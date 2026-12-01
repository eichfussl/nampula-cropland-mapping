"""
GEE Random Forest 10 m classification and 3-class cropland probability export.

Supports:
- `--mode classification`: exports the 8-class 10 m land-cover map (`0..7`).
- `--mode prob3`: trains RF in `MULTIPROBABILITY` mode and exports a 3-band
  int16 probability asset (`floodcrop`, `raincrop`, `noncrop` as max across classes 2..7,
  scaled x 10,000) used in Stage 3 probability thresholding.
"""

import argparse
import importlib.util
import os
import sys
from pathlib import Path

import ee

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _load_config():
    try:
        import config as cfg_mod
        return cfg_mod
    except ImportError:
        spec = importlib.util.spec_from_file_location("config_example", REPO_ROOT / "config.example.py")
        cfg_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cfg_mod)
        return cfg_mod


cfg = _load_config()

CLASS_PROB_LABELS = ["floodcrop", "raincrop", "wet", "wood", "shrub", "soil", "urban", "water"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train GEE RF and export 10 m classification or 3-class probabilities.")
    parser.add_argument("--project", default=os.environ.get("GEE_PROJECT_ID", cfg.GEE_PROJECT_ID), help="GEE Cloud project ID")
    parser.add_argument("--train-asset", default=cfg.ASSETS["train_fc"], help="Training FeatureCollection asset ID")
    parser.add_argument("--train-label-col", default="class_id", help="Training label column name")
    parser.add_argument("--include-ps", action="store_true", help="Include PlanetScope NICFI assets if available")
    parser.add_argument("--include-hand", action="store_true", help="Include MERIT Hydro HAND band")
    parser.add_argument("--mode", choices=["classification", "prob3"], default="classification", help="Output mode")
    parser.add_argument("--num-trees", type=int, default=500, help="Number of trees in smileRandomForest")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--asset-id", default=None, help="Override output GEE Image asset ID")
    parser.add_argument("--submit", action="store_true", help="Submit GEE batch export task")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ee.Initialize(project=args.project)

    nampula = ee.FeatureCollection("FAO/GAUL/2015/level1").filter(ee.Filter.eq("ADM1_NAME", "Nampula"))
    nampula_geo = nampula.geometry()

    datasets = {
        "s1": ee.Image(cfg.ASSETS["s1_monthly"]),
        "s2": ee.Image(cfg.ASSETS["s2_stms"]),
    }
    if args.include_ps:
        datasets.update({
            "ps1": ee.Image(cfg.ASSETS["ps1"]),
            "ps2": ee.Image(cfg.ASSETS["ps2"]),
            "ps3": ee.Image(cfg.ASSETS["ps3"]),
            "ps_ndvi": ee.Image(cfg.ASSETS["ps_ndvi"]),
        })

    prefixed = [img.regexpRename("^", f"{prefix}_") for prefix, img in datasets.items()]
    composite = ee.Image.cat(prefixed)
    if args.include_hand:
        composite = composite.addBands(ee.Image("MERIT/Hydro/v1_0_1").select("hnd"))

    feature_names = composite.bandNames()
    train_fc = ee.FeatureCollection(args.train_asset)
    training_samples = composite.sampleRegions(
        collection=train_fc,
        properties=[args.train_label_col],
        scale=10,
        tileScale=16,
        geometries=False,
    )

    rf = ee.Classifier.smileRandomForest(numberOfTrees=args.num_trees, seed=args.seed)
    if args.mode == "prob3":
        rf = rf.setOutputMode("MULTIPROBABILITY")

    classifier = rf.train(
        features=training_samples,
        classProperty=args.train_label_col,
        inputProperties=feature_names,
    )

    if args.mode == "classification":
        out_img = composite.classify(classifier).toInt8().clip(nampula_geo)
        default_asset = cfg.ASSETS["classified_map_10m"]
        desc = "Nampula_10m_RF_Classification"
    else:
        prob_8 = composite.classify(classifier).arrayFlatten([CLASS_PROB_LABELS]).multiply(10000).toInt16()
        prob_fc_rc = prob_8.select(["floodcrop", "raincrop"])
        prob_noncrop = prob_8.select(["wet", "wood", "shrub", "soil", "urban", "water"]).reduce(ee.Reducer.max()).rename("noncrop").toInt16()
        out_img = prob_fc_rc.addBands(prob_noncrop).clip(nampula_geo)
        default_asset = cfg.ASSETS["prob_3class_10m"]
        desc = "Nampula_10m_RF_Probabilities_3Class"

    target_asset = args.asset_id or default_asset
    task = ee.batch.Export.image.toAsset(
        image=out_img,
        description=desc,
        assetId=target_asset,
        region=nampula_geo,
        scale=10,
        maxPixels=1e13,
    )
    if args.submit:
        task.start()
        print(f"Submitted GEE export task ({args.mode}): {task.id} -> {target_asset}")
    else:
        print(f"Dry run complete ({args.mode}). Pass --submit to export to {target_asset}.")


if __name__ == "__main__":
    main()
