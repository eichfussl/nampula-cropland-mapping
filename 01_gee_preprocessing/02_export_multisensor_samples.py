"""
Sample multi-sensor Earth Observation predictors in Google Earth Engine at
training and stratified validation locations and export CSV tables to Drive.

By default, exports open Copernicus Sentinel-1 + Sentinel-2 features (204 bands).
Pass --include-ps if private PlanetScope NICFI GEE assets are configured.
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export multi-sensor training/validation feature CSVs from GEE.")
    parser.add_argument("--project", default=os.environ.get("GEE_PROJECT_ID", cfg.GEE_PROJECT_ID), help="GEE Cloud project ID")
    parser.add_argument("--train-asset", default=cfg.ASSETS["train_fc"], help="Training FeatureCollection asset ID")
    parser.add_argument("--val-asset", default=cfg.ASSETS["val_fc"], help="Validation FeatureCollection asset ID")
    parser.add_argument("--train-label-col", default="class_id", help="Label column in training FeatureCollection")
    parser.add_argument("--val-label-col", default="class_id", help="Label column in validation FeatureCollection")
    parser.add_argument("--drive-folder", default=cfg.DRIVE_EXPORT_FOLDER, help="Destination Google Drive folder")
    parser.add_argument("--include-ps", action="store_true", help="Include PlanetScope assets (requires NICFI license)")
    parser.add_argument("--submit", action="store_true", help="Submit GEE batch export tasks")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ee.Initialize(project=args.project)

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

    prefixed_images = [img.regexpRename("^", f"{prefix}_") for prefix, img in datasets.items()]
    composite = ee.Image.cat(prefixed_images).addBands(ee.Image.pixelLonLat())

    target_label = "class_id"
    train_fc = ee.FeatureCollection(args.train_asset).map(lambda f: f.set(target_label, f.get(args.train_label_col)))
    val_fc = ee.FeatureCollection(args.val_asset).map(lambda f: f.set(target_label, f.get(args.val_label_col)))

    train_samples = composite.sampleRegions(
        collection=train_fc,
        properties=[target_label],
        scale=10,
        geometries=False,
        tileScale=16,
    )
    val_samples = composite.sampleRegions(
        collection=val_fc,
        properties=[target_label, "strtCls"],
        scale=10,
        geometries=False,
        tileScale=16,
    )

    prefix_tag = "s1_s2_ps" if args.include_ps else "s1_s2_open"
    task_train = ee.batch.Export.table.toDrive(
        collection=train_samples,
        description=f"Export_{prefix_tag}_Train_CSV",
        folder=args.drive_folder,
        fileNamePrefix=f"{prefix_tag}_train_features",
        fileFormat="CSV",
    )
    task_val = ee.batch.Export.table.toDrive(
        collection=val_samples,
        description=f"Export_{prefix_tag}_Val_CSV",
        folder=args.drive_folder,
        fileNamePrefix=f"{prefix_tag}_val_features",
        fileFormat="CSV",
    )

    if args.submit:
        task_train.start()
        task_val.start()
        print(f"Submitted train export task: {task_train.id}")
        print(f"Submitted val export task:   {task_val.id}")
    else:
        print(f"Dry run complete ({prefix_tag}). Pass --submit to export CSVs to Drive folder '{args.drive_folder}'.")


if __name__ == "__main__":
    main()
