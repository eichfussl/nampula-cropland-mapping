"""
GEE Random Forest baseline on 2021 64-band AlphaEarth Foundations (AEF) embeddings.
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
    parser = argparse.ArgumentParser(description="Evaluate GEE RF baseline on 2021 AEF embeddings.")
    parser.add_argument("--project", default=os.environ.get("GEE_PROJECT_ID", cfg.GEE_PROJECT_ID), help="GEE Cloud project ID")
    parser.add_argument("--train-asset", default=cfg.ASSETS["train_fc"], help="Training FeatureCollection asset ID")
    parser.add_argument("--val-asset", default=cfg.ASSETS["val_fc"], help="Validation FeatureCollection asset ID")
    parser.add_argument("--train-label-col", default="class_id", help="Label column in training FeatureCollection")
    parser.add_argument("--val-label-col", default="class_id", help="Label column in validation FeatureCollection")
    parser.add_argument("--year", type=int, default=2021, help="AEF annual composite year")
    parser.add_argument("--num-trees", type=int, default=500, help="Number of trees in smileRandomForest")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--drive-folder", default=cfg.DRIVE_EXPORT_FOLDER, help="Optional Google Drive folder for map export")
    parser.add_argument("--export-map", action="store_true", help="Prepare classified map export to Drive")
    parser.add_argument("--submit", action="store_true", help="Submit export task when --export-map is enabled")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ee.Initialize(project=args.project)

    aef_mosaic = (
        ee.ImageCollection("GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL")
        .filter(ee.Filter.calendarRange(args.year, args.year, "year"))
        .mosaic()
    )
    feature_bands = aef_mosaic.bandNames()

    train_fc = ee.FeatureCollection(args.train_asset)
    val_fc = ee.FeatureCollection(args.val_asset)

    train_samples = aef_mosaic.sampleRegions(
        collection=train_fc,
        properties=[args.train_label_col],
        scale=10,
        tileScale=4,
        geometries=False,
    )
    val_samples = aef_mosaic.sampleRegions(
        collection=val_fc,
        properties=[args.val_label_col],
        scale=10,
        tileScale=4,
        geometries=False,
    )

    rf_classifier = (
        ee.Classifier.smileRandomForest(numberOfTrees=args.num_trees, seed=args.seed)
        .setOutputMode("CLASSIFICATION")
        .train(
            features=train_samples,
            classProperty=args.train_label_col,
            inputProperties=feature_bands,
        )
    )

    val_classified = val_samples.classify(rf_classifier)
    error_matrix = val_classified.errorMatrix(actual=args.val_label_col, predicted="classification")

    print("--- AEF GEE RF VALIDATION RESULTS ---")
    print("Confusion Matrix:\n", error_matrix.getInfo())
    print("Overall Accuracy:", round(error_matrix.accuracy().getInfo(), 4))
    print("Kappa Coefficient:", round(error_matrix.kappa().getInfo(), 4))
    print("Producer's Accuracy:", error_matrix.producersAccuracy().getInfo())
    print("User's Accuracy:", error_matrix.consumersAccuracy().getInfo())

    if args.export_map:
        classified_map = aef_mosaic.classify(rf_classifier)
        roi = train_fc.geometry().bounds()
        export_task = ee.batch.Export.image.toDrive(
            image=classified_map,
            description=f"AEF_RF_Classification_{args.year}",
            folder=args.drive_folder,
            scale=10,
            region=roi,
            maxPixels=1e13,
        )
        if args.submit:
            export_task.start()
            print(f"Submitted map export task: {export_task.id}")
        else:
            print("Dry run for map export. Pass --submit to start the task.")


if __name__ == "__main__":
    main()
