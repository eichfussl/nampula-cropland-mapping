"""
Sample 2021 AlphaEarth Foundations (AEF) 64-band annual embeddings at training
and stratified validation points in Google Earth Engine and export to Drive.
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
    parser = argparse.ArgumentParser(description="Export 2021 AEF embedding CSVs from GEE.")
    parser.add_argument("--project", default=os.environ.get("GEE_PROJECT_ID", cfg.GEE_PROJECT_ID), help="GEE Cloud project ID")
    parser.add_argument("--train-asset", default=cfg.ASSETS["train_fc"], help="Training FeatureCollection asset ID")
    parser.add_argument("--val-asset", default=cfg.ASSETS["val_fc"], help="Validation FeatureCollection asset ID")
    parser.add_argument("--train-label-col", default="class_id", help="Label column in training FeatureCollection")
    parser.add_argument("--val-label-col", default="class_id", help="Label column in validation FeatureCollection")
    parser.add_argument("--year", type=int, default=2021, help="AEF embedding mosaic year")
    parser.add_argument("--drive-folder", default=cfg.DRIVE_EXPORT_FOLDER, help="Destination Google Drive folder")
    parser.add_argument("--submit", action="store_true", help="Submit GEE batch export tasks")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ee.Initialize(project=args.project)

    aef_mosaic = (
        ee.ImageCollection("GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL")
        .filter(ee.Filter.calendarRange(args.year, args.year, "year"))
        .mosaic()
    )
    aef_bands = [f"A{i:02d}" for i in range(64)]

    train_fc = ee.FeatureCollection(args.train_asset).map(lambda f: f.set("class_id", f.get(args.train_label_col)))
    val_fc = ee.FeatureCollection(args.val_asset).map(lambda f: f.set("class_id", f.get(args.val_label_col)))

    train_samples = aef_mosaic.sampleRegions(
        collection=train_fc,
        properties=["class_id"],
        scale=10,
        tileScale=4,
        geometries=False,
    )
    val_samples = aef_mosaic.sampleRegions(
        collection=val_fc,
        properties=["class_id", "strtCls"],
        scale=10,
        tileScale=4,
        geometries=False,
    )

    task_train = ee.batch.Export.table.toDrive(
        collection=train_samples,
        description=f"AEF_Train_Samples_{args.year}",
        folder=args.drive_folder,
        fileNamePrefix=f"aef_{args.year}_train_embeddings",
        fileFormat="CSV",
        selectors=["class_id"] + aef_bands,
    )
    task_val = ee.batch.Export.table.toDrive(
        collection=val_samples,
        description=f"AEF_Val_Samples_{args.year}",
        folder=args.drive_folder,
        fileNamePrefix=f"aef_{args.year}_val_embeddings",
        fileFormat="CSV",
        selectors=["class_id", "strtCls"] + aef_bands,
    )

    if args.submit:
        task_train.start()
        task_val.start()
        print(f"Submitted AEF train export: {task_train.id}")
        print(f"Submitted AEF val export:   {task_val.id}")
    else:
        print(f"Dry run complete for AEF {args.year}. Pass --submit to export CSVs to Drive.")


if __name__ == "__main__":
    main()
