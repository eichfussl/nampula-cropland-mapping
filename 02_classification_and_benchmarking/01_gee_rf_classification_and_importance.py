"""
Train a 500-tree Random Forest classifier in Google Earth Engine and extract
variable importance (Total Gini Decrease) across multi-sensor predictors.
"""

import argparse
import importlib.util
import os
import sys
from pathlib import Path

import ee
import matplotlib.pyplot as plt
import pandas as pd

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


def assign_dataset(feature_name: str, dataset_prefixes: list[str]) -> str:
    for prefix in dataset_prefixes:
        if feature_name.startswith(f"{prefix}_"):
            return prefix
    return "other"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract GEE Random Forest feature importance.")
    parser.add_argument("--project", default=os.environ.get("GEE_PROJECT_ID", cfg.GEE_PROJECT_ID), help="GEE Cloud project ID")
    parser.add_argument("--train-asset", default=cfg.ASSETS["train_fc"], help="Training FeatureCollection asset ID")
    parser.add_argument("--train-label-col", default="class_id", help="Training label column name")
    parser.add_argument("--include-ps", action="store_true", help="Include PlanetScope NICFI assets if available")
    parser.add_argument("--top-n", type=int, default=50, help="Number of top features to plot")
    parser.add_argument("--out-csv", default=None, help="Optional CSV output path for all importance scores")
    parser.add_argument("--out-fig", default=None, help="Optional PNG output path for the importance chart")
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
    composite = ee.Image.cat(prefixed_images)
    feature_names = composite.bandNames().getInfo()

    label_property = args.train_label_col
    training_fc = ee.FeatureCollection(args.train_asset)
    training_samples = composite.sampleRegions(
        collection=training_fc,
        properties=[label_property],
        scale=10,
        geometries=False,
    )

    classifier = ee.Classifier.smileRandomForest(numberOfTrees=500, seed=42).train(
        features=training_samples,
        classProperty=label_property,
        inputProperties=feature_names,
    )

    importance_dict = ee.Dictionary(classifier.explain().get("importance")).getInfo()
    df_importance = (
        pd.DataFrame(list(importance_dict.items()), columns=["Feature", "Score"])
        .sort_values(by="Score", ascending=True)
        .reset_index(drop=True)
    )

    dataset_prefixes = sorted(datasets.keys(), key=len, reverse=True)
    df_importance["Dataset"] = df_importance["Feature"].apply(lambda f: assign_dataset(f, dataset_prefixes))

    if args.out_csv:
        Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
        df_importance.sort_values(by="Score", ascending=False).to_csv(args.out_csv, index=False)

    df_plot = df_importance.tail(args.top_n)
    color_map = {"s1": "#e41a1c", "s2": "#377eb8", "ps1": "#4daf4a", "ps2": "#4daf4a", "ps3": "#4daf4a", "ps_ndvi": "#4daf4a"}
    bar_colors = [color_map.get(d, "#999999") for d in df_plot["Dataset"]]

    plt.figure(figsize=(10, 8))
    plt.barh(df_plot["Feature"], df_plot["Score"], color=bar_colors)
    plt.xlabel("Variable Importance (Total Gini Decrease)")
    plt.title(f"Random Forest Feature Importance (Top {args.top_n} Predictors)")
    plt.grid(axis="x", linestyle="--", alpha=0.7)
    plt.tight_layout()

    if args.out_fig:
        Path(args.out_fig).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(args.out_fig, dpi=500, bbox_inches="tight", facecolor="white")
        plt.close()
    else:
        plt.show()

    print(df_importance.sort_values(by="Score", ascending=False).head(args.top_n).to_string(index=False))


if __name__ == "__main__":
    main()
