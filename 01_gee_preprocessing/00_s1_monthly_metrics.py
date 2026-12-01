"""
Monthly Sentinel-1 GRD (IW, VV + VH) backscatter mean and standard deviation
metric computation in Google Earth Engine for Nampula Province (2020-10 to 2021-09).

Produces 48 bands across 12 monthly timesteps (VH_mean, VV_mean, VH_stdDev,
VV_stdDev; linear power scaled by 10,000 and stored as int16).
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

# Note: GEE ee.Filter.date end dates are exclusive (preserved verbatim for exact asset parity)
MONTHLY_WINDOWS = [
    ("2020-10-01", "2020-10-31"),
    ("2020-11-01", "2020-11-30"),
    ("2020-12-01", "2020-12-31"),
    ("2021-01-01", "2021-01-31"),
    ("2021-02-01", "2021-02-28"),
    ("2021-03-01", "2021-03-31"),
    ("2021-04-01", "2021-04-30"),
    ("2021-05-01", "2021-05-31"),
    ("2021-06-01", "2021-06-30"),
    ("2021-07-01", "2021-07-31"),
    ("2021-08-01", "2021-08-31"),
    ("2021-09-01", "2021-09-30"),
]


def mask_edge(image: ee.Image) -> ee.Image:
    """Mask extreme incidence angles outside [20, 50] degrees."""
    angle = image.select("angle")
    return image.updateMask(angle.gt(20).And(angle.lt(50)))


def db_to_lin(image: ee.Image) -> ee.Image:
    """Convert Sentinel-1 backscatter from dB to linear scale."""
    band_names = image.bandNames()
    return ee.Image.constant(10).pow(image.select(band_names).divide(10)).rename(band_names)


def compute_monthly_metrics(s1_collection: ee.ImageCollection) -> ee.Image:
    """Compute monthly linear mean and stdDev for VV and VH across 12 timesteps."""
    timestep_filters = [ee.Filter.date(start, end) for start, end in MONTHLY_WINDOWS]

    def per_month(timestep):
        filtered = s1_collection.filter(timestep).select(["VH", "VV"]).map(db_to_lin)
        mean_img = filtered.reduce(ee.Reducer.mean()).rename(["VHmean", "VVmean"])
        std_img = filtered.reduce(ee.Reducer.stdDev()).rename(["VHstdDev", "VVstdDev"])
        return mean_img.addBands(std_img)

    stats_ic = ee.ImageCollection(ee.List(timestep_filters).map(per_month))
    target_names = [
        name
        for t in range(1, len(MONTHLY_WINDOWS) + 1)
        for name in (f"VH_mean_time{t}", f"VV_mean_time{t}", f"VH_stdDev_time{t}", f"VV_stdDev_time{t}")
    ]
    return stats_ic.toBands().rename(target_names).multiply(10000).toInt16()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compute and optionally export monthly Sentinel-1 metrics in GEE.")
    parser.add_argument("--project", default=os.environ.get("GEE_PROJECT_ID", cfg.GEE_PROJECT_ID), help="GEE Cloud project ID")
    parser.add_argument("--asset-id", default=cfg.ASSETS["s1_monthly"], help="Target GEE Image asset ID")
    parser.add_argument("--submit", action="store_true", help="Submit GEE batch export task")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ee.Initialize(project=args.project)

    nampula = ee.FeatureCollection("FAO/GAUL/2015/level1").filter(ee.Filter.eq("ADM1_NAME", "Nampula"))
    nampula_geo = nampula.geometry()

    s1_coll = (
        ee.ImageCollection("COPERNICUS/S1_GRD")
        .filter(ee.Filter.eq("instrumentMode", "IW"))
        .filterBounds(nampula_geo)
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH"))
        .map(mask_edge)
    )

    s1_monthly = compute_monthly_metrics(s1_coll)
    print(f"Prepared Sentinel-1 monthly stack ({len(MONTHLY_WINDOWS) * 4} expected bands).")

    task = ee.batch.Export.image.toAsset(
        image=s1_monthly,
        description="S1_Monthly_VHVV_2020_2021_Export",
        assetId=args.asset_id,
        region=nampula_geo,
        scale=10,
        maxPixels=1e13,
    )
    if args.submit:
        task.start()
        print(f"Submitted GEE export task: {task.id} -> {args.asset_id}")
    else:
        print(f"Dry run complete. Pass --submit to export to {args.asset_id}.")


if __name__ == "__main__":
    main()
