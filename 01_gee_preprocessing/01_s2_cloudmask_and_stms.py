"""
Sentinel-2 cloud/shadow masking (s2cloudless) and seasonal Spectral-Temporal Metric (STM)
extraction in Google Earth Engine for Nampula Province (2020-10-01 to 2021-10-01).

Produces 156 features across three 4-month windows (T1_OctJan, T2_FebMay, T3_JunSep):
- 12 base bands (B2-B12, NDVI, NDMI) x 4 reducers (median, stdDev, p25, p75) = 48 / window
- 4 NDVI formaTrend features (long-term, short-term, t-test, Hansen) = 4 / window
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


CLOUD_FILTER = 80
CLD_PRB_THRESH = 50
NIR_DRK_THRESH = 0.15
CLD_PRJ_DIST = 10  # 10 m pixels
BUFFER = 30  # meters

TIMESTEP_DEFINITIONS = [
    {"label": "T1_OctJan", "start": "2020-10-01", "end": "2021-02-01"},
    {"label": "T2_FebMay", "start": "2021-02-01", "end": "2021-06-01"},
    {"label": "T3_JunSep", "start": "2021-06-01", "end": "2021-10-01"},
]

SPECTRAL_BANDS = ["B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12"]
INDEX_BANDS = ["NDVI", "NDMI"]
ALL_BASE_BANDS = SPECTRAL_BANDS + INDEX_BANDS


def get_s2_sr_cld_col(aoi: ee.Geometry, start_date: str, end_date: str) -> ee.ImageCollection:
    """Join Sentinel-2 SR Harmonized with s2cloudless probability collection."""
    s2_sr = (
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
        .filterBounds(aoi)
        .filterDate(start_date, end_date)
        .filter(ee.Filter.lte("CLOUDY_PIXEL_PERCENTAGE", CLOUD_FILTER))
    )
    s2_cloudless = (
        ee.ImageCollection("COPERNICUS/S2_CLOUD_PROBABILITY")
        .filterBounds(aoi)
        .filterDate(start_date, end_date)
    )
    return ee.ImageCollection(
        ee.Join.saveFirst("s2cloudless").apply(
            primary=s2_sr,
            secondary=s2_cloudless,
            condition=ee.Filter.equals(leftField="system:index", rightField="system:index"),
        )
    )


def apply_cloud_shadow_mask(img: ee.Image) -> ee.Image:
    """Mask clouds and projected cloud shadows using s2cloudless and solar geometry."""
    cld_prb = ee.Image(img.get("s2cloudless")).select("probability")
    is_cloud = cld_prb.gt(CLD_PRB_THRESH).rename("clouds")

    not_water = img.select("SCL").neq(6)
    dark_pixels = img.select("B8").lt(NIR_DRK_THRESH * 1e4).multiply(not_water).rename("dark_pixels")

    shadow_azimuth = ee.Number(90).subtract(ee.Number(img.get("MEAN_SOLAR_AZIMUTH_ANGLE")))
    max_dist_pixels = ee.Number(CLD_PRJ_DIST).multiply(10).toInt().min(511)

    cld_proj = (
        is_cloud.directionalDistanceTransform(shadow_azimuth, max_dist_pixels)
        .reproject(crs=img.select(0).projection(), scale=100)
        .select("distance")
        .mask()
        .rename("cloud_transform")
    )

    shadows = cld_proj.multiply(dark_pixels).rename("shadows")
    is_cld_shdw = is_cloud.add(shadows).gt(0)

    cloudmask = (
        is_cld_shdw.focalMin(2)
        .focalMax(BUFFER * 2 / 20)
        .reproject(crs=img.select([0]).projection(), scale=20)
        .rename("cloudmask")
    )
    return img.select("B.*").updateMask(cloudmask.Not())


def add_indices(img: ee.Image) -> ee.Image:
    """Compute NDVI and NDMI scaled by 10,000 for int16 asset storage."""
    ndvi = img.normalizedDifference(["B8", "B4"]).multiply(10000).rename("NDVI")
    ndmi = img.normalizedDifference(["B8", "B11"]).multiply(10000).rename("NDMI")
    return img.addBands([ndvi, ndmi])


def process_timestep(timestep_info: dict, full_collection: ee.ImageCollection) -> ee.Image:
    """Compute base STMs (int16) and NDVI formaTrend features (int32) for one window."""
    label = timestep_info["label"]
    subset = full_collection.filterDate(timestep_info["start"], timestep_info["end"])

    stats_reducer = (
        ee.Reducer.median()
        .combine(reducer2=ee.Reducer.stdDev(), sharedInputs=True)
        .combine(reducer2=ee.Reducer.percentile([25, 75], ["p25", "p75"]), sharedInputs=True)
    )
    stats = subset.select(ALL_BASE_BANDS).reduce(stats_reducer)

    stat_bands = [
        stats.select(f"{band}_{metric}").rename(f"{band}_{metric}_{label}")
        for band in ALL_BASE_BANDS
        for metric in ["median", "stdDev", "p25", "p75"]
    ]
    base_stats_image = ee.Image.cat(stat_bands).toInt16()

    forma_trends = subset.select("NDVI").formaTrend()
    ndvi_trends = ee.Image.cat([
        forma_trends.select(0).multiply(100000).toInt32().rename(f"NDVI_formaLongTerm_{label}"),
        forma_trends.select(1).multiply(100000).toInt32().rename(f"NDVI_formaShortTerm_{label}"),
        forma_trends.select(2).multiply(10000).toInt32().rename(f"NDVI_formaTTest_{label}"),
        forma_trends.select(3).multiply(10000).toInt32().rename(f"NDVI_formaHansen_{label}"),
    ])
    return base_stats_image.addBands(ndvi_trends)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build and optionally export Sentinel-2 seasonal STMs in GEE.")
    parser.add_argument("--project", default=os.environ.get("GEE_PROJECT_ID", cfg.GEE_PROJECT_ID), help="GEE Cloud project ID")
    parser.add_argument("--asset-id", default=cfg.ASSETS["s2_stms"], help="Target GEE Image asset ID")
    parser.add_argument("--submit", action="store_true", help="Submit GEE batch export task")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ee.Initialize(project=args.project)

    nampula = ee.FeatureCollection("FAO/GAUL/2015/level1").filter(ee.Filter.eq("ADM1_NAME", "Nampula"))
    aoi = nampula.geometry().convexHull(1).simplify(1)

    s2_collection = get_s2_sr_cld_col(aoi, "2020-10-01", "2021-10-01")
    masked_collection = s2_collection.map(apply_cloud_shadow_mask).map(add_indices)

    timestep_images = [process_timestep(ts, masked_collection) for ts in TIMESTEP_DEFINITIONS]
    final_image = ee.Image.cat(timestep_images)

    total_bands = final_image.bandNames().size().getInfo()
    print(f"Prepared Sentinel-2 STM stack with {total_bands} bands (expected: 156).")

    task = ee.batch.Export.image.toAsset(
        image=final_image,
        description="S2_156_Metrics_2020_2021_Export",
        assetId=args.asset_id,
        region=aoi,
        scale=10,
        crs="EPSG:4326",
        maxPixels=1e13,
    )
    if args.submit:
        task.start()
        print(f"Submitted GEE export task: {task.id} -> {args.asset_id}")
    else:
        print(f"Dry run complete. Pass --submit to export to {args.asset_id}.")


if __name__ == "__main__":
    main()
