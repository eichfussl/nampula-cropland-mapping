"""
PlanetScope-to-Sentinel-2 Co-Registration and Seasonal STM / NDVI-Trend Extraction
in Google Earth Engine.

Note: Accessing `projects/planet-nicfi/assets/basemaps/africa` requires an
authorized Planet / NICFI Google Earth Engine account.

Workflow:
1. Build cloud- and shadow-masked Sentinel-2 SR (SCL + Cloud Displacement Index
   CDI > -0.8; Qiu et al., 2019) 10 m median NIR reference composites per season.
2. Load monthly PlanetScope NICFI mosaics (`B, G, R, N -> blue, green, red, nir`),
   compute scaled NDVI (`x 10,000`, int16), estimate spatial displacement relative
   to the Sentinel-2 NIR median reference (`maxOffset=100, stiffness=5`), and warp
   all PlanetScope bands via `.displace()`.
3. Compute seasonal Spectral-Temporal Metrics (`mean, median, p10, p25, p75, p90, stdDev`)
   across `blue, green, red, nir, NDVI` (35 bands per 4-month window across
   `T1_OctJan`, `T2_FebMay`, `T3_JunSep` = 105 bands) plus 4 optional annual NDVI
   `formaTrend` metrics (109 PlanetScope bands total) across 2020-10-01 to 2021-10-01.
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

SEASONS = [
    ("ps1", "T1_OctJan", "2020-10-01", "2021-02-01"),
    ("ps2", "T2_FebMay", "2021-02-01", "2021-06-01"),
    ("ps3", "T3_JunSep", "2021-06-01", "2021-10-01"),
]


def mask_s2_scl(image: ee.Image) -> ee.Image:
    """Mask Sentinel-2 saturated, shadow, cloud, cirrus, and snow pixels using SCL."""
    scl = image.select("SCL")
    clear = (
        scl.neq(1)
        .And(scl.neq(3))
        .And(scl.neq(7))
        .And(scl.neq(8))
        .And(scl.neq(9))
        .And(scl.neq(10))
        .And(scl.neq(11))
    )
    return image.updateMask(clear)


def mask_s2_cdi(image: ee.Image) -> ee.Image:
    """Filter elevated clouds using the Sentinel-2 Cloud Displacement Index (> -0.8)."""
    cdi = ee.Algorithms.Sentinel2.CDI(image)
    return image.updateMask(cdi.gt(-0.8)).addBands(cdi)


def build_s2_nir_reference(start_date: str, end_date: str, aoi: ee.Geometry) -> ee.Image:
    """Create a 10 m seasonal Sentinel-2 NIR median reference image for co-registration."""
    s2 = (
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
        .filterBounds(aoi)
        .filterDate(start_date, end_date)
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 50))
        .map(mask_s2_scl)
        .map(mask_s2_cdi)
        .select(["B8"], ["nir"])
    )
    return s2.reduce(ee.Reducer.percentile([50])).rename("nir_med").toInt16().clip(aoi)


def coregister_ps_to_s2(
    start_date: str,
    end_date: str,
    aoi: ee.Geometry,
    ref_s2_nir: ee.Image,
    region_key: str = "africa",
    max_offset: float = 100,
    stiffness: float = 5,
) -> ee.ImageCollection:
    """Displace-register each PlanetScope NICFI mosaic against the Sentinel-2 NIR reference."""
    psm = (
        ee.ImageCollection(f"projects/planet-nicfi/assets/basemaps/{region_key}")
        .filterBounds(aoi)
        .filterDate(start_date, end_date)
        .select(["B", "G", "R", "N"], ["blue", "green", "red", "nir"])
        .map(
            lambda img: img.addBands(
                img.normalizedDifference(["nir", "red"]).multiply(10000).toInt16().rename("NDVI")
            )
        )
    )

    as_ref_nir = ref_s2_nir.select("nir_med").clip(aoi)
    ids = psm.aggregate_array("system:index").getInfo()
    if not ids:
        raise RuntimeError(f"No NICFI mosaics found for {start_date} to {end_date}.")

    registered_list = []
    for idx in ids:
        to_reg = ee.Image(psm.filter(ee.Filter.eq("system:index", idx)).first()).clip(aoi)
        displacement = to_reg.select("nir").displacement(
            as_ref_nir, maxOffset=max_offset, stiffness=stiffness
        )
        registered_list.append(to_reg.displace(displacement))

    return ee.ImageCollection.fromImages(registered_list)


def compute_ps_seasonal_stms(ps_col: ee.ImageCollection) -> ee.Image:
    """Compute seasonal mean, median, p10/p25/p75/p90, and stdDev across PS bands (35/season)."""
    bands = ["blue", "green", "red", "nir", "NDVI"]
    sel = ps_col.select(bands)
    return ee.Image.cat([
        sel.reduce(ee.Reducer.mean()),
        sel.reduce(ee.Reducer.median()),
        sel.reduce(ee.Reducer.percentile([10, 25, 75, 90])),
        sel.reduce(ee.Reducer.stdDev()),
    ]).toInt16()


def compute_ps_ndvi_forma_trend(
    aoi: ee.Geometry,
    start_date: str = "2020-10-01",
    end_date: str = "2021-10-01",
    region_key: str = "africa",
) -> ee.Image:
    """Compute annual PlanetScope NDVI formaTrend slopes/statistics."""
    ps_ndvi = (
        ee.ImageCollection(f"projects/planet-nicfi/assets/basemaps/{region_key}")
        .filterBounds(aoi)
        .filterDate(start_date, end_date)
        .map(
            lambda img: img.addBands(
                img.normalizedDifference(["N", "R"]).rename("NDVI")
            ).addBands(img.metadata("system:time_start").divide(1e18))
        )
    )
    return ps_ndvi.select("NDVI").formaTrend().clip(aoi)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Co-register PlanetScope NICFI mosaics to Sentinel-2 and export seasonal STMs."
    )
    parser.add_argument("--project", default=os.environ.get("GEE_PROJECT_ID", cfg.GEE_PROJECT_ID), help="GEE Cloud project ID")
    parser.add_argument("--region-key", default="africa", help="NICFI basemap region key")
    parser.add_argument("--max-offset", type=float, default=100, help="Maximum displacement offset in meters")
    parser.add_argument("--stiffness", type=float, default=5, help="Displacement warp stiffness")
    parser.add_argument("--export-ndvi-trend", action="store_true", help="Also prepare annual PS NDVI formaTrend asset export")
    parser.add_argument("--submit", action="store_true", help="Submit GEE batch export tasks")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ee.Initialize(project=args.project)

    nampula = ee.FeatureCollection("FAO/GAUL/2015/level1").filter(ee.Filter.eq("ADM1_NAME", "Nampula"))
    aoi = nampula.geometry().convexHull(1).simplify(1)

    for asset_key, season_label, start_date, end_date in SEASONS:
        ref_nir = build_s2_nir_reference(start_date, end_date, aoi)
        ps_reg = coregister_ps_to_s2(
            start_date,
            end_date,
            aoi,
            ref_nir,
            region_key=args.region_key,
            max_offset=args.max_offset,
            stiffness=args.stiffness,
        )
        stm_img = compute_ps_seasonal_stms(ps_reg)
        target_asset = cfg.ASSETS[asset_key]
        task = ee.batch.Export.image.toAsset(
            image=stm_img,
            description=f"PS_CoReg_STM_{season_label}",
            assetId=target_asset,
            region=aoi,
            scale=4.77,
            maxPixels=1e13,
        )
        if args.submit:
            task.start()
            print(f"Submitted PS co-registration export ({season_label}): {task.id} -> {target_asset}")
        else:
            print(f"Dry run complete ({season_label}). Pass --submit to export to {target_asset}.")

    if args.export_ndvi_trend:
        ps_trend = compute_ps_ndvi_forma_trend(aoi, region_key=args.region_key)
        trend_asset = cfg.ASSETS["ps_ndvi"]
        task_trend = ee.batch.Export.image.toAsset(
            image=ps_trend,
            description="PS_2021_NDVIFormTrend",
            assetId=trend_asset,
            region=aoi,
            scale=4.77,
            maxPixels=1e13,
        )
        if args.submit:
            task_trend.start()
            print(f"Submitted PS NDVI formaTrend export: {task_trend.id} -> {trend_asset}")
        else:
            print(f"Dry run complete (PS NDVI trend). Pass --submit to export to {trend_asset}.")


if __name__ == "__main__":
    main()
