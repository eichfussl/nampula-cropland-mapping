# Stage 1: Google Earth Engine Preprocessing & Feature Extraction

Scripts in this directory reproduce the multi-sensor feature engineering and AlphaEarth Foundations (AEF) sampling workflow in Google Earth Engine (GEE).

## Scripts

1. **`00_s1_monthly_metrics.py`**
   - Filters `COPERNICUS/S1_GRD` (`IW`, dual-pol `VV`+`VH`) over Nampula Province, masks extreme incidence angles (`20 deg < angle < 50 deg`), converts dB backscatter to linear scale (`10^(x/10)`), and computes monthly `mean` and `stdDev` across 12 months (`2020-10-01` to `2021-09-30`), scaled `x 10,000` (`int16`, **48 bands total**).
2. **`01_s2_cloudmask_and_stms.py`**
   - Fetches Harmonized Sentinel-2 Surface Reflectance (`COPERNICUS/S2_SR_HARMONIZED`) joined with `s2cloudless` (`COPERNICUS/S2_CLOUD_PROBABILITY`).
   - Masks clouds (`probability > 50`) and projected cloud shadows using solar azimuth geometry, NIR dark-pixel detection, and focal morphological dilation.
   - Computes scaled `NDVI` and `NDMI` (`x 10,000`) and summarizes 12 optical bands (`B2`–`B12`, `NDVI`, `NDMI`) across three 4-month windows (`T1_OctJan`, `T2_FebMay`, `T3_JunSep`) using median, stdDev, p25, and p75 (48 bands/window), plus 4 `formaTrend()` NDVI trend metrics (52 bands/window; **156 bands total**).
3. **`01b_ps_coregistration_and_stms.py`**
   - Co-registers monthly PlanetScope NICFI mosaics (`projects/planet-nicfi/assets/basemaps/africa`, requires authorized NICFI GEE access) to seasonal 10 m Sentinel-2 NIR median reference composites (masked via SCL + Cloud Displacement Index `CDI > -0.8`) using `ee.Image.displacement()` / `.displace()` (`maxOffset=100`, `stiffness=5`), computes seasonal STMs (`mean`, `median`, `p10`, `p25`, `p75`, `p90`, `stdDev` across `blue`, `green`, `red`, `nir`, `NDVI` = 35 bands/season), and optionally exports annual `formaTrend()` NDVI slopes (`--export-ndvi-trend`; 109 PlanetScope bands total).
4. **`02_export_multisensor_samples.py`**
   - Stacks Sentinel-1 monthly metrics (`s1_*`, 48 features) and Sentinel-2 STMs (`s2_*`, 156 features) — and optionally commercial PlanetScope NICFI composites (`ps1_*`, `ps2_*`, `ps3_*`, `ps_ndvi_*`) when `--include-ps` is passed and private NICFI GEE assets exist — adds `pixelLonLat()`, samples training and validation points at 10 m, and prepares Google Drive CSV exports. Defaults to `class_id` labels (`--train-label-col` / `--val-label-col`).
5. **`03_export_aef_embeddings.py`**
   - Samples the annual 10 m 64-band `GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL` mosaic (`A00`–`A63`) for 2021 at training and stratified validation locations and exports CSV tables to Google Drive.

## Execution

Authenticate with Earth Engine (`earthengine authenticate`), copy `config.example.py` to `config.py` (or set `GEE_PROJECT_ID` / `GEE_ASSET_PREFIX`), and run with `--submit` when ready to start GEE batch tasks:

```bash
python 01_gee_preprocessing/00_s1_monthly_metrics.py --project your-gee-project-id --submit
python 01_gee_preprocessing/01_s2_cloudmask_and_stms.py --project your-gee-project-id --submit
```
