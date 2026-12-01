# Unpacking Smallholder Rainfed and Floodplain Cropland in sub-Saharan African Drylands: A Multi-Sensor Mapping Approach

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Data: Zenodo](https://img.shields.io/badge/Data%20%26%20Maps-Zenodo%20DOI%2010.5281%2Fzenodo.24724348-0a66c2)](https://doi.org/10.5281/zenodo.24724348)

Reference workflow and reproducible code repository for:

> Eichfuss, L., Lisboa, S. N., Hostert, P., Meyfroidt, P., & Rufin, P. *Unpacking Smallholder Rainfed and Floodplain Cropland in sub-Saharan African Drylands: A Multi-Sensor Mapping Approach.* Submitted to *Science of Remote Sensing*.

![Workflow overview](docs/Fig2_workflow.png)

## Overview

This repository provides the modular Google Earth Engine (GEE), Python, and R workflow for mapping **eight land-cover classes** and postprocessing **three target cropland classes** (`0 = Floodplain Cropland`, `1 = Rainfed Cropland`, `2 = Non-Cropland`) across Nampula Province, northern Mozambique (2020–2021):

| ID | Full Land Cover Class | Postprocessed 3-Class Map |
|---:|---|---|
| 0 | Floodplain Cropland | Floodplain Cropland (`0`) |
| 1 | Rainfed Cropland | Rainfed Cropland (`1`) |
| 2 | Wetland | Non-Cropland (`2`) |
| 3 | Woodland | Non-Cropland (`2`) |
| 4 | Shrubland | Non-Cropland (`2`) |
| 5 | Bare land | Non-Cropland (`2`) |
| 6 | Urban | Non-Cropland (`2`) |
| 7 | Water | Non-Cropland (`2`) |

The workflow covers the three core processing and modeling stages shown in `docs/Fig2_workflow.png`:

1. **Preprocessing (`01_gee_preprocessing/`)**: Monthly Sentinel-1 SAR backscatter metrics (`VH`/`VV` mean & stdDev), cloud- and shadow-masked Sentinel-2 spectral-temporal metrics (STMs) + `formaTrend` NDVI features, PlanetScope-to-Sentinel-2 co-registration and seasonal STMs, multi-sensor feature export, and AlphaEarth Foundations (AEF) annual embedding export in Google Earth Engine.
2. **Classification & Benchmarking (`02_classification_and_benchmarking/`)**: GEE Random Forest 10 m classification and 3-class probability export, GEE RF feature importance, GEE AEF RF baseline, and the local classifier benchmark and hyperparameter sensitivity suite comparing **Random Forest (RF)**, **SVM**, **LightGBM**, **1D-CNN**, and **Temporal Transformer** under three-way stratified data partitioning.
3. **Postprocessing & Validation (`03_postprocessing_and_validation/`)**: Per-class ROC/PR probability thresholding (`17.9%` / `17.0%`) and HAND/DEM filtering, design-based area-adjusted accuracy & area estimation via R `mapac` (Stehman, 2014; Olofsson et al., 2014), and 500 m cropland fraction distribution mapping.

## Data Availability & NICFI PlanetScope Licensing Note

Representative demonstration subsets (`n = 800` training points = `100` per class across classes `0..7`; `n = 800` stratified validation points = `100` per mapped stratum `strtCls` across strata `0..7`), the postprocessed **10 m 3-class cropland map** (`maps/nampula_cropland_10m_2021.tif`), derived **500 m and 1 km cropland fraction GeoTIFFs**, and **full-dataset** manuscript benchmark tables are archived in the companion **Zenodo** repository:

- **Zenodo Archive**: [`10.5281/zenodo.24724348`](https://doi.org/10.5281/zenodo.24724348)
- **Full Reference Datasets**: Complete reference point/polygon datasets are available from the corresponding author upon reasonable request.

> [!IMPORTANT]
> Commercial **PlanetScope (PS)** NICFI tropical basemap bands (`ps1_*`, `ps2_*`, `ps3_*`, `ps_ndvi_*`) are excluded from the public Zenodo feature CSVs and from public redistribution under the NICFI / Planet Data License Agreement. Accordingly:
> - The Zenodo feature archive provides representative **open `S1+S2` (204 features)** and **AEF (64 embedding bands)** demonstration tables (`800` train / `800` val each).
> - `02_classification_and_benchmarking/03_classifier_benchmark_and_tuning.py` automatically detects whether open `S1+S2` or full `S1+S2+PS` (313 features, when PlanetScope assets are provided via your own NICFI/GEE project) is supplied and adapts its deep-learning token embedder automatically.

## Repository Structure

```text
.
├── .github/workflows/ci.yml
├── .gitattributes
├── .gitignore
├── CHANGELOG.md
├── CITATION.cff
├── LICENSE
├── R_requirements.txt
├── README.md
├── config.example.py
├── requirements.txt
├── docs/
│   └── Fig2_workflow.png
├── 01_gee_preprocessing/
│   ├── README.md
│   ├── 00_s1_monthly_metrics.py
│   ├── 01_s2_cloudmask_and_stms.py
│   ├── 01b_ps_coregistration_and_stms.py
│   ├── 02_export_multisensor_samples.py
│   └── 03_export_aef_embeddings.py
├── 02_classification_and_benchmarking/
│   ├── README.md
│   ├── 00_gee_rf_classification_and_probabilities.py
│   ├── 01_gee_rf_classification_and_importance.py
│   ├── 02_gee_aef_rf_baseline.py
│   └── 03_classifier_benchmark_and_tuning.py
└── 03_postprocessing_and_validation/
    ├── README.md
    ├── 01_probability_thresholding_and_topo_filtering.R
    ├── 02_design_based_area_accuracy_mapac.R
    └── 03_cropland_distribution_maps.R
```

## Quick Start

### 1. Environment & Runtime Expectations

- **Python**: `>= 3.10` (tested on Python `3.13`)
- **R**: `>= 4.2` (packages listed in `R_requirements.txt`, including `mapac` from HU Berlin GitLab)
- **Benchmark Runtime (CPU)**: `--fast-demo` on the `800`-row Zenodo demonstration subset completes in ~2 minutes; a full 20-configuration CV sensitivity + 100-epoch DL training run takes ~15–30 minutes on CPU (faster with CUDA).

```bash
python -m venv .venv
source .venv/bin/activate  # On Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
cp config.example.py config.py
```

### 2. Run Classifier Benchmark on Downloaded Zenodo Subset

Download the Zenodo archive and copy its `data/`, `maps/`, and `results/` folders into the repository root (`./`, keeping this repository's `README.md` and `LICENSE`), then run:

```bash
# Rapid end-to-end verification (~2 min on CPU):
python 02_classification_and_benchmarking/03_classifier_benchmark_and_tuning.py \
  --data-dir ./data/features \
  --out-dir ./results_demo \
  --fast-demo

# Full 20-configuration sensitivity + 100-epoch DL training run:
python 02_classification_and_benchmarking/03_classifier_benchmark_and_tuning.py \
  --data-dir ./data/features \
  --out-dir ./results_demo
```

### 3. Validate the 10 m Map & Plot Distribution Maps (R)

```bash
Rscript 03_postprocessing_and_validation/02_design_based_area_accuracy_mapac.R
NAMPULA_SKIP_OSM=true Rscript 03_postprocessing_and_validation/03_cropland_distribution_maps.R
```

*Note*: Running `02_design_based_area_accuracy_mapac.R` on the `800`-point Zenodo demonstration subset produces demonstration accuracy estimates with wider standard errors than the full `1,878`-point assessment reported in Table 1 (`88.4% ± 0.8%`). Omit `NAMPULA_SKIP_OSM=true` to include live OpenStreetMap highway, railway, and city overlays.

## How to Cite

If you use this code or derived products in academic work, please cite the manuscript and companion Zenodo archive:

```bibtex
@article{eichfuss2026nampula,
  title   = {Unpacking Smallholder Rainfed and Floodplain Cropland in sub-Saharan African Drylands: A Multi-Sensor Mapping Approach},
  author  = {Eichfuss, Lennart and Lisboa, S{\'a} Nogueira and Hostert, Patrick and Meyfroidt, Patrick and Rufin, Philippe},
  journal = {Science of Remote Sensing},
  year    = {2026}
}

@dataset{eichfuss2026zenodo,
  title  = {Dataset, 10 m Cropland Map, Fraction Rasters, and Benchmark Results for: Unpacking Smallholder Rainfed and Floodplain Cropland in sub-Saharan African Drylands: A Multi-Sensor Mapping Approach},
  author = {Eichfuss, Lennart and Lisboa, S{\'a} Nogueira and Hostert, Patrick and Meyfroidt, Patrick and Rufin, Philippe},
  year   = {2026},
  doi    = {10.5281/zenodo.24724348},
  url    = {https://doi.org/10.5281/zenodo.24724348}
}
```

## External Data Sources & Citations

| Dataset | Source / Collection | Usage |
|---|---|---|
| Sentinel-1 GRD | Copernicus / ESA (`COPERNICUS/S1_GRD`) | Monthly VV/VH backscatter metrics |
| Sentinel-2 SR & s2cloudless | Copernicus / ESA (`COPERNICUS/S2_SR_HARMONIZED`) | Cloud-masked seasonal STMs & `formaTrend` |
| PlanetScope Tropical Mosaic | Norway's International Climate & Forests Initiative (NICFI) | High-res seasonal composites (proprietary) |
| AlphaEarth Foundations (AEF) | Google (`GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL`) | 64-band annual 10 m embeddings (2021) |
| MERIT Hydro & SRTM | Yamazaki et al. (`MERIT/Hydro/v1_0_1`) / NASA SRTM | HAND & elevation topographic filtering |
| Administrative Boundaries | FAO GAUL 2015 Level 1 (`ADM1_NAME = 'Nampula'`) | Study area boundary |
| Infrastructure Overlays | OpenStreetMap contributors (`osmdata`) | Highways, railways, and towns in Stage 3 |

## Contact

- **Corresponding Author**: Lennart Eichfuss (`lennart.eichfuss@web.de`, Humboldt-Universität zu Berlin)
