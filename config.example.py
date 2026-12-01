"""
Template configuration for the Nampula Cropland Mapping workflow.

Copy this file to `config.py` and adjust values for your Google Earth Engine
project and local directory layout, or override any setting via environment
variables.
"""

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent

# Google Earth Engine configuration
GEE_PROJECT_ID = os.environ.get("GEE_PROJECT_ID", "your-gee-project-id")
ASSET_PREFIX = os.environ.get(
    "GEE_ASSET_PREFIX",
    f"projects/{GEE_PROJECT_ID}/assets/nampula_cropland",
)
DRIVE_EXPORT_FOLDER = os.environ.get("GEE_DRIVE_FOLDER", "GEE_Exports_Nampula")

# Local paths (relative to repository root by default)
DATA_DIR = Path(os.environ.get("NAMPULA_DATA_DIR", str(REPO_ROOT / "data")))
FEATURES_DIR = DATA_DIR / "features"
REFERENCE_DIR = DATA_DIR / "reference"
MAPS_DIR = Path(os.environ.get("NAMPULA_MAPS_DIR", str(REPO_ROOT / "maps")))
RESULTS_DIR = Path(os.environ.get("NAMPULA_RESULTS_DIR", str(REPO_ROOT / "results")))
FIGURES_DIR = Path(os.environ.get("NAMPULA_FIGURES_DIR", str(REPO_ROOT / "figures")))

# Earth Engine asset identifiers used by Stage 01 & Stage 02 scripts
ASSETS = {
    "study_area": f"{ASSET_PREFIX}/Nampula_boundary",
    "train_fc": f"{ASSET_PREFIX}/Cropland_Nampula_Train",
    "val_fc": f"{ASSET_PREFIX}/Cropland_Nampula_Validation",
    "s1_monthly": f"{ASSET_PREFIX}/s1_nampula_monthly",
    "s2_stms": f"{ASSET_PREFIX}/s2_stms_nampula",
    "classified_map_10m": f"{ASSET_PREFIX}/Nampula_10m_RF_Classification",
    "prob_3class_10m": f"{ASSET_PREFIX}/Nampula_10m_RF_Probabilities_3Class",
    # Optional NICFI PlanetScope assets (excluded from open data archive due to license)
    "ps1": f"{ASSET_PREFIX}/ps1_nampula",
    "ps2": f"{ASSET_PREFIX}/ps2_nampula",
    "ps3": f"{ASSET_PREFIX}/ps3_nampula",
    "ps_ndvi": f"{ASSET_PREFIX}/ps_stms_nampula_ndvi",
}
