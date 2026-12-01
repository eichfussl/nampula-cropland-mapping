# Stage 2: Classification & Model Benchmarking

Scripts in this directory cover GEE Random Forest 10 m classification, probability map export, feature importance, and the local multi-classifier benchmark suite.

## Scripts

1. **`00_gee_rf_classification_and_probabilities.py`**
   - Trains a 500-tree `ee.Classifier.smileRandomForest` (`seed=42`) on the multi-sensor composite in GEE and exports either the 10 m 8-class land-cover classification (`--mode classification`) or 3-band class probability asset (`--mode prob3`: `floodcrop`, `raincrop`, `noncrop` scaled `x 10,000`) for Stage 3 postprocessing.
2. **`01_gee_rf_classification_and_importance.py`**
   - Extracts Total Gini Decrease variable importance scores from GEE `smileRandomForest(500, seed=42)` and optionally plots/saves the Top 50 predictors.
3. **`02_gee_aef_rf_baseline.py`**
   - Evaluates a 500-tree GEE Random Forest baseline directly on the 2021 64-band AlphaEarth Foundations (`GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL`) embeddings against independent validation points, with optional raster export via `--export-map --submit`.
4. **`03_classifier_benchmark_and_tuning.py`**
   - Runs the local benchmark comparing five classifier families (**Random Forest**, **LightGBM**, **RBF-SVM**, **1D-CNN**, and **Temporal Transformer**) under three-way stratified data partitioning, reporting design-based area-adjusted metrics (Stehman, 2014; Olofsson et al., 2014).
   - Automatically supports both the open Zenodo `S1+S2` dataset (204 features, 15 temporal tokens) and full `S1+S2+PS` datasets (313 features, 19 temporal tokens).
   - Supports `--fast-demo` for rapid end-to-end verification on the 800-row Zenodo demonstration subset.

## Usage

```bash
# Quick end-to-end verification on the Zenodo 800-row subset (~2 min on CPU):
python 02_classification_and_benchmarking/03_classifier_benchmark_and_tuning.py \
  --data-dir ./data/features \
  --out-dir ./results \
  --fast-demo

# Full benchmark and 20-configuration hyperparameter sensitivity run:
python 02_classification_and_benchmarking/03_classifier_benchmark_and_tuning.py \
  --data-dir ./data/features \
  --out-dir ./results
```
