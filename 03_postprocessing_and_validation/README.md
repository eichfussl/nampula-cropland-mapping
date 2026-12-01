# Stage 3: Postprocessing, Topographic-Hydrologic Filtering & Validation

## Postprocessing & Design-Based Validation Protocol

Following 10 m classification and class-probability extraction, map postprocessing and validation proceed as follows:

1. **Class-Probability Thresholding & Topo-Hydrologic Filtering (`01_probability_thresholding_and_topo_filtering.R`)**:
   - Derives ROC and precision-recall curves (`sens + spec` optimal cutoffs) on validation points using the 3-band cropland probability raster (`17.9%` Floodplain Cropland, `17.0%` Rainfed Cropland).
   - Evaluates Height Above the Nearest Drainage (`HAND <= 30 m`, MERIT Hydro) and SRTM DEM elevation masks (`< 1,200 m` floodplain; `< 2,000 m` rainfed).
2. **Spatial Filtering & Design-Based Accuracy Estimation (`02_design_based_area_accuracy_mapac.R`)**:
   - Non-cropland classes (`2..7`) are aggregated into `Non-Cropland` (`2`), followed by a `3x3` spatial sieve filter to produce the final 10 m 3-class map (`maps/nampula_cropland_10m_2021.tif`).
   - Evaluates the final 10 m map against the stratified validation sample (`strtCls`) using the R `mapac::aa_stratified` implementation of Stehman (2014) and Olofsson et al. (2014).
3. **Cropland Fraction Distribution Mapping (`03_cropland_distribution_maps.R`)**:
   - Aggregates 10 m predictions into 500 m and 1 km fractional cover maps (`frac_fc`, `frac_rc`, `frac_nc`) and generates dual-panel province distribution maps (`rainfed >= 0.50`, `floodplain >= 0.15`, optional OpenStreetMap overlays, and inset site markers `A`–`F`).

## Scripts & Demo Execution

Install CRAN dependencies and `mapac` (via HU Berlin GitLab) as documented in `../R_requirements.txt`:

- `01_probability_thresholding_and_topo_filtering.R`
- `02_design_based_area_accuracy_mapac.R` (set `NAMPULA_CM_HTML=results_demo/cm.html` to save an HTML confusion matrix table)
- `03_cropland_distribution_maps.R` (set `NAMPULA_SKIP_OSM=true` for fast offline rendering without querying OpenStreetMap Overpass)
