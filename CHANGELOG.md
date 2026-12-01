# Changelog

## [1.0.0] - 2026-01-01

- Initial public-ready release accompanying *Unpacking Smallholder Rainfed and Floodplain Cropland in sub-Saharan African Drylands: A Multi-Sensor Mapping Approach* (*Science of Remote Sensing*).
- Stage 1 GEE preprocessing scripts: Sentinel-1 monthly metrics (`00_`), Sentinel-2 `s2cloudless` STMs & NDVI `formaTrend` (`01_`), PlanetScope-to-Sentinel-2 displacement co-registration & seasonal STMs (`01b_`), multi-sensor sample export (`02_`), and 2021 AlphaEarth Foundations embedding export (`03_`).
- Stage 2 classification & benchmarking scripts: GEE 10 m RF classification/probability export (`00_`), GEE RF variable importance (`01_`), GEE AEF RF baseline (`02_`), and local 5-classifier benchmark + hyperparameter sensitivity (`03_`).
- Stage 3 R postprocessing & validation scripts: ROC/PR thresholding & HAND/elevation filtering (`01_`), `mapac` design-based area-adjusted accuracy estimation (`02_`), and 500 m cropland fraction distribution mapping (`03_`).
- Linked companion Zenodo data archive (`10.5281/zenodo.24724348`).
