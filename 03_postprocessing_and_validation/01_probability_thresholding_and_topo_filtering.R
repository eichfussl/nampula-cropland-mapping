# Stage 3a: Probability Thresholding (ROC/PR) and Topographic-Hydrologic Grid Search
# Requires: probability brick (3 bands: FC, RC, NC), DEM/HAND rasters, and validation vector

library(terra)
library(sf)
library(pROC)
library(ROCR)
library(caret)

val_path <- Sys.getenv("NAMPULA_VAL_PATH", unset = "data/reference/validation_stratified_sample.gpkg")
prob_path <- Sys.getenv("NAMPULA_PROB_TIF", unset = "maps/prob_3class_10m.tif")
elev_path <- Sys.getenv("NAMPULA_ELEV_TIF", unset = "maps/nampula_elevation_10m.tif")
hand_path <- Sys.getenv("NAMPULA_HAND_TIF", unset = "maps/nampula_hand_10m.tif")
map_path <- Sys.getenv("NAMPULA_10M_TIF", unset = "maps/nampula_cropland_10m_2021.tif")

if (!file.exists(val_path)) {
  stop("Validation vector not found: ", val_path)
}
val_pts <- st_read(val_path, quiet = TRUE)
# Collapse 8-class labels into 3 target classes: 0 = Floodplain, 1 = Rainfed, 2 = Non-Cropland
ref_3class <- ifelse(val_pts$class_id < 2, val_pts$class_id, 2L)

# --- Part 1: Per-Class ROC / PR Thresholding (Youden Index: max(sens + spec)) ---
if (file.exists(prob_path)) {
  prob_r <- rast(prob_path)
  val_proj <- st_transform(val_pts, crs(prob_r))
  proba_mat <- as.matrix(terra::extract(prob_r, vect(val_proj))[, -1])
  # Rescale int16 probabilities [0..10000] -> [0..1] if needed
  if (max(proba_mat, na.rm = TRUE) > 1.5) {
    proba_mat <- proba_mat / 10000.0
  }
  colnames(proba_mat) <- c("0", "1", "2")

  optimal_cutoffs <- list()
  for (cls in c("0", "1", "2")) {
    binary_resp <- ifelse(ref_3class == as.integer(cls), 1L, 0L)
    pred_obj <- prediction(proba_mat[, cls], binary_resp)
    perf_ss <- performance(pred_obj, "sens", "spec")
    df_ss <- data.frame(
      cut = perf_ss@alpha.values[[1]],
      sens = perf_ss@x.values[[1]],
      spec = perf_ss@y.values[[1]]
    )
    df_ss <- df_ss[is.finite(df_ss$cut), ]
    optimal_cutoffs[[cls]] <- df_ss[which.max(df_ss$sens + df_ss$spec), ]
    message(sprintf(
      "Class %s optimal probability cutoff = %.4f (sens=%.3f, spec=%.3f)",
      cls, optimal_cutoffs[[cls]]$cut, optimal_cutoffs[[cls]]$sens, optimal_cutoffs[[cls]]$spec
    ))
  }
} else {
  message("Skipping ROC/PR probability search: prob raster not present at ", prob_path)
}

# --- Part 2: Elevation & HAND Filter Verification ---
if (file.exists(map_path) && file.exists(elev_path) && file.exists(hand_path)) {
  lc_r <- rast(map_path)
  elev_r <- rast(elev_path)
  hand_r <- rast(hand_path)
  val_m <- st_transform(val_pts, crs(lc_r))

  ext_df <- data.frame(
    lc = terra::extract(lc_r, vect(val_m))[, 2],
    elev = terra::extract(elev_r, vect(st_transform(val_pts, crs(elev_r))))[, 2],
    hand = terra::extract(hand_r, vect(st_transform(val_pts, crs(hand_r))))[, 2],
    truth = ref_3class
  )
  ext_df <- na.omit(ext_df)

  # Manuscript topo-hydrologic rules:
  # Floodplain (0): HAND <= 30 m and elevation < 1200 m; Rainfed (1): elevation < 2000 m
  filtered_lc <- ext_df$lc
  filtered_lc[filtered_lc == 0 & (ext_df$hand > 30 | ext_df$elev >= 1200)] <- 2L
  filtered_lc[filtered_lc == 1 & ext_df$elev >= 2000] <- 2L

  cm <- confusionMatrix(factor(filtered_lc, levels = c(0, 1, 2)), factor(ext_df$truth, levels = c(0, 1, 2)))
  print(cm)
} else {
  message("Skipping HAND/DEM validation: provide NAMPULA_ELEV_TIF and NAMPULA_HAND_TIF to run Part 2.")
}
