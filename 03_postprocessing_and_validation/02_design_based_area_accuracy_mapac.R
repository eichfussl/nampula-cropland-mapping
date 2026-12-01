# Stage 3b: Design-Based Area-Adjusted Accuracy & Area Estimation (Stehman 2014 / Olofsson 2014)
# Uses the R `mapac` package against maps/nampula_cropland_10m_2021.tif

library(terra)
library(sf)
library(mapac)
library(gt)

map_path <- Sys.getenv("NAMPULA_10M_TIF", unset = "maps/nampula_cropland_10m_2021.tif")
val_path <- Sys.getenv("NAMPULA_VAL_PATH", unset = "data/reference/validation_stratified_sample.gpkg")

# Mapped 10 m stratum pixel counts across Nampula Province (classes 0..7)
stratum_pixels <- c(
  "0" = 34208348,   # Floodplain Cropland
  "1" = 259636160,  # Rainfed Cropland
  "2" = 15573446,   # Wetland
  "3" = 94161748,   # Woodland
  "4" = 375887152,  # Shrubland
  "5" = 25966772,   # Bare land
  "6" = 5517462,    # Urban
  "7" = 3540684     # Water
)

lc_map <- rast(map_path)
ref <- st_read(val_path, quiet = TRUE)
ref <- st_transform(ref, crs(lc_map))

# Extract 10 m 3-class map values (0 = Floodplain, 1 = Rainfed, 2 = Non-Cropland)
map_vals <- terra::extract(lc_map, vect(ref))[, 2]
ref_3class <- ifelse(ref$class_id < 2, ref$class_id, 2L)

valid_mask <- !is.na(map_vals) & !(map_vals == 255) & !is.na(ref$strtCls)
strata <- as.character(ref$strtCls[valid_mask])
ref_vec <- as.character(ref_3class[valid_mask])
map_vec <- as.character(as.integer(map_vals[valid_mask]))

h_levels <- sort(unique(strata))
n_h_ordered <- as.numeric(stratum_pixels[h_levels])
names(n_h_ordered) <- h_levels

result <- aa_stratified(
  stratum = strata,
  reference = ref_vec,
  map = map_vec,
  h = h_levels,
  N_h = n_h_ordered
)

cat("=== Area-Adjusted Overall Accuracy & SE ===\n")
print(result$accuracy)
cat("\n=== Per-Class Producer's / User's / F1 Accuracy ===\n")
print(result$stats)
cat("\n=== Error-Adjusted Area Proportions ===\n")
print(result$area)

cm_out_html <- Sys.getenv("NAMPULA_CM_HTML", unset = "")
if (nzchar(cm_out_html) || interactive()) {
  cm_table <- aa_confusion_matrix_gtable(result)
  if (nzchar(cm_out_html)) {
    dir.create(dirname(cm_out_html), recursive = TRUE, showWarnings = FALSE)
    gt::gtsave(cm_table, filename = cm_out_html)
    message("Saved confusion matrix table to: ", cm_out_html)
  } else {
    print(cm_table)
  }
}
