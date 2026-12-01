# Stage 3c: Cropland Fraction Distribution Map Visualization (Nampula Province, 2021)
# Requires Zenodo layers placed under ./maps/ and ./data/reference/

library(terra)
library(ggplot2)
library(patchwork)
library(ggspatial)
library(sf)
library(osmdata)

options(osmdata.timeout = 60)

skip_osm <- tolower(Sys.getenv("NAMPULA_SKIP_OSM", unset = "false")) %in% c("1", "true", "yes")
raster_path <- Sys.getenv("NAMPULA_FRACTION_TIF", unset = "maps/nampula_cropland_fraction_500m_2021.tif")
boundary_path <- Sys.getenv("NAMPULA_BOUNDARY_PATH", unset = "data/reference/nampula_province_boundary.geojson")
locations_path <- Sys.getenv("NAMPULA_LOCATIONS_PATH", unset = "data/reference/example_zoom_locations.gpkg")
out_fig_path <- Sys.getenv("NAMPULA_MAP_OUT", unset = "figures/nampula_cropland_distribution_500m.png")

# --- 1. Load Spatial Data ---
r <- rast(raster_path)
names(r) <- c("Floodplain", "Rainfed", "NonCropland")

region_shp <- st_read(boundary_path, quiet = TRUE)
region_shp <- st_transform(region_shp, crs(r))

pts <- NULL
if (file.exists(locations_path)) {
  pts <- st_read(locations_path, quiet = TRUE)
  pts <- st_transform(pts, crs(r))
  if (!("location" %in% names(pts)) && ("name" %in% names(pts))) {
    pts$location <- pts$name
  }
}

# --- 2. OpenStreetMap Infrastructure Overlay ---
bbox_raw <- as.vector(st_bbox(st_transform(region_shp, 4326)))

fetch_and_clip <- function(key, value, type = "lines") {
  tryCatch({
    dat_osm <- opq(bbox = bbox_raw, timeout = 60) |>
      add_osm_feature(key = key, value = value) |>
      osmdata_sf()

    dat <- if (type == "lines") dat_osm$osm_lines else dat_osm$osm_points
    if (!is.null(dat) && nrow(dat) > 0) {
      dat_proj <- st_transform(dat, crs(r))
      if (type == "lines") {
        return(st_intersection(dat_proj, region_shp))
      } else {
        return(st_filter(dat_proj, region_shp))
      }
    }
    return(NULL)
  }, error = function(e) {
    message("Skipping OSM layer (", value, "): ", conditionMessage(e))
    return(NULL)
  })
}

highways <- NULL
railways <- NULL
cities <- NULL
if (!skip_osm) {
  highways <- fetch_and_clip("highway", "primary")
  railways <- fetch_and_clip("railway", "rail")
  cities <- fetch_and_clip("place", c("city", "town"), type = "points")
  if (!is.null(cities)) {
    cities <- cities[!is.na(cities$name) & cities$name != "", ]
    if (nrow(cities) == 0) cities <- NULL
  }
  if (!is.null(highways) && nrow(highways) == 0) highways <- NULL
  if (!is.null(railways) && nrow(railways) == 0) railways <- NULL
} else {
  message("NAMPULA_SKIP_OSM=true: skipping live OpenStreetMap Overpass queries.")
}

# Dynamic OSM legend spec so override.aes never fails if any OSM layer is NULL
osm_specs <- list()
if (!is.null(cities)) {
  osm_specs[["City/Town"]] <- list(color = "red", linetype = "blank", shape = 16, linewidth = NA)
}
if (!is.null(highways)) {
  osm_specs[["Primary Highway"]] <- list(color = "#333333", linetype = "solid", shape = NA, linewidth = 0.8)
}
if (!is.null(railways)) {
  osm_specs[["Railway"]] <- list(color = "#666666", linetype = "dashed", shape = NA, linewidth = 0.7)
}

# --- 3. Prepare Raster Data Frames ---
df <- as.data.frame(r, xy = TRUE, na.rm = TRUE)
df_rainfed <- df[df$Rainfed >= 0.5, ]
df_floodplain <- df[df$Floodplain >= 0.15, ]

# --- 4. Plotting Helper ---
create_plot <- function(crop_df, crop_color, crop_label, title_text, show_scale = FALSE) {
  p <- ggplot() +
    geom_sf(data = region_shp, fill = "#f2f2f2", color = "#999999", linewidth = 0.5) +
    geom_tile(data = df, aes(x = x, y = y, alpha = NonCropland), fill = "#d3d3d3") +
    geom_tile(data = crop_df, aes(x = x, y = y, fill = crop_label)) +
    {if (!is.null(highways)) geom_sf(data = highways, aes(color = "Primary Highway"), linewidth = 0.8, key_glyph = "path")} +
    {if (!is.null(railways)) geom_sf(data = railways, aes(color = "Railway"), linetype = "dashed", linewidth = 0.7)} +
    {if (!is.null(cities)) geom_sf(data = cities, aes(color = "City/Town"), size = 1.8)} +
    {if (!is.null(pts) && ("location" %in% names(pts))) geom_sf(data = pts, color = "black", size = 2)} +
    {if (!is.null(pts) && ("location" %in% names(pts))) geom_sf_text(data = pts, aes(label = location), vjust = -1.2, size = 4.2, fontface = "bold")} +
    scale_alpha_continuous(range = c(0, 0.8), name = "Non-Cropland Intensity") +
    scale_fill_manual(values = setNames(crop_color, crop_label), name = NULL)

  if (length(osm_specs) > 0) {
    osm_names <- sort(names(osm_specs))
    osm_colors <- vapply(osm_names, function(k) osm_specs[[k]]$color, character(1))
    osm_ltys <- vapply(osm_names, function(k) osm_specs[[k]]$linetype, character(1))
    osm_shapes <- vapply(osm_names, function(k) osm_specs[[k]]$shape, numeric(1))
    osm_lws <- vapply(osm_names, function(k) osm_specs[[k]]$linewidth, numeric(1))

    p <- p +
      scale_color_manual(name = "OSM Features", values = setNames(osm_colors, osm_names)) +
      guides(
        fill = guide_legend(order = 1),
        alpha = guide_legend(order = 2, title.position = "top"),
        color = guide_legend(
          order = 3,
          override.aes = list(linetype = unname(osm_ltys), shape = unname(osm_shapes), linewidth = unname(osm_lws))
        )
      )
  } else {
    p <- p + guides(fill = guide_legend(order = 1), alpha = guide_legend(order = 2, title.position = "top"))
  }

  p <- p +
    {if (show_scale) annotation_scale(location = "bl", width_hint = 0.3, style = "ticks")} +
    coord_sf(expand = FALSE) +
    theme_minimal() +
    theme(
      panel.grid = element_blank(),
      axis.text = element_blank(),
      axis.title = element_blank(),
      plot.title = element_text(hjust = 0.5, face = "bold"),
      legend.position = "bottom"
    ) +
    labs(title = title_text)

  return(p)
}

# --- 5. Combine & Save ---
p_rainfed <- create_plot(df_rainfed, "#fc8d62", "Rainfed Cropland", "Rainfed Cropland (>50%)", show_scale = FALSE)
p_floodplain <- create_plot(df_floodplain, "#66c2a5", "Floodplain Cropland", "Floodplain Cropland (>15%)", show_scale = TRUE)

final_map <- p_floodplain + p_rainfed +
  plot_layout(ncol = 2) &
  theme(legend.position = "bottom", legend.box = "vertical")

dir.create(dirname(out_fig_path), recursive = TRUE, showWarnings = FALSE)
ggsave(out_fig_path, final_map, width = 13, height = 7.5, dpi = 300, bg = "white")
message("Saved cropland distribution map to: ", out_fig_path)
