"""Add distance to road and river, curvature, land cover and mean annual rainfall.
All layers match elevation.tif. Run from the project root:  python src/get_layers.py
"""
import geopandas as gpd
import numpy as np
import osmnx as ox
import planetary_computer
import pystac_client
import rioxarray
from rasterio.features import rasterize
from rioxarray.merge import merge_arrays
from scipy.ndimage import distance_transform_edt

OUT, RES = "data/processed", 30
YEARS = range(2015, 2025)   # CHIRPS annual rainfall
CHIRPS = "https://data.chc.ucsb.edu/products/CHIRPS-2.0/global_annual/tifs/chirps-v2.0.{}.tif"

dem = rioxarray.open_rasterio(f"{OUT}/elevation.tif", masked=True).squeeze(drop=True)
west, south, east, north = dem.rio.transform_bounds("EPSG:4326")

def save(name, values):
    layer = dem.copy(data=values.astype("float32"))
    layer.encoding, layer.attrs = {}, {}
    layer.rio.write_nodata(np.nan, inplace=True)
    layer.rio.to_raster(f"{OUT}/{name}.tif", compress="deflate")
    print(f"{name}: min {np.nanmin(values):.3f}, max {np.nanmax(values):.3f}")

def distance_to(lines):
    lines = lines.to_crs(dem.rio.crs)
    burned = rasterize(lines.geometry, out_shape=dem.shape,
                       transform=dem.rio.transform(), all_touched=True)
    if not burned.any():
        raise SystemExit("A line layer does not overlap the elevation grid.")
    return distance_transform_edt(burned == 0) * RES

# Road and river distance
save("dist_road", distance_to(gpd.read_file(f"{OUT}/nh44.geojson")))
water = ox.features_from_bbox((west, south, east, north), {"waterway": ["river", "stream"]})
save("dist_river", distance_to(water[water.geom_type.isin(["LineString", "MultiLineString"])]))

# Curvature (Laplacian of elevation; positive = hollow, negative = ridge)
d_row, d_col = np.gradient(dem.values, RES)
save("curvature", np.gradient(d_row, RES, axis=0) + np.gradient(d_col, RES, axis=1))

# Land cover: ESA WorldCover 2021 (class codes)
catalog = pystac_client.Client.open(
    "https://planetarycomputer.microsoft.com/api/stac/v1",
    modifier=planetary_computer.sign_inplace)
items = list(catalog.search(collections=["esa-worldcover"], datetime="2021",
                            bbox=[west, south, east, north]).items())
if not items:
    raise SystemExit("No land cover tiles found.")
tiles = [rioxarray.open_rasterio(i.assets["map"].href)
         .rio.clip_box(west, south, east, north) for i in items]
cover = merge_arrays(tiles).rio.reproject_match(dem, resampling=0)
save("landcover", np.where(cover.values[0] == 0, np.nan, cover.values[0]))

# Rainfall: mean of annual totals
total = 0
for year in YEARS:
    print("Rainfall", year)
    r = rioxarray.open_rasterio(CHIRPS.format(year)).rio.clip_box(
        west - 0.2, south - 0.2, east + 0.2, north + 0.2).load()
    total = total + r.where(r != -9999).astype("float32")
mean = (total / len(YEARS)).rio.write_crs("EPSG:4326").rio.write_nodata(np.nan)
save("rainfall", mean.rio.reproject_match(dem, resampling=1).values[0])
