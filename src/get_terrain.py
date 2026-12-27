"""Download Copernicus 30 m elevation for the NH-44 corridor; compute slope and aspect.
Run from the project root:  python src/get_terrain.py
"""
import geopandas as gpd
import numpy as np
import planetary_computer
import pystac_client
import rioxarray
from rioxarray.merge import merge_arrays

OUT, UTM, RES = "data/processed", 32643, 30

nh = gpd.read_file(f"{OUT}/nh44.geojson").to_crs(UTM)
area = gpd.GeoSeries(nh.geometry.buffer(6000), crs=UTM)   # 5 km strip plus 1 km margin
west, south, east, north = area.to_crs(4326).total_bounds

catalog = pystac_client.Client.open(
    "https://planetarycomputer.microsoft.com/api/stac/v1",
    modifier=planetary_computer.sign_inplace,
)
items = list(catalog.search(collections=["cop-dem-glo-30"],
                            bbox=[west, south, east, north]).items())
if not items:
    raise SystemExit("No elevation tiles found.")
print("Tiles:", len(items))

tiles = [rioxarray.open_rasterio(i.assets["data"].href, masked=True)
         .rio.clip_box(west - 0.01, south - 0.01, east + 0.01, north + 0.01)
         for i in items]
dem = merge_arrays(tiles).rio.reproject(f"EPSG:{UTM}", resolution=RES,
                                        resampling=1, nodata=np.nan).squeeze(drop=True)

z = dem.values
d_row, d_col = np.gradient(z, RES)
dz_east, dz_north = d_col, -d_row        # rows run north to south
slope = np.degrees(np.arctan(np.hypot(dz_east, dz_north)))
aspect = np.degrees(np.arctan2(-dz_east, -dz_north)) % 360   # downslope, 0 = north

for name, values in {"elevation": z, "slope": slope, "aspect": aspect}.items():
    layer = dem.copy(data=values.astype("float32"))
    layer.rio.write_nodata(np.nan, inplace=True)
    layer.rio.to_raster(f"{OUT}/{name}.tif", compress="deflate")
    print(f"{name}: min {np.nanmin(values):.0f}, max {np.nanmax(values):.0f}")
print("Saved to", OUT)
