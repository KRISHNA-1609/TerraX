"""Mean annual rainfall 2015-2024 from CHIRPS v3, matched to elevation.tif.
Uses files in data/raw/chirps and tries to download any that are missing.
Run from the project root:  python src/get_rainfall.py
"""
import gzip
import shutil
import urllib.request
from pathlib import Path

import numpy as np
import rioxarray

YEARS = range(2015, 2025)
BASE = "https://data.chc.ucsb.edu/products/CHIRPS/v3.0/annual/global/tifs/"
RAW, OUT = Path("data/raw/chirps"), Path("data/processed")
RAW.mkdir(parents=True, exist_ok=True)

def fetch(year):
    path = RAW / f"chirps-v3.0.{year}.tif"
    if path.exists():
        return path
    for suffix in ("",):
        url = BASE + path.name + suffix
        tmp = RAW / (path.name + suffix + ".part")
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
                shutil.copyfileobj(r, f)
        except OSError as error:
            print("Failed:", url, "-", error)
            tmp.unlink(missing_ok=True)
            continue
        if suffix:
            with gzip.open(tmp) as src, open(path, "wb") as dst:
                shutil.copyfileobj(src, dst)
            tmp.unlink()
        else:
            tmp.replace(path)
        return path
    raise SystemExit(f"Download {path.name} in your browser, put it in {RAW}, and run again.")

dem = rioxarray.open_rasterio(OUT / "elevation.tif", masked=True).squeeze(drop=True)
west, south, east, north = dem.rio.transform_bounds("EPSG:4326")

total = 0
for year in YEARS:
    print("Rainfall", year)
    r = rioxarray.open_rasterio(fetch(year)).rio.clip_box(
        west - 0.2, south - 0.2, east + 0.2, north + 0.2).load()
    total = total + r.where(r != -9999).astype("float32")

mean = (total / len(YEARS)).rio.write_crs("EPSG:4326").rio.write_nodata(np.nan)
values = mean.rio.reproject_match(dem, resampling=1).values[0]
layer = dem.copy(data=values.astype("float32"))
layer.encoding, layer.attrs = {}, {}
layer.rio.write_nodata(np.nan, inplace=True)
layer.rio.to_raster(OUT / "rainfall.tif", compress="deflate")
print(f"rainfall: min {np.nanmin(values):.0f}, max {np.nanmax(values):.0f} mm")
