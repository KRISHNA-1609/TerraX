"""Build the training table: GSI landslides (1) and sampled non-landslide cells (0).
Run from the project root:  python src/build_dataset.py
"""
import geopandas as gpd
import numpy as np
import pandas as pd
import rioxarray
from rasterio.features import rasterize

RAW, OUT = "data/raw", "data/processed"
UTM, SEED = 32643, 42
CORRIDOR_M, AVOID_M = 5000, 250    # sample within 5 km, at least 250 m from known slides
NEG_PER_POS, BLOCK_M = 2, 3000
LAYERS = ["elevation", "slope", "aspect", "curvature", "dist_road",
          "dist_river", "landcover", "rainfall"]

def read(name):
    return rioxarray.open_rasterio(f"{OUT}/{name}.tif", masked=True).squeeze(drop=True)

dem = read("elevation")
stack = np.stack([read(n).values for n in LAYERS])
transform = dem.rio.transform()

def mask(shapes):
    return rasterize(shapes, out_shape=dem.shape, transform=transform,
                     all_touched=True).astype(bool)

nh = gpd.read_file(f"{OUT}/nh44.geojson").to_crs(UTM)
slides = gpd.read_file(f"{OUT}/gsi_nh44.geojson").to_crs(UTM)
all_gsi = gpd.read_file(f"{RAW}/gsi_landslide_inventory.geojson").to_crs(UTM)
ju = gpd.read_file(f"{RAW}/ju_landslide_inventory.geojson").to_crs(UTM)

# Positive cells (one row per cell)
inv = ~transform
cols, rows = inv * (slides.geometry.x.values, slides.geometry.y.values)
pos = np.unique(np.c_[rows.astype(int), cols.astype(int)], axis=0)
inside = ((pos >= 0) & (pos < dem.shape)).all(axis=1)
pos = pos[inside]

# Negative cells
allowed = mask(nh.geometry.buffer(CORRIDOR_M))
allowed &= ~mask(pd.concat([all_gsi.geometry, ju.geometry]).buffer(AVOID_M))
allowed &= np.isfinite(stack).all(axis=0)
allowed &= stack[LAYERS.index("landcover")] != 80      # skip open water
candidates = np.argwhere(allowed)
rng = np.random.default_rng(SEED)
neg = candidates[rng.choice(len(candidates), len(pos) * NEG_PER_POS, replace=False)]

cells = np.vstack([pos, neg])
r, c = cells[:, 0], cells[:, 1]
table = pd.DataFrame(stack[:, r, c].T, columns=LAYERS)
table["label"] = np.r_[np.ones(len(pos)), np.zeros(len(neg))].astype(int)
table["x"], table["y"] = transform * (c + 0.5, r + 0.5)
table["block"] = ((table.x // BLOCK_M).astype(int).astype(str) + "_"
                  + (table.y // BLOCK_M).astype(int).astype(str))
table["aspect_sin"] = np.sin(np.radians(table.aspect))
table["aspect_cos"] = np.cos(np.radians(table.aspect))
table = table.drop(columns="aspect").dropna()
table.to_csv(f"{OUT}/training.csv", index=False)

print(table.label.value_counts().to_dict(), "blocks:", table.block.nunique())
print("Blocks containing landslides:", table[table.label == 1].block.nunique())
print(table.groupby("label")[["slope", "dist_road", "dist_river", "rainfall"]].median().T)
