"""Independent check: how highly do the models rank the university landslides?
Run from the project root:  python src/validate_ju.py
"""
import runpy

import geopandas as gpd
import numpy as np
from rasterio.features import rasterize

d = runpy.run_path("src/score_segments.py")      # same models and features as the site
models, features, stack, transform = d["models"], d["features"], d["stack"], d["transform"]
valid = np.isfinite(stack).all(axis=0)
water = stack[d["layers"].index("landcover")] == 80

def predict(cells):
    X = features(cells)
    return np.mean([m.predict_proba(X)[:, 1] for m in models], axis=0)

nh = gpd.read_file("data/processed/nh44.geojson").to_crs(32643)
corridor = rasterize(nh.geometry.buffer(5000), out_shape=valid.shape,
                     transform=transform).astype(bool)
reference = np.sort(predict(np.argwhere(corridor & valid & ~water)))

ju = gpd.read_file("data/raw/ju_landslide_inventory.geojson").to_crs(32643)
results = []
for i, shape in enumerate(ju.geometry):
    mine = rasterize([shape], out_shape=valid.shape, transform=transform,
                     all_touched=True).astype(bool) & valid
    if not mine.any():
        continue
    rank = np.searchsorted(reference, predict(np.argwhere(mine)).mean()) / len(reference)
    distance = nh.distance(shape).min()
    results.append((i, round(100 * rank), round(distance)))

print(f"\nUniversity slides inside the mapped area: {len(results)} of {len(ju)}")
print("slide  percentile  metres_from_NH44")
for row in results:
    print("{:5d}  {:10d}  {:16d}".format(*row))
if results:
    p = np.array([r[1] for r in results])
    print(f"\nMedian percentile: {np.median(p):.0f} (random guessing is about 50)")
    print(f"In the top 30% of the corridor: {(p >= 70).sum()} of {len(p)}")
