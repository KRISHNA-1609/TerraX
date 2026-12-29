"""Score 500 m stretches of NH-44 with road-matched XGBoost models and SHAP values.
Run from the project root:  python src/score_segments.py
"""
import json
import os
import runpy

import geopandas as gpd
import numpy as np
import osmnx as ox
import pandas as pd
import xgboost as xgb
from rasterio.features import rasterize
from shapely.geometry import box
from shapely.ops import linemerge, substring, unary_union

UTM, BIN, SEG_M, NEAR_M = 32643, 250, 500, 300
d = runpy.run_path("src/build_dataset.py")
stack, layers, pos, transform = d["stack"], d["LAYERS"], d["pos"], d["transform"]
candidates = np.argwhere(d["allowed"])
road = stack[layers.index("dist_road")]
cand_bin = (road[candidates[:, 0], candidates[:, 1]] // BIN).astype(int)
pos_bin = (road[pos[:, 0], pos[:, 1]] // BIN).astype(int)
CODES = [10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 100]     # WorldCover classes

def features(cells):
    t = pd.DataFrame(stack[:, cells[:, 0], cells[:, 1]].T, columns=layers)
    t["aspect_sin"] = np.sin(np.radians(t.aspect))
    t["aspect_cos"] = np.cos(np.radians(t.aspect))
    for code in CODES:
        t[f"cover_{code}"] = (t.landcover == code).astype(int)
    return t.drop(columns=["aspect", "dist_road", "landcover"])

models = []
for seed in range(10):
    rng = np.random.default_rng(seed)
    neg = []
    for b, n in zip(*np.unique(pos_bin, return_counts=True)):
        pool = candidates[cand_bin == b]
        neg.append(pool[rng.choice(len(pool), min(2 * n, len(pool)), replace=False)])
    neg = np.vstack(neg)
    y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    models.append(xgb.XGBClassifier(
        n_estimators=200, max_depth=3, learning_rate=0.03, subsample=0.8,
        colsample_bytree=0.8, min_child_weight=5, random_state=seed,
    ).fit(features(np.vstack([pos, neg])), y))

# Road pieces: skip tunnels and the second carriageway
nh = gpd.read_file("data/processed/nh44.geojson").to_crs(UTM)
area = gpd.GeoSeries([box(74.9, 32.92, 75.5, 33.52)], crs=4326).to_crs(UTM).iloc[0]
line = unary_union(nh.geometry).intersection(area)
tags = ox.features_from_bbox((74.9, 32.9, 75.5, 33.55), {"tunnel": True}).to_crs(UTM)
tunnels = tags[tags.geom_type == "LineString"]
if len(tunnels):
    line = line.difference(unary_union(tunnels.geometry).buffer(15))
if line.geom_type == "MultiLineString":
    line = linemerge(line)
pieces, covered = [], None
for part in sorted(getattr(line, "geoms", [line]), key=lambda g: -g.length):
    for start in np.arange(0, part.length, SEG_M):
        piece = substring(part, start, min(start + SEG_M, part.length))
        if piece.length < 100:
            continue
        if covered is not None and piece.intersection(covered).length > 0.6 * piece.length:
            continue
        pieces.append(piece)
        covered = piece.buffer(80) if covered is None else covered.union(piece.buffer(80))
pieces.sort(key=lambda g: g.centroid.y)          # number from south to north

slides = gpd.read_file("data/processed/gsi_nh44.geojson").to_crs(UTM)
valid = np.isfinite(stack).all(axis=0)
rows = []
for number, piece in enumerate(pieces, 1):
    near = rasterize([piece.buffer(NEAR_M)], out_shape=valid.shape, transform=transform)
    cells = np.argwhere(near.astype(bool) & valid)
    if not len(cells):
        continue
    X = features(cells)
    probs = np.array([m.predict_proba(X)[:, 1] for m in models])
    mean = probs.mean(axis=0)
    top = np.argsort(mean)[-max(1, len(mean) // 4):]        # most susceptible quarter
    matrix = xgb.DMatrix(X.iloc[top])
    shap = np.mean([m.get_booster().predict(matrix, pred_contribs=True)
                    for m in models], axis=0).mean(axis=0)[:-1]
    by_name = dict(zip(X.columns, shap))
    groups = {
        "Slope": by_name["slope"], "Elevation": by_name["elevation"],
        "Curvature": by_name["curvature"], "River distance": by_name["dist_river"],
        "Rainfall": by_name["rainfall"],
        "Slope direction": by_name["aspect_sin"] + by_name["aspect_cos"],
        "Land cover": sum(v for k, v in by_name.items() if k.startswith("cover_")),
    }
    spread = probs[:, top].mean(axis=1).std()
    rows.append({
        "geometry": piece, "segment": number,
        "score": round(float(mean[top].mean()) * 100),
        "confidence": "High" if spread < 0.04 else "Medium" if spread < 0.08 else "Low",
        "factors": json.dumps({k: round(float(v), 3) for k, v in
                               sorted(groups.items(), key=lambda kv: -abs(kv[1]))}),
        "slope_deg": round(float(np.median(X.slope.iloc[top]))),
        "river_m": round(float(np.median(X.dist_river.iloc[top]))),
        "rain_mm": round(float(np.median(X.rainfall.iloc[top]))),
        "past_slides": int(slides.within(piece.buffer(250)).sum()),
    })

out = gpd.GeoDataFrame(rows, crs=UTM)
rank = out.score.rank(pct=True, method="first")
out["rating"] = pd.cut(rank, [0, 0.4, 0.7, 0.9, 1],
                       labels=["Low", "Moderate", "High", "Very high"]).astype(str)
os.makedirs("web/public", exist_ok=True)
out.to_crs(4326).to_file("web/public/segments.geojson", driver="GeoJSON")

print("Segments:", len(out), "| tunnel lines removed:", len(tunnels))
print(out.sort_values("score", ascending=False)
         [["segment", "score", "rating", "confidence", "past_slides"]].head(10)
         .to_string(index=False))
print("Mean past slides per segment:")
print(out.groupby("rating").past_slides.mean().round(2).to_string())
