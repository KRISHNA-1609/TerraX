"""Harder test: non-landslide cells have the same road distances as landslide cells.
Run from the project root:  python src/check_road_bias.py
"""
import runpy

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

d = runpy.run_path("src/build_dataset.py")   # reuse layers, slides and allowed cells
stack, layers, pos, transform = d["stack"], d["LAYERS"], d["pos"], d["transform"]
candidates = np.argwhere(d["allowed"])
road = stack[layers.index("dist_road")]
BIN = 250
cand_bin = (road[candidates[:, 0], candidates[:, 1]] // BIN).astype(int)
pos_bin = (road[pos[:, 0], pos[:, 1]] // BIN).astype(int)

scores = {}
for seed in range(10):
    rng = np.random.default_rng(seed)
    neg = []
    for b, n in zip(*np.unique(pos_bin, return_counts=True)):
        pool = candidates[cand_bin == b]
        neg.append(pool[rng.choice(len(pool), min(2 * n, len(pool)), replace=False)])
    neg = np.vstack(neg)
    cells = np.vstack([pos, neg])
    r, c = cells[:, 0], cells[:, 1]
    t = pd.DataFrame(stack[:, r, c].T, columns=layers)
    y = np.r_[np.ones(len(pos)), np.zeros(len(neg))].astype(int)
    x, yy = transform * (c + 0.5, r + 0.5)
    blocks = np.array([f"{int(a // 3000)}_{int(b // 3000)}" for a, b in zip(x, yy)])
    t["aspect_sin"] = np.sin(np.radians(t.aspect))
    t["aspect_cos"] = np.cos(np.radians(t.aspect))
    X = pd.get_dummies(t.drop(columns=["aspect", "dist_road"]).fillna(0),
                       columns=["landcover"], dtype=int)
    models = {
        "logistic": make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)),
        "random_forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=5,
                                                random_state=42),
        "xgboost": XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.03,
                                 subsample=0.8, colsample_bytree=0.8,
                                 min_child_weight=5, random_state=42),
    }
    for name, m in models.items():
        for train, test in GroupKFold(5).split(X, y, blocks):
            if len(set(y[test])) == 2:
                p = m.fit(X.iloc[train], y[train]).predict_proba(X.iloc[test])[:, 1]
                scores.setdefault(name, []).append(roc_auc_score(y[test], p))
    print("sample", seed + 1, "of 10, non-landslide cells:", len(neg))

print("\nRoad-matched, spatial CV, no road feature:")
for name, s in scores.items():
    print(f"{name:14s} ROC-AUC {np.mean(s):.3f} +/- {np.std(s):.3f}")
