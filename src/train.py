"""Compare models with spatial block CV, with and without road distance.
Run from the project root:  python src/train.py
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

t = pd.read_csv("data/processed/training.csv")
y = t.label
X = pd.get_dummies(t.drop(columns=["label", "x", "y", "block"]),
                   columns=["landcover"], dtype=int)
print("Median distance to road (m):", t.groupby("label").dist_road.median().round().to_dict())

models = {
    "logistic": lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)),
    "random_forest": lambda: RandomForestClassifier(
        n_estimators=500, min_samples_leaf=5, random_state=42),
    "xgboost": lambda: XGBClassifier(
        n_estimators=200, max_depth=3, learning_rate=0.03, subsample=0.8,
        colsample_bytree=0.8, min_child_weight=5, random_state=42),
}

# Placeholder expert-style weights, NOT a real AHP. Negative = nearer is worse.
WEIGHTS = {"slope": .35, "dist_road": -.20, "dist_river": -.15,
           "rainfall": .15, "curvature": .15}

def baseline(cols):
    score = 0
    for name, w in WEIGHTS.items():
        if name in cols:
            rank = t[name].rank(pct=True)
            score = score + abs(w) * (rank if w > 0 else 1 - rank)
    return score.values

splits = {
    "spatial": list(GroupKFold(5).split(X, y, t.block)),
    "random": list(StratifiedKFold(5, shuffle=True, random_state=42).split(X, y)),
}

rows = []
for features, cols in {"all": list(X.columns),
                       "no_road": [c for c in X.columns if c != "dist_road"]}.items():
    for split, folds in splits.items():
        for name in ["baseline", *models]:
            roc, pr = [], []
            for train, test in folds:
                if name == "baseline":
                    p = baseline(cols)[test]
                else:
                    m = models[name]().fit(X.iloc[train][cols], y.iloc[train])
                    p = m.predict_proba(X.iloc[test][cols])[:, 1]
                if y.iloc[test].nunique() == 2:
                    roc.append(roc_auc_score(y.iloc[test], p))
                    pr.append(average_precision_score(y.iloc[test], p))
            rows.append([features, split, name, np.mean(roc), np.std(roc), np.mean(pr)])

out = pd.DataFrame(rows, columns=["features", "split", "model", "roc_auc", "roc_std", "pr_auc"])
out.to_csv("docs/results.csv", index=False)
print(out.round(3).to_string(index=False))
