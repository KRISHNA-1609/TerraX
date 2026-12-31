"""Road-matched test without land cover, plus land cover shares for each group.
Run from the project root:  python src/check_landcover.py
"""
import re
import runpy
from pathlib import Path

import pandas as pd

code = Path("src/check_road_bias.py").read_text(encoding="utf-8")
code, found = re.subn(r"X = pd\.get_dummies\(.*?dtype=int\)",
                      'X = t.drop(columns=["aspect", "dist_road", "landcover"]).fillna(0)',
                      code, flags=re.S)
if found != 1:
    raise SystemExit("Could not find the feature line in check_road_bias.py")
print("WITHOUT LAND COVER")
exec(compile(code, "check_without_landcover", "exec"), {})

t = pd.read_csv("data/processed/training.csv")
print("\nLand cover share (%), label 1 = landslide")
print((pd.crosstab(t.landcover, t.label, normalize="columns") * 100).round(1))
