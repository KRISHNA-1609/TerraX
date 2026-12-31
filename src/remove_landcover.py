"""Remove land cover from the segment model and update the site's text.
Run once from the project root:  python src/remove_landcover.py
"""
from pathlib import Path

def edit(path, changes):
    text = Path(path).read_text(encoding="utf-8")
    for old, new in changes:
        if old not in text:
            raise SystemExit(f"{path}: could not find {old!r}. Nothing was changed.")
        text = text.replace(old, new)
    return path, text

results = [
    edit("src/score_segments.py", [
        ('    for code in CODES:\n        t[f"cover_{code}"] = (t.landcover == code).astype(int)\n', ""),
        (',\n        "Land cover": sum(v for k, v in by_name.items() if k.startswith("cover_")),', ","),
    ]),
    edit("web/src/App.jsx", [
        ("river distance, land cover and rainfall", "river distance and rainfall"),
        ("0.79 ± 0.07", "0.72 ± 0.08"),
    ]),
]
for path, text in results:
    Path(path).write_text(text, encoding="utf-8")
    print("Updated", path)
