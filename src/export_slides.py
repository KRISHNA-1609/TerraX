"""Run from the project root:  python src/export_slides.py"""
import geopandas as gpd

g = gpd.read_file("data/processed/gsi_nh44.geojson").to_crs(4326)
g[["geometry"]].to_file("web/public/slides.geojson", driver="GeoJSON")
print("Saved", len(g), "slides")
