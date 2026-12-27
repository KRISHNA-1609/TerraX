"""Keep GSI landslides within 5 km of NH-44 between Udhampur and Banihal.
Run from the project root:  python src/filter_highway.py
"""
import geopandas as gpd
import osmnx as ox
from shapely.geometry import box

RAW, OUT = "data/raw", "data/processed"
BBOX = (74.9, 32.9, 75.5, 33.55)     # west, south, east, north
UTM = 32643                          # metres
BUFFER_M, JU_EXCLUDE_M = 5000, 100

# 1. NH-44 from OpenStreetMap
roads = ox.features_from_bbox(BBOX, {"highway": ["motorway", "trunk", "primary"]})
if "ref" not in roads:
    raise SystemExit("No road reference numbers returned from OpenStreetMap.")
nh = roads[roads["ref"].fillna("").str.contains(r"NH\s*-?\s*44(?!\d)", regex=True)]
nh = nh[nh.geom_type.isin(["LineString", "MultiLineString"])]
nh = gpd.clip(nh, box(*BBOX))
if nh.empty:
    raise SystemExit("NH-44 not found. Send me: print(roads['ref'].value_counts())")
nh = nh[["geometry"]].to_crs(UTM)
nh.to_file(f"{OUT}/nh44.geojson", driver="GeoJSON")

# 2. GSI points inside the 5 km strip
g = gpd.read_file(f"{RAW}/gsi_landslide_inventory.geojson").to_crs(UTM)
corridor = nh.geometry.buffer(BUFFER_M).union_all()
g = g[g.within(corridor)].copy()
print("Within 5 km of NH-44:", len(g))

# 3. Remove duplicate locations
g = g[~g.geometry.apply(lambda p: (round(p.x), round(p.y))).duplicated()]
print("After removing duplicates:", len(g))

# 4. Hold out anything on or near the university polygons
ju = gpd.read_file(f"{RAW}/ju_landslide_inventory.geojson").to_crs(UTM)
g = g[~g.within(ju.geometry.buffer(JU_EXCLUDE_M).union_all())]
print("After holding out JU overlaps:", len(g))

# 5. Year, if the slide number contains one
g["year_from_id"] = g["SLIDE_NO"].str.extract(r"/((?:19|20)\d{2})/", expand=False)
print("With a year in SLIDE_NO:", g["year_from_id"].notna().sum())
print(g["TRIGGERING"].value_counts())

g.to_file(f"{OUT}/gsi_nh44.geojson", driver="GeoJSON")
print("Saved", f"{OUT}/gsi_nh44.geojson")
