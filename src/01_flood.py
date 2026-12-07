import geopandas as gpd
path = r"data/raw/flood/FL20250818PAK_SHP/FL20250818PAK_SHP/S1_20250827_20250828_FloodExtent_Punjab.shp"
fl = gpd.read_file(path)
print("crs:", fl.crs, "| features:", len(fl))
print(list(fl.columns))
dist = gpd.read_file("data/processed/district.gpkg").to_crs(fl.crs)
clipped = fl.clip(dist.geometry.iloc[0])
clipped.to_file("data/processed/flood.gpkg", driver="GPKG")
print("clipped features:", len(clipped))
print("flood km2 in Narowal:", round(clipped.to_crs(32643).area.sum() / 1e6, 1))
print("flood share of district:", round(100 * clipped.to_crs(32643).area.sum() / dist.to_crs(32643).area.iloc[0], 1), "%")
