import geopandas as gpd
g = gpd.read_file(r"data/raw/flood/FL20250818PAK_SHP/FL20250818PAK_SHP/S1_20250827_20250828_FloodExtent_Punjab.shp")
print(len(g), g.crs); print(g.total_bounds)
