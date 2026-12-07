import osmnx as ox, geopandas as gpd

ox.settings.use_cache = True
dist = ox.geocode_to_gdf("Narowal District, Punjab, Pakistan")
print("district area km2:", round(dist.to_crs(32643).area.iloc[0] / 1e6))
dist.to_file("data/processed/district.gpkg", driver="GPKG")
poly = dist.geometry.iloc[0]

G = ox.graph_from_polygon(poly, network_type="drive", simplify=True)
ox.save_graphml(G, "data/processed/roads.graphml")

tags = {"amenity": ["school", "college", "hospital", "community_centre"]}
fac = ox.features_from_polygon(poly, tags).reset_index(drop=True)
fac["geometry"] = fac.geometry.representative_point()
fac = fac[[c for c in ["amenity", "name", "geometry"] if c in fac.columns]]
fac.to_file("data/processed/shelters.gpkg", driver="GPKG")
print("road edges:", G.number_of_edges(), "| shelter candidates:", len(fac))
