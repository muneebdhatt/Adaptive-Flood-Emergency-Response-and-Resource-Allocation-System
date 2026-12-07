import osmnx as ox, geopandas as gpd, pandas as pd, time
ox.settings.use_cache = True
ox.settings.requests_timeout = 180
dist = gpd.read_file("data/processed/district.gpkg")
poly = dist.geometry.iloc[0]
simple = poly.simplify(0.01, preserve_topology=True)

SERVERS = ["https://overpass-api.de/api", "https://overpass.kumi.systems/api", "https://overpass.private.coffee/api"]
queries = [
    {"amenity": ["school", "college", "university", "hospital", "clinic", "kindergarten"]},
    {"amenity": ["community_centre", "townhall"], "building": ["school", "college", "hospital", "public"]},
]

def fetch(tags):
    for attempt in range(6):
        url = SERVERS[attempt % len(SERVERS)]
        ox.settings.overpass_url = url
        try:
            g = ox.features_from_polygon(simple, tags).reset_index(drop=True)
            print("ok via", url, "| rows:", len(g)); return g
        except Exception as e:
            wait = 15 * (attempt + 1)
            print("failed via", url, "-", str(e)[:70], "| waiting", wait, "s")
            time.sleep(wait)
    raise SystemExit("all servers busy, try again in 10 minutes")

parts = [fetch(t) for t in queries]
fac = pd.concat(parts, ignore_index=True)
fac = gpd.GeoDataFrame(fac, geometry="geometry", crs=4326)
fac["geometry"] = fac.geometry.representative_point()
fac = fac[fac.within(poly)]
cols = [c for c in ["amenity", "building", "name", "geometry"] if c in fac.columns]
fac = fac[cols]
m = fac.to_crs(32643)
key = (m.geometry.x // 100).astype(int).astype(str) + "_" + (m.geometry.y // 100).astype(int).astype(str)
fac = fac[~key.duplicated()]
fac.to_file("data/processed/shelters.gpkg", driver="GPKG")
print("shelter candidates after widening and de-duplicating:", len(fac))
