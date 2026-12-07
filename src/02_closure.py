import numpy as np, geopandas as gpd, osmnx as ox, rasterio.features as rf, json
from rasterio.transform import from_origin
from scipy import ndimage as ndi

CRS, CELL = "EPSG:32643", 20
RULES = {"strict": dict(min_ha=5, buf=0, share=0.50),
         "middle": dict(min_ha=1, buf=1, share=0.25)}

flood = gpd.read_file("data/processed/flood.gpkg").to_crs(CRS)
dist = gpd.read_file("data/processed/district.gpkg").to_crs(CRS)
minx, miny, maxx, maxy = dist.total_bounds
W, H = int((maxx - minx) // CELL) + 1, int((maxy - miny) // CELL) + 1
print("raster size:", H, "x", W)
tr = from_origin(minx, maxy, CELL, CELL)
raw = rf.rasterize(((g, 1) for g in flood.geometry), out_shape=(H, W),
                   transform=tr, dtype="uint8").astype(bool)
print("flooded cells:", int(raw.sum()), "| km2:", round(raw.sum() * CELL * CELL / 1e6, 1))

def clean(m, min_ha, buf):
    lab, n = ndi.label(m)
    sizes = ndi.sum(m, lab, range(1, n + 1))
    keep = np.isin(lab, 1 + np.flatnonzero(sizes * CELL * CELL / 1e4 >= min_ha))
    return ndi.binary_dilation(keep, iterations=buf) if buf else keep

def share_flooded(geom, mask):
    n = max(2, int(geom.length // CELL) + 1)
    pts = [geom.interpolate(i / (n - 1), normalized=True) for i in range(n)]
    cols = ((np.array([p.x for p in pts]) - minx) // CELL).astype(int)
    rows = ((maxy - np.array([p.y for p in pts])) // CELL).astype(int)
    ok = (rows >= 0) & (rows < H) & (cols >= 0) & (cols < W)
    return float(mask[rows[ok], cols[ok]].mean()) if ok.any() else 0.0

G = ox.load_graphml("data/processed/roads.graphml")
edges = ox.graph_to_gdfs(G, nodes=False).to_crs(CRS).reset_index()
is_bridge = edges["bridge"].notna().to_numpy() if "bridge" in edges else np.zeros(len(edges), bool)
print("edges:", len(edges), "| bridge edges:", int(is_bridge.sum()))

out = {}
for name, r in RULES.items():
    m = clean(raw, r["min_ha"], r["buf"])
    sh = np.array([share_flooded(g, m) for g in edges.geometry])
    closed = (sh >= r["share"]) & ~is_bridge
    edges[name] = closed
    ways = edges.loc[closed, "osmid"].astype(str).nunique()
    out[name] = {"closed_edges": int(closed.sum()), "closed_ways": int(ways)}
    print(name, out[name])

edges[["u", "v", "key", "strict", "middle"]].to_csv("data/processed/closed_edges.csv", index=False)
json.dump(out, open("out/step2.json", "w"), indent=2)
