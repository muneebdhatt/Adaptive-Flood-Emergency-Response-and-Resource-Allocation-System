"""Shared pieces for the flood-timeline replay. Closure logic is copied from 02_closure.py and
tau logic from 03_graph.py so the timeline uses exactly the same rules as the single-flood pipeline."""
import numpy as np, geopandas as gpd, osmnx as ox, networkx as nx, rasterio.features as rf
from rasterio.transform import from_origin
from scipy import ndimage as ndi

CRS, CELL = "EPSG:32643", 20
RULES = {"strict": dict(min_ha=5, buf=0, share=0.50),
         "middle": dict(min_ha=1, buf=1, share=0.25)}

class Grid:
    def __init__(self, dist_gdf):
        d = dist_gdf.to_crs(CRS)
        self.minx, self.miny, self.maxx, self.maxy = d.total_bounds
        self.W = int((self.maxx - self.minx) // CELL) + 1
        self.H = int((self.maxy - self.miny) // CELL) + 1
        self.tr = from_origin(self.minx, self.maxy, CELL, CELL)

def rasterize_polys(grid, gdf):
    g = gdf.to_crs(CRS)
    return rf.rasterize(((x, 1) for x in g.geometry), out_shape=(grid.H, grid.W),
                        transform=grid.tr, dtype="uint8").astype(bool)

def clean(m, min_ha, buf):
    lab, n = ndi.label(m)
    sizes = ndi.sum(m, lab, range(1, n + 1))
    keep = np.isin(lab, 1 + np.flatnonzero(sizes * CELL * CELL / 1e4 >= min_ha))
    return ndi.binary_dilation(keep, iterations=buf) if buf else keep

def load_edges(G):
    edges = ox.graph_to_gdfs(G, nodes=False).to_crs(CRS).reset_index()
    is_bridge = edges["bridge"].notna().to_numpy() if "bridge" in edges else np.zeros(len(edges), bool)
    return edges, is_bridge

def edge_samples(edges, grid):
    """Pre-compute, once, the raster cells each road edge passes through (same sampling as 02_closure)."""
    out = []
    for geom in edges.geometry:
        n = max(2, int(geom.length // CELL) + 1)
        pts = [geom.interpolate(i / (n - 1), normalized=True) for i in range(n)]
        cols = ((np.array([p.x for p in pts]) - grid.minx) // CELL).astype(int)
        rows = ((grid.maxy - np.array([p.y for p in pts])) // CELL).astype(int)
        ok = (rows >= 0) & (rows < grid.H) & (cols >= 0) & (cols < grid.W)
        out.append((rows[ok], cols[ok]))
    return out

def closed_edges(raw_mask, samples, is_bridge, rule):
    r = RULES[rule]
    m = clean(raw_mask, r["min_ha"], r["buf"])
    sh = np.array([float(m[rr, cc].mean()) if len(rr) else 0.0 for rr, cc in samples])
    return (sh >= r["share"]) & ~is_bridge

def tau_matrix(G, edges, closed, sn, zn):
    """Travel minutes zone->shelter on the network with the closed edges removed (as in 03_graph.py)."""
    Gv = G.copy()
    rem = [tuple(r) for r in edges.loc[closed, ["u", "v", "key"]].to_numpy()]
    Gv.remove_edges_from(rem)
    Gr = Gv.reverse(copy=False)
    T = {}
    for s, node in enumerate(sn):
        dist = nx.single_source_dijkstra_path_length(Gr, node, weight="travel_time")
        for z, zk in enumerate(zn):
            if zk in dist:
                T[(z, s)] = dist[zk] / 60.0
    return T
