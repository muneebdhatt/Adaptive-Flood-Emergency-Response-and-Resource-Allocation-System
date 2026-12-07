import pickle, json, numpy as np, pandas as pd, geopandas as gpd, osmnx as ox
from alloc import solve, check

R4 = lambda v: round(float(v), 4)
D = pickle.load(open("data/processed/tau.pkl", "rb")); T = D["T"]; sn = D["sn"]
A = pickle.load(open("data/processed/alloc.pkl", "rb"))
d, alpha, plans, caps = A["d"], A["alpha"], A["plans"], A["caps"]
zones = gpd.read_file("data/processed/zones.gpkg")
shel = gpd.read_file("data/processed/shelters.gpkg")
dist = gpd.read_file("data/processed/district.gpkg")
flood = gpd.read_file("data/processed/flood.gpkg")
Z, S = len(d), len(sn)
LAM, SEED_SHOWN, SLACKS, SEEDS = 2.0, 0, (1.15, 1.0), (0, 1, 2)
tau = T["middle"]

def sent_of(pl):
    s = np.zeros(Z)
    for (z, sh), v in pl.items(): s[z] += v
    return s
def load_of(pl):
    l = np.zeros(S)
    for (z, sh), v in pl.items(): l[sh] += v
    return l
def moved(old, new):
    return sum(max(0.0, v - new.get(p, 0.0)) for p, v in old.items())
def cost_in(view, pl):
    return sum(T[view][p] * v for p, v in pl.items()) + alpha * (d.sum() - sum(pl.values()))
def sparse(pl):
    return [[int(z), int(s), int(round(v))] for (z, s), v in pl.items()]
def by_zone(old, new, broken):
    mz, fz = np.zeros(Z), np.zeros(Z)
    for p, v in old.items(): mz[p[0]] += max(0.0, v - new.get(p, 0.0))
    for p, v in broken.items(): fz[p[0]] += v
    return [[int(z), int(round(fz[z])), max(0, int(round(mz[z] - fz[z])))] for z in np.nonzero(mz)[0]]

states, rows = {}, []
for slack in SLACKS:
    for seed in SEEDS:
        cap = caps[(slack, seed)]
        pa = plans[(slack, seed, "strict")]
        keep = {p: v for p, v in pa.items() if p in tau}
        broken = {p: v for p, v in pa.items() if p not in tau}
        forced, base = sum(broken.values()), sum(pa.values())
        out = {"C1": keep}
        d_b = np.zeros(Z)
        for (z, s), v in broken.items(): d_b[z] += v
        sub = {p: t for p, t in tau.items() if d_b[p[0]] > 0}
        fix, _, _ = solve(sub, d_b, cap - load_of(keep), alpha)
        merged = dict(keep)
        for p, v in fix.items(): merged[p] = merged.get(p, 0.0) + v
        out["C1R"] = merged
        out["G"], _, _ = solve(tau, d, cap, alpha)
        out["GS"], _, _ = solve(tau, d, cap, alpha, {p: LAM for p in tau if p not in pa})
        cG = cost_in("middle", out["G"])
        if seed == SEED_SHOWN:
            u = d - sent_of(pa); check(pa, u, d, cap)
            states[f"strict|A|{slack}"] = {"plan": sparse(pa), "unserved": int(u.sum()),
                "cost": round(cost_in("strict", pa)), "load": [int(x) for x in load_of(pa)]}
        for name, pl in out.items():
            u = d - sent_of(pl); check(pl, u, d, cap)
            m = moved(pa, pl)
            r = dict(slack=slack, seed=seed, policy=name, moved_pct=100 * m / base, forced_pct=100 * forced / base,
                     avoidable_pct=100 * (m - forced) / base, unserved=int(u.sum()),
                     cost_vs_G_pct=100 * (cost_in("middle", pl) - cG) / cG)
            rows.append(r)
            if seed == SEED_SHOWN:
                states[f"middle|{name}|{slack}"] = {"plan": sparse(pl), "unserved": int(u.sum()),
                    "cost": round(cost_in("middle", pl)), "load": [int(x) for x in load_of(pl)],
                    "moved_pct": round(r["moved_pct"], 2), "forced_pct": round(r["forced_pct"], 2),
                    "avoidable_pct": round(r["avoidable_pct"], 2), "cost_vs_G_pct": round(r["cost_vs_G_pct"], 2),
                    "byzone": by_zone(pa, pl, broken)}

summary = {}
df = pd.DataFrame(rows)
for slack in SLACKS:
    summary[str(slack)] = {}
    for pol in ("C1", "C1R", "G", "GS"):
        x = df[(df.slack == slack) & (df.policy == pol)]
        summary[str(slack)][pol] = {k: [round(float(x[k].mean()), 2), round(float(x[k].min()), 2), round(float(x[k].max()), 2)]
            for k in ("moved_pct", "forced_pct", "avoidable_pct", "unserved", "cost_vs_G_pct")}

reach = {k: {z for (z, s) in t} for k, t in T.items()}
zl = zones.copy()
zdata = [{"lon": R4(g.x), "lat": R4(g.y), "pop": int(p), "d": int(dd),
          "isoS": int(z in reach["open"] and z not in reach["strict"]),
          "isoM": int(z in reach["open"] and z not in reach["middle"])}
         for z, (g, p, dd) in enumerate(zip(zl.geometry, zl["pop"], d))]
sdata = [{"lon": R4(g.x), "lat": R4(g.y), "name": (str(n) if isinstance(n, str) and n else f"Shelter {i+1}"),
          "kind": str(k), "cap": {str(sl): int(caps[(sl, SEED_SHOWN)][i]) for sl in SLACKS}}
         for i, (g, n, k) in enumerate(zip(shel.geometry, shel["name"] if "name" in shel else [None]*len(shel),
                                           shel["amenity"] if "amenity" in shel else ["facility"]*len(shel)))]

def rings(gdf, tol):
    out = []
    for geom in gdf.geometry.simplify(tol, preserve_topology=True):
        for poly in (geom.geoms if hasattr(geom, "geoms") else [geom]):
            if poly.is_empty: continue
            out.append([[R4(x), R4(y)] for x, y in poly.exterior.coords])
    return out

G = ox.load_graphml("data/processed/roads.graphml")
ed = ox.graph_to_gdfs(G, nodes=False).reset_index()
cl = pd.read_csv("data/processed/closed_edges.csv")
ed = ed.merge(cl, on=["u", "v", "key"], how="left")
ed["state"] = np.where(ed["strict"].fillna(False), 2, np.where(ed["middle"].fillna(False), 1, 0))
major = ed["highway"].astype(str).str.contains("motorway|trunk|primary|secondary|tertiary")
keep_r = ed[(ed["state"] > 0) | major]
roads = []
for geom, st in zip(keep_r.geometry.simplify(0.0003), keep_r["state"]):
    if geom.geom_type == "LineString":
        roads.append({"p": [[R4(x), R4(y)] for x, y in geom.coords], "s": int(st)})

meta = {"district": "Narowal", "flood_source": "UNOSAT FL20250818PAK, Sentinel-1, 27-28 Aug 2025",
        "assumptions": {"demand_share": 0.05, "capacity": "simulated, random draw per seed", "lambda_min": LAM,
                        "alpha_min": round(alpha, 1), "seed_shown": SEED_SHOWN},
        "rules": {"strict": "patches >=5 ha, no buffer, >=50% of road flooded", "middle": ">=1 ha, 1-cell buffer, >=25% flooded"},
        "counts": {"zones": Z, "shelters": S, "demand": int(d.sum()), "population": int(zones["pop"].sum())}}
data = {"meta": meta, "boundary": rings(dist, 0.002), "flood": rings(flood, 0.0008), "roads": roads,
        "shelters": sdata, "zones": zdata, "summary": summary, "states": states}
json.dump(data, open("out/precomputed.json", "w"), separators=(",", ":"))
import os
print("states:", len(states), "| roads drawn:", len(roads), "| flood rings:", len(data["flood"]))
print("file size MB:", round(os.path.getsize("out/precomputed.json") / 1e6, 2))
for pol in ("C1", "C1R", "G", "GS"):
    print("slack 1.15", pol, summary["1.15"][pol]["moved_pct"][0], "% moved")
