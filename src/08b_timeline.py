"""Flood timeline: one flood map per Sentinel-1 pass, re-planning after each one.

As-if-live: step t uses only the radar pass of that date (compared with the June baseline of the same orbit),
never a later pass. Each re-planning policy carries its own plan from step to step.

Inputs  : data/processed/timeline/a_YYYYMMDD_{A|D}.tif   (from 08a_timeline_masks.py)
          data/processed/stack/Narowal.tif, tau.pkl, alloc.pkl, roads.graphml, zones.gpkg, district.gpkg
Outputs : out/timeline.json   (for the dashboard)   out/timeline_report.csv   (one row per step and policy)
Run     : python src\\08b_timeline.py            (optional: set STEPS=asc to use only the ascending orbit)
"""
import json, os, sys, glob, re, pickle, csv, time
import numpy as np, geopandas as gpd, osmnx as ox, rasterio
from rasterio.warp import reproject, Resampling
from rasterio.features import shapes
from shapely.geometry import shape
from shapely.geometry.polygon import orient
from shapely.ops import transform as shp_transform
import warnings; warnings.filterwarnings('ignore', category=DeprecationWarning)
from pyproj import Transformer
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
from alloc import solve, check
from tl_lib import *

RULE = "strict"                 # PROPOSED closure rule for the timeline ("middle" is the cautious alternative)
LAM = 2.0                       # PROPOSED stickiness penalty, minutes per person (same as 05_policies.py)
SLACKS, SEEDS, SHOW_SEED = (1.15, 1.0), (0, 1, 2), 0
OCC_MAX, SLOPE_MAX, NODATA = 80, 50, -32768     # same units as 06b_stack.py (slope x10)
MIN_COVER = 0.90                # PROPOSED: a pass must cover at least 90% of the district to be used
CONSIST_MIN = 0.60              # PROPOSED: cross-orbit agreement needed to use both orbits as steps
POLS = ("C1", "C1R", "G", "GS")
STEPS_MODE = os.environ.get("STEPS", "auto")    # auto | asc | all
TL_DIR = "data/processed/timeline"
R4 = lambda v: round(float(v), 4)

tuned = json.load(open("out/step6b_tuned.json"))
DROP, DARK = round(tuned["best_drop_db"] * 100), round(tuned["best_dark_db"] * 100)
print(f"rule: drop {DROP/100} dB, dark {DARK/100} dB, occurrence < {OCC_MAX}, slope < {SLOPE_MAX/10} deg | closure rule: {RULE}")

# ---------------------------------------------------------------- district, grids, road network
dist = gpd.read_file("data/processed/district.gpkg")
grid = Grid(dist)
inside20 = rasterize_polys(grid, dist)
G = ox.load_graphml("data/processed/roads.graphml")
edges, is_bridge = load_edges(G)
samples = edge_samples(edges, grid)
G = ox.add_edge_speeds(G); G = ox.add_edge_travel_times(G)
zones = gpd.read_file("data/processed/zones.gpkg")
D = pickle.load(open("data/processed/tau.pkl", "rb")); sn, zn = D["sn"], D["zn"]
T_open = D["T"]["open"]
A = pickle.load(open("data/processed/alloc.pkl", "rb"))
d, alpha0, caps = A["d"], A["alpha"], A["caps"]
Z, S = len(d), len(sn)
reach_open = {z for (z, s) in T_open}
print(f"zones {Z} | shelters {S} | demand {int(d.sum())} | edges {len(edges)}")
_chk = tau_matrix(G, edges, np.zeros(len(edges), bool), sn, zn)
assert set(_chk) == set(T_open) and max(abs(_chk[k] - T_open[k]) for k in T_open) < 1e-6, "open-network travel times differ from 03_graph.py"
print("open-network travel times reproduce 03_graph.py")

# ---------------------------------------------------------------- radar passes -> flood masks
with rasterio.open("data/processed/stack/Narowal.tif") as src:
    ST = src.read().astype(np.int32); st_tr, st_crs, st_shape = src.transform, src.crs, src.shape
aB, aA, dB, dA, occ, slope = ST
inside_st = rf.rasterize(((g, 1) for g in dist.to_crs(st_crs).geometry), out_shape=st_shape, transform=st_tr, dtype="uint8").astype(bool)
BASE = {"A": aB, "D": dB}

passes = []
for p in sorted(glob.glob(f"{TL_DIR}/a_*_*.tif")):
    m = re.search(r"a_(\d{8})_([AD])\.tif$", p)
    if not m: continue
    ds, orb = m.groups()
    with rasterio.open(p) as src:
        a = src.read(1).astype(np.int32)
        if src.shape != st_shape or src.transform != st_tr:      # bring onto the stack grid
            out = np.full(st_shape, NODATA, np.int16)
            reproject(src.read(1), out, src_transform=src.transform, src_crs=src.crs, dst_transform=st_tr,
                      dst_crs=st_crs, resampling=Resampling.nearest, src_nodata=NODATA, dst_nodata=NODATA)
            a = out.astype(np.int32)
    base = BASE[orb]
    valid = (a > NODATA) & (base > NODATA)
    cover = float((valid & inside_st).sum() / inside_st.sum())
    flood = valid & ((a - base) < DROP) & (a < DARK) & (occ < OCC_MAX) & (slope < SLOPE_MAX)
    passes.append(dict(date=f"{ds[:4]}-{ds[4:6]}-{ds[6:]}", orbit=orb, a=a, valid=valid, flood=flood, cover=cover))
passes.sort(key=lambda x: (x["date"], x["orbit"]))
assert passes, f"no pass files in {TL_DIR}; run 08a_timeline_masks.py first"

px30 = 30 * 30 / 1e6
print("\npass        orbit  coverage  flood km2")
for P in passes:
    P["km2"] = float((P["flood"] & inside_st).sum() * px30)
    print(f"{P['date']}  {P['orbit']}      {100*P['cover']:5.1f}%   {P['km2']:7.1f}")
usable = [P for P in passes if P["cover"] >= MIN_COVER]
dropped = [P for P in passes if P["cover"] < MIN_COVER]
for P in dropped: print(f"  dropped {P['date']} {P['orbit']}: covers only {100*P['cover']:.0f}% of the district")

# agreement with UNOSAT on the pass that falls in its analysis window (27-28 Aug)
unosat = gpd.read_file("data/processed/flood.gpkg")
un_st = rf.rasterize(((g, 1) for g in unosat.to_crs(st_crs).geometry), out_shape=st_shape, transform=st_tr, dtype="uint8").astype(bool)
for P in usable:
    P["iou_unosat"] = None
    if P["date"] in ("2025-08-27", "2025-08-28"):
        m = inside_st & P["valid"]; p_, t_ = P["flood"] & m, un_st & m
        P["iou_unosat"] = float((p_ & t_).sum() / max((p_ | t_).sum(), 1))
        print(f"agreement with UNOSAT on {P['date']}: IoU {P['iou_unosat']:.3f} (Narowal, tuned rule earlier: 0.776)")

# cross-orbit consistency: consecutive passes on different orbits a few days apart should show similar flood
print("\nconsecutive passes from different orbits (flood should change little within a few days):")
cons = []
for P, Q in zip(usable, usable[1:]):
    if P["orbit"] == Q["orbit"]: continue
    m = inside_st & P["valid"] & Q["valid"]
    a_, b_ = P["flood"] & m, Q["flood"] & m
    iou = float((a_ & b_).sum() / max((a_ | b_).sum(), 1)) if (a_ | b_).sum() > 0 else 1.0
    cons.append(iou)
    print(f"  {P['date']} {P['orbit']} vs {Q['date']} {Q['orbit']}: IoU {iou:.2f}")
if STEPS_MODE == "asc": mode = "asc"
elif STEPS_MODE == "all": mode = "all"
else: mode = "all" if (cons and min(cons) >= CONSIST_MIN) else "asc"
steps_p = [P for P in usable if mode == "all" or P["orbit"] == "A"]
print(f"\nsteps used: {mode} ({len(steps_p)} flood maps)" + ("" if STEPS_MODE != "auto" else
      f" | rule: both orbits only if every cross-orbit pair has IoU >= {CONSIST_MIN}"))
assert len(steps_p) >= 2, "need at least two usable passes"

# ---------------------------------------------------------------- per-step network, closures, travel times
def to20(mask30):
    out = np.zeros((grid.H, grid.W), np.uint8)
    reproject(mask30.astype(np.uint8), out, src_transform=st_tr, src_crs=st_crs, dst_transform=grid.tr, dst_crs=CRS,
              resampling=Resampling.nearest)
    return out.astype(bool) & inside20

steps = []
for P in steps_p:
    t0 = time.time()
    raw = to20(P["flood"])
    shown = clean(raw, 1, 0)                                  # what the map draws: patches of at least 1 ha
    closed = closed_edges(raw, samples, is_bridge, RULE)
    T = tau_matrix(G, edges, closed, sn, zn)
    reach = {z for (z, s) in T}
    steps.append(dict(P=P, raw=raw, shown=shown, closed=closed, T=T, iso=sorted(reach_open - reach)))
    print(f"{P['date']} {P['orbit']}: closed edges {int(closed.sum()):4d} | cut-off zones {len(steps[-1]['iso']):3d} "
          f"({int(zones['pop'].to_numpy()[steps[-1]['iso']].sum()):,} people) | {time.time()-t0:.0f}s", flush=True)
alpha = max(alpha0, 2 * max(max(s["T"].values()) for s in steps))      # one penalty for the whole timeline
print(f"unserved penalty alpha = {alpha:.1f} min/person (from the earlier pipeline: {alpha0:.1f})")

# ---------------------------------------------------------------- re-planning policies chained over the steps
def sent_of(pl):
    s = np.zeros(Z)
    for (z, sh), v in pl.items(): s[z] += v
    return s
def load_of(pl):
    l = np.zeros(S)
    for (z, sh), v in pl.items(): l[sh] += v
    return l
def moved(old, new): return sum(max(0.0, v - new.get(p, 0.0)) for p, v in old.items())
def by_zone(old, new, tau):
    """[zone, forced, avoidable] people moved out of each zone's old shelter, split into forced (route closed) and avoidable."""
    mz, fz = np.zeros(Z), np.zeros(Z)
    for p, v in old.items():
        mz[p[0]] += max(0.0, v - new.get(p, 0.0))
        if p not in tau: fz[p[0]] += v
    return [[int(z), int(round(fz[z])), max(0, int(round(mz[z] - fz[z])))] for z in np.nonzero(mz > 0.5)[0]]
def cost(tau, pl): return sum(tau[p] * v for p, v in pl.items()) + alpha * (d.sum() - sum(pl.values()))

def step_policies(tau, prev, cap):
    """prev: dict policy -> that policy's own plan from the previous step."""
    out = {}
    keep = {p: v for p, v in prev["C1"].items() if p in tau}
    out["C1"] = keep
    keep2 = {p: v for p, v in prev["C1R"].items() if p in tau}
    gap = np.maximum(d - sent_of(keep2), 0.0)                  # every person not currently placed
    sub = {p: t for p, t in tau.items() if gap[p[0]] > 0}
    merged = dict(keep2)
    if sub and gap.sum() > 0:
        fix, _, _ = solve(sub, gap, cap - load_of(keep2), alpha)
        for p, v in fix.items(): merged[p] = merged.get(p, 0.0) + v
    out["C1R"] = merged
    out["G"], _, _ = solve(tau, d, cap, alpha)
    out["GS"], _, _ = solve(tau, d, cap, alpha, {p: LAM for p in tau if p not in prev["GS"]})
    return out

results = {}           # (slack, seed) -> list over steps of {pol: metrics}
plans_out = {}         # (slack) -> list over steps of {pol: sparse plan}   (seed SHOW_SEED only)
initial_out = {}       # (slack) -> the normal-conditions plan before any flood (seed SHOW_SEED only)
t0 = time.time()
for slack in SLACKS:
    for seed in SEEDS:
        cap = caps[(slack, seed)]
        p0, u0, _ = solve(T_open, d, cap, alpha); check(p0, u0, d, cap)
        prev = {k: dict(p0) for k in POLS}
        if seed == SHOW_SEED:
            initial_out[slack] = dict(plan=[[int(z), int(s), int(round(v))] for (z, s), v in p0.items()],
                                      load=[int(round(x)) for x in load_of(p0)], unserved=int(round(float(u0.sum()))))
        rows = []
        for si, stp in enumerate(steps):
            tau = stp["T"]
            new = step_policies(tau, prev, cap)
            cG = cost(tau, new["G"])
            rec = {}
            for k in POLS:
                u = d - sent_of(new[k]); check(new[k], u, d, cap)
                base = max(sum(prev[k].values()), 1.0)
                m = moved(prev[k], new[k])
                forced = sum(v for p, v in prev[k].items() if p not in tau)
                rec[k] = dict(moved=m, forced=forced, base=base, unserved=float(u.sum()),
                              cost_vs_G=100 * (cost(tau, new[k]) - cG) / max(cG, 1e-9))
            rows.append(rec)
            if seed == SHOW_SEED:
                plans_out.setdefault(slack, []).append({k: dict(plan=[[int(z), int(s), int(round(v))] for (z, s), v in new[k].items()],
                                                                load=[int(round(x)) for x in load_of(new[k])],
                                                                byzone=by_zone(prev[k], new[k], tau)) for k in POLS})
            prev = new
        results[(slack, seed)] = rows
        print(f"policies done: slack {slack} seed {seed} ({time.time()-t0:.0f}s)", flush=True)

# ---------------------------------------------------------------- summaries
def agg(slack, k, f):
    v = [f(results[(slack, s)], k) for s in SEEDS]
    return [round(float(np.mean(v)), 2), round(float(min(v)), 2), round(float(max(v)), 2)]
summary = {}
for slack in SLACKS:
    summary[str(slack)] = {}
    for k in POLS:
        summary[str(slack)][k] = {
            "moved_total_pct": agg(slack, k, lambda r, k: 100 * sum(x[k]["moved"] for x in r) / max(r[0][k]["base"], 1.0)),
            "forced_total_pct": agg(slack, k, lambda r, k: 100 * sum(x[k]["forced"] for x in r) / max(r[0][k]["base"], 1.0)),
            "avoidable_total_pct": agg(slack, k, lambda r, k: 100 * sum(x[k]["moved"] - x[k]["forced"] for x in r) / max(r[0][k]["base"], 1.0)),
            "unserved_mean": agg(slack, k, lambda r, k: np.mean([x[k]["unserved"] for x in r])),
            "unserved_final": agg(slack, k, lambda r, k: r[-1][k]["unserved"]),
            "cost_vs_G_mean_pct": agg(slack, k, lambda r, k: np.mean([x[k]["cost_vs_G"] for x in r]))}

with open("out/timeline_report.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["slack", "seed", "step", "date", "orbit", "policy", "moved_pct", "forced_pct", "avoidable_pct", "unserved", "cost_vs_G_pct"])
    for (slack, seed), rows in results.items():
        for si, rec in enumerate(rows):
            for k in POLS:
                x = rec[k]
                w.writerow([slack, seed, si + 1, steps[si]["P"]["date"], steps[si]["P"]["orbit"], k,
                            round(100 * x["moved"] / x["base"], 2), round(100 * x["forced"] / x["base"], 2),
                            round(100 * (x["moved"] - x["forced"]) / x["base"], 2), int(x["unserved"]), round(x["cost_vs_G"], 2)])

# ---------------------------------------------------------------- export for the dashboard
ed4326 = ox.graph_to_gdfs(ox.load_graphml("data/processed/roads.graphml"), nodes=False).reset_index()
ever = np.zeros(len(edges), bool)
for s in steps: ever |= s["closed"]
major = ed4326["highway"].astype(str).str.contains("motorway|trunk|primary|secondary|tertiary").to_numpy()
keep_idx = np.flatnonzero(ever | major)
road_of = {}
roads = []
for i in keep_idx:
    g = ed4326.geometry.iloc[i].simplify(0.0003)
    if g.geom_type != "LineString": continue
    road_of[int(i)] = len(roads)
    roads.append({"p": [[R4(x), R4(y)] for x, y in g.coords]})

tf = Transformer.from_crs(CRS, "EPSG:4326", always_xy=True).transform
def rings_of(mask):
    out = []
    for geom, v in shapes(mask.astype(np.uint8), mask=mask, transform=grid.tr):
        poly = shape(geom).simplify(CELL * 2, preserve_topology=True)
        if poly.is_empty or poly.area < 5000: continue            # drop pieces under 0.5 ha
        poly = orient(shp_transform(tf, poly), 1.0)                # exterior and holes wind in opposite directions
        for g in (poly.geoms if hasattr(poly, "geoms") else [poly]):
            out.append([[R4(x), R4(y)] for x, y in g.exterior.coords])
            for h in g.interiors: out.append([[R4(x), R4(y)] for x, y in h.coords])
    return out

pop = zones["pop"].to_numpy()
tsteps, prev_closed = [], np.zeros(len(edges), bool)
for si, s in enumerate(steps):
    cl = s["closed"]
    new_c = [road_of[int(i)] for i in np.flatnonzero(cl & ~prev_closed) if int(i) in road_of]
    reop = [road_of[int(i)] for i in np.flatnonzero(~cl & prev_closed) if int(i) in road_of]
    cur = [road_of[int(i)] for i in np.flatnonzero(cl) if int(i) in road_of]
    ways = int(edges.loc[cl, "osmid"].astype(str).nunique())
    pol = {}
    for slack in SLACKS:
        row = results[(slack, SHOW_SEED)][si]
        for k in POLS:
            x = row[k]
            pol.setdefault(str(slack), {})[k] = dict(plan=plans_out[slack][si][k]["plan"], load=plans_out[slack][si][k]["load"],
                byzone=plans_out[slack][si][k]["byzone"],
                moved_pct=round(100 * x["moved"] / x["base"], 2), forced_pct=round(100 * x["forced"] / x["base"], 2),
                avoidable_pct=round(100 * (x["moved"] - x["forced"]) / x["base"], 2), unserved=int(x["unserved"]),
                cost_vs_G_pct=round(x["cost_vs_G"], 2))
    P = s["P"]
    tsteps.append({"date": P["date"], "orbit": "ascending" if P["orbit"] == "A" else "descending",
                   "flood_km2": round(float((s["shown"]).sum() * CELL * CELL / 1e6), 1), "flood": rings_of(s["shown"]),
                   "closed": cur, "newly_closed": new_c, "reopened": reop,
                   "closed_edges": int(cl.sum()), "closed_ways": ways,
                   "iso": [int(z) for z in s["iso"]], "iso_people": int(pop[s["iso"]].sum()),
                   "iou_unosat": None if P["iou_unosat"] is None else round(P["iou_unosat"], 3),
                   "pol": pol})
    # (initial plan is exported once, below)
    prev_closed = cl

meta = {"district": "Narowal", "rule": RULE, "steps_mode": mode, "lambda_min": LAM, "alpha_min": round(alpha, 1),
        "radar_rule": {"drop_db": DROP / 100, "dark_db": DARK / 100, "occurrence_max": OCC_MAX, "slope_max_deg": SLOPE_MAX / 10},
        "baseline": "Sentinel-1 VV median of 1-25 June 2025, same orbit direction",
        "dropped_passes": [f"{P['date']} {P['orbit']} (coverage {100*P['cover']:.0f}%)" for P in dropped],
        "cross_orbit_iou": [round(c, 2) for c in cons], "seeds": list(SEEDS), "seed_shown": SHOW_SEED,
        "note": "Each step uses only the radar pass of its own date. Capacities are simulated."}
json.dump({"meta": meta, "roads": roads, "initial": {str(k): v for k, v in initial_out.items()}, "steps": tsteps, "summary": summary}, open("out/timeline.json", "w"), separators=(",", ":"))
print(f"\nout/timeline.json: {os.path.getsize('out/timeline.json')/1e6:.2f} MB | steps {len(tsteps)} | roads drawn {len(roads)}")
print("\nacross the timeline, slack 1.15, mean [min-max] over 3 capacity draws:")
for k in POLS:
    x = summary["1.15"][k]
    print(f"  {k:3s} moved {x['moved_total_pct'][0]:5.1f}% | avoidable {x['avoidable_total_pct'][0]:5.1f}% [{x['avoidable_total_pct'][1]:.1f}-{x['avoidable_total_pct'][2]:.1f}] "
          f"| unserved/step {x['unserved_mean'][0]:7.0f} | cost vs G {x['cost_vs_G_mean_pct'][0]:+.2f}%")
