import json, itertools, numpy as np, geopandas as gpd, rasterio
from rasterio.features import rasterize

NODATA = -32768
train = ["Narowal", "Okara", "Mandi Bahauddin", "Kasur"]
test = ["Sialkot", "Hafizabad", "Gujrat", "Pakpattan"]
base = "data/raw/flood/FL20250818PAK_SHP/FL20250818PAK_SHP/"
truth_all = gpd.read_file(base + "S1_20250827_20250828_FloodExtent_Punjab.shp").to_crs(4326)
extent = gpd.read_file(base + "S1_20250827_20250828_AnalysisExtent_Punjab.shp").to_crs(4326)
D = gpd.read_file("data/processed/districts8.gpkg")

data = {}
for n in train + test:
    with rasterio.open(f"data/processed/stack/{n.replace(' ','_')}.tif") as src:
        A = src.read().astype(np.int32); tr, crs, shp = src.transform, src.crs, src.shape
    aB, aA, dB, dA, oc, sl = A
    va, vd = (aB > NODATA) & (aA > NODATA), (dB > NODATA) & (dA > NODATA)
    rz = lambda g: rasterize([(x, 1) for x in g.to_crs(crs).geometry], out_shape=shp, transform=tr, dtype="uint8").astype(bool)
    m = rz(D[D.name == n]) & rz(extent) & (va | vd)
    t = rz(truth_all)[m]
    diffA = np.where(va, aA - aB, 0)[m].astype(np.int16); aftA = np.where(va, aA, 0)[m].astype(np.int16)
    diffD = np.where(vd, dA - dB, 0)[m].astype(np.int16); aftD = np.where(vd, dA, 0)[m].astype(np.int16)
    stat = ((oc < 80) & (sl < 50))[m]
    data[n] = (diffA, aftA, diffD, aftD, stat, t)
    print("loaded", n, int(m.sum()), "scored px", flush=True)

def iou(n, thr, dark):
    dA, aA, dD, aD, stat, t = data[n]
    p = (((dA < thr) & (aA < dark)) | ((dD < thr) & (aD < dark))) & stat
    return (p & t).sum() / max((p | t).sum(), 1)

thrs, darks = range(-50, -450, -25), range(-1200, -2300, -100)
best, bs = None, -1
for thr, dark in itertools.product(thrs, darks):
    s = np.mean([iou(n, thr, dark) for n in train])
    if s > bs: best, bs = (thr, dark), s
print("\nbest thresholds (train only): drop", best[0] / 100, "dB, dark", best[1] / 100, "dB")

rows = []
for n in train + test:
    rows.append((n, "train" if n in train else "TEST", iou(n, -350, -1300), iou(n, *best)))
    print(f"{n:16s} {rows[-1][1]:5s} untuned {rows[-1][2]:.3f} | tuned {rows[-1][3]:.3f}")
for grp in ("train", "TEST"):
    r = [x for x in rows if x[1] == grp]
    print(f"mean {grp}: untuned {np.mean([x[2] for x in r]):.3f} | tuned {np.mean([x[3] for x in r]):.3f}")
json.dump({"best_drop_db": best[0] / 100, "best_dark_db": best[1] / 100,
           "rows": [dict(district=a, split=b, untuned=float(c), tuned=float(d)) for a, b, c, d in rows]},
          open("out/step6b_tuned.json", "w"), indent=1)


