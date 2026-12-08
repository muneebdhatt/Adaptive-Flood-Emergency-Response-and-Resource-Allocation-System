import json, os, numpy as np, geopandas as gpd, rasterio
from rasterio.features import rasterize

NODATA = -32768
t = json.load(open("out/step6b_tuned.json"))
train = [r["district"] for r in t["rows"] if r["split"] == "train"]
test = [r["district"] for r in t["rows"] if r["split"] == "TEST"]
tuned_test = float(np.mean([r["tuned"] for r in t["rows"] if r["split"] == "TEST"]))
json.dump({"train": train, "test": test, "rule_test_mean_iou": tuned_test, "gate_iou": tuned_test + 0.05,
           "rule_drop_db": t["best_drop_db"], "rule_dark_db": t["best_dark_db"],
           "channels": ["a_before","a_after","a_diff","a_valid","d_before","d_after","d_diff","d_valid","water_occ","slope"]},
          open("out/gate.json", "w"), indent=1)
os.makedirs("data/processed/c6", exist_ok=True)
base = "data/raw/flood/FL20250818PAK_SHP/FL20250818PAK_SHP/"
truth_all = gpd.read_file(base + "S1_20250827_20250828_FloodExtent_Punjab.shp").to_crs(4326)
extent = gpd.read_file(base + "S1_20250827_20250828_AnalysisExtent_Punjab.shp").to_crs(4326)
D = gpd.read_file("data/processed/districts8.gpkg")

for n in train + test:
    with rasterio.open(f"data/processed/stack/{n.replace(' ','_')}.tif") as src:
        A = src.read().astype(np.float32); tr, crs, shp = src.transform, src.crs, src.shape
    aB, aA, dB, dA, oc, sl = A
    va, vd = (aB > NODATA) & (aA > NODATA), (dB > NODATA) & (dA > NODATA)
    ch = []
    for b, a, v in [(aB, aA, va), (dB, dA, vd)]:
        ch += [np.where(v, b / 1000, 0), np.where(v, a / 1000, 0), np.where(v, (a - b) / 500, 0), v.astype(np.float32)]
    ch += [oc / 100, sl / 100]
    X = np.stack(ch).astype(np.float16)
    rz = lambda g: rasterize([(x, 1) for x in g.to_crs(crs).geometry], out_shape=shp, transform=tr, dtype="uint8").astype(bool)
    y = rz(truth_all).astype(np.uint8)
    m = rz(D[D.name == n]) & rz(extent) & (va | vd)
    p = f"data/processed/c6/{n.replace(' ','_')}.npz"
    np.savez_compressed(p, X=X, y=y, m=m)
    print(f"{n:16s} {'train' if n in train else 'TEST':5s} X{X.shape} flood in scored area {100*(y[m]).mean():.1f}%  {os.path.getsize(p)/1e6:.0f} MB", flush=True)
print("gate:", round(tuned_test + 0.05, 3))
