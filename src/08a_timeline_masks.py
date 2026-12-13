"""Download one Sentinel-1 VV image per pass date over Narowal, on the same 30 m grid as the stack.

Run first:  python src\\08a_timeline_masks.py        (needs the earthengine login you already did)
Then:       python src\\08b_timeline.py
The flood mask is built locally from these images by 08b, with the tuned rule (-1.75 dB drop, -16 dB dark).
"""
import ee, io, re, os, math, time, zipfile, datetime, requests
import numpy as np, rasterio
from rasterio.merge import merge
from rasterio.warp import transform_bounds

PROJECT = re.search(r'PROJECT = "(.*?)"', open("src/06a_rule.py").read()).group(1)
ee.Initialize(project=PROJECT)
S, T, NODATA = 30, 1400, -32768
START, END = "2025-08-10", "2025-09-25"      # PROPOSED window: before the flood to well after the peak
OUT = "data/processed/timeline"
os.makedirs(OUT + "/tiles", exist_ok=True)

with rasterio.open("data/processed/stack/Narowal.tif") as src:
    x0, y0, x1, y1 = src.bounds
    assert str(src.crs).endswith("32643"), src.crs
    lo, la, hi, ha = transform_bounds(src.crs, "EPSG:4326", x0, y0, x1, y1)
aoi = ee.Geometry.Rectangle([lo, la, hi, ha])
x0, y0 = math.floor(x0 / S) * S, math.floor(y0 / S) * S
x1, y1 = math.ceil(x1 / S) * S, math.ceil(y1 / S) * S

s1 = (ee.ImageCollection("COPERNICUS/S1_GRD").filter(ee.Filter.eq("instrumentMode", "IW"))
      .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV")).select("VV"))

def fetch(img, region, path):
    if os.path.exists(path): return
    for k in range(3):
        try:
            url = img.getDownloadURL({"region": region, "crs": "EPSG:32643", "scale": S, "format": "GEO_TIFF"})
            data = requests.get(url, timeout=900).content
            if data[:2] == b"PK":
                z = zipfile.ZipFile(io.BytesIO(data)); data = z.read([x for x in z.namelist() if x.endswith(".tif")][0])
            elif data[:4] not in (b"II*\x00", b"MM\x00*"):
                raise RuntimeError(data[:200].decode("utf8", "ignore"))
            open(path, "wb").write(data); return
        except Exception as e:
            print("   retry", k + 1, str(e)[:120], flush=True); time.sleep(5)
    raise RuntimeError("tile failed: " + path)

jobs = []
for pas, tag in [("ASCENDING", "A"), ("DESCENDING", "D")]:
    c = s1.filter(ee.Filter.eq("orbitProperties_pass", pas)).filterBounds(aoi).filterDate(START, END)
    ms = c.aggregate_array("system:time_start").getInfo()
    days = sorted({datetime.datetime.fromtimestamp(t / 1000, datetime.timezone.utc).strftime("%Y-%m-%d") for t in ms})
    print(pas, "passes over Narowal:", days)
    for day in days: jobs.append((pas, tag, day, c))

nx, ny = math.ceil((x1 - x0) / S / T), math.ceil((y1 - y0) / S / T)
for pas, tag, day, c in jobs:
    final = f"{OUT}/a_{day.replace('-', '')}_{tag}.tif"
    if os.path.exists(final): print("have", final); continue
    d0 = ee.Date(day)
    a = c.filterDate(d0, d0.advance(1, "day")).mosaic().focal_median(30, "circle", "meters")
    img = a.multiply(100).round().unmask(NODATA).toInt16().rename("a")      # dB x 100, same units as the stack
    paths = []
    for i in range(nx):
        for j in range(ny):
            tx0 = x0 + i * T * S; tx1 = min(x1, tx0 + T * S)
            ty1 = y1 - j * T * S; ty0 = max(y0, ty1 - T * S)
            p = f"{OUT}/tiles/{day}_{tag}_{i}_{j}.tif"
            print(day, tag, "tile", i, j, flush=True)
            fetch(img, ee.Geometry.Rectangle([tx0, ty0, tx1, ty1], "EPSG:32643", False), p)
            paths.append(p)
    srcs = [rasterio.open(p) for p in paths]
    arr, tr = merge(srcs, nodata=NODATA)
    prof = dict(driver="GTiff", height=arr.shape[1], width=arr.shape[2], count=1, dtype="int16",
                crs=srcs[0].crs, transform=tr, nodata=NODATA, compress="lzw")
    for s in srcs: s.close()
    with rasterio.open(final, "w", **prof) as dst: dst.write(arr.astype(np.int16))
    print("saved", final, flush=True)

# check: the 27 Aug ascending pass must match the stack's 26-30 Aug ascending image (that window holds only this pass)
chk = f"{OUT}/a_20250827_A.tif"
if os.path.exists(chk):
    with rasterio.open("data/processed/stack/Narowal.tif") as st, rasterio.open(chk) as new:
        ref = st.read(2).astype(np.int32); a = new.read(1).astype(np.int32)
        if ref.shape == a.shape:
            ok = (ref > NODATA) & (a > NODATA)
            print(f"\nCHECK vs stack: same pixels {100 * (ref == a)[ok].mean():.1f}% | valid in both {int(ok.sum())} | "
                  f"valid only in one {int(((ref > NODATA) ^ (a > NODATA)).sum())}")
        else:
            print("\nCHECK: grid differs from the stack", ref.shape, a.shape, "(08b will resample it)")
