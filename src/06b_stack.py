import ee, io, re, os, math, time, zipfile, requests
import numpy as np, geopandas as gpd, osmnx as ox, rasterio
from rasterio.merge import merge
from rasterio.features import rasterize

PROJECT = re.search(r'PROJECT = "(.*?)"', open("src/06a_rule.py").read()).group(1)
ee.Initialize(project=PROJECT)
S, T, NODATA = 30, 1400, -32768
names = ["Sialkot","Narowal","Hafizabad","Okara","Mandi Bahauddin","Gujrat","Pakpattan","Kasur"]
prior = {"Sialkot":.735,"Narowal":.753,"Hafizabad":.767,"Okara":.586,"Mandi Bahauddin":.657,"Gujrat":.621,"Pakpattan":.629,"Kasur":.546}
base = "data/raw/flood/FL20250818PAK_SHP/FL20250818PAK_SHP/"
truth_all = gpd.read_file(base + "S1_20250827_20250828_FloodExtent_Punjab.shp").to_crs(4326)
extent = gpd.read_file(base + "S1_20250827_20250828_AnalysisExtent_Punjab.shp").to_crs(4326)
os.makedirs("data/processed/stack/tiles", exist_ok=True)

s1 = (ee.ImageCollection("COPERNICUS/S1_GRD").filter(ee.Filter.eq("instrumentMode", "IW"))
      .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV")).select("VV"))
occ = ee.Image("JRC/GSW1_4/GlobalSurfaceWater").select("occurrence").unmask(0).toInt16().rename("occ")
slope = ee.Terrain.slope(ee.Image("USGS/SRTMGL1_003")).multiply(10).round().unmask(0).toInt16().rename("slope")

def db16(img, name):
    return img.multiply(100).round().unmask(NODATA).toInt16().rename(name)

def stack(aoi_ll):
    bands = []
    for pas, tag in [("ASCENDING", "a"), ("DESCENDING", "d")]:
        c = s1.filter(ee.Filter.eq("orbitProperties_pass", pas)).filterBounds(aoi_ll)
        b = c.filterDate("2025-06-01", "2025-06-25").median().focal_median(30, "circle", "meters")
        a = c.filterDate("2025-08-26", "2025-08-30").mosaic().focal_median(30, "circle", "meters")
        bands += [db16(b, tag + "VVb"), db16(a, tag + "VVa")]
    return ee.Image.cat(bands + [occ, slope])

def fetch(img, region, tx0, ty1, path):
    if os.path.exists(path): return
    for k in range(3):
        try:
            url = img.getDownloadURL({"region": region, "crs": "EPSG:32643",
                                      "scale": S, "format": "GEO_TIFF"})
            data = requests.get(url, timeout=900).content
            if data[:2] == b"PK":
                z = zipfile.ZipFile(io.BytesIO(data)); data = z.read([x for x in z.namelist() if x.endswith(".tif")][0])
            elif data[:4] not in (b"II*\x00", b"MM\x00*"):
                raise RuntimeError(data[:200].decode("utf8", "ignore"))
            open(path, "wb").write(data); return
        except Exception as e:
            print("   retry", k + 1, str(e)[:120], flush=True); time.sleep(5)
    raise RuntimeError("tile failed: " + path)

BN = ["aVVb","aVVa","dVVb","dVVa","occ","slope"]
polys = []
for n in names:
    out = f"data/processed/stack/{n.replace(' ','_')}.tif"
    d = ox.geocode_to_gdf(f"{n} District, Punjab, Pakistan").to_crs(4326); d["name"] = n; polys.append(d[["name","geometry"]])
    if not os.path.exists(out):
        x0, y0, x1, y1 = d.to_crs(32643).total_bounds
        x0, y0 = math.floor(x0 / S) * S, math.floor(y0 / S) * S
        x1, y1 = math.ceil(x1 / S) * S, math.ceil(y1 / S) * S
        minx, miny, maxx, maxy = d.total_bounds
        img = stack(ee.Geometry.Rectangle([minx, miny, maxx, maxy]))
        nx, ny = math.ceil((x1 - x0) / S / T), math.ceil((y1 - y0) / S / T)
        paths = []
        for i in range(nx):
            for j in range(ny):
                tx0 = x0 + i * T * S; tx1 = min(x1, tx0 + T * S)
                ty1 = y1 - j * T * S; ty0 = max(y0, ty1 - T * S)
                p = f"data/processed/stack/tiles/{n.replace(' ','_')}_{i}_{j}.tif"
                print(n, "tile", i, j, flush=True)
                fetch(img, ee.Geometry.Rectangle([tx0, ty0, tx1, ty1], "EPSG:32643", False), tx0, ty1, p)
                paths.append(p)
        srcs = [rasterio.open(p) for p in paths]
        arr, tr = merge(srcs, nodata=NODATA)
        prof = dict(driver="GTiff", height=arr.shape[1], width=arr.shape[2], count=6, dtype="int16",
                    crs=srcs[0].crs, transform=tr, nodata=NODATA, compress="lzw")
        for s in srcs: s.close()
        with rasterio.open(out, "w", **prof) as dst:
            dst.write(arr)
            for k, b in enumerate(BN): dst.set_band_description(k + 1, b)
    print("saved", out, flush=True)
gpd.GeoDataFrame(__import__("pandas").concat(polys), crs=4326).to_file("data/processed/districts8.gpkg", driver="GPKG")

print("\nVERIFY: union rule rebuilt from saved files vs earlier run")
for n in names:
    with rasterio.open(f"data/processed/stack/{n.replace(' ','_')}.tif") as src:
        A = src.read().astype(np.int32); tr, crs, shp = src.transform, src.crs, src.shape
    aB, aA, dB, dA, oc, sl = A
    def flood(b, a):
        v = (b > NODATA) & (a > NODATA)
        return ((a - b < -350) & (a < -1300) & (oc < 80) & (sl < 50) & v), v
    fa, va = flood(aB, aA); fd, vd = flood(dB, dA)
    pred, val = fa | fd, va | vd
    d = gpd.read_file("data/processed/districts8.gpkg").query("name == @n")
    rz = lambda g: rasterize([(x, 1) for x in g.to_crs(crs).geometry], out_shape=shp, transform=tr, dtype="uint8").astype(bool)
    m = rz(d) & rz(extent) & val
    p, t = pred & m, rz(truth_all) & m
    iou = (p & t).sum() / max((p | t).sum(), 1)
    print(f"{n:16s} IoU from files {iou:.3f} | earlier {prior[n]:.3f} | diff {iou - prior[n]:+.3f}")


