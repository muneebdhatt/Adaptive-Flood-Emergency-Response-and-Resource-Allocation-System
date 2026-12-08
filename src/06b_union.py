import ee, io, re, zipfile, requests
import geopandas as gpd, pandas as pd, osmnx as ox, rasterio
from rasterio.features import rasterize

PROJECT = re.search(r'PROJECT = "(.*?)"', open("src/06a_rule.py").read()).group(1)
ee.Initialize(project=PROJECT)
base = "data/raw/flood/FL20250818PAK_SHP/FL20250818PAK_SHP/"
truth_all = gpd.read_file(base + "S1_20250827_20250828_FloodExtent_Punjab.shp").to_crs(4326)
extent = gpd.read_file(base + "S1_20250827_20250828_AnalysisExtent_Punjab.shp").to_crs(4326)
names = ["Sialkot","Narowal","Hafizabad","Okara","Mandi Bahauddin","Gujrat","Pakpattan","Kasur"]
S = 30
s1 = (ee.ImageCollection("COPERNICUS/S1_GRD").filter(ee.Filter.eq("instrumentMode", "IW"))
      .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV")).select("VV"))
occ = ee.Image("JRC/GSW1_4/GlobalSurfaceWater").select("occurrence").unmask(0)
slope = ee.Terrain.slope(ee.Image("USGS/SRTMGL1_003"))

def build(pas, aoi):
    c = s1.filter(ee.Filter.eq("orbitProperties_pass", pas)).filterBounds(aoi)
    b = c.filterDate("2025-06-01", "2025-06-25").median().focal_median(30, "circle", "meters")
    a = c.filterDate("2025-08-26", "2025-08-30").mosaic().focal_median(30, "circle", "meters")
    fl = a.subtract(b).lt(-3.5).And(a.lt(-13)).And(occ.lt(80)).And(slope.lt(5))
    v = a.mask().And(b.mask())
    return fl.And(v).unmask(0), v.unmask(0)

rows = []
for n in names:
    try:
        d = ox.geocode_to_gdf(f"{n} District, Punjab, Pakistan").to_crs(4326)
        minx, miny, maxx, maxy = d.total_bounds
        aoi = ee.Geometry.Rectangle([minx, miny, maxx, maxy])
        fa, va = build("ASCENDING", aoi); fd, vd = build("DESCENDING", aoi)
        img = ee.Image.cat([fa.Or(fd).rename("flood"), va.Or(vd).rename("valid")]).toUint8()
        url = img.getDownloadURL({"region": aoi, "scale": S, "crs": "EPSG:32643", "format": "GEO_TIFF"})
        data = requests.get(url, timeout=900).content
        if data[:2] == b"PK":
            z = zipfile.ZipFile(io.BytesIO(data)); data = z.read([x for x in z.namelist() if x.endswith(".tif")][0])
        elif data[:4] not in (b"II*\x00", b"MM\x00*"):
            raise RuntimeError(data[:200].decode("utf8", "ignore"))
        with rasterio.MemoryFile(data) as mf, mf.open() as src:
            pred, val = src.read(1) > 0, src.read(2) > 0
            tr, crs, shp = src.transform, src.crs, src.shape
        def rz(g): return rasterize([(x, 1) for x in g.to_crs(crs).geometry], out_shape=shp, transform=tr, dtype="uint8").astype(bool)
        inside, ext, truth = rz(d), rz(extent), rz(truth_all)
        m = inside & ext & val
        p, t = pred & m, truth & m
        tp, fp, fn = int((p & t).sum()), int((p & ~t).sum()), int((~p & t).sum())
        px = S * S / 1e6
        rows.append(dict(district=n, scored_pct=round(100 * m.sum() / inside.sum(), 1),
                         truth_km2=round(t.sum() * px, 1), pred_km2=round(p.sum() * px, 1),
                         iou=round(tp / max(tp + fp + fn, 1), 3), precision=round(tp / max(tp + fp, 1), 3),
                         recall=round(tp / max(tp + fn, 1), 3)))
    except Exception as e:
        rows.append(dict(district=n, scored_pct=None, truth_km2=None, pred_km2=None, iou=None, precision=None, recall=str(e)[:60]))
    print(rows[-1], flush=True)
df = pd.DataFrame(rows); print(df.to_string(index=False))
ok = df[df.scored_pct.fillna(0) >= 90]
print("districts scored >=90%:", len(ok), "| mean IoU:", round(ok.iou.mean(), 3), "| median:", round(ok.iou.median(), 3))
df.to_csv("out/step6b_union.csv", index=False)

