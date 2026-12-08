import ee, io, re, json, zipfile, requests
import numpy as np, geopandas as gpd, pandas as pd, osmnx as ox, rasterio
from rasterio.features import rasterize

PROJECT = re.search(r'PROJECT = "(.*?)"', open("src/06a_rule.py").read()).group(1)
ee.Initialize(project=PROJECT)
base = "data/raw/flood/FL20250818PAK_SHP/FL20250818PAK_SHP/"
truth_all = gpd.read_file(base + "S1_20250827_20250828_FloodExtent_Punjab.shp").to_crs(4326)
extent = gpd.read_file(base + "S1_20250827_20250828_AnalysisExtent_Punjab.shp").to_crs(4326)

names = ["Sialkot","Narowal","Hafizabad","Okara","Mandi Bahauddin","Gujrat","Pakpattan","Kasur"]
S = 30   # metres; 30 keeps the big districts under the download limit

s1 = (ee.ImageCollection("COPERNICUS/S1_GRD")
      .filter(ee.Filter.eq("instrumentMode", "IW"))
      .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
      .filter(ee.Filter.eq("orbitProperties_pass", "DESCENDING")).select("VV"))
occ = ee.Image("JRC/GSW1_4/GlobalSurfaceWater").select("occurrence").unmask(0)
slope = ee.Terrain.slope(ee.Image("USGS/SRTMGL1_003"))

rows = []
for n in names:
    try:
        d = ox.geocode_to_gdf(f"{n} District, Punjab, Pakistan").to_crs(4326)
        minx, miny, maxx, maxy = d.total_bounds
        aoi = ee.Geometry.Rectangle([minx, miny, maxx, maxy])
        c = s1.filterBounds(aoi)
        before = c.filterDate("2025-06-01", "2025-06-25").median().focal_median(30, "circle", "meters")
        after = c.filterDate("2025-08-26", "2025-08-30").mosaic().focal_median(30, "circle", "meters")
        flood = (after.subtract(before).lt(-3.5).And(after.lt(-13))
                 .And(occ.lt(80)).And(slope.lt(5))).rename("flood")
        valid = after.mask().And(before.mask()).rename("valid")
        img = ee.Image.cat([flood, valid]).toUint8()
        url = img.getDownloadURL({"region": aoi, "scale": S, "crs": "EPSG:32643", "format": "GEO_TIFF"})
        data = requests.get(url, timeout=900).content
        if data[:2] == b"PK":
            z = zipfile.ZipFile(io.BytesIO(data)); data = z.read([x for x in z.namelist() if x.endswith(".tif")][0])
        elif data[:4] not in (b"II*\x00", b"MM\x00*"):
            raise RuntimeError(data[:200].decode("utf8", "ignore"))
        with rasterio.MemoryFile(data) as mf, mf.open() as src:
            pred, val = src.read(1) > 0, src.read(2) > 0
            tr, crs, shp = src.transform, src.crs, src.shape
        def rz(gdf): return rasterize([(g, 1) for g in gdf.to_crs(crs).geometry], out_shape=shp, transform=tr, dtype="uint8").astype(bool)
        inside, ext, truth = rz(d), rz(extent), rz(truth_all)
        m = inside & ext & val
        p, t = pred & m, truth & m
        tp, fp, fn = (p & t).sum(), (p & ~t).sum(), (~p & t).sum()
        px = S * S / 1e6
        rows.append(dict(district=n, scored_pct=round(100 * m.sum() / inside.sum(), 1),
                         truth_km2=round(t.sum() * px, 1), pred_km2=round(p.sum() * px, 1),
                         iou=round(tp / (tp + fp + fn), 3), precision=round(tp / (tp + fp), 3),
                         recall=round(tp / (tp + fn), 3)))
    except Exception as e:
        rows.append(dict(district=n, scored_pct=None, truth_km2=None, pred_km2=None,
                         iou=None, precision=None, recall=str(e)[:60]))
    print(rows[-1], flush=True)
df = pd.DataFrame(rows); print(df.to_string(index=False))
df.to_csv("out/step6b_desc.csv", index=False)

