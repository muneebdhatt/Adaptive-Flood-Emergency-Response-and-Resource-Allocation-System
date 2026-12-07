import ee, io, json, zipfile, requests
import numpy as np, geopandas as gpd, rasterio
from rasterio.features import rasterize

PROJECT = "molten-box-472605-s0"
ee.Initialize(project=PROJECT)

dist = gpd.read_file("data/processed/district.gpkg").to_crs(4326)
minx, miny, maxx, maxy = dist.total_bounds
aoi = ee.Geometry.Rectangle([minx, miny, maxx, maxy])

s1 = (ee.ImageCollection("COPERNICUS/S1_GRD").filterBounds(aoi)
      .filter(ee.Filter.eq("instrumentMode", "IW"))
      .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
      .filter(ee.Filter.eq("orbitProperties_pass", "ASCENDING"))
      .select("VV"))

before = s1.filterDate("2025-06-01", "2025-06-25").median().focal_median(30, "circle", "meters")
after  = s1.filterDate("2025-08-26", "2025-08-30").mosaic().focal_median(30, "circle", "meters")

occ   = ee.Image("JRC/GSW1_4/GlobalSurfaceWater").select("occurrence").unmask(0)
slope = ee.Terrain.slope(ee.Image("USGS/SRTMGL1_003"))

flood = (after.subtract(before).lt(-3.5)          # relative drop > 3.5 dB
         .And(after.lt(-13))                       # dark enough to be water
         .And(occ.lt(80))                          # not permanent water
         .And(slope.lt(5))).rename("flood").toUint8()

url = flood.getDownloadURL({"region": aoi, "scale": 20, "crs": "EPSG:32643",
                            "format": "GEO_TIFF"})
print("downloading...")
r = requests.get(url, timeout=600); r.raise_for_status()
data = r.content
if data[:2] == b"PK":
    z = zipfile.ZipFile(io.BytesIO(data))
    data = z.read([n for n in z.namelist() if n.endswith(".tif")][0])
elif data[:4] not in (b"II*\x00", b"MM\x00*"):
    raise SystemExit("Unexpected response: " + data[:300].decode("utf8", "ignore"))
open("data/processed/rule_flood.tif", "wb").write(data)

with rasterio.open("data/processed/rule_flood.tif") as src:
    pred = src.read(1) > 0
    tr, crs, shp = src.transform, src.crs, src.shape

d = dist.to_crs(crs)
inside = rasterize([(g, 1) for g in d.geometry], out_shape=shp, transform=tr, dtype="uint8").astype(bool)
fl = gpd.read_file("data/processed/flood.gpkg").to_crs(crs)
truth = rasterize([(g, 1) for g in fl.geometry], out_shape=shp, transform=tr, dtype="uint8").astype(bool)

p, t = pred & inside, truth & inside
tp = (p & t).sum(); fp = (p & ~t).sum(); fn = (~p & t).sum()
res = {"iou": float(tp/(tp+fp+fn)), "precision": float(tp/(tp+fp)), "recall": float(tp/(tp+fn)),
       "pred_km2": float(p.sum()*0.0004), "truth_km2": float(t.sum()*0.0004)}
print(res)
json.dump(res, open("out/step6a.json", "w"), indent=1)

