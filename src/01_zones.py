import rasterio, numpy as np, geopandas as gpd, glob
from rasterio.mask import mask

tif = glob.glob("data/raw/*.tif")[0]
print("using", tif)
poly = gpd.read_file("data/processed/district.gpkg").geometry.iloc[0]
with rasterio.open(tif) as src:
    arr, tr = mask(src, [poly], crop=True, nodata=0)
a = np.nan_to_num(arr[0]); a[a < 0] = 0
k = 10
h, w = (a.shape[0] // k) * k, (a.shape[1] // k) * k
blocks = a[:h, :w].reshape(h // k, k, w // k, k).sum(axis=(1, 3))
ii, jj = np.nonzero(blocks > 0.5)
x = tr.c + (jj * k + k / 2) * tr.a
y = tr.f + (ii * k + k / 2) * tr.e
zones = gpd.GeoDataFrame({"pop": blocks[ii, jj]}, geometry=gpd.points_from_xy(x, y), crs="EPSG:4326")
zones.to_file("data/processed/zones.gpkg", driver="GPKG")
print("zones:", len(zones), "| total pop:", int(zones["pop"].sum()))
