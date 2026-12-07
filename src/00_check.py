import geopandas as gpd, rasterio, osmnx, networkx, scipy
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from shapely.geometry import box

print("geopandas", gpd.__version__, "| rasterio", rasterio.__version__,
      "| osmnx", osmnx.__version__, "| scipy", scipy.__version__)
g = gpd.GeoDataFrame(geometry=[box(74.7, 32.0, 75.0, 32.2)], crs="EPSG:4326")
g.plot()
plt.savefig("out/check.png")
print("ok")
