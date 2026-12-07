import ee
PROJECT = "molten-box-472605-s0"
ee.Initialize(project=PROJECT)
print("connected")

aoi = ee.Geometry.Rectangle([74.58, 31.92, 75.39, 32.50])
s1 = (ee.ImageCollection("COPERNICUS/S1_GRD").filterBounds(aoi)
      .filter(ee.Filter.eq("instrumentMode", "IW"))
      .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV")))
for name, a, b in [("before (dry)", "2025-06-01", "2025-06-25"), ("flood", "2025-08-26", "2025-08-30")]:
    c = s1.filterDate(a, b)
    print(name, "| images:", c.size().getInfo(), "| passes:", c.aggregate_array("orbitProperties_pass").getInfo())
