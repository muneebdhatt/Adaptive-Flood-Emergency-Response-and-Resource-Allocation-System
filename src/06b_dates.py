import ee, re
PROJECT = re.search(r'PROJECT = "(.*?)"', open("src/06a_rule.py").read()).group(1)
ee.Initialize(project=PROJECT)
boxes = {"Hafizabad": [73.2, 31.8, 73.9, 32.3], "Narowal": [74.58, 31.92, 75.39, 32.50],
         "Mandi Bahauddin": [73.1, 32.3, 73.9, 32.9], "Okara": [73.0, 30.4, 74.3, 31.2]}
s1 = (ee.ImageCollection("COPERNICUS/S1_GRD").filter(ee.Filter.eq("instrumentMode", "IW"))
      .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV")))
for n, b in boxes.items():
    c = s1.filterBounds(ee.Geometry.Rectangle(b)).filterDate("2025-08-24", "2025-09-01")
    info = c.reduceColumns(ee.Reducer.toList(2), ["system:time_start", "orbitProperties_pass"]).get("list").getInfo()
    print(n, sorted((ee.Date(t).format("YYYY-MM-dd HH:mm").getInfo(), p) for t, p in info))
