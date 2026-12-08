import os, geopandas as gpd, osmnx as ox, pandas as pd
base = r"data/raw/flood/FL20250818PAK_SHP/FL20250818PAK_SHP"
print([f for f in os.listdir(base) if f.endswith(".shp")])

fl = gpd.read_file(base + "/S1_20250827_20250828_FloodExtent_Punjab.shp").to_crs(6933)
names = ["Narowal","Sialkot","Gujranwala","Sheikhupura","Lahore","Kasur","Okara","Pakpattan",
         "Sahiwal","Bahawalnagar","Multan","Jhang","Khanewal","Vehari","Mandi Bahauddin",
         "Hafizabad","Gujrat","Faisalabad","Toba Tek Singh","Lodhran","Muzaffargarh","Bahawalpur"]
rows = []
for n in names:
    try:
        d = ox.geocode_to_gdf(f"{n} District, Punjab, Pakistan").to_crs(6933)
        area = d.geometry.area.sum() / 1e6
        f = gpd.clip(fl, d).geometry.area.sum() / 1e6
        rows.append((n, round(area), round(f, 1), round(100 * f / area, 1)))
    except Exception as e:
        rows.append((n, None, None, str(e)[:40]))
df = pd.DataFrame(rows, columns=["district", "km2", "flood_km2", "pct"])
print(df.sort_values("flood_km2", ascending=False).to_string(index=False))
df.to_csv("out/step6b_districts.csv", index=False)
