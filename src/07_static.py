import json, os, shutil
os.makedirs("site", exist_ok=True)
d = json.load(open("out/precomputed.json"))
d["closures"] = json.load(open("out/step2.json"))
json.dump(d, open("site/data.json", "w"), separators=(",", ":"))
shutil.copy("web/index.html", "site/index.html")
print("site/ ready:", round(os.path.getsize("site/data.json") / 1e6, 2), "MB data")
