import json, os, shutil
os.makedirs("site", exist_ok=True)
d = json.load(open("out/precomputed.json"))
d["closures"] = json.load(open("out/step2.json"))
json.dump(d, open("site/data.json", "w"), separators=(",", ":"))
shutil.copy("web/index.html", "site/index.html")
if os.path.exists("out/timeline.json"):
    shutil.copy("out/timeline.json", "site/timeline.json")
    print("timeline.json copied:", round(os.path.getsize("site/timeline.json") / 1e6, 2), "MB")
elif os.path.exists("site/timeline.json"):
    os.remove("site/timeline.json")
    print("no out/timeline.json: removed the old site/timeline.json")
print("site/ ready:", round(os.path.getsize("site/data.json") / 1e6, 2), "MB data")
