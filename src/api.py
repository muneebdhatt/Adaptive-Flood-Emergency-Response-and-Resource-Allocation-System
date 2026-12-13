import json, os
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

app = FastAPI(title="Flood planner")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["GET"])
DATA = json.load(open("out/precomputed.json"))
STEP2 = json.load(open("out/step2.json")) if os.path.exists("out/step2.json") else None

@app.get("/")
def home():
    return FileResponse("web/index.html")

@app.get("/api/meta")
def meta():
    d = {k: v for k, v in DATA.items() if k != "states"}
    d["closures"] = STEP2
    return d

@app.get("/api/state")
def state(rule: str = "middle", policy: str = "GS", slack: float = 1.15):
    pol = "A" if rule == "strict" else policy
    key = f"{rule}|{pol}|{float(slack)}"
    if key not in DATA["states"]:
        raise HTTPException(404, f"no precomputed result for {key}")
    return DATA["states"][key]

@app.get("/timeline.json")
def timeline():
    # made by 08b_timeline.py; the page falls back to the one-flood replay when this file is missing
    if not os.path.exists("out/timeline.json"):
        raise HTTPException(404, "run src/08a_timeline_masks.py and src/08b_timeline.py first")
    return FileResponse("out/timeline.json", media_type="application/json")
