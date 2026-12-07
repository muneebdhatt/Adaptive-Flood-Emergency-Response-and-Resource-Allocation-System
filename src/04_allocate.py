import pickle, numpy as np, geopandas as gpd
from alloc import solve, check

D = pickle.load(open("data/processed/tau.pkl", "rb"))
T = D["T"]
pop = gpd.read_file("data/processed/zones.gpkg")["pop"].to_numpy()
d = np.ceil(0.05 * pop).astype(float)            # ASSUMED: 5% of people need shelter
S = len(D["sn"])
alpha = 2 * max(max(t.values()) for t in T.values())
print("total demand:", int(d.sum()), "| shelters:", S, "| alpha:", round(alpha, 1))

plans, caps = {}, {}
for slack in (1.15, 1.0):
    for seed in (0, 1, 2):
        w = np.random.default_rng(seed).uniform(0.5, 1.5, S)     # SIMULATED capacities
        cap = np.floor(w / w.sum() * slack * d.sum())
        caps[(slack, seed)] = cap
        for view in ("strict", "middle"):
            plan, u, obj = solve(T[view], d, cap, alpha)
            check(plan, u, d, cap)
            reach = {z for (z, s) in T[view]}
            cut = sum(d[z] for z in range(len(d)) if z not in reach)
            plans[(slack, seed, view)] = plan
            print(f"slack {slack} seed {seed} {view:6s}: unserved {int(u.sum()):6d} (cut off {int(cut):6d}) | cost {obj:,.0f}")
pickle.dump({"plans": plans, "caps": caps, "d": d, "alpha": alpha}, open("data/processed/alloc.pkl", "wb"))
print("all plans pass the checks")
