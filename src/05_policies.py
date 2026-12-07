import pickle, numpy as np, csv
from alloc import solve, check

D = pickle.load(open("data/processed/tau.pkl", "rb")); T = D["T"]
A = pickle.load(open("data/processed/alloc.pkl", "rb"))
d, alpha, plans, caps = A["d"], A["alpha"], A["plans"], A["caps"]
LAM = 2.0                      # PROPOSED stickiness penalty, minutes per person
tau = T["middle"]              # the updated view
S, Z = len(D["sn"]), len(d)

def sent_of(plan):
    s = np.zeros(Z)
    for (z, sh), v in plan.items(): s[z] += v
    return s
def load_of(plan):
    l = np.zeros(S)
    for (z, sh), v in plan.items(): l[sh] += v
    return l
def moved(old, new):
    return sum(max(0.0, v - new.get(p, 0.0)) for p, v in old.items())
def cost(plan):
    return sum(tau[p] * v for p, v in plan.items()) + alpha * (d.sum() - sum(plan.values()))

rows = []
for (slack, seed), cap in caps.items():
    pa = plans[(slack, seed, "strict")]                  # plan made on the old (strict) view
    keep = {p: v for p, v in pa.items() if p in tau}
    broken = {p: v for p, v in pa.items() if p not in tau}
    forced, base = sum(broken.values()), sum(pa.values())
    out = {"C1": keep}
    d_b = np.zeros(Z)
    for (z, s), v in broken.items(): d_b[z] += v
    sub = {p: t for p, t in tau.items() if d_b[p[0]] > 0}
    fix, _, _ = solve(sub, d_b, cap - load_of(keep), alpha)
    merged = dict(keep)
    for p, v in fix.items(): merged[p] = merged.get(p, 0.0) + v
    out["C1R"] = merged
    out["G"], _, _ = solve(tau, d, cap, alpha)
    extra = {p: LAM for p in tau if p not in pa}
    out["GS"], _, _ = solve(tau, d, cap, alpha, extra)
    cG = cost(out["G"])
    for name, pl in out.items():
        u = d - sent_of(pl)
        check(pl, u, d, cap)
        m = moved(pa, pl)
        rows.append(dict(slack=slack, seed=seed, policy=name,
                         moved_pct=100 * m / base, forced_pct=100 * forced / base,
                         avoidable_pct=100 * (m - forced) / base, unserved=int(u.sum()),
                         cost_vs_G_pct=100 * (cost(pl) - cG) / cG))

with open("out/policies.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

print("all policy plans pass the checks\n")
for slack in (1.15, 1.0):
    print("slack", slack)
    for pol in ("C1", "C1R", "G", "GS"):
        r = [x for x in rows if x["slack"] == slack and x["policy"] == pol]
        av = [x["avoidable_pct"] for x in r]
        print(f"  {pol:3s} moved {np.mean([x['moved_pct'] for x in r]):5.1f}% | forced {np.mean([x['forced_pct'] for x in r]):4.1f}% | "
              f"avoidable {min(av):4.1f}-{max(av):4.1f}% | unserved {np.mean([x['unserved'] for x in r]):7.0f} | cost vs G {np.mean([x['cost_vs_G_pct'] for x in r]):+6.2f}%")
