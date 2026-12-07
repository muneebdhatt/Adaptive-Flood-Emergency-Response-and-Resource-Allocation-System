import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

def solve(tau, d, cap, alpha, extra=None):
    pairs = list(tau); P = len(pairs); Z = len(d); S = len(cap)
    cost = [tau[p] + (extra.get(p, 0.0) if extra else 0.0) for p in pairs]
    c = np.r_[cost, np.full(Z, alpha)]
    zi = [z for z, s in pairs]; si = [s for z, s in pairs]
    A_eq = coo_matrix((np.ones(P + Z), (zi + list(range(Z)), list(range(P)) + [P + z for z in range(Z)])), shape=(Z, P + Z))
    A_ub = coo_matrix((np.ones(P), (si, list(range(P)))), shape=(S, P + Z))
    r = linprog(c, A_ub=A_ub, b_ub=cap, A_eq=A_eq, b_eq=d, bounds=(0, None), method="highs-ds")
    assert r.status == 0, r.message
    x, u = r.x[:P], r.x[P:]
    plan = {p: float(v) for p, v in zip(pairs, x) if v > 1e-6}
    return plan, u, float(r.fun)

def check(plan, u, d, cap):
    load = np.zeros(len(cap))
    for (z, s), v in plan.items(): load[s] += v
    assert (load <= cap + 1e-6).all(), "capacity violated"
    sent = np.zeros(len(d))
    for (z, s), v in plan.items(): sent[z] += v
    assert np.allclose(sent + u, d, atol=1e-6), "zone balance broken"
    assert all(abs(v - round(v)) < 1e-6 for v in plan.values()), "fractional people"
    return True
