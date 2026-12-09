"""Feasibility run for a third study: does estimating the background jointly repair the
credible-interval failure under background-model error?  Same environment, scenarios and
noise streams as the benchmark (test family, seed 20261207, 3% noise, budget 25)."""
import sys, json, time
import numpy as np
sys.path.insert(0, __import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "..", ".."))
from em_env import (ACTIONS, DEPTH_GRID, RES_GRID, AIR_RES, WEATHERED_RES, HOST_RES, BASEMENT_RES, WEATHERED_THICK, TARGET_THICK, forward)
from em_adaptive import generate_scenario_family
S_GRID = np.geomspace(0.7, 1.4, 9)                       # background scale (nuisance), prior uniform in log
offs = [a[0] for a in ACTIONS]; frs = [a[1] for a in ACTIONS]
def resp(d, r, s=1.0, thick=TARGET_THICK):
    return forward([0.0, WEATHERED_THICK, d, d + thick], [AIR_RES, WEATHERED_RES * s, HOST_RES * s, r, BASEMENT_RES * s], offs, frs)
t0 = time.time()
T = np.array([[[resp(float(d), float(r), float(s)) for r in RES_GRID] for d in DEPTH_GRID] for s in S_GRID])   # (S, D, R, A)
print("table", T.shape, round(time.time() - t0, 1), "s", flush=True)
i0 = int(np.argmin(np.abs(S_GRID - 1.0)))
A15, A11, A14, A7 = ACTIONS.index((80.0, 6400.0)), ACTIONS.index((80.0, 1600.0)), ACTIONS.index((40.0, 6400.0)), ACTIONS.index((80.0, 400.0))
POL = {"random": None, "static-1": [A15], "static-2": [A15, A11], "static-4": [A15, A11, A14, A7], "all-16": list(range(16))}
def interval(p, grid, level=0.90):
    c = np.cumsum(p); a = (1 - level) / 2
    return grid[min(int(np.searchsorted(c, a)), len(grid) - 1)], grid[min(int(np.searchsorted(c, 1 - a)), len(grid) - 1)]
def summarize(chi2, truth_d, truth_r, truth_s=None):
    w = np.exp(-0.5 * (chi2 - chi2.min())); p = w / w.sum()
    pd = p.sum(axis=tuple(i for i in range(p.ndim) if i != p.ndim - 2)); pr = p.sum(axis=tuple(range(p.ndim - 1)))
    idx = np.unravel_index(np.argmax(p), p.shape)
    lo, hi = interval(pd, DEPTH_GRID); rlo, rhi = interval(pr, RES_GRID)
    out = dict(err=abs(DEPTH_GRID[idx[-2]] - truth_d), pm=abs(float(pd @ DEPTH_GRID) - truth_d), cov=bool(lo <= truth_d <= hi), w=float(hi - lo), rcov=bool(rlo <= truth_r <= rhi))
    if p.ndim == 3:
        ps = p.sum(axis=(1, 2)); slo, shi = interval(ps, S_GRID); out.update(s_hat=float(np.exp(ps @ np.log(S_GRID))), scov=bool(slo <= truth_s <= shi))
    return out
N = 120; rng_s = np.random.default_rng(20261207); scen = [generate_scenario_family(rng_s, "test") for _ in range(N)]
res = {}
for gname, gs in (("nominal", 1.0), ("bg x0.8", 0.8), ("bg x1.2", 1.2), ("bg x0.9", 0.9), ("bg x1.1", 1.1)):
    for pname, seq in POL.items():
        rec = {"fixed": [], "joint": []}
        for i, sc in enumerate(scen):
            rn = np.random.default_rng(1000 + i); rp = np.random.default_rng(5000 + i)
            truth = resp(sc.target_top, sc.target_res, gs)
            chi_f = np.zeros(T.shape[1:3]); chi_j = np.zeros(T.shape[:3])
            for t in range(25):
                a = int(rp.integers(16)) if seq is None else seq[t % len(seq)]
                y = truth[a] + 0.03 * abs(truth[a]) / np.sqrt(2) * (rn.standard_normal() + 1j * rn.standard_normal())
                sc2 = (0.03 * abs(y)) ** 2
                chi_j += np.abs(T[..., a] - y) ** 2 / sc2
            chi_f = chi_j[i0]
            rec["fixed"].append(summarize(chi_f, sc.target_top, sc.target_res)); rec["joint"].append(summarize(chi_j, sc.target_top, sc.target_res, gs))
        res[f"{gname}|{pname}"] = rec
        f = lambda e, k: float(np.mean([r[k] for r in rec[e]]))
        print(f"{gname:8s} {pname:9s} FIXED err {f('fixed','err'):5.1f} cov {f('fixed','cov'):.2f} rcov {f('fixed','rcov'):.2f} w {f('fixed','w'):4.1f} | JOINT err {f('joint','err'):5.1f} cov {f('joint','cov'):.2f} rcov {f('joint','rcov'):.2f} w {f('joint','w'):4.1f} s_cov {f('joint','scov'):.2f} s_hat {f('joint','s_hat'):.2f}", flush=True)
json.dump(res, open("joint_bg.json", "w"))
