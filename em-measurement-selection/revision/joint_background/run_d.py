"""Study 3: credible intervals and design when the background is uncertain.
Estimators: FIXED (background assumed nominal) vs JOINT (one background-scale nuisance, marginalised).
Policies: random; static 1/2/4 configurations; greedy information gain on the target marginal under each estimator.
Generators: uniform background scaling (inside the nuisance family) and four errors outside it."""
import sys, json, time
import numpy as np
sys.path.insert(0, __import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "..", ".."))
from em_env import (ACTIONS, DEPTH_GRID, RES_GRID, AIR_RES, WEATHERED_RES, HOST_RES, BASEMENT_RES, WEATHERED_THICK, TARGET_THICK, forward)
from em_adaptive import generate_scenario_family
FINE = len(sys.argv) > 1 and sys.argv[1] == "fine"
DG = np.arange(20.0, 90.5, 2.0) if FINE else DEPTH_GRID; RG = np.geomspace(1.0, 30.0, 12) if FINE else RES_GRID
SG = np.geomspace(0.7, 1.4, 9); ETA = 0.03; NA = 16
offs = [a[0] for a in ACTIONS]; frs = [a[1] for a in ACTIONS]
def resp(d, r, w=1.0, h=1.0, b=1.0, wt=WEATHERED_THICK, tt=TARGET_THICK):
    return forward([0.0, wt, d, d + tt], [AIR_RES, WEATHERED_RES * w, HOST_RES * h, r, BASEMENT_RES * b], offs, frs)
T = np.array([[[resp(float(d), float(r), s, s, s) for r in RG] for d in DG] for s in SG])          # (S, D, R, A)
i0 = int(np.argmin(np.abs(SG - 1.0))); nD, nR = len(DG), len(RG)
A = {k: ACTIONS.index(v) for k, v in dict(a=(80.0, 6400.0), b=(80.0, 1600.0), c=(40.0, 6400.0), d=(80.0, 400.0)).items()}
SEQ = {"static-1": [A["a"]], "static-2": [A["a"], A["b"]], "static-4": [A["a"], A["b"], A["c"], A["d"]]}
GEN = {"nominal": {}, "bg x0.8": dict(w=.8, h=.8, b=.8), "bg x0.9": dict(w=.9, h=.9, b=.9), "bg x1.1": dict(w=1.1, h=1.1, b=1.1), "bg x1.2": dict(w=1.2, h=1.2, b=1.2),
       "host only x0.8": dict(h=.8), "weathered only x1.25": dict(w=1.25), "weathered 15->12 m": dict(wt=12.0), "target 8->10 m": dict(tt=10.0)}
def P(chi): w = np.exp(-0.5 * (chi - chi.min())); return w / w.sum()
def tgt_ent(chi):                       # entropy of the (depth, res) marginal; works for (D,R) and (S,D,R), batched on leading axes
    w = np.exp(-0.5 * (chi - chi.min(axis=tuple(range(chi.ndim - (3 if JOINT_SHAPE else 2), chi.ndim)), keepdims=True)))
    if JOINT_SHAPE: w = w.sum(axis=-3)
    p = w / w.sum(axis=(-1, -2), keepdims=True); return -(p * np.log(np.maximum(p, 1e-300))).sum(axis=(-1, -2))
def iv(p, g): c = np.cumsum(p); return g[min(int(np.searchsorted(c, .05)), len(g) - 1)], g[min(int(np.searchsorted(c, .95)), len(g) - 1)]
def score(chi, d, r):
    p = P(chi); joint = p.ndim == 3; pt = p.sum(0) if joint else p; k = np.unravel_index(np.argmax(p), p.shape)
    lo, hi = iv(pt.sum(1), DG); rlo, rhi = iv(pt.sum(0), RG)
    return dict(err=float(abs(DG[k[-2]] - d)), cov=bool(lo <= d <= hi), w=float(hi - lo), rcov=bool(rlo <= r <= rhi))
def episode(sc, i, gen, pol):
    global JOINT_SHAPE
    rn = np.random.default_rng(1000 + i); rp = np.random.default_rng(5000 + i)
    truth = resp(sc.target_top, sc.target_res, **gen); chi = np.zeros(T.shape[:3]); acts = []
    for t in range(25):
        if pol == "random": a = int(rp.integers(NA))
        elif pol in SEQ: a = SEQ[pol][t % len(SEQ[pol])]
        else:
            JOINT_SHAPE = pol == "ig-joint"; c0 = chi if JOINT_SHAPE else chi[i0]; Tb = T if JOINT_SHAPE else T[i0]
            p = P(c0).ravel(); th = rp.choice(p.size, size=24, p=p); mu = Tb.reshape(-1, NA)[th]                       # (24, A)
            y = mu + ETA * np.abs(mu) / np.sqrt(2) * (rp.standard_normal(mu.shape) + 1j * rp.standard_normal(mu.shape))
            best, a = np.inf, 0
            for k in range(NA):
                c = c0[None] + np.abs(Tb[None, ..., k] - y[:, k].reshape((-1,) + (1,) * c0.ndim)) ** 2 / (ETA * np.abs(y[:, k]).reshape((-1,) + (1,) * c0.ndim)) ** 2
                e = float(tgt_ent(c).mean())
                if e < best: best, a = e, k
        y = truth[a] + ETA * abs(truth[a]) / np.sqrt(2) * (rn.standard_normal() + 1j * rn.standard_normal())
        chi += np.abs(T[..., a] - y) ** 2 / (ETA * abs(y)) ** 2; acts.append(a)
    return score(chi[i0], sc.target_top, sc.target_res), score(chi, sc.target_top, sc.target_res), acts
JOINT_SHAPE = False
if __name__ == "__main__":
    seeds = [20261207] if FINE else [20261207, 20261208, 20261209, 20261210]; pols = ["random", "static-1", "static-2", "static-4", "ig-fixed", "ig-joint"]
    if FINE: pols = ["static-1", "static-2", "ig-joint"]
    res = {}; t0 = time.time(); out = f"run_d{'_fine' if FINE else ''}.json"
    for g, kw in GEN.items():
        if FINE and g not in ("nominal", "bg x0.8", "bg x1.2"): continue
        for pol in pols:
            ss = seeds if g in ("nominal", "bg x0.8", "bg x1.2") else seeds[:1]
            recs = []
            for s in ss:
                rng = np.random.default_rng(s); scs = [generate_scenario_family(rng, "test") for _ in range(120)]
                recs.append([episode(sc, i, kw, pol) for i, sc in enumerate(scs)])
            res[f"{g}|{pol}"] = dict(fixed=[[e[0] for e in r] for r in recs], joint=[[e[1] for e in r] for r in recs], actions=[[e[2] for e in r] for r in recs][:1])
            m = lambda e, k: np.mean([x[k] for r in res[f"{g}|{pol}"][e] for x in r])
            print(f"{g:22s} {pol:9s} FIXED err {m('fixed','err'):5.2f} cov {m('fixed','cov'):.2f} rcov {m('fixed','rcov'):.2f} w {m('fixed','w'):4.1f} | JOINT err {m('joint','err'):5.2f} cov {m('joint','cov'):.2f} rcov {m('joint','rcov'):.2f} w {m('joint','w'):4.1f}  ({time.time()-t0:.0f}s)", flush=True)
            json.dump(res, open(out, "w"))
