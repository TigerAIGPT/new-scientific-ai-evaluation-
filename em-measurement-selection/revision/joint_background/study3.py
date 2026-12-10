"""Study 3, extended: credible intervals and survey design when the background is uncertain.

One driver for five experiments (first argument):
  rep    main experiment: 9 generator conditions x 8 policies x 4 seeds, one background-scale nuisance (9 values)
  two    two nuisance parameters (weathered-layer scale and host/basement scale, 9 x 9), compared with one and none
  range  resolution and range of the nuisance prior (5, 9, 17 values on 0.7-1.4) and generator errors outside it
  fine   refined target grid (36 depths x 12 resistivities)
  floor  task with an absolute noise floor and 36 configurations (the "version 2" task of the benchmark paper)
  floorfine  the same task on the refined target grid
Optional second argument: number of worker processes (default 2). Output: study3_<exp>.json in $OUT_DIR (default: next to this file).

An estimator is a subset of a list of background models; its posterior is uniform-prior over (subset x depth x
resistivity). FIXED is the single nominal model. Every policy is scored under every estimator on identical data.
Noise streams (1000 + i) and policy streams (5000 + i) are those of the benchmark.
"""
import sys, json, time, os
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
EM = os.environ.get("EM_REPO", os.path.join(HERE, "..", ".."))
sys.path.insert(0, EM)
from em_env import (ACTIONS, DEPTH_GRID, RES_GRID, AIR_RES, WEATHERED_RES, HOST_RES, BASEMENT_RES, WEATHERED_THICK, TARGET_THICK, forward)
from em_adaptive import generate_scenario_family

EXP = sys.argv[1] if len(sys.argv) > 1 else "rep"
NPROC = int(sys.argv[2]) if len(sys.argv) > 2 else 2
ETA, TSTEPS, N_MC, SEEDS = 0.03, 25, 24, [20261207, 20261208, 20261209, 20261210]

# ---------------------------------------------------------------- task definition per experiment
S9 = np.geomspace(0.7, 1.4, 9); S17 = np.geomspace(0.7, 1.4, 17)
ACT, DG, RG, S0 = list(ACTIONS), np.asarray(DEPTH_GRID, float), np.asarray(RES_GRID, float), 0.0
if EXP in ("fine", "floorfine"): DG, RG = np.arange(20.0, 90.5, 2.0), np.geomspace(1.0, 30.0, 12)
if EXP in ("floor", "floorfine"):
    ACT = [(o, f) for f in [100.0, 400.0, 1600.0, 6400.0, 25600.0, 102400.0] for o in [10.0, 20.0, 40.0, 80.0, 160.0, 320.0]]; S0 = 5e-9
if EXP == "two": BG = [(float(w), float(h)) for w in S9 for h in S9]
elif EXP == "range": BG = [(float(s), float(s)) for s in S17]
else: BG = [(float(s), float(s)) for s in S9]
NA, NB, nD, nR = len(ACT), len(BG), len(DG), len(RG)
offs = [a[0] for a in ACT]; frs = [a[1] for a in ACT]

def resp(d, r, w=1.0, h=1.0, b=None, wt=WEATHERED_THICK, tt=TARGET_THICK):
    b = h if b is None else b
    return forward([0.0, wt, d, d + tt], [AIR_RES, WEATHERED_RES * w, HOST_RES * h, r, BASEMENT_RES * b], offs, frs)

def near(pairs):                               # indices of BG entries nearest to the requested (w, h) pairs
    return [int(np.argmin([abs(np.log(w / a)) + abs(np.log(h / c)) for a, c in BG])) for w, h in pairs]
I0 = near([(1.0, 1.0)])
if EXP == "two":
    EST = {"fixed": I0, "joint1": near([(s, s) for s in S9]), "joint2": list(range(NB))}
elif EXP == "range":
    EST = {"fixed": I0, "joint5": list(range(0, 17, 4)), "joint9": list(range(0, 17, 2)), "joint17": list(range(17))}
else:
    EST = {"fixed": I0, "joint": list(range(NB))}

G_ALL = {"nominal": {}, "bg x0.8": dict(w=.8, h=.8), "bg x0.9": dict(w=.9, h=.9), "bg x1.1": dict(w=1.1, h=1.1), "bg x1.2": dict(w=1.2, h=1.2),
         "host only x0.8": dict(h=.8, b=1.0), "weathered only x1.25": dict(w=1.25), "weathered 15->12 m": dict(wt=12.0), "target 8->10 m": dict(tt=10.0)}
if EXP == "rep": GEN = G_ALL
elif EXP == "two":
    GEN = {k: G_ALL[k] for k in ("nominal", "bg x0.8", "bg x1.2", "weathered only x1.25", "weathered 15->12 m", "target 8->10 m")}
    GEN["host+basement x0.8"] = dict(h=.8); GEN["weathered x1.25, host x0.8"] = dict(w=1.25, h=.8); GEN["weathered x0.8, host x1.2"] = dict(w=.8, h=1.2)
elif EXP == "range":
    GEN = {"nominal": {}, "bg x0.6": dict(w=.6, h=.6), "bg x0.8": dict(w=.8, h=.8), "bg x1.2": dict(w=1.2, h=1.2), "bg x1.6": dict(w=1.6, h=1.6)}
else: GEN = {k: G_ALL[k] for k in ("nominal", "bg x0.8", "bg x1.2")}

def var(y): return (ETA * np.abs(y)) ** 2 + S0 ** 2
def draw(mu, rng):
    mu = np.asarray(mu); return mu + np.sqrt(var(mu) / 2) * (rng.standard_normal(mu.shape) + 1j * rng.standard_normal(mu.shape))
def post(chi):                                 # (..., nb, D, R) -> normalised over the last three axes
    w = np.exp(-0.5 * (chi - chi.min(axis=(-1, -2, -3), keepdims=True))); return w / w.sum(axis=(-1, -2, -3), keepdims=True)
def tgt_ent(chi):                              # entropy of the (depth, resistivity) marginal
    p = post(chi).sum(axis=-3); return -(p * np.log(np.maximum(p, 1e-300))).sum(axis=(-1, -2))
def iv(p, g):
    c = np.cumsum(p); return g[min(int(np.searchsorted(c, .05)), len(g) - 1)], g[min(int(np.searchsorted(c, .95)), len(g) - 1)]
def score(chi, d, r):
    p = post(chi); pt = p.sum(0); k = np.unravel_index(np.argmax(p), p.shape)
    lo, hi = iv(pt.sum(1), DG); rlo, rhi = iv(pt.sum(0), RG)
    return [float(abs(DG[k[1]] - d)), bool(lo <= d <= hi), float(hi - lo), bool(rlo <= r <= rhi), float(abs(float(pt.sum(1) @ DG) - d))]

def build_table():
    return np.array([[[resp(float(d), float(r), w, h) for r in RG] for d in DG] for (w, h) in BG])      # (NB, D, R, A)

def batch_design(T, idx, n_mc=200, seed=4242):
    """Non-adaptive greedy design: minimise the expected entropy of the target marginal under the estimator's prior."""
    rng = np.random.default_rng(seed); Tb = T[idx]; flat = Tb.reshape(-1, NA)
    th = rng.integers(flat.shape[0], size=n_mc); chi = np.zeros((n_mc,) + Tb.shape[:3]); seq = []
    def sim(a):
        y = draw(flat[th, a], rng); return np.abs(Tb[None, ..., a] - y[:, None, None, None]) ** 2 / var(y)[:, None, None, None]
    for _ in range(TSTEPS):
        best, a_best, c_best = np.inf, 0, None
        for a in range(NA):
            c = sim(a); e = float(tgt_ent(chi + c).mean())
            if e < best: best, a_best, c_best = e, a, c
        chi = chi + c_best; seq.append(a_best)
    return seq

def episode(T, sc, i, gen, pol, seqs):
    rn = np.random.default_rng(1000 + i); rp = np.random.default_rng(5000 + i)
    truth = resp(sc.target_top, sc.target_res, **gen); chi = np.zeros(T.shape[:3]); acts = []
    for t in range(TSTEPS):
        if pol == "random": a = int(rp.integers(NA))
        elif pol in seqs: a = seqs[pol][t % len(seqs[pol])]
        else:                                                                  # greedy information gain under estimator pol[3:]
            idx = EST[pol[3:]]; c0 = chi[idx]; Tb = T[idx]
            p = post(c0).ravel(); th = rp.choice(p.size, size=N_MC, p=p); mu = Tb.reshape(-1, NA)[th]
            y = mu + np.sqrt(var(mu) / 2) * (rp.standard_normal(mu.shape) + 1j * rp.standard_normal(mu.shape))
            best, a = np.inf, 0
            for k in range(NA):
                c = c0[None] + np.abs(Tb[None, ..., k] - y[:, k].reshape(-1, 1, 1, 1)) ** 2 / var(y[:, k]).reshape(-1, 1, 1, 1)
                e = float(tgt_ent(c).mean())
                if e < best: best, a = e, k
        y = truth[a] + np.sqrt(var(truth[a]) / 2) * (rn.standard_normal() + 1j * rn.standard_normal())
        chi += np.abs(T[..., a] - y) ** 2 / var(y); acts.append(a)
    return {e: score(chi[idx], sc.target_top, sc.target_res) for e, idx in EST.items()}, acts

def _init(): pass
def work(job):
    g, pol, s = job
    rng = np.random.default_rng(s); scs = [generate_scenario_family(rng, "test") for _ in range(120)]
    out = [episode(TBL, sc, i, GEN[g], pol, SEQS) for i, sc in enumerate(scs)]
    return g, pol, s, {e: [o[0][e] for o in out] for e in EST}, [o[1] for o in out]

if __name__ == "__main__":
    import multiprocessing as mp
    t0 = time.time(); TBL = build_table(); print(f"table {TBL.shape} built in {time.time() - t0:.0f}s", flush=True)
    ia = {k: ACT.index(v) for k, v in dict(a=(80.0, 6400.0), b=(80.0, 1600.0), c=(40.0, 6400.0), d=(80.0, 400.0)).items()}
    SEQS = {"static-1": [ia["a"]], "static-2": [ia["a"], ia["b"]], "static-4": [ia["a"], ia["b"], ia["c"], ia["d"]]}
    meta = dict(exp=EXP, actions=ACT, depth_grid=DG.tolist(), res_grid=RG.tolist(), bg=BG, est=EST, gen=GEN, eta=ETA, s0=S0, seeds=SEEDS, n_mc=N_MC,
                fields=["err_mode", "cov_depth", "width_depth", "cov_res", "err_mean"])
    if EXP in ("floor", "floorfine"):        # choose the single configuration on the train family, nominal generator, fixed estimator
        rng = np.random.default_rng(777); tr = [generate_scenario_family(rng, "train") for _ in range(120)]
        def single(a):
            return float(np.mean([episode(TBL, sc, i, {}, "s", {"s": [a]})[0]["fixed"][0] for i, sc in enumerate(tr)]))
        errs = [single(a) for a in range(NA)]
        SEQS = {"single-train": [int(np.argmin(errs))]}; meta["single_train_errors"] = errs
        print("single config chosen on train:", ACT[SEQS["single-train"][0]], f"({time.time() - t0:.0f}s)", flush=True)
    if EXP in ("rep", "floor", "floorfine", "two", "fine"):
        for e in EST:
            if e == "joint1" or (EXP == "fine" and e == "fixed"): continue
            SEQS[f"batch-{e}"] = batch_design(TBL, EST[e]); print(f"batch-{e}:", [f"{int(ACT[a][0])}/{int(ACT[a][1])}" for a in SEQS[f"batch-{e}"]], f"({time.time() - t0:.0f}s)", flush=True)
    if EXP == "rep": pols = ["random", "static-1", "static-2", "static-4", "batch-fixed", "batch-joint", "ig-fixed", "ig-joint"]
    elif EXP == "two": pols = ["static-1", "static-2", "static-4", "batch-fixed", "batch-joint2"]
    elif EXP == "range": pols = ["static-2", "static-4"]
    elif EXP == "fine": pols = ["static-1", "static-2", "static-4", "batch-joint", "ig-joint"]
    elif EXP == "floorfine": pols = ["random", "single-train", "batch-fixed", "batch-joint", "ig-joint"]
    else: pols = ["random", "single-train", "batch-fixed", "batch-joint", "ig-fixed", "ig-joint"]
    meta["seqs"] = SEQS; meta["policies"] = pols
    jobs = [(g, p, s) for g in GEN for p in pols for s in SEEDS]; res = {}; out = os.path.join(os.environ.get("OUT_DIR", HERE), f"study3_{EXP}.json")
    with mp.Pool(NPROC) as pool:
        for n, (g, pol, s, sc, acts) in enumerate(pool.imap_unordered(work, jobs), 1):
            r = res.setdefault(f"{g}|{pol}", {"scores": {}, "actions": {}}); r["scores"][str(s)] = sc
            if s == SEEDS[0]: r["actions"][str(s)] = acts
            if n % 8 == 0 or n == len(jobs):
                json.dump(dict(meta=meta, res=res), open(out, "w")); print(f"{n}/{len(jobs)} jobs  {time.time() - t0:.0f}s", flush=True)
    for key in sorted(res, key=lambda k: (list(GEN).index(k.split('|')[0]), pols.index(k.split('|')[1]))):
        r = res[key]["scores"]; line = f"{key:42s}"
        for e in EST:
            a = np.array([x for s in r for x in r[s][e]], float); line += f" | {e} err {a[:, 0].mean():5.2f} cov {a[:, 1].mean():.2f} w {a[:, 2].mean():4.1f}"
        print(line)
