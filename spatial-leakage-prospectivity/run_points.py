#!/usr/bin/env python
"""Experiment 2 (real data, public GitHub tables of the source study).

Data: EarthByte/MPM_Lachlan_Porphyry, Datasets/Outputs_Cu_NSW/
  training_data_deposit.csv (+_coords)  277 porphyry occurrences with the source study's feature vector
  target_data.csv                       7,699 cells of the 0.1-degree NSW prediction grid, same features
Task: occurrences (positive) against grid cells (background), random forest with fixed hyperparameters.
Partitions: stratified random 5-fold; spatial blocks of 25 / 50 / 100 km; 50 km blocks with a 25 km buffer.
Each protocol is repeated REPS times with a new random partition (random CV: new shuffle; blocks: random grid
origin and random tie order in the balanced block-to-fold assignment). Scores are pooled out-of-fold.
Usage: python run_points.py DATA_DIR OUT_JSON REPS [START]
"""
import sys, json, time
import numpy as np, pandas as pd
from scipy.spatial import cKDTree
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

D, OUT, REPS = sys.argv[1], sys.argv[2], int(sys.argv[3]); START = int(sys.argv[4]) if len(sys.argv) > 4 else 0
SEED0, N_TREES, MIN_LEAF = 20261207, 100, 2
dep = pd.read_csv(f"{D}/training_data_deposit.csv"); dc = pd.read_csv(f"{D}/training_data_deposit_coords.csv")
tg = pd.read_csv(f"{D}/target_data.csv")
feat = [c for c in dep.columns if c not in ("label", "sample_weight") and c in tg.columns and pd.api.types.is_numeric_dtype(dep[c]) and pd.api.types.is_numeric_dtype(tg[c])]
X = np.vstack([dep[feat].to_numpy(float), tg[feat].to_numpy(float)])
y = np.r_[np.ones(len(dep), int), np.zeros(len(tg), int)]
lon = np.r_[dc["X"].to_numpy(), tg["X"].to_numpy()]; lat = np.r_[dc["Y"].to_numpy(), tg["Y"].to_numpy()]
k = np.pi * 6371.0088 / 180.0; xk = lon * k * np.cos(np.deg2rad(lat.mean())); yk = lat * k
med = np.nanmedian(X, axis=0); bad = ~np.isfinite(X); X[bad] = np.take(med, np.where(bad)[1])   # global median fill (features only)
print(f"{len(y)} samples, {int(y.sum())} positives, {len(feat)} numeric features", flush=True)

def block_folds(L, rng):
    ox, oy = rng.uniform(0, L, 2)
    key = np.floor((xk + ox) / L).astype(np.int64) * 100000 + np.floor((yk + oy) / L).astype(np.int64)
    uk, inv = np.unique(key, return_inverse=True)
    bp = np.bincount(inv, weights=y, minlength=len(uk)); bc = np.bincount(inv, minlength=len(uk)).astype(float)
    fob = np.zeros(len(uk), int); fp = np.zeros(5); fc = np.zeros(5)
    for b in np.lexsort((rng.random(len(uk)), -bp)):
        f = int(np.argmin((fp + bp[b]) / (bp.sum() / 5) + (fc + bc[b]) / (bc.sum() / 5))); fob[b] = f; fp[f] += bp[b]; fc[f] += bc[b]
    return fob[inv], len(uk)

def oof(fid, seed, buffer_km=0.0):
    p = np.full(len(y), np.nan); folds = []
    for f in range(5):
        te = np.where(fid == f)[0]; tr = np.where(fid != f)[0]
        if buffer_km > 0:
            d, _ = cKDTree(np.c_[xk[te], yk[te]]).query(np.c_[xk[tr], yk[tr]]); tr = tr[d > buffer_km]
        clf = RandomForestClassifier(n_estimators=N_TREES, min_samples_leaf=MIN_LEAF, n_jobs=-1, random_state=seed + f).fit(X[tr], y[tr])
        p[te] = clf.predict_proba(X[te])[:, 1]
        folds.append(dict(n_train_pos=int(y[tr].sum()), n_test_pos=int(y[te].sum()), n_test=int(len(te)),
                          pr_auc=float(average_precision_score(y[te], p[te])) if y[te].sum() else None))
    return dict(pooled_pr_auc=float(average_precision_score(y, p)), pooled_roc_auc=float(roc_auc_score(y, p)), folds=folds)

try: res = json.load(open(OUT))
except Exception: res = {"meta": dict(n=int(len(y)), n_pos=int(y.sum()), n_features=len(feat), prevalence=float(y.mean()), n_trees=N_TREES, min_leaf=MIN_LEAF, seed0=SEED0), "reps": {}}
t0 = time.time()
for r in range(START, START + REPS):
    if str(r) in res["reps"]: continue
    seed = SEED0 + r; rng = np.random.default_rng(seed); out = {}
    fid = np.zeros(len(y), int)
    for f, (_, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y)): fid[te] = f
    out["random"] = oof(fid, seed)
    for L in (25, 50, 100):
        fb, nb = block_folds(float(L), rng); out[f"block{L}"] = oof(fb, seed); out[f"block{L}"]["n_blocks"] = int(nb)
        if L == 50: out["buffered50_25"] = oof(fb, seed, buffer_km=25.0)
    res["reps"][str(r)] = out; json.dump(res, open(OUT, "w"))
    print(f"rep {r}: " + "  ".join(f"{n} {v['pooled_pr_auc']:.3f}/{v['pooled_roc_auc']:.3f}" for n, v in out.items()) + f"  ({time.time() - t0:.0f}s)", flush=True)
