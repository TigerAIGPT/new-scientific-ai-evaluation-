#!/usr/bin/env python
"""Partition-replicate experiment for the spatial-leakage study.

Why: in run_experiment.py the block-to-fold assignment is deterministic, so the
three seeds share one spatial partition and their spread reflects only forest
and negative-subsample randomness. This script resamples the PARTITION itself:

  * random CV          : R different stratified 5-fold partitions
  * block CV (L km)    : R partitions, each with a random grid-origin shift in
                         [0, L) x [0, L) and a randomly ordered (still balanced)
                         block-to-fold assignment
  * buffered blocks    : the same R block-25 partitions with a 10 km exclusion

For every replicate it stores the pooled out-of-fold PR-AUC / ROC-AUC (one score
per cell, all cells scored exactly once) as well as per-fold values, then reports
mean, SD and percentile interval ACROSS PARTITIONS, and the paired per-replicate
random/spatial ratio.

Usage:  python run_partition_replicates.py --data data/samples.npz --reps 20
        python run_partition_replicates.py --synthetic        (pipeline self-test)
Model, features, training budget and imputation are identical to run_experiment.py.
"""
import argparse, json, time
import numpy as np
from scipy.spatial import cKDTree
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

NEG_TRAIN, N_TREES, MIN_LEAF, BUFFER_KM = 60_000, 300, 2, 10.0


def to_km(lon, lat):
    lat0 = np.deg2rad(np.mean(lat)); k = np.pi * 6371.0088 / 180.0
    return lon * k * np.cos(lat0), lat * k


def block_folds(x, y_km, y, L, rng, n_splits=5):
    """Balanced block-to-fold assignment with a random origin shift and random
    tie order (blocks with equal positive counts are visited in random order)."""
    ox, oy = rng.uniform(0, L, size=2)
    key = np.floor((x + ox) / L).astype(np.int64) * 100000 + np.floor((y_km + oy) / L).astype(np.int64)
    uk, inv = np.unique(key, return_inverse=True)
    bpos = np.bincount(inv, weights=y, minlength=len(uk)); bcell = np.bincount(inv, minlength=len(uk)).astype(float)
    order = np.lexsort((rng.random(len(uk)), -bpos))
    fob = np.zeros(len(uk), dtype=np.int64); fpos = np.zeros(n_splits); fcell = np.zeros(n_splits)
    tpos, tcell = max(bpos.sum() / n_splits, 1.0), bcell.sum() / n_splits
    for b in order:
        f = int(np.argmin((fpos + bpos[b]) / tpos + (fcell + bcell[b]) / tcell))
        fob[b] = f; fpos[f] += bpos[b]; fcell[f] += bcell[b]
    return fob[inv]


def oof_scores(X, y, fid, x, y_km, seed, aster_idx, buffer_km=0.0, n_trees=N_TREES, neg_train=NEG_TRAIN):
    p = np.full(len(y), np.nan); folds = []
    for f in range(5):
        te = np.where(fid == f)[0]; cand = np.where(fid != f)[0]
        if buffer_km > 0:
            d, _ = cKDTree(np.column_stack([x[te], y_km[te]])).query(np.column_stack([x[cand], y_km[cand]]), k=1)
            cand = cand[d > buffer_km]
        rng = np.random.default_rng(seed + 100 * f)
        pos, neg = cand[y[cand] == 1], cand[y[cand] == 0]
        if len(neg) > neg_train: neg = rng.choice(neg, size=neg_train, replace=False)
        tr = np.concatenate([pos, neg]); rng.shuffle(tr)
        Xtr, Xte = X[tr].astype(float).copy(), X[te].astype(float).copy()
        for j in aster_idx:
            med = np.nanmedian(Xtr[:, j]); Xtr[np.isnan(Xtr[:, j]), j] = med; Xte[np.isnan(Xte[:, j]), j] = med
        clf = RandomForestClassifier(n_estimators=n_trees, min_samples_leaf=MIN_LEAF, n_jobs=-1, random_state=seed)
        clf.fit(Xtr, y[tr]); p[te] = clf.predict_proba(Xte)[:, 1]
        folds.append(dict(n_train_pos=int(len(pos)), n_test_pos=int(y[te].sum()),
                          pr_auc=float(average_precision_score(y[te], p[te])) if y[te].sum() else None,
                          roc_auc=float(roc_auc_score(y[te], p[te])) if 0 < y[te].sum() < len(te) else None))
    ok = [f for f in folds if f["pr_auc"] is not None]
    return dict(pooled_pr_auc=float(average_precision_score(y, p)), pooled_roc_auc=float(roc_auc_score(y, p)),
                foldmean_pr_auc=float(np.mean([f["pr_auc"] for f in ok])),
                foldmean_roc_auc=float(np.mean([f["roc_auc"] for f in ok])), folds=folds)


def synthetic(n_side=220, seed=0):
    """Smooth features + district-clustered positives on a 1 km grid (self-test only)."""
    from scipy.ndimage import gaussian_filter
    rng = np.random.default_rng(seed)
    F = np.stack([gaussian_filter(rng.standard_normal((n_side, n_side)), s) for s in (4, 8, 8, 15, 15, 25)], -1)
    F = (F - F.mean((0, 1))) / F.std((0, 1))
    logit = 2.2 * F[..., 3] + 1.5 * F[..., 5] + 0.8 * F[..., 0]
    prob = np.exp(logit) / np.exp(logit).sum() * 120
    y = (rng.random((n_side, n_side)) < prob).astype(np.int8)
    yy, xx = np.mgrid[0:n_side, 0:n_side]
    return F.reshape(-1, F.shape[-1]).astype(np.float32), y.ravel(), xx.ravel().astype(float), yy.ravel().astype(float)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/samples.npz"); ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--seed", type=int, default=20261207); ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--out", default="results_partition_replicates.json")
    a = ap.parse_args()
    kw = {}
    if a.synthetic:
        X, y, x, yk = synthetic(); aster = []; kw = dict(n_trees=60, neg_train=8000)
    else:
        d = np.load(a.data); X, y = d["X"], d["y"]; x, yk = to_km(d["lon"], d["lat"]); aster = [17, 18, 19, 20]
    print(f"{len(y)} cells, {int(y.sum())} positives, {a.reps} partition replicates", flush=True)
    names = ["random", "block10", "block25", "block50", "buffered25_10"]
    res = {n: [] for n in names}; t0 = time.time()
    for r in range(a.reps):
        seed = a.seed + r; rng = np.random.default_rng(seed)
        fid = np.zeros(len(y), dtype=np.int64)
        for f, (_, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y)): fid[te] = f
        res["random"].append(oof_scores(X, y, fid, x, yk, seed, aster, **kw))
        for L in (10, 25, 50):
            fb = block_folds(x, yk, y, float(L), rng)
            res[f"block{L}"].append(oof_scores(X, y, fb, x, yk, seed, aster, **kw))
            if L == 25:
                res["buffered25_10"].append(oof_scores(X, y, fb, x, yk, seed, aster, buffer_km=BUFFER_KM, **kw))
        print(f"rep {r + 1}/{a.reps}  " + "  ".join(f"{n} {res[n][-1]['pooled_pr_auc']:.4f}" for n in names)
              + f"  ({time.time() - t0:.0f}s)", flush=True)
        json.dump(res, open(a.out, "w"))
    summ = {}
    print("\nprotocol         pooled PR-AUC mean ± sd [2.5%, 97.5%]   ROC-AUC mean ± sd   random/spatial PR-AUC ratio (paired by replicate)")
    R = np.array([q["pooled_pr_auc"] for q in res["random"]])
    for n in names:
        v = np.array([q["pooled_pr_auc"] for q in res[n]]); u = np.array([q["pooled_roc_auc"] for q in res[n]])
        ratio = R / v
        summ[n] = dict(pr_mean=float(v.mean()), pr_sd=float(v.std(ddof=1)) if len(v) > 1 else None,
                       pr_lo=float(np.percentile(v, 2.5)), pr_hi=float(np.percentile(v, 97.5)),
                       roc_mean=float(u.mean()), roc_sd=float(u.std(ddof=1)) if len(u) > 1 else None,
                       ratio_mean=float(ratio.mean()), ratio_lo=float(np.percentile(ratio, 2.5)),
                       ratio_hi=float(np.percentile(ratio, 97.5)), frac_reps_random_higher=float((ratio > 1).mean()))
        s = summ[n]
        print(f"{n:15s}  {s['pr_mean']:.4f} ± {s['pr_sd'] or 0:.4f} [{s['pr_lo']:.4f}, {s['pr_hi']:.4f}]   "
              f"{s['roc_mean']:.4f} ± {s['roc_sd'] or 0:.4f}   {s['ratio_mean']:.2f} [{s['ratio_lo']:.2f}, {s['ratio_hi']:.2f}]")
    json.dump(dict(replicates=res, summary=summ, synthetic=a.synthetic, reps=a.reps, seed=a.seed), open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
