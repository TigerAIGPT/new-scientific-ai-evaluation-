#!/usr/bin/env python
"""Experiment 3 (United States, public USGS data): Nevada stream-sediment geochemistry against MRDS producers.

Data (public domain, U.S. Geological Survey), Nevada extracts as redistributed with their download manifest in
github.com/ethannol/mineral-prospectivity (data/raw):
  nure_nv_sediment.csv   NURE-HSSR sediment database, records with state = NV
  mrds_nv.csv            Mineral Resources Data System, records with state = Nevada
Units: 5 km cells of a local equirectangular grid that contain at least one sediment sample.
Features: per-cell median of log10 concentration for every element reported in at least 40% of the Nevada records
  (non-positive values are treated as not reported; cells without a value get the global median). No laboratory,
  quadrangle or coordinate variable is used.
Labels: a cell is positive if it contains an MRDS site with development status Producer or Past Producer whose
  primary commodity field (commod1) lists a target commodity.
  gold      Gold
  critical  Tungsten, Antimony, Barium-Barite, Manganese or Fluorine-Fluorite
Model and partitions are those of Experiment 2 (random forest, 100 trees, min leaf 2; stratified random 5-fold;
blocks of 25/50/100 km with random origin; 50 km blocks with a 25 km buffer), repeated REPS times.
Usage: python run_nevada.py DATA_DIR OUT_JSON REPS
"""
import sys, json, time
import numpy as np, pandas as pd
from scipy.spatial import cKDTree
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

D, OUT, REPS = sys.argv[1], sys.argv[2], int(sys.argv[3])
SEED0, N_TREES, MIN_LEAF, CELL_KM, MIN_COV = 20261207, 100, 2, 5.0, 0.40
TARGETS = {"gold": ["Gold"], "critical": ["Tungsten", "Antimony", "Barium-Barite", "Manganese", "Fluorine-Fluorite"]}
n = pd.read_csv(f"{D}/nure_nv_sediment.csv", low_memory=False); m = pd.read_csv(f"{D}/mrds_nv.csv", low_memory=False)
n = n[np.isfinite(n.latitude) & np.isfinite(n.longitude)]
el = [c for c in n.columns if c.endswith("_ppm") or c.endswith("_pct")]
V = n[el].apply(pd.to_numeric, errors="coerce"); V = V.where(V > 0)
el = [c for c in el if V[c].notna().mean() >= MIN_COV]; V = np.log10(V[el])
k = np.pi * 6371.0088 / 180.0; lat0 = np.deg2rad(38.5)
def xy(lon, lat): return np.asarray(lon) * k * np.cos(lat0), np.asarray(lat) * k
sx, sy = xy(n.longitude, n.latitude)
def cell(x, y): return np.floor(x / CELL_KM).astype(np.int64) * 100000 + np.floor(y / CELL_KM).astype(np.int64)
V["cell"] = cell(sx, sy); V["x"] = sx; V["y"] = sy
G = V.groupby("cell").median(); nsamp = V.groupby("cell").size()
X = G[el].to_numpy(float).copy(); med = np.nanmedian(X, axis=0); bad = ~np.isfinite(X); X[bad] = np.take(med, np.where(bad)[1])
xk = (np.floor(G["x"].to_numpy() / CELL_KM) + 0.5) * CELL_KM; yk = (np.floor(G["y"].to_numpy() / CELL_KM) + 0.5) * CELL_KM
prod = m[m.dev_stat.isin(["Producer", "Past Producer"]) & np.isfinite(m.latitude) & np.isfinite(m.longitude)]
Y = {}
for t, names in TARGETS.items():
    toks = prod.commod1.fillna("").apply(lambda s: {a.strip() for a in s.split(",")})
    p = prod[toks.apply(lambda s: bool(s & set(names)))]; px, py = xy(p.longitude, p.latitude)
    Y[t] = np.isin(G.index.to_numpy(), np.unique(cell(px, py))).astype(int)
    print(t, "sites", len(p), "positive cells", int(Y[t].sum()), "of", len(G), flush=True)
print(len(el), "features:", " ".join(c.split("_")[0] for c in el), flush=True)

def block_folds(L, rng, y):
    ox, oy = rng.uniform(0, L, 2)
    key = np.floor((xk + ox) / L).astype(np.int64) * 100000 + np.floor((yk + oy) / L).astype(np.int64)
    uk, inv = np.unique(key, return_inverse=True)
    bp = np.bincount(inv, weights=y, minlength=len(uk)); bc = np.bincount(inv, minlength=len(uk)).astype(float)
    fob = np.zeros(len(uk), int); fp = np.zeros(5); fc = np.zeros(5)
    for b in np.lexsort((rng.random(len(uk)), -bp)):
        f = int(np.argmin((fp + bp[b]) / (bp.sum() / 5) + (fc + bc[b]) / (bc.sum() / 5))); fob[b] = f; fp[f] += bp[b]; fc[f] += bc[b]
    return fob[inv], len(uk)

def oof(fid, seed, y, buffer_km=0.0):
    p = np.full(len(y), np.nan); folds = []
    for f in range(5):
        te = np.where(fid == f)[0]; tr = np.where(fid != f)[0]
        if buffer_km > 0:
            d, _ = cKDTree(np.c_[xk[te], yk[te]]).query(np.c_[xk[tr], yk[tr]]); tr = tr[d > buffer_km]
        clf = RandomForestClassifier(n_estimators=N_TREES, min_samples_leaf=MIN_LEAF, n_jobs=-1, random_state=seed + f).fit(X[tr], y[tr])
        p[te] = clf.predict_proba(X[te])[:, 1]
        folds.append(dict(n_train=int(len(tr)), n_train_pos=int(y[tr].sum()), n_test_pos=int(y[te].sum()), n_test=int(len(te)),
                          pr_auc=float(average_precision_score(y[te], p[te])) if y[te].sum() else None))
    return dict(pooled_pr_auc=float(average_precision_score(y, p)), pooled_roc_auc=float(roc_auc_score(y, p)), folds=folds)

res = {"meta": dict(n_cells=int(len(G)), n_records=int(len(n)), cell_km=CELL_KM, min_cov=MIN_COV, features=el, n_trees=N_TREES, min_leaf=MIN_LEAF,
                    seed0=SEED0, targets=TARGETS, n_pos={t: int(v.sum()) for t, v in Y.items()}, median_samples_per_cell=float(nsamp.median())), "reps": {t: {} for t in Y}}
t0 = time.time()
for r in range(REPS):
    for t, y in Y.items():
        seed = SEED0 + r; rng = np.random.default_rng(seed); out = {}
        fid = np.zeros(len(y), int)
        for f, (_, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y)): fid[te] = f
        out["random"] = oof(fid, seed, y)
        for L in (25, 50, 100):
            fb, nb = block_folds(float(L), rng, y); out[f"block{L}"] = oof(fb, seed, y); out[f"block{L}"]["n_blocks"] = int(nb)
            if L == 50: out["buffered50_25"] = oof(fb, seed, y, buffer_km=25.0)
        res["reps"][t][str(r)] = out
        print(f"rep {r} {t}: " + "  ".join(f"{a} {v['pooled_pr_auc']:.3f}/{v['pooled_roc_auc']:.3f}" for a, v in out.items()) + f"  ({time.time() - t0:.0f}s)", flush=True)
    json.dump(res, open(OUT, "w"))
