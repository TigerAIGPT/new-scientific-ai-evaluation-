#!/usr/bin/env python
"""Paper B partition replication: shifted block-grid origins.

The original experiment (run_experiment.py) uses one block partition per
block size (grid origin at (0, 0)). This script re-runs the spatial
protocols (block10/25/50 and buffered 25+10) under seed 20261207 with the
grid origin shifted by a documented fraction of the block size, giving
partition-level replication of the spatial estimates.

Usage: python run_partition.py <k>   with k in {1, 2, 3}
  k=1: origin shift (L/3, L/3)
  k=2: origin shift (2L/3, L/7)
  k=3: origin shift (L/7, 2L/3)

Output: results_partition<k>.json in the paper-b root.
Everything else (model, training-budget rule, fold count, seed) is
identical to run_experiment.py.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_experiment import (BUFFER_KM, ROOT, SEED, evaluate, summarise,
                            to_km)

SHIFTS = {1: (1 / 3, 1 / 3), 2: (2 / 3, 1 / 7), 3: (1 / 7, 2 / 3)}


def block_folds_offset(x_km, y_km, y, block_km, ox, oy, n_splits=5):
    """block_folds from run_experiment.py with a shifted grid origin."""
    bx = np.floor((x_km - ox) / block_km).astype(np.int64)
    by = np.floor((y_km - oy) / block_km).astype(np.int64)
    key = bx * 100000 + by
    ukey, inv = np.unique(key, return_inverse=True)
    bpos = np.bincount(inv, weights=y, minlength=len(ukey)).astype(np.float64)
    bcell = np.bincount(inv, minlength=len(ukey)).astype(np.float64)
    order = np.lexsort((ukey, -bpos))
    fold_of_block = np.zeros(len(ukey), dtype=np.int64)
    fpos = np.zeros(n_splits)
    fcell = np.zeros(n_splits)
    tpos = max(bpos.sum() / n_splits, 1.0)
    tcell = bcell.sum() / n_splits
    for b in order:
        score = (fpos + bpos[b]) / tpos + (fcell + bcell[b]) / tcell
        f = int(np.argmin(score))
        fold_of_block[b] = f
        fpos[f] += bpos[b]
        fcell[f] += bcell[b]
    return fold_of_block[inv], len(ukey)


def main():
    k = int(sys.argv[1])
    fx, fy = SHIFTS[k]
    d = np.load(os.path.join(ROOT, "data", "samples.npz"))
    X, y = d["X"], d["y"]
    lon, lat = d["lon"], d["lat"]
    x_km, y_km = to_km(lon, lat)
    print(f"partition {k}: origin shift fractions ({fx:.4f}, {fy:.4f}) of L; "
          f"samples {len(y)}, positives {int(y.sum())}", flush=True)

    results = {
        "partition": {"index": k, "origin_shift_frac": [fx, fy],
                      "note": "grid origin shifted by (fx*L, fy*L) per block "
                              "size L; seed, model and protocol otherwise "
                              "identical to run_experiment.py"},
        "protocol": {"seed": SEED},
        "protocols": {},
    }
    block_ids = {}
    for L in (10, 25, 50):
        fid_b, nb = block_folds_offset(x_km, y_km, y, float(L),
                                       fx * L, fy * L)
        block_ids[L] = fid_b
        results["protocols"][f"block{L}"] = {
            "n_blocks": int(nb),
            "folds": evaluate(f"block{L}", fid_b, X, y, x_km, y_km)}
    results["protocols"]["buffered25_10"] = {
        "folds": evaluate("buffered", block_ids[25], X, y, x_km, y_km,
                          buffer_km=BUFFER_KM)}
    for blk in results["protocols"].values():
        blk["summary"] = summarise(blk["folds"])

    out = os.path.join(ROOT, f"results_partition{k}.json")
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n=== partition {k} summary ===")
    for name, blk in results["protocols"].items():
        s = blk["summary"]
        print(f"{name:14s} ROC-AUC {s['roc_auc_mean']:.4f}   "
              f"PR-AUC {s['pr_auc_mean']:.4f} ± {s['pr_auc_sd']:.4f}")
    print("wrote", out)


if __name__ == "__main__":
    main()
