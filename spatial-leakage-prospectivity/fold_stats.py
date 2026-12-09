"""Paper B: fold-level uncertainty from the released per-fold results (no rerun)."""
import json, numpy as np
R = "results/"
S = [20261207, 20261208, 20261209]
D = {s: json.load(open(f"{R}results_seed{s}.json"))["protocols"] for s in S}
P = ["random", "block10", "block25", "block50", "buffered25_10"]
rng = np.random.default_rng(5); out = {}
def arr(p, m): return np.array([[f[m] for f in D[s][p]["folds"]] for s in S])   # seeds x folds
for m in ("pr_auc", "roc_auc"):
    for p in P:
        A = arr(p, m)
        # spatial folds are identical across seeds -> average seeds first (5 independent folds);
        # random folds are redrawn per seed -> 15 fold values, 3 partitions
        fm = A.mean(0) if p != "random" else A.ravel()
        out[f"{m}|{p}"] = dict(seed_means=A.mean(1).tolist(), mean=float(A.mean()), seed_sd=float(A.mean(1).std(ddof=1)),
                               fold_min=float(A.min()), fold_max=float(A.max()),
                               fold_sd_within_seed=float(np.mean(A.std(axis=1, ddof=1))), fold_means=fm.tolist())
    r = arr("random", m)
    for p in P[1:]:
        b = arr(p, m).mean(0)                       # 5 spatial folds
        boots = []
        for _ in range(20000):
            rs = r[rng.integers(3)][rng.integers(5, size=5)].mean() if False else r[:, rng.integers(5, size=5)].mean()
            bs = b[rng.integers(5, size=5)].mean()
            boots.append((rs / bs, rs - bs))
        boots = np.array(boots)
        out[f"{m}|{p}"]["ratio"] = float(r.mean() / b.mean())
        out[f"{m}|{p}"]["ratio_ci"] = np.percentile(boots[:, 0], [2.5, 97.5]).tolist()
        out[f"{m}|{p}"]["diff"] = float(r.mean() - b.mean())
        out[f"{m}|{p}"]["diff_ci"] = np.percentile(boots[:, 1], [2.5, 97.5]).tolist()
        out[f"{m}|{p}"]["n_fold_values_above_random_mean"] = int((arr(p, m) > r.mean()).sum())
        out[f"{m}|{p}"]["per_seed_inflation_pct"] = [float(100 * (arr("random", m)[i].mean() / arr(p, m)[i].mean() - 1)) for i in range(3)]
for k, v in out.items():
    print(k, {a: (np.round(b, 4).tolist() if isinstance(b, (list, float)) else b) for a, b in v.items() if a != "fold_means"})
tp = {p: ([f["n_train_pos"] for f in D[S[0]][p]["folds"]], [f["n_test_pos"] for f in D[S[0]][p]["folds"]], [f["n_test"] for f in D[S[0]][p]["folds"]], D[S[0]][p].get("n_blocks")) for p in P}
print(tp); out["counts"] = {p: dict(train_pos=v[0], test_pos=v[1], n_test=v[2], n_blocks=v[3]) for p, v in tp.items()}
json.dump(out, open("results/fold_stats.json", "w"), indent=1)
