"""Paper A revision, block 3: (a) refined estimator grid, (b) extended action space.
Module constants are patched BEFORE the environment modules build their tables."""
import sys, json, time
import numpy as np
REPO = __import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "..")
sys.path.insert(0, REPO)
import em_env
mode = sys.argv[1]
if mode == "finegrid":
    em_env.DEPTH_GRID = np.arange(20.0, 90.5, 1.0)       # 71 values, 1 m steps
    em_env.RES_GRID = np.geomspace(1.0, 30.0, 16)        # 16 values
elif mode == "extended":
    em_env.OFFSETS = [10.0, 20.0, 40.0, 80.0, 160.0, 320.0]
    em_env.FREQS = [100.0, 400.0, 1600.0, 6400.0, 25600.0, 102400.0]
    em_env.ACTIONS = [(o, f) for f in em_env.FREQS for o in em_env.OFFSETS]
from rev_common import *
out = {"mode": mode, "n_cells": int(response_table().shape[0]), "actions": [list(a) for a in ACTIONS]}
path = f"results/rev_{mode}.json"
test = scenarios_for(20261207, "test")
if mode == "finegrid":
    single = [ACTIONS.index((80.0, 6400.0))]
    names = ["random", "uncertainty-snr", "static-single", "static-eig", "info-gain"]
    for noise in (0.01, 0.03):
        static = {"static-single": single, "static-eig": static_eig_sequence(noise, n_mc=300)}
        r = run_condition(test, names, observe_nominal, noise, noise, static)
        for n in r: r[n].pop("actions")
        out[f"noise_{noise:.2f}"] = r
        print(noise, {n: {b: (round(agg(r[n]["records"][str(b)])["mean"], 2), round(agg(r[n]["records"][str(b)])["dcov"], 2),
              round(agg(r[n]["records"][str(b)])["rcov"], 2), round(agg(r[n]["records"][str(b)])["width"], 1)) for b in BUDGETS} for n in names}); sys.stdout.flush()
        json.dump(out, open(path, "w"))
else:
    singles = [f"single:{a}" for a in range(NA)]
    train = scenarios_for(20261207, "train")
    rt = run_condition(train, singles)
    tt = {n: agg(rt[n]["records"]["25"])["mean"] for n in singles}
    best = min(tt, key=tt.get); out["single_train"] = tt; out["best_train"] = best
    print("train best single:", best, ACTIONS[int(best.split(':')[1])], sorted(tt.items(), key=lambda kv: kv[1])[:4]); sys.stdout.flush()
    seq = static_eig_sequence(0.03); out["static_eig_sequence"] = seq
    print("static-eig:", [ACTIONS[a] for a in seq]); sys.stdout.flush()
    static = {"static-single": [int(best.split(':')[1])], "static-eig": seq}
    names = ["random", "uncertainty", "uncertainty-snr", "static-single", "static-eig", "info-gain"]
    for fam, sc in (("test", test), ("train", train), ("dev", scenarios_for(20261207, "dev"))):
        r = run_condition(sc, names + (singles if fam == "test" else []), static=static)
        out[fam] = r
        print(fam, {n: tuple(round(agg(r[n]["records"][str(b)])["mean"], 2) for b in BUDGETS) for n in names}); sys.stdout.flush()
        json.dump(out, open(path, "w"))
    st = {n: agg(out["test"][n]["records"]["25"])["mean"] for n in singles}
    print("test single top:", [(ACTIONS[int(k.split(':')[1])], round(v, 2)) for k, v in sorted(st.items(), key=lambda kv: kv[1])[:6]])
