"""Paper A revision, block 1: new baselines on train/test, four seeds, per-scenario records."""
import json, time, sys
import numpy as np
from rev_common import *

SEEDS = [20261207, 20261208, 20261209, 20261210]
t_all = time.time()
out = {"meta": {"seeds": SEEDS, "n": 120, "noise": 0.03}}

# --- design-time choices, made WITHOUT the test family -------------------
seq = static_eig_sequence(0.03)
out["static_eig_sequence"] = [dict(idx=a, offset=ACTIONS[a][0], freq=ACTIONS[a][1]) for a in seq]
print("static-EIG sequence:", [ACTIONS[a] for a in seq]); sys.stdout.flush()

singles = [f"single:{a}" for a in range(NA)]
train = scenarios_for(20261207, "train")
rt = run_condition(train, singles)
train_tab = {n: agg(rt[n]["records"]["25"])["mean"] for n in singles}
best_train = min(train_tab, key=train_tab.get)
out["single_action_train_B25"] = train_tab
out["static_single_train_choice"] = dict(name=best_train, action=ACTIONS[int(best_train.split(':')[1])])
print("best single action on TRAIN:", out["static_single_train_choice"]); sys.stdout.flush()
static = {"static-eig": seq, "static-single": [int(best_train.split(':')[1])]}

# --- test family, four seeds --------------------------------------------
names = ["random", "fixed-grid", "uncertainty", "uncertainty-snr", "static-single",
         "static-eig", "info-gain"]
out["test"] = {}
for s in SEEDS:
    sc = scenarios_for(s, "test")
    r = run_condition(sc, names, static=static)
    if s == SEEDS[0]:
        r.update(run_condition(sc, singles))     # per-action value table (oracle view)
    out["test"][str(s)] = r
    print(s, {n: round(agg(r[n]["records"]["25"])["mean"], 2) for n in names}); sys.stdout.flush()
out["meta"]["wall_s"] = time.time() - t_all
json.dump(out, open("results/rev_main.json", "w"))
print("done", out["meta"]["wall_s"])
