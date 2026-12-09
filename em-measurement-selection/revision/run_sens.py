"""Paper A revision, block 2: sensitivity axes for all policies incl. new baselines (seed 20261207)."""
import json, time, sys
from rev_common import *
main = json.load(open("results/rev_main.json"))
single = [int(main["static_single_train_choice"]["name"].split(":")[1])]
names = ["random", "fixed-grid", "uncertainty", "uncertainty-snr", "static-single", "static-eig", "info-gain"]
test, dev = scenarios_for(20261207, "test"), scenarios_for(20261207, "dev")
out = {}
def go(key, scen, fn, on, en):
    static = {"static-single": single, "static-eig": static_eig_sequence(en)}
    r = run_condition(scen, names, fn, on, en, static)
    for n in r: r[n].pop("actions")
    out[key] = r
    print(key, {n: (round(agg(r[n]["records"]["25"])["mean"], 2), round(agg(r[n]["records"]["25"])["dcov"], 2)) for n in names}); sys.stdout.flush()
    json.dump(out, open("results/rev_sens.json", "w"))
go("noise_0.01", test, observe_nominal, 0.01, 0.01)
go("noise_0.10", test, observe_nominal, 0.10, 0.10)
for key, kw in [("bg_x0.8", dict(bg_scale=0.8)), ("bg_x1.2", dict(bg_scale=1.2)), ("thick_6m", dict(target_thick=6.0)),
                ("thick_10m", dict(target_thick=10.0)), ("combined", dict(bg_scale=1.2, target_thick=10.0))]:
    go(key, test, make_observe_perturbed(**kw), 0.03, 0.03)
go("dev", dev, observe_nominal, 0.03, 0.03)
go("train", scenarios_for(20261207, "train"), observe_nominal, 0.03, 0.03)
