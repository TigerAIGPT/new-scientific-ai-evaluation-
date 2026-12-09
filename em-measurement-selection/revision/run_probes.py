"""Small probes: (1) stability of the train-family choice of a single static action,
(2) IG Monte-Carlo size at 10% noise, (3) refined-grid calibration under background mismatch."""
import sys, json
import numpy as np
REPO = __import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "..")
sys.path.insert(0, REPO)
import em_env
mode = sys.argv[1]
if mode == "fine":
    em_env.DEPTH_GRID = np.arange(20.0, 90.5, 1.0); em_env.RES_GRID = np.geomspace(1.0, 30.0, 16)
from rev_common import *
out = {}
test = scenarios_for(20261207, "test")
if mode == "coarse":
    singles = [f"single:{a}" for a in range(NA)]
    for fam in ("train", "dev"):
        r = run_condition(scenarios_for(20261207, fam), singles)
        E = np.array([[x["depth_error"] for x in r[n]["records"]["25"]] for n in singles])  # 16 x 120
        rng = np.random.default_rng(11); picks = np.zeros(NA, int)
        for _ in range(5000):
            idx = rng.integers(120, size=120); picks[np.argmin(E[:, idx].mean(1))] += 1
        out[f"select_{fam}"] = dict(means=E.mean(1).tolist(), boot_pick_share=(picks / 5000).tolist())
        print(fam, "means", np.round(E.mean(1), 2).tolist()); print(fam, "bootstrap selection share", {str(ACTIONS[i]): round(picks[i] / 5000, 3) for i in range(NA) if picks[i]})
    class IG96(GreedyInfoGainPolicy):
        def __init__(self, rng, noise_rel): super().__init__(rng, noise_rel=noise_rel, n_mc=96)
    import rev_common
    base = rev_common.make_policy
    rev_common.make_policy = lambda name, rp, noise, static=None: IG96(rp, noise) if name == "ig96" else base(name, rp, noise, static)
    for noise in (0.03, 0.10):
        r = rev_common.run_condition(test, ["ig96"], observe_nominal, noise, noise)
        out[f"ig96_{noise}"] = {b: agg(r["ig96"]["records"][str(b)]) for b in BUDGETS}
        print("IG n_mc=96 noise", noise, {b: round(out[f"ig96_{noise}"][b]["mean"], 2) for b in BUDGETS})
else:
    single = [ACTIONS.index((80.0, 6400.0))]
    for key, kw in (("bg_x0.8", dict(bg_scale=0.8)), ("bg_x1.2", dict(bg_scale=1.2))):
        r = run_condition(test, ["random", "static-single", "uncertainty-snr", "info-gain"], make_observe_perturbed(**kw), 0.03, 0.03, {"static-single": single})
        out[key] = {n: {b: agg(r[n]["records"][str(b)]) for b in BUDGETS} for n in r}
        print(key, {n: (round(out[key][n][25]["mean"], 2), round(out[key][n][25]["dcov"], 2), round(out[key][n][25]["rcov"], 2), round(out[key][n][25]["width"], 1)) for n in r})
json.dump(out, open(f"results/rev_probe_{mode}.json", "w"))
