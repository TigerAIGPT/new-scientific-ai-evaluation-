import json, sys, numpy as np
R = __import__("os").path.abspath(__import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "..", "..", ".."))
sys.path.insert(0, R + "/em-measurement-selection")
from em_env import ACTIONS, Observation, observe
from em_adaptive import GridPosterior, generate_scenario_family
N = 20; rng_s = np.random.default_rng(20261207); scen = [generate_scenario_family(rng_s, "test") for _ in range(N)]
def score(i, acts):
    rng = np.random.default_rng(1000 + i); post = GridPosterior(0.03); out = {}
    for t, a in enumerate(acts, 1):
        post.update_observation(Observation(ACTIONS[a], observe(scen[i], ACTIONS[a], rng, 0.03)))
        if t in (10, 15, 25):
            d, r = post.map_estimate(); lo, hi = post.depth_interval(0.9)
            out[t] = dict(err=abs(d - scen[i].target_top), pm=abs(post.mean_depth() - scen[i].target_top), cov=lo <= scen[i].target_top <= hi, w=hi - lo)
    return out
res = {}
for arm in ("hint", "nohint"):
    A = [json.load(open(__import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), f"episodes/f_{arm}_{i:02d}.json")))["actions"] for i in range(N)]; assert all(len(a) == 25 for a in A)
    S = [score(i, a) for i, a in enumerate(A)]; flat = np.array(A)
    c = np.bincount(flat.ravel(), minlength=16)
    res[arm] = dict(actions=A, err={b: [s[b]["err"] for s in S] for b in (10, 15, 25)}, counts=c.tolist(),
                    distinct=[len(set(a)) for a in A], top2_share=float((c[15] + c[11]) / c.sum()),
                    late_top2=float(np.isin(flat[:, 15:], [11, 15]).mean()), early_top2=float(np.isin(flat[:, :10], [11, 15]).mean()),
                    repeats=float(np.mean([np.mean([a[t] in a[:t] for t in range(1, 25)]) for a in A])),
                    cov=float(np.mean([s[25]["cov"] for s in S])), width=float(np.mean([s[25]["w"] for s in S])), pm=float(np.mean([s[25]["pm"] for s in S])))
    print(arm, "mean err", {b: round(float(np.mean(res[arm]["err"][b])), 2) for b in (10, 15, 25)}, "distinct/ep", np.mean(res[arm]["distinct"]).round(1),
          "share on 80m/6400+80m/1600: all %.2f early %.2f late %.2f" % (res[arm]["top2_share"], res[arm]["early_top2"], res[arm]["late_top2"]), "repeat rate %.2f" % res[arm]["repeats"],
          "cov %.2f width %.1f" % (res[arm]["cov"], res[arm]["width"]))
    print("   counts", {f"{int(ACTIONS[i][0])}/{int(ACTIONS[i][1])}": int(c[i]) for i in np.argsort(-c) if c[i]})
M = json.load(open(R + "/em-measurement-selection/revision/results/rev_main.json"))["test"]["20261207"]
ck = json.load(open(R + "/llm-acquisition-policy/results/results_run2_checkpoint.json"))
rng = np.random.default_rng(2)
def ci(x):
    x = np.array(x); b = [x[rng.integers(len(x), size=len(x))].mean() for _ in range(10000)]; return float(x.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))
res["ref"] = {}
for b in (10, 15, 25):
    for n in ("random", "fixed-grid", "static-single", "uncertainty-snr", "info-gain"):
        res["ref"][f"{n}|{b}"] = float(np.mean([M[n]["records"][str(b)][i]["depth_error"] for i in range(N)]))
    res["ref"][f"sonnet5|{b}"] = float(np.mean([ck[str(i)][str(b)]["depth_error"] for i in range(N)]))
    print(b, "same 11 scenarios:", {k.split("|")[0]: round(v, 2) for k, v in res["ref"].items() if k.endswith(f"|{b}")})
    print("   nohint - hint:", [round(v, 2) for v in ci(np.array(res["nohint"]["err"][b]) - np.array(res["hint"]["err"][b]))],
          " hint - random:", [round(v, 2) for v in ci(np.array(res["hint"]["err"][b]) - np.array([M["random"]["records"][str(b)][i]["depth_error"] for i in range(N)]))],
          " hint - static:", [round(v, 2) for v in ci(np.array(res["hint"]["err"][b]) - np.array([M["static-single"]["records"][str(b)][i]["depth_error"] for i in range(N)]))],
          " hint - sonnet5:", [round(v, 2) for v in ci(np.array(res["hint"]["err"][b]) - np.array([ck[str(i)][str(b)]["depth_error"] for i in range(N)]))])
print("first actions hint", [a[0] for a in res["hint"]["actions"]], "nohint", [a[0] for a in res["nohint"]["actions"]])
json.dump(res, open("abl_results.json", "w"), indent=1)
