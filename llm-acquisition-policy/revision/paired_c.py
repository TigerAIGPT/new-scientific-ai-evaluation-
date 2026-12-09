import json, numpy as np
from scipy import stats
ck = json.load(open("../results/results_run2_checkpoint.json"))
m = json.load(open("../../em-measurement-selection/revision/results/rev_main.json"))["test"]["20261207"]
rng = np.random.default_rng(3); out = {}
names = ["random","fixed-grid","uncertainty","uncertainty-snr","static-single","static-eig","info-gain"]
for b in ("10","15","25"):
    a = np.array([ck[str(i)][b]["depth_error"] for i in range(120)])
    row = dict(agent_mean=float(a.mean()), agent_median=float(np.median(a)),
               postmean=float(np.mean([ck[str(i)][b]["postmean_depth_error"] for i in range(120)])),
               res=float(np.mean([ck[str(i)][b]["res_factor_error"] for i in range(120)])),
               dcov=float(np.mean([ck[str(i)][b]["depth_covered"] for i in range(120)])),
               rcov=float(np.mean([ck[str(i)][b]["res_covered"] for i in range(120)])),
               width=float(np.mean([ck[str(i)][b]["depth_interval_width"] for i in range(120)])))
    for n in names:
        x = np.array([r["depth_error"] for r in m[n]["records"][b]]); d = a - x
        bs = [d[rng.integers(120, size=120)].mean() for _ in range(10000)]
        lo, hi = np.percentile(bs, [2.5, 97.5])
        row[n] = dict(base_mean=float(x.mean()), diff=float(d.mean()), lo=float(lo), hi=float(hi),
                      p=float(stats.wilcoxon(a, x).pvalue), ratio=float(a.mean()/x.mean()))
        print(b, f"agent {a.mean():.2f} vs {n:16s} {x.mean():6.2f}: diff {d.mean():+.2f} [{lo:+.2f},{hi:+.2f}] wilcoxon p={row[n]['p']:.3g} ratio {row[n]['ratio']:.2f}")
    out[b] = row
# parse failures by step bucket & cost
pf = {b: sum(ck[str(i)][b]["usage"]["parse_failures"] for i in range(120)) for b in ("10","15","25")}
print("cumulative parse failures", pf)
print({k: round(v, 3) if isinstance(v, float) else v for k, v in out["25"].items() if not isinstance(v, dict)})
print("wall mean", np.mean([ck[str(i)]["25"]["episode_wall_s"] for i in range(120)]))
json.dump(out, open("paired_c.json", "w"), indent=1)
