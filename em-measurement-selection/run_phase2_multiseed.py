"""
run_phase2_multiseed.py -- Phase 2 headline comparisons at Paper C's
statistical standard: multiple seeds with per-scenario paired tests.

Runs the Phase 2 protocol (TEST family, 120 scenarios, budgets
{10, 15, 25} as checkpoints, 3% relative noise, matched per-scenario
streams 1000+i / 5000+i) for all seven policies -- the four original
(random, fixed-grid, uncertainty, info-gain) plus the Phase 2b
additions (uncertainty-normalized, static-80-6400, static-80-1600) --
under master seeds 20261207, 20261208, 20261209. The master seed drives
only the scenario draws; within a seed, all policies face the same 120
scenarios and the same noise streams, so per-scenario depth errors are
paired across policies.

Paired comparisons (info-gain vs random, vs static-80-6400, vs
uncertainty-normalized) use the per-scenario differences
d_i = err_other,i - err_ig,i (positive means info-gain's error is
lower). For each seed and budget we report the mean difference, a
percentile bootstrap 95% CI (10,000 resamples of the 120 paired
differences, RNG seeded deterministically), and a two-sided Wilcoxon
signed-rank p-value (scipy default zero handling). A pooled analysis
concatenates the three seeds' difference vectors (360 pairs).

Outputs: results_phase2_multiseed.json / .md in this directory.
"""

import json
import time
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

import run_phase2 as rp
import run_phase2b_baselines as rb
from em_adaptive import generate_scenario_family

HERE = Path(__file__).resolve().parent
SEEDS = [20261207, 20261208, 20261209]
N_SCEN = 120
BUDGETS = rp.BUDGETS
POLICY_NAMES = rp.POLICY_NAMES + rb.POLICY_NAMES
COMPARISONS = ["random", "static-80-6400", "uncertainty-normalized"]
N_BOOT = 10_000


def make_policy(name, rng_policy):
    if name in rp.POLICY_NAMES:
        return rp.make_policy(name, rng_policy)
    return rb.make_policy(name)


def paired_stats(diffs: np.ndarray, rng: np.random.Generator) -> dict:
    diffs = np.asarray(diffs, dtype=float)
    n = len(diffs)
    idx = rng.integers(0, n, size=(N_BOOT, n))
    boot_means = diffs[idx].mean(axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    try:
        p = float(wilcoxon(diffs).pvalue)
    except ValueError:
        p = float("nan")
    return {"n_pairs": int(n), "mean_diff_m": float(diffs.mean()),
            "median_diff_m": float(np.median(diffs)),
            "bootstrap95_ci_m": [float(lo), float(hi)],
            "wilcoxon_p": p,
            "frac_pairs_other_worse": float(np.mean(diffs > 0))}


def main():
    t_all = time.time()
    out = {"meta": {
        "protocol": "Phase 2 protocol; master seed drives scenario draws "
                    "only; noise/policy streams 1000+i / 5000+i matched "
                    "across policies within a seed",
        "seeds": SEEDS, "n_scenarios_per_seed": N_SCEN,
        "budgets": BUDGETS, "policies": POLICY_NAMES,
        "paired_method": "d_i = err_other - err_info-gain per scenario; "
                         "percentile bootstrap (10,000 resamples) + "
                         "two-sided Wilcoxon signed-rank; pooled = the "
                         "three seeds' difference vectors concatenated "
                         "(360 pairs)",
    }, "per_seed": {}, "paired": {}}

    pooled_err = {name: {b: [] for b in BUDGETS} for name in POLICY_NAMES}
    for seed in SEEDS:
        rng_scen = np.random.default_rng(seed)
        scenarios = [generate_scenario_family(rng_scen, "test")
                     for _ in range(N_SCEN)]
        seed_block = {}
        for name in POLICY_NAMES:
            per_budget = {b: [] for b in BUDGETS}
            errs = {b: [] for b in BUDGETS}
            for i, scen in enumerate(scenarios):
                rng_noise = np.random.default_rng(1000 + i)
                rng_policy = np.random.default_rng(5000 + i)
                policy = make_policy(name, rng_policy)
                ep = rp.run_episode_checkpoints(scen, policy, rng_noise)
                for b in BUDGETS:
                    per_budget[b].append(ep[b])
                    errs[b].append(ep[b]["depth_error"])
            seed_block[name] = {
                "aggregates": {str(b): rp.aggregate(per_budget[b])
                               for b in BUDGETS},
                "per_scenario_depth_error": {str(b): errs[b]
                                             for b in BUDGETS},
            }
            for b in BUDGETS:
                pooled_err[name][b].extend(errs[b])
            r = seed_block[name]["aggregates"]["25"]["depth_error"]
            print(f"seed {seed} [{name}] B=25 mean {r['mean']:.2f} "
                  f"median {r['median']:.2f}", flush=True)
        out["per_seed"][str(seed)] = seed_block

        rng_boot = np.random.default_rng(seed + 777)
        out["paired"][str(seed)] = {}
        for comp in COMPARISONS:
            out["paired"][str(seed)][f"info-gain vs {comp}"] = {}
            for b in BUDGETS:
                d = (np.array(seed_block[comp]["per_scenario_depth_error"][str(b)])
                     - np.array(seed_block["info-gain"]["per_scenario_depth_error"][str(b)]))
                out["paired"][str(seed)][f"info-gain vs {comp}"][str(b)] = \
                    paired_stats(d, rng_boot)

    rng_boot = np.random.default_rng(20261207 + 777)
    out["paired"]["pooled"] = {}
    for comp in COMPARISONS:
        out["paired"]["pooled"][f"info-gain vs {comp}"] = {}
        for b in BUDGETS:
            d = (np.array(pooled_err[comp][b])
                 - np.array(pooled_err["info-gain"][b]))
            out["paired"]["pooled"][f"info-gain vs {comp}"][str(b)] = \
                paired_stats(d, rng_boot)

    out["meta"]["total_wall_s"] = time.time() - t_all
    (HERE / "results_phase2_multiseed.json").write_text(
        json.dumps(out, indent=2))

    lines = ["# Phase 2 multi-seed results with paired statistics", "",
             "Seeds 20261207/08/09, 120 TEST scenarios each; paired "
             "differences are err(other) − err(info-gain), positive = "
             "info-gain better.", ""]
    for scope in [str(s) for s in SEEDS] + ["pooled"]:
        lines += [f"## {scope}", "",
                  "| Comparison | Budget | Mean diff (m) | 95% CI | "
                  "Wilcoxon p |", "|---|---|---|---|---|"]
        for comp in COMPARISONS:
            for b in BUDGETS:
                s = out["paired"][scope][f"info-gain vs {comp}"][str(b)]
                lo, hi = s["bootstrap95_ci_m"]
                lines.append(
                    f"| info-gain vs {comp} | {b} | {s['mean_diff_m']:+.2f} "
                    f"| [{lo:+.2f}, {hi:+.2f}] | {s['wilcoxon_p']:.2e} |")
        lines.append("")
    lines.append(f"Total wall time: {out['meta']['total_wall_s']:.1f} s.")
    (HERE / "results_phase2_multiseed.md").write_text("\n".join(lines) + "\n")
    print(f"Wrote results_phase2_multiseed.json / .md "
          f"({out['meta']['total_wall_s']:.1f} s)")


if __name__ == "__main__":
    main()
