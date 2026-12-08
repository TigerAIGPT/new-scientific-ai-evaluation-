"""
run_phase2b_baselines.py -- Phase 2b: two additional baseline groups.

Added after external review of the Phase 2 benchmark:

* ``uncertainty-normalized``: uncertainty sampling with the predictive
  variance normalised by the per-action observation-noise scale,
  score(a) = Var(z_a) / (noise_rel^2 * E|z_a|^2). The unnormalised rule
  compares variances across actions whose response magnitudes differ by
  orders of magnitude; under the environment's relative (heteroscedastic)
  noise model the raw variance is not scale-free. This variant tests
  whether the diagnosed fixation of plain uncertainty sampling survives
  the normalisation.

* ``static-80-6400`` / ``static-80-1600``: non-adaptive policies that
  repeat one fixed action at every step. (80 m, 6400 Hz) is the action
  the greedy info-gain policy itself selects most often (72.9% of its
  picks in the Phase 3 histogram), so repeating it is an *oracle* static
  baseline: it upper-bounds what a fixed design can extract from the
  single best configuration, and isolates how much of info-gain's
  advantage is sequential adaptation rather than action choice plus
  noise averaging over repeated measurements.

Protocol is identical to run_phase2.py (TEST family, 120 scenarios,
budgets {10, 15, 25} scored as checkpoints on one budget-25 trajectory,
3% relative noise, seed 20261207, matched per-scenario streams
1000+i / 5000+i). Action histograms over all 3,000 picks are recorded
for every policy.

Outputs: results_phase2b.json and results_phase2b.md in this directory.
"""

import json
import time
from collections import Counter
from pathlib import Path

import numpy as np

from em_env import ACTIONS, Observation, observe
from em_adaptive import (GridPosterior, _PosteriorPolicy,
                         generate_scenario_family)
from run_phase2 import BUDGETS, NOISE_REL, aggregate

HERE = Path(__file__).resolve().parent
SEED = 20261207
N_SCEN = 120


class NormalizedUncertaintySamplingPolicy(_PosteriorPolicy):
    """Uncertainty sampling on the noise-normalised predictive variance.

    score(a) = Var(z_a) / (noise_rel^2 * E|z_a|^2), where Var and E are
    under the current posterior over grid cells. Dividing by the expected
    squared response makes the score dimensionless: it is the predictive
    variance measured in units of the observation variance that a
    measurement at that action would carry under the relative-noise
    model.
    """
    name = "uncertainty-normalized"

    def select(self, observations):
        self._sync(observations)
        post = self.posterior
        p = post.probs()
        ez2 = p @ (np.abs(post.table) ** 2)
        var = post.predictive_variance()
        score = var / (post.noise_rel ** 2 * np.maximum(ez2, 1e-300))
        return ACTIONS[int(np.argmax(score))]


class StaticRepeatPolicy:
    """Repeat one fixed action at every step (non-adaptive)."""

    def __init__(self, action):
        self.action = action
        self.name = f"static-{int(action[0])}-{int(action[1])}"

    def select(self, observations):
        return self.action


class Recorder:
    """Wrap a policy and record every selected action."""

    def __init__(self, policy):
        self.policy = policy
        self.picks: list = []

    def select(self, observations):
        a = self.policy.select(observations)
        self.picks.append(a)
        return a


def make_policy(name: str):
    if name == "uncertainty-normalized":
        return NormalizedUncertaintySamplingPolicy(noise_rel=NOISE_REL)
    if name == "static-80-6400":
        return StaticRepeatPolicy((80.0, 6400.0))
    if name == "static-80-1600":
        return StaticRepeatPolicy((80.0, 1600.0))
    raise ValueError(name)


POLICY_NAMES = ["uncertainty-normalized", "static-80-6400", "static-80-1600"]


def run_episode_recording(scenario, policy, rng_noise):
    """Same checkpoint scoring as run_phase2.run_episode_checkpoints."""
    observations: list[Observation] = []
    posterior = GridPosterior(noise_rel=NOISE_REL)
    out = {}
    t0 = time.time()
    for step in range(1, max(BUDGETS) + 1):
        action = policy.select(observations)
        value = observe(scenario, action, rng_noise, noise_rel=NOISE_REL)
        obs = Observation(action=action, value=value)
        observations.append(obs)
        posterior.update_observation(obs)
        if step in BUDGETS:
            est_d, est_r = posterior.map_estimate()
            d_lo, d_hi = posterior.depth_interval(0.90)
            r_lo, r_hi = posterior.res_interval(0.90)
            out[step] = {
                "depth_error": abs(est_d - scenario.target_top),
                "postmean_depth_error": abs(posterior.mean_depth()
                                            - scenario.target_top),
                "res_factor_error": float(np.exp(abs(
                    np.log(est_r / scenario.target_res)))),
                "depth_covered": bool(d_lo <= scenario.target_top <= d_hi),
                "res_covered": bool(r_lo <= scenario.target_res <= r_hi),
                "depth_interval_width": d_hi - d_lo,
                "n_measurements": step,
            }
    wall = time.time() - t0
    for step in BUDGETS:
        out[step]["episode_wall_s"] = wall
    return out


def histogram(picks):
    counts = Counter(picks)
    total = sum(counts.values())
    top = counts.most_common(5)
    return {
        "n_picks": total,
        "n_distinct_actions": len(counts),
        "counts_by_action": {f"{a[0]:.0f}m/{a[1]:.0f}Hz": int(c)
                             for a, c in counts.most_common()},
        "top_actions": [{"offset_m": a[0], "freq_hz": a[1], "count": int(c),
                         "share": c / total} for a, c in top],
    }


def main():
    rng_scen = np.random.default_rng(SEED)
    scenarios = [generate_scenario_family(rng_scen, "test")
                 for _ in range(N_SCEN)]
    print(f"Phase 2b: {N_SCEN} TEST-family scenarios, budgets {BUDGETS}, "
          f"noise {NOISE_REL:.0%}, seed {SEED}")
    results = {"meta": {
        "family": "test (depth [55,90] m, res [7,20] ohm-m)",
        "n_scenarios": N_SCEN, "budgets": BUDGETS, "noise_rel": NOISE_REL,
        "seed": SEED, "policies": POLICY_NAMES,
        "note": "identical protocol to run_phase2.py; new baselines added "
                "after external review (normalised uncertainty sampling; "
                "oracle static-repeat actions)",
    }, "policies": {}, "histograms": {}}

    t_all = time.time()
    for name in POLICY_NAMES:
        per_budget = {b: [] for b in BUDGETS}
        all_picks: list = []
        for i, scen in enumerate(scenarios):
            rng_noise = np.random.default_rng(1000 + i)
            rec = Recorder(make_policy(name))
            ep = run_episode_recording(scen, rec, rng_noise)
            all_picks.extend(rec.picks)
            for b in BUDGETS:
                per_budget[b].append(ep[b])
        results["policies"][name] = {str(b): aggregate(per_budget[b])
                                     for b in BUDGETS}
        results["histograms"][name] = histogram(all_picks)
        r25 = results["policies"][name]["25"]
        h = results["histograms"][name]
        print(f"[{name}] B=25 depth err mean {r25['depth_error']['mean']:.2f} "
              f"median {r25['depth_error']['median']:.2f}, res "
              f"x{r25['res_factor_error']['mean']:.2f}, cov90 "
              f"{r25['depth_coverage90']:.2f}; distinct actions "
              f"{h['n_distinct_actions']}, top share "
              f"{h['top_actions'][0]['share']:.2f}")
    results["meta"]["total_wall_s"] = time.time() - t_all
    (HERE / "results_phase2b.json").write_text(json.dumps(results, indent=2))

    lines = ["# Phase 2b results — additional baselines", "",
             "TEST family, 120 scenarios, 3% noise, seed 20261207; "
             "protocol identical to Phase 2.", ""]
    for b in BUDGETS:
        lines += [f"## Budget = {b}", "",
                  "| Policy | Depth err mean | Depth err median | Res factor "
                  "err | Depth cov@90 | Res cov@90 | Width mean |",
                  "|---|---|---|---|---|---|---|"]
        for name in POLICY_NAMES:
            r = results["policies"][name][str(b)]
            lines.append(
                f"| {name} | {r['depth_error']['mean']:.2f} | "
                f"{r['depth_error']['median']:.2f} | "
                f"{r['res_factor_error']['mean']:.2f} | "
                f"{r['depth_coverage90']:.2f} | {r['res_coverage90']:.2f} | "
                f"{r['depth_interval_width']['mean']:.1f} |")
        lines.append("")
    lines.append(f"Total wall time: {results['meta']['total_wall_s']:.1f} s.")
    (HERE / "results_phase2b.md").write_text("\n".join(lines) + "\n")
    print(f"Wrote results_phase2b.json / .md "
          f"({results['meta']['total_wall_s']:.1f} s)")


if __name__ == "__main__":
    main()
