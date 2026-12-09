"""Shared pieces for the Paper A revision experiments (new baselines)."""
import sys, time
import numpy as np
REPO = __import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "..")
sys.path.insert(0, REPO)
import em_env, em_adaptive
from em_env import ACTIONS, Observation, RandomPolicy, FixedGridPolicy
from em_adaptive import (GridPosterior, UncertaintySamplingPolicy, GreedyInfoGainPolicy,
                         _PosteriorPolicy, response_table, generate_scenario_family)
from run_phase3 import observe_nominal, make_observe_perturbed

BUDGETS = [10, 15, 25]
NA = len(ACTIONS)


class NormalizedUncertaintyPolicy(_PosteriorPolicy):
    """Uncertainty sampling with the predictive variance expressed in noise units.

    Noise in this environment is relative (std = noise_rel*|y|), so the
    comparable quantity is the posterior variance of the predicted response
    divided by the noise variance at the predicted mean response.
    """
    name = "uncertainty-snr"

    def select(self, observations):
        self._sync(observations)
        p = self.posterior.probs()
        t = self.posterior.table
        ez = p @ t
        var = np.maximum(p @ (np.abs(t) ** 2) - np.abs(ez) ** 2, 0.0)
        score = var / (self.posterior.noise_rel ** 2 * np.abs(ez) ** 2)
        return ACTIONS[int(np.argmax(score))]


class SequencePolicy:
    """Non-adaptive policy following a precomputed action-index sequence."""
    def __init__(self, seq, name="static"):
        self.seq, self.step, self.name = list(seq), 0, name

    def select(self, observations):
        a = self.seq[self.step % len(self.seq)]
        self.step += 1
        return ACTIONS[a]


def static_eig_sequence(noise_rel, T=25, n_mc=600, seed=4242):
    """Non-adaptive (batch) Bayesian design under the uniform grid prior.

    Greedy in sequence position but data-independent: at each position pick the
    action minimizing the prior-expected posterior entropy given the actions
    already placed, with outcomes simulated from n_mc prior draws.
    """
    rng = np.random.default_rng(seed)
    tab = response_table()
    nc = tab.shape[0]
    th = rng.integers(nc, size=n_mc)
    chi2 = np.zeros((n_mc, nc))
    seq = []

    def sim(a):
        mu = tab[th, a]
        sig = noise_rel * np.abs(mu) / np.sqrt(2)
        y = mu + sig * (rng.standard_normal(n_mc) + 1j * rng.standard_normal(n_mc))
        return np.abs(tab[None, :, a] - y[:, None]) ** 2 / (noise_rel * np.abs(y[:, None])) ** 2

    def ent(c):
        z = -0.5 * (c - c.min(axis=1, keepdims=True))
        w = np.exp(z); p = w / w.sum(axis=1, keepdims=True)
        return float((-(p * np.log(np.maximum(p, 1e-300))).sum(axis=1)).mean())

    for _ in range(T):
        # average two outcome draws per action to steady the argmin
        scores = [np.mean([ent(chi2 + sim(a)) for _ in range(2)]) for a in range(NA)]
        a = int(np.argmin(scores))
        chi2 = chi2 + sim(a)
        seq.append(a)
    return seq


def make_policy(name, rng_policy, noise, static=None):
    if name == "random": return RandomPolicy(rng_policy)
    if name == "fixed-grid": return FixedGridPolicy()
    if name == "uncertainty": return UncertaintySamplingPolicy(noise_rel=noise)
    if name == "uncertainty-snr": return NormalizedUncertaintyPolicy(noise_rel=noise)
    if name == "info-gain": return GreedyInfoGainPolicy(rng_policy, noise_rel=noise)
    if name.startswith("single:"): return SequencePolicy([int(name.split(":")[1])], name)
    if name in static: return SequencePolicy(static[name], name)
    raise ValueError(name)


def run_episode(scen, policy, rng_noise, observe_fn, obs_noise, est_noise):
    obs, post, out, acts = [], GridPosterior(noise_rel=est_noise), {}, []
    for step in range(1, max(BUDGETS) + 1):
        action = policy.select(obs)
        o = Observation(action=action, value=observe_fn(scen, action, rng_noise, obs_noise))
        obs.append(o); acts.append(ACTIONS.index(action)); post.update_observation(o)
        if step in BUDGETS:
            d, r = post.map_estimate()
            dl, dh = post.depth_interval(0.90); rl, rh = post.res_interval(0.90)
            out[step] = dict(
                depth_error=abs(d - scen.target_top),
                postmean_depth_error=abs(post.mean_depth() - scen.target_top),
                res_factor_error=float(np.exp(abs(np.log(r / scen.target_res)))),
                depth_covered=bool(dl <= scen.target_top <= dh),
                res_covered=bool(rl <= scen.target_res <= rh),
                depth_interval_width=dh - dl)
    return out, acts


def run_condition(scenarios, names, observe_fn=observe_nominal, obs_noise=0.03,
                  est_noise=0.03, static=None):
    """Per-scenario records for each policy; RNG streams matched (1000+i / 5000+i)."""
    res = {}
    for name in names:
        t0 = time.time()
        recs = {b: [] for b in BUDGETS}; actions = []
        for i, sc in enumerate(scenarios):
            pol = make_policy(name, np.random.default_rng(5000 + i), est_noise, static or {})
            ep, acts = run_episode(sc, pol, np.random.default_rng(1000 + i), observe_fn,
                                   obs_noise, est_noise)
            for b in BUDGETS: recs[b].append(ep[b])
            actions.append(acts)
        res[name] = dict(records={str(b): recs[b] for b in BUDGETS}, actions=actions,
                         wall_per_episode=(time.time() - t0) / len(scenarios))
    return res


def scenarios_for(seed, family, n=120):
    rng = np.random.default_rng(seed)
    return [generate_scenario_family(rng, family) for _ in range(n)]


def agg(recs):
    f = lambda k: np.array([r[k] for r in recs], float)
    return dict(mean=float(f("depth_error").mean()), median=float(np.median(f("depth_error"))),
                postmean=float(f("postmean_depth_error").mean()),
                res=float(f("res_factor_error").mean()),
                dcov=float(f("depth_covered").mean()), rcov=float(f("res_covered").mean()),
                width=float(f("depth_interval_width").mean()))
