#!/usr/bin/env python3
"""One-episode driver for the prompt ablation. Usage:
   python3 step.py EPDIR            -> print the current state (the fixed prompt, filled in)
   python3 step.py EPDIR --action K -> take measurement K (0..15), then print the next state
Episode identity (scenario index, prompt arm) lives in EPDIR/ep.json; the true target is never written to disk."""
import sys, json, os
import numpy as np
R = __import__("os").path.abspath(__import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "..", "..", ".."))
sys.path.insert(0, R + "/em-measurement-selection"); sys.path.insert(0, R + "/llm-acquisition-policy")
from em_env import ACTIONS, Observation, observe
from em_adaptive import GridPosterior, generate_scenario_family
ep_dir = sys.argv[1]; st_path = os.path.join(ep_dir, "ep.json"); st = json.load(open(st_path))
T = 25
tmpl = open(R + "/llm-acquisition-policy/" + ("prompt_template.txt" if st["arm"] == "hint" else "prompt_template_nohint.txt")).read()
rng_s = np.random.default_rng(20261207)
scen = [generate_scenario_family(rng_s, "test") for _ in range(st["i"] + 1)][-1]
rng = np.random.default_rng(1000 + st["i"])
obs, post = [], GridPosterior(noise_rel=0.03)
for a in st["actions"]:                       # replay: same noise stream as the benchmark
    o = Observation(action=ACTIONS[a], value=observe(scen, ACTIONS[a], rng, noise_rel=0.03)); obs.append(o); post.update_observation(o)
if "--action" in sys.argv:
    if len(obs) >= T: print("EPISODE COMPLETE. Stop."); sys.exit(0)
    try:
        a = int(sys.argv[sys.argv.index("--action") + 1]); assert 0 <= a <= 15
    except Exception:
        print("INVALID ACTION. Give an integer index from 0 to 15."); sys.exit(0)
    o = Observation(action=ACTIONS[a], value=observe(scen, ACTIONS[a], rng, noise_rel=0.03)); obs.append(o); post.update_observation(o)
    st["actions"].append(a); json.dump(st, open(st_path, "w"))
if len(obs) >= T: print("EPISODE COMPLETE. Stop."); sys.exit(0)
hist = "\n".join(f"{k + 1}: action {ACTIONS.index(o.action)} (offset {o.action[0]:.0f} m, {o.action[1]:.0f} Hz) -> Re {o.value.real:+.3e}, Im {o.value.imag:+.3e}" for k, o in enumerate(obs)) or "(none yet)"
md, mr = post.map_estimate(); dl, dh = post.depth_interval(0.90); rl, rh = post.res_interval(0.90)
pb = (f"- Best current estimate (posterior mode): depth {md:.0f} m, resistivity {mr:.1f} ohm-m\n- Posterior mean depth: {post.mean_depth():.1f} m\n"
      f"- 90% credible interval for depth: [{dl:.0f}, {dh:.0f}] m (width {dh - dl:.0f} m)\n- 90% credible interval for resistivity: [{rl:.1f}, {rh:.1f}] ohm-m\n"
      f"- Posterior entropy: {post.entropy():.2f} nats (starts at {np.log(120):.2f} for the uniform prior; lower means more localized)")
print(tmpl.format(budget_total=T, n_done=len(obs), n_remaining=T - len(obs), history_block=hist, posterior_block=pb))
