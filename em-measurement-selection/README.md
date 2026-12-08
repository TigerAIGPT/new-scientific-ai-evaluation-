# Sequential measurement selection in a synthetic EM environment

## Layout

- `em_env.py` — the environment: 1D layered earth with one conductive target
  layer; 16 frequency-domain EM sounding actions (offset × frequency),
  responses computed with `empymod`; scenario generation and the Phase 1
  baseline policies (random, fixed-grid).
- `em_adaptive.py` — grid posterior over (depth, resistivity), the adaptive
  policies (information gain, uncertainty sampling), and the train/test
  scenario families.
- `run_smoke.py` — tiny smoke run of the prototype (random vs fixed-grid).
- `run_phase2.py` — the main experiment (Phase 2).
- `run_phase2_seeds.py` — across-seed replication of the Phase 2 protocol.
- `run_phase3.py` — sensitivity experiments (Phase 3): noise level, model
  mismatch, and further axes reusing the Phase 2 protocol.
- `run_phase2b_baselines.py` — revision baselines under the identical
  Phase 2 protocol: noise-normalised uncertainty sampling
  (predictive variance / expected noise power) and two static-repeat
  policies, (80 m, 6400 Hz) and (80 m, 1600 Hz).
- `run_phase2_multiseed.py` — three-seed replication of the main
  comparison (all seven policies) with per-scenario depth errors and
  paired bootstrap / Wilcoxon statistics for the headline comparisons.
- `make_figs.py` — figures from the results JSONs.

## How to run

```bash
pip install numpy empymod matplotlib
python run_smoke.py            # quick prototype check
python run_phase2.py           # main experiment -> results_phase2.json / .md
python run_phase2_seeds.py     # seed replication -> results_phase2_seeds.json / .md
python run_phase3.py           # sensitivity runs -> results_phase3.json / .md
python run_phase2b_baselines.py    # revision baselines -> results_phase2b.json / .md
python run_phase2_multiseed.py     # 3-seed paired stats -> results_phase2_multiseed.json / .md
python make_figs.py            # figures into figs/
```

`run_phase2.py --quick` and `run_phase3.py --quick` run small validation
versions (8 scenarios). Note the main runs precompute an empymod response
table and are CPU-heavy.

## Protocol and seeds

- Main run: 120 scenarios from the held-out **test** family (target depth
  55–90 m, resistivity 7–20 Ω·m; the train family is disjoint in both),
  budgets {10, 15, 25}, 3% relative observation noise, master seed
  **20261207**; per-scenario noise/policy RNG streams are seeded 1000+i /
  5000+i and matched across policies.
- Replication: `run_phase2_seeds.py` repeats the identical protocol under
  master seeds **20261208, 20261209, 20261210** and summarizes all four seeds
  (mean ± sample SD of per-seed mean depth error).

## Results in this release

`results/` holds the JSON outputs behind the paper's tables:
`results_phase2.json` (headline numbers), `results_phase2_seeds.json`
(four-seed replication), `results_phase3.json` (sensitivity),
`results_phase2b.json` (revision baselines: normalised uncertainty
sampling ties information gain at 7.22 / 5.12 / 4.14 m; the oracle static
policy reaches 6.28 / 4.85 / 5.00 m), and `results_phase2_multiseed.json`
(three-seed replication of all seven policies with paired intervals:
info-gain vs random +12.27 / +10.84 / +7.62 m; vs the oracle static
policy +0.07 / +0.01 / +0.73 m).
