# Calibration under background error: experiments

Code and per-scenario results for "Credible Intervals That Survive a Wrong Background".

- `study3.py EXP [NPROC]` runs one experiment and writes `study3_EXP.json`:
  `rep` (main: 9 generator conditions x 8 designs x 4 seeds), `two` (two nuisance parameters), `range` (range and
  resolution of the nuisance prior), `fine` (refined target grid), `floor` and `floorfine` (noise-floor task, standard
  and refined grid). Run times on two cores: about 7 min, 2 min, 15 s, 14 min, 15 min and 21 min.
- `study3_EXP.json.gz` are the results used in the paper (`gunzip -k` to read them). For every design, generator
  condition, seed and scenario they hold, per estimator: depth error of the posterior mode, depth-interval coverage,
  depth-interval width, resistivity-interval coverage, and depth error of the posterior mean.
- `make_figures.py` draws Figures 1 and 2 from `study3_rep.json`.
- `run_d.py`, `joint_bg.py`, `run_d.json` are the first version of the main experiment (six designs, four seeds for
  three conditions only). `study3.py rep` reproduces its numbers for the cells they share and supersedes it.

All runs are deterministic. Requires numpy and empymod 2.6.1.
