# EGU General Assembly 2027 — abstract texts (plain text, ready to paste)

Author: Hu Li, Converge AI Group LLC, East Palo Alto, CA, USA

---

## A. Design matters more than adaptivity: a benchmark for sequential geophysical measurement selection

Geophysical surveys are sequential decisions under a measurement budget, but proposed acquisition strategies are rarely compared with simple alternatives under controlled conditions. We present an open simulation environment for sequential measurement selection: localizing a conductive layer in a 1D earth with frequency-domain electromagnetic soundings, with 16 offset–frequency configurations, explicit budget accounting, scenario families with disjoint depth and resistivity bands as a leakage control, and metrics for both error and the calibration of credible intervals.

We benchmark seven policies over four scenario seeds. Greedy Bayesian information gain reaches a mean depth error of 4.4 m at 25 measurements against 12.2 m for random selection. A non-adaptive design that repeats one configuration chosen on a separate training family reaches 4.9 m and captures 93–101% of that improvement; paired intervals for the difference include zero at every budget. The model-based rules earn their place through robustness: the best single configuration differs between scenario families, its empirical selection is nearly a coin flip, and the wrong choice costs up to a factor of two.

Predictive-variance sampling fails completely (35 m, one configuration in 100% of picks) only when the variance is left in physical units under amplitude-proportional noise; expressed in noise units it matches information gain. Greedy information gain is not uniformly best: at 10% noise the single-configuration design beats it by 7 m. Credible intervals fail in two separable ways — grid quantization, which a refined grid repairs (depth coverage 0.55 to 0.96), and background-model error, which it does not.

We conclude that comparisons of acquisition strategies should include a competent static design, state criteria in noise units, and report coverage with its causes separated. Code and per-scenario results are open.

---

## B. Spatial leakage inflates mineral prospectivity scores: a controlled comparison of random and spatial cross-validation

Prospectivity models are usually validated with random splits, although neighbouring cells share geology, geophysical texture and clustered labels. We measure the consequence in an experiment that changes only the geometry of the cross-validation partition. On an open porphyry Cu–Au data set for New South Wales (741,238 one-kilometre cells, 203 deposit-bearing cells), a random forest scores PR-AUC 0.078 under random 5-fold cross-validation and 0.037, 0.029 and 0.020 under 10, 25 and 50 km spatial blocks; a 10 km buffer gives 0.020. ROC-AUC is 0.964 under random folds and 0.962 under 25 km blocks.

The direction of the effect is robust; its size is not tightly determined. With five folds of about 40 positives, a fold-level bootstrap puts the 25 km ratio between 1.6 and 5.1. Replicate block partitions with shifted origins reproduce the gap but not the ordering among block sizes, so the apparent decline with block size in one tiling should not be read as a dose–response relationship.

A second experiment on the source study's published occurrence and grid tables, with 11 independent partitions per protocol, shows the same pattern at much higher prevalence: PR-AUC 0.94 under random folds against 0.70 under 50 km blocks and 0.49 with a buffer, while ROC-AUC stays above 0.96. The random-fold estimate is also deceptively stable across partitions.

The model retains skill under every protocol. What changes is how much of the headline number describes prediction on new ground. We recommend reporting a spatially blocked evaluation, PR-AUC, and fold-level spread.

---

## C. Can a language-model agent choose geophysical measurements? Two agents on one benchmark

We evaluate language-model agents as acquisition policies in an open benchmark for sequential electromagnetic measurement selection. The agent sees the measurement history and a textual posterior summary and picks the next configuration; it has no access to the forward model.

In a 120-scenario run through an API with a fixed prompt, one model performed at the level of random selection (12.8 m mean depth error at 25 measurements against 11.2 m for random and 4.3 m for greedy information gain) and 2.6 times worse than a rule that simply repeats one well-chosen configuration. That rule uses no model at decision time, so the gap is not explained by the missing forward model. Per-step actions were not retained, and the prompt contained advice that is wrong for this task.

In a second experiment a newer model, run as a tool-using agent on 20 of the same scenarios with every action logged, behaved differently: it explored for a few steps and then concentrated on the informative configurations (40% of its first five picks, 96% of its last five), reaching 4.9 m against 13.5 m for random selection on those scenarios. Removing the misleading advice changed its error by less than 1.5 m, with intervals including zero.

The two agents differ in model and interface together, so the contrast is not attributable to either alone. The benchmark separates the two outcomes clearly, and shows that even the successful agent only matches, after an exploration phase, what a one-line rule achieves from the first measurement.
