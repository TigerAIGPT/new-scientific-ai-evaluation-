# EGU General Assembly 2027 — abstract texts (plain text, ready to paste)

Author: Hu Li, East Palo Alto, CA, USA

---

## A. Design matters more than adaptivity: a benchmark for sequential geophysical measurement selection

Geophysical surveys are sequential decisions under a measurement budget, but proposed acquisition strategies are rarely compared with simple alternatives under controlled conditions. We present an open simulation environment for sequential measurement selection: localizing a conductive layer in a 1D earth with frequency-domain electromagnetic soundings, with 16 offset–frequency configurations, explicit budget accounting, scenario families with disjoint depth and resistivity bands as a leakage control, and metrics for both error and the calibration of credible intervals.

We benchmark seven policies over four scenario seeds. Greedy Bayesian information gain reaches a mean depth error of 4.4 m at 25 measurements against 12.2 m for random selection. A non-adaptive design that repeats one configuration chosen on a separate training family reaches 4.9 m and captures 93–101% of that improvement; paired intervals for the difference include zero at every budget. The model-based rules earn their place through robustness: the best single configuration differs between scenario families, its empirical selection is nearly a coin flip, and the wrong choice costs up to a factor of two.

Predictive-variance sampling fails completely (35 m, one configuration in 100% of picks) only when the variance is left in physical units under amplitude-proportional noise; expressed in noise units it matches information gain. Greedy information gain is not uniformly best: at 10% noise the single-configuration design beats it by 7 m. Credible intervals fail in two separable ways — grid quantization, which a refined grid repairs (depth coverage 0.55 to 0.96), and background-model error, which it does not.

A second task version with an absolute noise floor makes the best configuration depend on the target, yet a single well-chosen configuration still beats greedy information gain by up to a factor of two, which measures the margin left for planning methods. Two language-model agents connected through the same interface behaved differently: one performed like random selection, the other learned the informative configurations within about ten steps.

We conclude that comparisons of acquisition strategies should include a competent static design, state criteria in noise units, and report coverage with its causes separated. Code and per-scenario results are open.

---

## B. Spatial leakage inflates mineral prospectivity scores: a controlled comparison of random and spatial cross-validation

Prospectivity models are usually validated with random splits, although neighbouring cells share geology, geophysical texture and clustered labels. We measure the consequence in an experiment that changes only the geometry of the cross-validation partition. On an open porphyry Cu–Au data set for New South Wales (741,238 one-kilometre cells, 203 deposit-bearing cells), a random forest scores PR-AUC 0.078 under random 5-fold cross-validation and 0.037, 0.029 and 0.020 under 10, 25 and 50 km spatial blocks; a 10 km buffer gives 0.020. ROC-AUC is 0.964 under random folds and 0.962 under 25 km blocks.

The direction of the effect is robust; its size is not tightly determined. With five folds of about 40 positives, a fold-level bootstrap puts the 25 km ratio between 1.6 and 5.1. Replicate block partitions with shifted origins reproduce the gap but not the ordering among block sizes, so the apparent decline with block size in one tiling should not be read as a dose–response relationship.

A second experiment on the source study's published occurrence and grid tables, with 11 independent partitions per protocol, shows the same pattern at much higher prevalence: PR-AUC 0.94 under random folds against 0.70 under 50 km blocks and 0.49 with a buffer, while ROC-AUC stays above 0.96. The random-fold estimate is also deceptively stable across partitions.

A third experiment on public U.S. Geological Survey data for Nevada (stream-sediment geochemistry in 8,949 five-kilometre cells against producing sites) shows the same direction with a smaller ratio (in all 11 replicates for blocks of 50 km or more): PR-AUC 0.183 against 0.136 under 100 km blocks for gold, and 0.107 against 0.087 for a group of five critical minerals. The model there is weak, so there is little skill to inflate.

The model retains skill under every protocol. What changes is how much of the headline number describes prediction on new ground. We recommend reporting a spatially blocked evaluation, PR-AUC, and fold-level spread.

---

## C. Credible intervals that survive a wrong background: joint nuisance estimation and survey design in electromagnetic sounding

Bayesian estimates of a buried conductive target from electromagnetic soundings are usually computed with the host structure fixed at an assumed value. In a controlled benchmark for sequential frequency-domain soundings over a layered earth, a 20% error in the assumed background resistivity left point estimates usable but destroyed the uncertainty statements: 90% credible intervals for target depth covered the truth in as few as one case in ten, and refining the estimator grid did not help.

We test the standard remedy, treating the background as a nuisance parameter and marginalising it, and ask what it does to the choice of measurements. A single extra parameter, a common scale on the background resistivities, is added to the grid posterior and compared with the fixed-background estimator on identical data, across eight acquisition designs, nine generator conditions and four scenario seeds, with paired bootstrap intervals.

Joint estimation keeps depth coverage at about 0.95 or above in all 72 combinations of design and error tested (480 episodes each), including four errors outside the nuisance family (one layer only, the weathered-layer thickness, or the target thickness). Under a 20% background error it reduces the mean depth error of a two-configuration design from 18.8 m to 6.5 m; when the assumed background is in fact correct it costs 0.4 m.

The remedy changes which survey is best. Repeating a single configuration, the strongest simple design when the background is known, becomes one of the weakest when it is not (5.0 m to 7.7 m), because one configuration cannot separate the background from the target. Two configurations suffice, and greedy information gain computed on the joint model adds nothing measurable beyond them.

The remedy has limits that the experiments locate. Opposed errors in two layers defeat a one-parameter model (coverage 0.85) and need a second parameter; a true background outside the prior range on the conductive side collapses coverage; and on a more informative task with a noise floor, joint estimation removes the background-induced failure but not a residual under-coverage caused by the posterior grid.

Calibration under model error is achievable at low cost in this setting, provided the survey is designed for the parameters one admits not knowing.
