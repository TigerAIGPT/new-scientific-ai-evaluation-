import json, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#666666", "xtick.color": "#666666", "ytick.color": "#666666", "axes.labelcolor": "#191919",
                     "text.color": "#191919", "figure.dpi": 200, "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6})
O = "/home/claude/revision/out/figs/"
C = {"random": "#257de0", "fixed-grid": "#f47230", "uncertainty": "#00b894", "uncertainty-snr": "#f2a600",
     "static-single": "#ee7fac", "static-eig": "#008a17", "info-gain": "#6a4ce2", "llm-agent": "#ec4647"}
MK = {"random": "o", "fixed-grid": "s", "uncertainty": "^", "uncertainty-snr": "v", "static-single": "P", "static-eig": "X", "info-gain": "D", "llm-agent": "*"}
LB = {"random": "Random", "fixed-grid": "Fixed grid", "uncertainty": "Variance (raw)", "uncertainty-snr": "Variance (noise-normalised)",
      "static-single": "Static, one configuration", "static-eig": "Static, batch design", "info-gain": "Greedy information gain", "llm-agent": "LLM agent"}
B = [10, 15, 25]
A = json.load(open("A/analysis_main.json"))

# ---- A Fig 1: error vs budget, 4-seed mean ± sd; right panel zooms on the informed policies
fig, ax = plt.subplots(1, 2, figsize=(7.4, 3.3), gridspec_kw={"width_ratios": [1, 1]})
for n in C:
    if n == "llm-agent": continue
    m = [A["across"][n][str(b)][0] for b in B]; s = [A["across"][n][str(b)][1] for b in B]
    ax[0].errorbar(B, m, yerr=s, color=C[n], marker=MK[n], ms=5, lw=1.6, capsize=2, mec="white", mew=0.6)
    if n in ("uncertainty-snr", "static-single", "static-eig", "info-gain"):
        ax[1].errorbar(np.array(B) + {"uncertainty-snr": -0.45, "static-single": -0.15, "static-eig": 0.15, "info-gain": 0.45}[n], m, yerr=s,
                       color=C[n], marker=MK[n], ms=6, lw=1.6, capsize=2, mec="white", mew=0.6, label=LB[n])
ax[0].text(25.6, A["across"]["uncertainty"]["25"][0], LB["uncertainty"], va="center", fontsize=8)
ax[0].text(25.6, A["across"]["fixed-grid"]["25"][0] + 0.9, LB["fixed-grid"], va="center", fontsize=8)
ax[0].text(25.6, A["across"]["random"]["25"][0] - 0.9, LB["random"], va="center", fontsize=8)
ax[0].text(25.6, 4.6, "four informed\npolicies (panel b)", va="center", fontsize=8)
ax[0].set_xlim(9, 34); ax[0].set_ylim(0, 38); ax[0].set_xticks(B); ax[1].set_xticks(B); ax[1].set_ylim(0, 9.5)
ax[1].legend(frameon=False, fontsize=8, loc="upper right")
for a, t in zip(ax, ("(a) all policies", "(b) informed policies")): a.set_xlabel("Measurement budget"); a.set_title(t, fontsize=9, loc="left")
ax[0].set_ylabel("Mean depth error (m)"); fig.tight_layout(); fig.savefig(O + "A_fig1.png"); plt.close(fig)

# ---- A Fig 2: value of repeating one configuration, by family
pc = json.load(open("A/rev_probe_coarse.json"))
fam = {"train (shallow, conductive)": pc["select_train"]["means"], "dev (shallow, weak)": pc["select_dev"]["means"],
       "test (deep, weak)": [A["single_test"][str(i)]["mean"] for i in range(16)]}
fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.75))
for a, (t, v) in zip(ax, fam.items()):
    M = np.array(v).reshape(4, 4)          # rows = freq (100..6400), cols = offset (10..80)
    im = a.imshow(M, cmap="Blues_r", vmin=0, vmax=37, origin="lower")
    for i in range(4):
        for j in range(4):
            a.text(j, i, f"{M[i, j]:.1f}", ha="center", va="center", fontsize=7.5, color="white" if M[i, j] < 16 else "#191919",
                   fontweight="bold" if M[i, j] == M.min() else "normal")
    a.set_xticks(range(4), ["10", "20", "40", "80"]); a.set_yticks(range(4), ["100", "400", "1600", "6400"]); a.grid(False)
    a.set_title(t, fontsize=8.5); a.set_xlabel("Offset (m)")
ax[0].set_ylabel("Frequency (Hz)"); fig.tight_layout(); fig.savefig(O + "A_fig2.png"); plt.close(fig)

# ---- B Fig 1: every fold value, by protocol
Rr = "/home/claude/tigeraigpt/new-scientific-ai-evaluation-/spatial-leakage-prospectivity/results/"
S = [20261207, 20261208, 20261209]; D = {s: json.load(open(f"{Rr}results_seed{s}.json"))["protocols"] for s in S}
P = ["random", "block10", "block25", "block50", "buffered25_10"]; PL = ["Random\n5-fold", "Blocks\n10 km", "Blocks\n25 km", "Blocks\n50 km", "25 km +\n10 km buffer"]
fig, ax = plt.subplots(1, 2, figsize=(7.4, 3.1))
for a, m, t in zip(ax, ("roc_auc", "pr_auc"), ("(a) ROC-AUC", "(b) PR-AUC (average precision)")):
    for k, p in enumerate(P):
        for si, s in enumerate(S):
            v = [f[m] for f in D[s][p]["folds"]]
            a.scatter(k + (si - 1) * 0.16 + np.zeros(5), v, s=14, color="#257de0" if p == "random" else "#f47230", alpha=0.75, lw=0, zorder=3)
        mu = np.mean([[f[m] for f in D[s][p]["folds"]] for s in S])
        a.plot([k - 0.33, k + 0.33], [mu, mu], color="#191919", lw=1.6, zorder=4)
    a.set_xticks(range(5), PL, fontsize=7.5); a.set_title(t, fontsize=9, loc="left")
ax[1].axhline(203 / 741238, color="#666666", ls="--", lw=0.9); ax[1].text(4.45, 0.004, "prevalence", ha="right", fontsize=7.5, color="#666666")
ax[0].set_ylim(0.84, 1.0); ax[1].set_ylim(0, 0.2); fig.tight_layout(); fig.savefig(O + "B_fig1.png"); plt.close(fig)

# ---- C Fig 1: agent vs reference policies, shared 120 scenarios, bootstrap 95% CI of the mean
ck = json.load(open("/home/claude/tigeraigpt/new-scientific-ai-evaluation-/llm-acquisition-policy/results/results_run2_checkpoint.json"))
mm = json.load(open("A/rev_main.json"))["test"]["20261207"]; rng = np.random.default_rng(1)
fig, a = plt.subplots(figsize=(5.6, 3.4)); off = {"random": -0.4, "fixed-grid": -0.2, "llm-agent": 0, "static-single": 0.2, "info-gain": 0.4}; ends = {}
for n in ("fixed-grid", "random", "llm-agent", "static-single", "info-gain"):
    m, lo, hi = [], [], []
    for b in B:
        x = np.array([ck[str(i)][str(b)]["depth_error"] for i in range(120)]) if n == "llm-agent" else np.array([r["depth_error"] for r in mm[n]["records"][str(b)]])
        bs = [x[rng.integers(120, size=120)].mean() for _ in range(4000)]; m.append(x.mean()); lo.append(x.mean() - np.percentile(bs, 2.5)); hi.append(np.percentile(bs, 97.5) - x.mean())
    a.errorbar(np.array(B) + off[n], m, yerr=[lo, hi], color=C[n], marker=MK[n], ms=9 if n == "llm-agent" else 5, lw=1.6, capsize=2, mec="white", mew=0.6); ends[n] = m[-1]
for n, dy in (("fixed-grid", 1.2), ("llm-agent", 0.2), ("random", -1.2), ("static-single", 0.9), ("info-gain", -0.9)):
    a.text(26.1, ends[n] + dy, LB[n], va="center", fontsize=8)
a.set_xlim(9, 35.5); a.set_ylim(0, 30); a.set_xticks(B); a.set_xlabel("Measurement budget"); a.set_ylabel("Mean depth error (m)")
fig.tight_layout(); fig.savefig(O + "C_fig1.png"); plt.close(fig)
