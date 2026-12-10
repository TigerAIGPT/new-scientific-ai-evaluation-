"""Figures 1 and 2 of the calibration paper, from study3_rep.json (plain matplotlib). Usage: python make_figures.py [OUT_DIR]"""
import json, os, sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = sys.argv[1] if len(sys.argv) > 1 else HERE
plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False, "axes.titlelocation": "left", "savefig.dpi": 400, "savefig.bbox": "tight"})
import gzip
_p = os.path.join(HERE, "study3_rep.json")
R = (json.load(open(_p)) if os.path.exists(_p) else json.load(gzip.open(_p + ".gz", "rt")))["res"]
def A(g, p, e, k):
    r = R[f"{g}|{p}"]["scores"]; return np.array([[row[k] for row in r[s][e]] for s in sorted(r)], float)
GL = [("nominal", "none (nominal)"), ("bg x0.9", "all layers ×0.9"), ("bg x1.1", "all layers ×1.1"), ("bg x0.8", "all layers ×0.8"), ("bg x1.2", "all layers ×1.2"),
      ("host only x0.8", "host only ×0.8"), ("weathered only x1.25", "weathered only ×1.25"), ("weathered 15->12 m", "weathered 15 → 12 m"), ("target 8->10 m", "target 8 → 10 m")]
PL = [("static-1", "one configuration"), ("static-2", "two configurations"), ("static-4", "four configurations"), ("batch-fixed", "batch design, fixed model"),
      ("batch-joint", "batch design, joint model"), ("ig-joint", "greedy IG, joint model")]
CF, CJ = "#8a8a8a", "#1f5fa8"
fig, axs = plt.subplots(1, 2, figsize=(6.9, 3.0), sharey=True, gridspec_kw=dict(wspace=0.08)); y = np.arange(len(GL))[::-1]
for ax, (pol, ttl) in zip(axs, [("static-1", "one repeated configuration"), ("static-2", "two alternating configurations")]):
    cf = [A(g, pol, "fixed", 1).mean() for g, _ in GL]; cj = [A(g, pol, "joint", 1).mean() for g, _ in GL]
    for yi, a, b in zip(y, cf, cj): ax.plot([a, b], [yi, yi], color="#c9c9c9", lw=1.2, zorder=1)
    ax.scatter(cf, y, s=26, color=CF, zorder=3, label="background fixed"); ax.scatter(cj, y, s=26, color=CJ, zorder=3, label="background estimated jointly")
    ax.axvline(0.90, color="#444444", lw=0.8, ls=(0, (4, 3)), zorder=0); ax.set_xlim(-0.03, 1.04); ax.set_ylim(-0.6, len(GL) - 0.4)
    ax.set_xlabel("coverage of the 90% depth interval"); ax.set_title(ttl)
axs[0].set_yticks(y); axs[0].set_yticklabels([l for _, l in GL]); axs[0].set_ylabel("error in the data generator")
axs[0].text(0.885, -0.45, "nominal 0.90", ha="right", va="bottom", fontsize=7, color="#444444"); axs[0].legend(loc="center left", bbox_to_anchor=(0.02, 0.36), handletextpad=0.3)
for ax, l, dx in zip(axs, "ab", (-0.62, -0.06)): ax.text(dx, 1.02, l, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")
fig.savefig(os.path.join(OUT, "fig_c1.png")); plt.close(fig)
fig, axs = plt.subplots(1, 3, figsize=(6.9, 2.5), sharey=True, gridspec_kw=dict(wspace=0.08)); yy = np.arange(len(PL))[::-1]
for ax, (g, ttl) in zip(axs, [("nominal", "background correct"), ("bg x0.8", "background ×0.8"), ("bg x1.2", "background ×1.2")]):
    for e, c, off in (("fixed", CF, 0.14), ("joint", CJ, -0.14)):
        mu = [A(g, p, e, 0).mean() for p, _ in PL]; sdv = [A(g, p, e, 0).mean(axis=1).std(ddof=1) for p, _ in PL]
        ax.errorbar(mu, yy + off, xerr=sdv, fmt="o", ms=4.5, color=c, lw=1.0, capsize=0, label=e)
    ax.set_title(ttl); ax.set_ylim(-0.6, len(PL) - 0.4); ax.set_xlim(0, 22.5); ax.set_xlabel("mean depth error (m)")
axs[0].set_yticks(yy); axs[0].set_yticklabels([l for _, l in PL]); axs[0].legend(loc="center right", title="background", handletextpad=0.2)
for ax, l, dx in zip(axs, "abc", (-0.95, -0.06, -0.06)): ax.text(dx, 1.02, l, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")
fig.savefig(os.path.join(OUT, "fig_c2.png")); plt.close(fig)
