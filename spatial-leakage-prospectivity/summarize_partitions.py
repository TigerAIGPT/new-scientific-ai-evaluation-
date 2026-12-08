"""Aggregate Paper B partition replication (round-2 revision, B1).

For each spatial protocol, compute the fold-mean PR-AUC / ROC-AUC under
seed 20261207 for the ORIGINAL partition (results.json) and the three
shifted partitions (results_partition1..3.json), then report:
  - partition component: mean +/- sd across the 4 partitions (seed fixed);
  - seed component: mean +/- sd across the 3 seeds on the original
    partition (from results.json / results_seed*.json summaries);
  - the inflation of the random estimate over each spatial protocol
    under each partition (seed 20261207), and whether the protocol
    ordering (random > block10 > block25 > block50 ~ buffered) holds
    in every partition.
Output: results_partition_summary.json / .md in the paper-b root.
"""
import json
import os
import statistics as st

HERE = os.path.dirname(os.path.abspath(__file__))
PROTOCOLS = ["block10", "block25", "block50", "buffered25_10"]


def fold_means(path):
    d = json.load(open(path))
    return {k: (v["summary"]["pr_auc_mean"], v["summary"]["roc_auc_mean"])
            for k, v in d["protocols"].items()}


orig = fold_means(os.path.join(HERE, "results.json"))  # seed 20261207
parts = [orig] + [fold_means(os.path.join(HERE, f"results_partition{k}.json"))
                  for k in (1, 2, 3)]

seed_files = ["results.json", "results_seed20261208.json",
              "results_seed20261209.json"]
seed_runs = [fold_means(os.path.join(HERE, f)) for f in seed_files]

out = {"note": "fold-mean AUCs; partition component = sd across 4 grid-origin "
               "partitions at seed 20261207; seed component = sd across 3 seeds "
               "on the original partition",
       "protocols": {}}
for p in PROTOCOLS + ["random"]:
    pr_part = [r[p][0] for r in parts]
    roc_part = [r[p][1] for r in parts]
    pr_seed = [r[p][0] for r in seed_runs]
    entry = {
        "pr_auc_by_partition_seed20261207": [round(x, 4) for x in pr_part],
        "pr_auc_partition_mean": round(st.mean(pr_part), 4),
        "pr_auc_partition_sd": round(st.stdev(pr_part), 4) if len(pr_part) > 1 else 0.0,
        "roc_auc_partition_mean": round(st.mean(roc_part), 4),
        "roc_auc_partition_sd": round(st.stdev(roc_part), 4) if len(roc_part) > 1 else 0.0,
        "pr_auc_seed_mean_orig_partition": round(st.mean(pr_seed), 4),
        "pr_auc_seed_sd_orig_partition": round(st.stdev(pr_seed), 4),
    }
    out["protocols"][p] = entry

# inflation of random over each spatial protocol, per partition (seed 20261207)
infl = {}
for p in PROTOCOLS:
    infl[p] = [round((r["random"][0] / r[p][0] - 1) * 100, 1) for r in parts]
out["inflation_pct_by_partition"] = infl
out["inflation_pct_mean"] = {p: round(st.mean(v), 1) for p, v in infl.items()}
out["inflation_pct_sd"] = {p: round(st.stdev(v), 1) for p, v in infl.items()}

# ordering check per partition (PR-AUC): random > b10 > b25 > b50, buffered
order_ok = []
for r in parts:
    order_ok.append(r["random"][0] > r["block10"][0] > r["block25"][0] >
                    r["block50"][0] and r["buffered25_10"][0] <= r["block25"][0])
out["ordering_random_gt_b10_gt_b25_gt_b50_and_buffered_le_b25"] = order_ok

with open(os.path.join(HERE, "results_partition_summary.json"), "w") as f:
    json.dump(out, f, indent=1)

lines = ["# Paper B partition replication summary (B1)", "",
         "Fold-mean PR-AUC, seed 20261207, by partition (P0 = original):", "",
         "| Protocol | P0 | P1 | P2 | P3 | Partition mean ± sd | Seed mean ± sd (orig. partition) |",
         "|---|---|---|---|---|---|---|"]
for p in ["random"] + PROTOCOLS:
    e = out["protocols"][p]
    vals = " | ".join(f"{x:.4f}" for x in e["pr_auc_by_partition_seed20261207"])
    lines.append(f"| {p} | {vals} | {e['pr_auc_partition_mean']:.4f} ± {e['pr_auc_partition_sd']:.4f} "
                 f"| {e['pr_auc_seed_mean_orig_partition']:.4f} ± {e['pr_auc_seed_sd_orig_partition']:.4f} |")
lines += ["", "Inflation of random over protocol (%), by partition:",
          str(out["inflation_pct_by_partition"]), "",
          "Inflation mean ± sd (%): " + str({k: f"{out['inflation_pct_mean'][k]} ± {out['inflation_pct_sd'][k]}" for k in PROTOCOLS}),
          "", "Ordering holds per partition: " + str(order_ok)]
with open(os.path.join(HERE, "results_partition_summary.md"), "w") as f:
    f.write("\n".join(lines) + "\n")
print("\n".join(lines))
