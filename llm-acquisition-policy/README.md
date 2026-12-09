# An LLM agent as an acquisition policy

The LLM policy runs in the EM study's environment under the **identical**
protocol as the EM study's Phase 2 (same held-out test family, same scenario
seed 20261207, same budgets {10, 15, 25}, same 3% noise and matched
per-scenario noise streams), so its numbers are directly comparable with
`../em-measurement-selection/results/results_phase2.json`. This folder therefore imports
the EM study's modules — keep `em-measurement-selection/` and `llm-acquisition-policy/` side by side, as in this
repository (the scripts add `../em-measurement-selection` to `sys.path` themselves).

## Layout

- `llm_policy.py` — the LLM agent policy and the three backends
  (`mock`, `openai`, `anthropic`). The Anthropic backend talks to
  `https://api.anthropic.com/v1/messages` with the key taken from the
  `ANTHROPIC_API_KEY` environment variable; the OpenAI backend likewise
  uses `OPENAI_API_KEY`. No key is stored in code.
- `prompt_template.txt` — the exact prompt template used for every call
  (its SHA-256 is recorded in the results metadata).
- `prompt_template_nohint.txt` — a no-hint variant of the prompt (the
  repeat-measurement hint sentence replaced by a plain permission to
  repeat), prepared for an ablation; it has **not been run**.
- `run_paper_c.py` — the experiment runner, with per-episode accounting of
  LLM calls, prompt/completion tokens, parse failures, fallbacks, and USD
  cost. A later patch makes the per-scenario checkpoint record every
  executed action index, each reply text, and which steps needed a retry;
  the published full run predates this patch (see the archival note under
  Results).
- `paired_stats_vs_random.py` — paired comparison of the LLM policy against
  the random baseline on the 120 shared scenarios (paired bootstrap 95% CIs
  and Wilcoxon signed-rank tests per budget).

## How to run

```bash
pip install numpy scipy        # the EM study additionally needs empymod
python run_paper_c.py --backend mock --n 8                 # free pipeline dry-run
export ANTHROPIC_API_KEY=...                               # your own key
python run_paper_c.py --backend anthropic --model claude-sonnet-5 --full
python paired_stats_vs_random.py                           # after a full run
```

Outputs are `results.json` / `results.md` in this folder (the metadata
records backend, model, and prompt hash; mock runs are flagged as pipeline
validation only).

## Cost warning

Real backends cost real money. The published full run — 120 scenarios,
`claude-sonnet-5`, `max_tokens=1024` — cost **≈ US$40** in API charges
(US$39.75 measured). Pilot first with `--n 8` or `--n 30`.

## Results in this release

`results/results_full_run.json` is the full 120-scenario run behind the
paper (LLM depth error 17.13 / 12.92 / 12.80 m at budgets 10/15/25, vs
19.30 / 16.20 / 11.20 m for the random baseline and 6.36 / 5.28 / 4.33 m for
information gain in the EM study). `results/paired_stats_vs_random.json` holds
the paired bootstrap / Wilcoxon output.
`results/results_action_histogram.json` documents a negative archival
finding: the full run did not retain per-step action picks (the runner
never persisted the policy's in-memory transcripts), so no agent action
histogram can be computed from the stored run data; the file records the
evidence for that conclusion and the indirect evidence that remains.
Also included: `results/results_pilot30.json` (30-scenario pilot),
`results/results_validation8.json` (8-scenario validation run) and
`results/results_mock.json` (mock-backend pipeline validation).
