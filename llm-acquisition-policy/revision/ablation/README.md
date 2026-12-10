# Second language-model agent experiment: raw data

This folder holds the complete record of the experiment reported as "Agent B" (Claude Fable 5.2 run as a
tool-using agent) in the measurement-selection paper.

## Contents

- `episodes/f_{hint|nohint}_{00..19}.json` — the 40 scored episodes. `hint` is the original prompt, `nohint` the
  prompt with the sentence about repeated measurements removed. Each file has three fields: `i` (index of the
  scenario among the first 20 test-family scenarios of master seed 20261207), `arm`, and `actions` (the 25 action
  indices the agent chose, in order; 0..15 index `ACTIONS` in `em-measurement-selection/em_env.py`).
  Total: 40 episodes, 1,000 decisions.
- `step.py` — the episode driver the agent called. It prints the fixed prompt filled in with the history and the
  posterior summary, and accepts one action per call. The true target is never written to disk.
- `analyze_abl.py` — recomputes every number reported for this experiment from the action logs.
- `abl_results.json` — its output.
- `pilot/pilot_hint_00.json` — one episode played to test the driver before the experiment. It is not used in any
  reported number. The 40 scored episodes were run afterwards as a separate batch.

## Reproducing the reported numbers

    python analyze_abl.py

Observations are not stored because they are a deterministic function of the scenario seed, the per-scenario noise
stream (`1000 + i`) and the action sequence; `analyze_abl.py` replays them.

## What was not saved

Only the chosen actions were logged. The agent's step-by-step text output (its reasoning before each action) and
token counts per episode were not stored; the figure of about 100,000 tokens per episode in the paper is an
estimate from the session, not a logged measurement. Each episode was played by a fresh agent instance that was
instructed to use only `step.py`; that restriction was an instruction, not a technical sandbox.
