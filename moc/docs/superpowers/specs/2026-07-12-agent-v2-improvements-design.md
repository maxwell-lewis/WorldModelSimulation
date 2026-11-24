# Agent v2 Improvements — Design

**Date:** 2026-07-12
**Status:** Approved in discussion ("yes, begin implementation")
**Goal:** Close the mechanical-waste gaps the pilot traces exposed, so the seeded agent can contest BO-warm on sims-to-feasible. Three improvements, all buildable and testable offline; validated on haiku (quota constraint), sonnet drip later.

## Motivating trace evidence (results/transfer/runs*, 2026-07-03..12)

- Sonnet edited the "run this EXACT config first" seed in 6/6 reps; haiku sometimes wandered — prompt adherence is unreliable, so seeding must be mechanical.
- Sonnet burned 5–15 sims/run manually line-searching the keep-out boundary (safe→violate→back-off oscillation visible in every near trace).
- Haiku re-ran near-identical configs and died on the 30-turn cap with 25–44 of its 50 sims unused; prompt-level anti-repetition (workflow item 9) demonstrably failed.

## Deliverables

### 1. `agent_seeded_auto` condition (mechanical seed-first)

New condition in `experiments/transfer_lib.py` (existing conditions unchanged — past batteries stay comparable):
- After enforcement is installed, the harness itself runs the banked seed config as counted sim #1 by invoking the `lbg_simulate` skill module directly (same pinned path the agent uses; result cached under a real `run_id`).
- The agent's extra system prompt gets the seed config JSON, the sim-#1 metrics, and the `run_id` ("already run for you — diagnose and adapt; do not re-run it"), plus the frozen reasoning block (same retrieval as `agent_frozen_reasoning`).
- Seed selection logic identical to `agent_frozen_reasoning_seeded` (nearest reasoning entry's train_scenario → `train_best_configs.json`, fallback first entry).

### 2. Budget + duplicate feedback at the tool layer

- `agent/loop.py` gains module global `result_annotator: Callable[[dict], dict] | None`; when set, every tool result dict passes through it before JSON-serialization to the model.
- `experiments/study_lib.py` `install_enforcement` sets it to append `{"budget": {"sims_used", "sim_cap", "turns_used"}}` (+ `"note"` on duplicates, below) from the run's Recorder.
- Duplicate guard in `_make_pinned_simulate`: exact-match config (the 10 BOUNDS params) against the run's own history returns the cached `(logs, score)` WITHOUT consuming a sim; the annotator marks the next result `"note": "duplicate config — cached result returned, no sim consumed"`. Duplicates were previously counted; v2 conditions are analyzed separately so no comparability break.
- `_SYSTEM_PROMPT` (agent/loop.py) gains two sentences telling the model the `budget` field exists and that duplicate configs return cached results.

### 3. `refine_to_boundary` skill (`skills/refine_to_boundary/`)

- `run(config_safe: dict, config_violating: dict, n_steps: int = 4)` — linear interpolation between the two configs in raw parameter space; binary search on the feasibility boundary (`d_BG >= 80`); every probe is a counted sim through the pinned path (`simulate` imported inside `run()` so enforcement binds).
- Returns best keep-out-safe probe: config, `d_BL_min`, `d_BG_min`, `score`, `run_id` (cached full log), plus the probe history.
- Integer param (`Kkoz`) rounds at each probe; params identical in both endpoints stay fixed.
- Added to the `tactician` and `tuner` skill subsets (`agent/specialists.py`); auto-discovered for the generalist.

## Non-goals

- No surrogate/EI skill (option #4) — separate decision after v2 results.
- No changes to `oracle/evaluate.py`, `bo/run_bo.py`, `lbg_core/`, `skills/lbg_simulate/` (frozen contract; roundtrip gate must stay |Δ|=0).
- No re-run of v1 conditions; v2 = new condition names only.

## Testing

- `tests/test_agent_offline.py`: new flow asserting `result_annotator` is applied to tool results.
- `tests/test_scenario_pinning.py`: extended — duplicate config returns cached result without incrementing `sim_count`; budget fields present under enforcement.
- New `tests/test_refine_skill.py`: offline, under enforcement — returns a safe config, consumes ≤ n_steps sims, respects the sim cap (SimBudgetExceeded propagates).
- New offline check for `agent_seeded_auto`: fake SDK query captures `options.system_prompt`; assert seed metrics + run_id present and `rec.sim_count == 1` before the first agent turn.
- Full suite + roundtrip |Δ|=0 before battery.

## Validation battery

`run_logs/pilotA2_battery.sh`: `agent_seeded_auto`, haiku, reps 0–4 × {near, mid, far}, sequential, checkpointed. Success bar (informal, haiku): conversion rate on near/far above v1 seeded haiku (2/5); far sims-to-feasible median ≤ 5. Sonnet drip deferred until quota allows.
