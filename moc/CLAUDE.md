# CLAUDE.md — moc/ (Mixture-of-Claws agent stack)

Guidance for Claude Code when working in `moc/`. The workspace-level
`../CLAUDE.md` still governs the Rust crates.

## What this is

The Mixture-of-Claws study, moved here from `~/Downloads/MetaAgentTest`: can
an LLM meta-agent with domain skills (a router over tactician / tuner /
geometer specialists, plus a persistent playbook) tune the Bandit's MPC + ECBF
controller as sample-efficiently as CMA-ES and BO? All three go through the
same `oracle/evaluate.py::evaluate()` path. Headline metric:
simulations-to-feasible.

Three things changed in the move:

1. **The simulator is Rust.** `lbg_core/simulate.py`, `dynamics.py` and
   `cbf.py` are thin front ends over `crates/lbg-moc` (MPC, ECBF, closed loop)
   and `crates/lbg-policies` (the guards), imported as the `lbg` module. The
   Python API (`Params`, `Logs`, `simulate`) is unchanged.
2. **The Lady is passive**: no thrust, she drifts under HCW. The original
   study froze her (`lady_static=True`); that and `lady_impulse_prob > 0`
   now raise. With L0 = (800, 200, -50) at rest she drifts ~1.4 m/s
   along-track, so the scenarios are harder than the archived ones.
3. **The LLM is a local Ollama model** (`agent/llm_backend.py`), default
   `RefinedNeuro/qwen3.8-27b-noslop:q2_k_m`. No API key.

## Environment & commands

`moc/.venv` (separate from the repo-root world-model venv, which pins torch):

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
# the simulator module, from the repo root:
(cd ../crates/lbg-py && maturin build --release -o /tmp/w) && .venv/bin/pip install --force-reinstall /tmp/w/lbg-*.whl
```

Rebuild and reinstall the wheel after any change under `crates/lbg-moc` or
`crates/lbg-policies`. Ollama must be running (`ollama serve`) for live
agent runs; the offline tests do not need it.

Backend knobs (env): `MOC_MODEL`, `OLLAMA_HOST` (default
`http://localhost:11434`), `MOC_NUM_CTX` (32768), `MOC_THINK` (`1` enables
thinking; off by default, on for `agent/reflection.py`), `MOC_TEMPERATURE`
(0.2), `MOC_LLM_TIMEOUT` (600 s).

Context fitting: past `num_ctx` Ollama silently drops the *oldest* messages,
user prompt included, and qwen then 500s with "no user query found in
messages" (6 of 8 errors in the 2026-11-23 imagine pilot). `llm_backend`
now trims client-side before every call (`fit_context`): once the estimate
passes `num_ctx - 4096`, it trims to 60% of that, stubbing old tool results
oldest-first (newest 2 spared), then dropping whole old turns; system and user
prompt never touched. Estimate = digits as 1 token each (qwen splits digits)
plus other chars / 3.5 (errs ~10-20% high vs measured prompts). An HTTP 500
gets one retry, after a harder trim when anything can be trimmed (a 500 can
also be a malformed tool call, which a resample usually fixes). Test:
`tests/test_llm_context_fit.py`.

Tests are plain scripts (no pytest):

```bash
.venv/bin/python tests/test_oracle_agent_roundtrip.py   # gate: oracle <-> skill |Δ|=0 (needs oracle_results/summary.json)
.venv/bin/python tests/test_agent_offline.py            # agent loop + real backend loop, scripted model, no network
.venv/bin/python tests/test_router_offline.py
.venv/bin/python tests/test_scenario_pinning.py         # agent can only tune the Bandit MPC
.venv/bin/python tests/test_sweep_parameters.py
for t in tests/test_*.py; do .venv/bin/python $t; done  # everything
```

Rust side (from the repo root, release only — the parity test runs twelve
900 s sims): `cargo test --release -p lbg-moc -p lbg-policies`.

Pipeline (oracle -> BO -> agent):

```bash
.venv/bin/python experiments/run_oracle.py --scenario all --budget 2000
.venv/bin/python experiments/run_bo.py --scenario all --opt_seeds 5 --budget 300
.venv/bin/python experiments/run_agent.py "The guard is a pd guard. Intercept Lady within 5 meters while keeping d_BG above 80m." --no-playbook
.venv/bin/python experiments/launch_study.py --mode pilot --max-parallel 2
```

Main study (250 cells, imagine off, ~11 h): `experiments/run_main_study.sh`,
run detached (`setsid nohup moc/experiments/run_main_study.sh >/dev/null 2>&1 &`),
log `results/main_study.log`. It starts Ollama if needed, launches
`--mode full --max-parallel 2 --skip-existing` and runs `analyze_study.py` at
the end. Rerunning it resumes. `launch_study.py` refuses to start without
Ollama, stops starting cells after an infrastructure error (connection
refused / server died / timeout; earlyoom prefers killing Ollama) and exits 2;
those records count as not done. E chains go first (longest jobs). Use
`--max-parallel 2`: 4 was slower per cell (GPU serialises the LLM) and ran
the machine out of memory. Pilot results: `results/*_pilot1`, `*_pilot2`.

Playbook (condition E): `agent/mixture.py` saves only when a run's *last*
sim succeeded, and never when the run hits the sim cap (the cap exception
leaves `run_mixture` first), so in the pilots most E chains kept an empty
playbook. Since 2026-11-24 `study_lib.run_one_cell` saves the run's best
feasible sim (`playbook_fallback_entry`) whenever mixture saved nothing;
records carry `playbook_fallback_saved`. The pilots ran without this, so
their E numbers are not comparable. Test: `tests/test_playbook_fallback.py`.

One `simulate()` is ~1.5-5 s in Rust (was ~9 s in Python).

## Architecture

- `oracle/evaluate.py` — `BOUNDS`, `SCENARIOS`, `evaluate()`, score
  `d_BL_min**2 + 1e6/(d_BG_min + 0.1)`. The `lbg_simulate` skill schema is
  derived from `BOUNDS`.
- `lbg_core/` — Rust front end + `run_cache.py`, `playbook_memory.py`,
  `obs_log.py` (still Python).
- `agent/` — `llm_backend.py` (Ollama, with the Claude Agent SDK's names and
  message shapes, so tests patch `agent.loop.query` / `agent.llm_backend.chat`),
  `loop.py`, `router.py`, `specialists.py`, `mixture.py`, `reflection.py`.
- `skills/` — `SKILL.md` + `skill.py` per skill; `mpc_solve` calls
  `lbg.moc_mpc_step`.

## Numerics you should know before touching the simulator

- The MPC QP is strictly convex but nearly flat along some control
  directions (tiny `wU` against a large tracking cost; cond(H) up to ~1e11 at
  `wKOZ = 1e10`). The original OSQP at 1e-3 moved a 900 s trajectory by up
  to ~86 m. OSQP at 1e-9 still fails some steps, and so does quadprog. The
  Rust solve is Clarabel followed by a primal active-set refinement to the
  exact optimum (`crates/lbg-moc/src/mpc.rs`); it succeeded on every step
  tested, and matches quadprog to ~5e-10 (median) wherever quadprog succeeds.
- Parity vs the Python original (passive Lady, quadprog MPC):
  `crates/lbg-moc/tests/python_parity.rs` + `tests/fixtures/moc_reference.json`
  (regenerate with `tests/fixtures/gen_moc_fixtures.py`). Bandit tracks agree
  within 1 cm over 900 s on all 12 runs.
- `lqdg_hybrid` here is the MoC law: the Rust guard with
  `closing_threshold = 0.5`, engage 200 / 300 m and a frozen prediction mode,
  set by `crates/lbg-moc/src/guards.rs`. The world-model guard bank keeps the
  Rust defaults (no gate, 250 / 350 m).
- `hj_reachability` is the mock-value-function guard only.

## Efficiency targets (shared by oracle, BO and the agent study)

`simulate()` stops a run on the first step with d_BL < 1 m, so a d_BL_min
below 1 m is only where the last 0.2 s step landed. Never rank configs by it.
The original targets did (BO: oracle best d_BL × 1.05; study: d_BL ≤ 0.5 m)
and were unreachable noise with the passive Lady.

- **capture** = `oracle.evaluate.is_capture`: d_BL_min < 1 m AND d_BG_min ≥ 80 m.
  Study `sims_to_target`, BO `sims_to_capture`, oracle `sims_to_first_capture`.
- **d_BG target** = capture AND d_BG_min ≥ 0.95 × the oracle's best capture
  clearance (`best_capture_d_BG_min` in `oracle_results/summary.json`).
  Study `sims_to_dBG_target`, BO `sims_to_dBG_target`.
- All `sims_to_*` are 1-based simulation counts.
- Re-score saved runs without simulating: `python -m oracle.recompute_stats`,
  then `python experiments/run_bo.py --rescore`. Test:
  `tests/test_capture_targets.py`.
- The constrained objective ranks captures by clearance (0.5·80/d_BG < 1),
  then non-captures by d_BL (≥ 1). Before 2026-11-22 it minimised d_BL
  everywhere, so after capture CMA-ES/BO chased landing noise; results
  from that objective are not comparable.

## The `imagine` skill (optional study factor)

`skills/imagine/` runs `../train/imagine.py` under the repo-root venv (torch)
as a subprocess: the world-model planner flies the pinned scenario against a
learned Guard model the agent picks (pd, lqdg, lqdg_defender, sentinel,
lqdg_hybrid, zem_dg) and returns a **predictor** summary, no waypoints:
predicted outcome plus a Guard threat timeline (`min_d_GB_m`, `t_min_d_GB_s`,
`d_BL_at_min_d_GB_m`, `max_closing_speed_GB_mps`, `t_first_inside_m` at
300/150/80 m). The agent turns that into tactic and MPC/ECBF settings. The
full CLI output (waypoints, sampled path, checkpoint sha) goes only to
`Recorder.imagine_log`, never to the agent.
It is `optional: true`: loaded only when `MOC_OPTIONAL_SKILLS` contains
`imagine` (`launch_study.py --imagine` / `run_one_agent_cell.py --imagine`
set it; `launch_study.py --imagine` suffixes both the out and logs dirs
(`results/agent_runs_imagine`, `results/agent_logs_imagine`), and
`run_one_agent_cell.py --imagine` defaults its out dir the same way; analyse
with `analyze_study.py --agent-dir results/agent_runs_imagine`). Own budget:
5 calls per run, never counted as sims; identical calls are cached free,
`truncated` results are not cached (a repeat runs again and counts). Records carry `imagine_enabled`, `imagine_calls`, `imagine_wall_s` and
`imagine_log`. Env: `LBG_TRAIN_PYTHON` (default `../.venv/bin/python`).
Effort `quick` (default) takes ~80 s wall for a ~270 s imagined capture
alone, ~110-150 s with six running at once; `normal` ~110 s alone. Deadline
240 s, subprocess timeout 300 s, so load does not change results (a 100 s
deadline truncated every call under 6-way contention). Four
MoC scenario Guards are outside the learned bank (defender alpha 0.3, alpha
0.7, gated hybrid, hj): that mismatch is part of the experiment. End-to-end
check: the imagined outcome matched the real closed loop. For lqdg `t_end`
matched exactly and min d_GB was within 2.3 m; for pd the outcome matched but
the real Guard came 57 m closer and capture took 491 s vs 272 s. Lady-relative
waypoints could not carry the plan into MoC, hence the predictor-only output.
Spec:
`../docs/superpowers/specs/2026-11-23-imagine-skill-design.md`.

## Supervisory live arm (`live/`)

The agent supervises ONE live 900 s flight instead of tuning offline. The
Rust `Session` (`crates/lbg-moc/src/session.rs`, `lbg.MocSession`) is the
`simulate()` loop one step at a time. `simulate()` is a Session wrapper, and
a segmented flight is bit-identical to it
(`crates/lbg-moc/tests/session.rs`, golden in
`tests/fixtures/moc_session_golden.json`).

How a flight runs:
- The router picks a specialist; that specialist flies the whole flight, with
  no playbook. It gets the live bias variant (`LIVE_BIAS` in
  `live/live_lib.py`), not the offline-tuning bias.
- Tools: `set_controller` (the 10 knobs + waypoints), `continue_flight`
  (20-120 s plus edge-triggered guard/lady/cbf stops), `hcw_propagate`,
  `analyze_geometry`, `mpc_solve`, `safety_check`, and in the imagine arm
  `imagine` from the current state (8 calls, 60-180 s horizon, quick).
- No oracle sim mid-flight.
- Caps: 4 turns per checkpoint (then auto-continue 60 s), 25 checkpoints,
  75 turns.
- Triggers fire on per-step downward crossings of their thresholds (edge, not
  level), so a threshold already crossed does not re-stop the flight.
- Input limits: at most 10 waypoints, each |coord| <= 2000 m, `wp_radius`
  1-200 m; a non-finite `next_s` becomes 60. Bad input is rejected as a tool
  error, not a crash.

Records: `results/live_runs[_imagine]/{scen}__live[_imagine]__rep{r}.json`.
Besides the outcome fields they carry `tool_trace` (per tool step: turn,
tool, ok) and `unknown_tool_calls` (calls to names outside the registry; should
be 0). A failed flight leaves a minimal record (scenario, arm, rep,
specialist, error, elapsed_s); the analysis skips those, and `launch_live.py`
re-runs them on `--skip-existing` when the error is an infra error.
Overnight driver: `setsid nohup moc/live/run_live_chain.sh >/dev/null 2>&1 &`
waits for the main study (exit 4 after 16 h, exit 5 if it did not end rc=0),
starts Ollama, flies two smoke flights in parallel (`lqdg_hybrid` rep 0, imagine
and plain, into `results/live_smoke[_imagine]`, outside the analysis), and sets
`MOC_LIVE_CHECKPOINT_CAP=15` if the median smoke flight exceeds 600 s and
`MOC_LIVE_IMAGINE_HORIZON=90` if the median imagine call exceeds 60 s (exit 6 on
a smoke error), writes them to `results/live_settings.env` (which
`run_live_study.sh` sources, so a manual resume flies the same caps), then execs
`run_live_study.sh`. Both env vars are recorded
in each record (`checkpoint_cap`, `imagine_horizon_default_s`). Each flight has
a 5400 s wall bound (killed, no record, re-run on resume); LLM server errors
(`HTTPError`, `RuntimeError: ollama`) abort the queue like infra errors.
Run: `setsid nohup moc/live/run_live_study.sh >/dev/null 2>&1 &` (refuses
while the main study runs); analysis `live/analyze_live.py` ->
`results/LIVE_REPORT.md`. Venv: `.venv-live` (a copy of `.venv` with the
session-enabled wheel). Tests: `tests/test_live_*.py`,
`tests/test_imagine_live.py`, `tests/test_launch_live.py`. Spec:
`../docs/superpowers/specs/2026-11-24-supervisory-live-control-design.md`.

### Opus pilots, notes and blind Guards (`live/fly_cli.py`)

Since 2026-11-25 the live flights are flown by Opus 5.5 Claude Code subagents
through `live/fly_fast.sh` (a wrapper over `fly_cli.py`: check-ins 20-30 s,
cap 32); Ollama stays off. `fly_cli.py` replays the flight from t = 0 on every
call, so a state file is the whole flight. Results and tables:
`live/compare_models.py` -> `results/LIVE_MODELS_REPORT.md`; figures:
`live/plot_live.py` -> `results/figures/live_*.{png,pdf}` (`live_paths` draws two flights
of one start from `results/figures/live_paths_traces.json`, replayed from state files;
`live_freeflight` draws the abstract's free-flight test from `live_freeflight_traces.json`).
The manuscript is built by `paper/build_paper.py` and its three drawn diagrams by
`paper/draw_diagrams.py` (see `paper/README.md`); the figure house style is set at the top of `plot_live.py`.
`live/delta_v.py` replays every blind record from its check-in log (all reproduce exactly) and writes
`results/live_delta_v.json`. `live/sign_check.py` flies the same set under a controller variant and
writes what changed: `LBG_MOC_ECBF_GUARD_SIGN=+1` selects the derived sign of the Guard term in the
filter (`ecbf_guard_sign` in `crates/lbg-moc/src/session.rs`, `results/live_sign_check.json`), and
`LBG_MOC_KOZ_ROW=barrier` the first-order barrier form of the MPC keep-out row (`koz_row_is_barrier`
in `crates/lbg-moc/src/mpc.rs`, `results/live_koz_check.json`). Both default off, so the Python
parity tests and every recorded flight use the inherited code; neither changes any outcome. The notes files
the pilots read are kept in `results/live_notes/` (see its README). The flight
records the report reads (`results/live_runs`, `live_runs_fast`,
`live_runs_claude*`) are tracked as data; other `live_runs*`, logs and smoke
runs stay gitignored.

- `LiveSession(scenario, ic_seed)` shifts the Lady and Guard start (up to
  150 m per axis), so a copied command timeline does not transfer. The pinned
  layout has the Guard 440-750 m behind the Bandit; `geometry="between"`
  (`prompt --geometry between`, needs a seed) starts it on the Bandit-Lady
  line instead. Seeds 1-8 fed the first notes edition and 9-20 the second;
  use seeds 21 and above for a start no notes file has seen.
- Live-only Guards (`live/session.py`, `LIVE_SCENARIOS`; not in the oracle, BO
  or the config-only study): `sentinel`, `zem_dg`, and `switch_*`, which fly
  one law and then another after a time or Bandit-Lady range trigger
  (`SwitchingGuard` in `crates/lbg-moc/src/guards.rs`, one-way).
- `prompt --blind` hides the scenario and the Guard law. Blind pilots also get
  `guard_fit` (observed Guard thrust against the five study laws, per time
  window; `live/guard_fit.py`) and `imagine` (4 calls; results are stored in
  the state file, so replays never rerun the world model).
- A Guard recogniser plugs into `guard_fit`: set `MOC_GUARD_RECOGNISER` to
  `module:function`; the function gets the flight history
  (`guard_fit.history`) and its returned dict is printed under `recogniser`.
- To keep a pilot blind, the orchestrator runs `prompt` and `record` itself
  under an opaque state-file name; the pilot runs `briefing`.
- `live/rule_supervisor.py` is the adaptive non-LLM baseline: the scripted pass with a 25 s
  check-in that runs the guard_fit residual on the last 20 s and, the first time no known law
  fits, flies one hold-off leg. `--tune` picks the leg on seeds 61-80 (2,000 flights, ~15 min),
  `--eval` flies the frozen rule on the test starts and then a navigation-noise sweep; both
  write `results/rule_supervisor.json`, which `compare_models.py` reports. Seeds 61-80 are now
  used: take new test starts from 81 up.
- Repeat flights are arms `live_claude_blind_{notes,v1w,v2}_repeat` (same prompt and notes as
  the base arm, a second flight on the same start). `live/prompts/` holds the pilot prompt and
  the system rules as given; the paper's Appendix C is set from those files.
- `live/scripted_pass.py` is the non-LLM baseline: one fast pass by a fixed
  rule (far-waypoint signs from the zero-effort miss), no knowledge of the
  Guard. `compare_models.py` puts it in every hidden-Guard table;
  `scripted_pass.py --scan` writes its results on unselected seeds 21-40.
  `scripted_pass.py --search` is the hindsight search: the pass after one
  opening leg (8 far corners x 8 durations), flown against the real Guard on
  law-change starts of seeds 41-60, written to `results/hindsight_search.json`.
  It certifies starts as winnable (a lower bound) and fixed the second
  law-change test set: the two lowest seeds per scenario that some leg wins
  and the plain pass loses. Seeds 41-60 are now used; take new test starts
  from 61 up.
- Test: `tests/test_live_blind.py`. Spec:
  `../docs/superpowers/specs/2026-11-26-universal-notes-blind-guard-design.md`.

## Hard constraints

- `evaluate()`, `BOUNDS`, `SCENARIOS`, the `lbg_simulate` schema and the
  `Params` defaults are the shared contract; the roundtrip test must show
  |Δ| = 0.
- `oracle_results/` and `bo_results/` stay at `moc/` root (hard-coded paths;
  BO reads `oracle_results/summary.json`).
- `playbook.json` is live agent memory (gitignored) — don't hand-edit it.
- `results/transfer/` holds legacy fixtures from the old simulator; see its
  `LEGACY.md` before quoting numbers.
