# `imagine` skill — design

Date: 2026-11-23. Status: implemented; amended 2026-11-23 (predictor-only output, see "Amendment" at the end).

## Purpose

The merged paper ("Mixture-of-Claws: placing specialised intelligence at the
configuration and action layers") needs a bridge between its two layers:

- **Configuration layer** (`moc/`): LLM specialists tune the Bandit's MPC +
  ECBF controller with a 50-simulation budget.
- **Action layer** (`train/`): a world-model planner (exact HCW + learned
  Guard, CEM, race/fight arbiter) that imagines futures.

`imagine` is skill 12 in `moc/skills/`. It flies the world-model planner
**entirely in imagination** from the pinned MoC scenario and returns the
predicted outcome plus the imagined path thinned to Lady-relative waypoints,
which the agent can feed to `plan_waypoints` / `lbg_simulate`. The study
question: do specialists solve more, with fewer real simulations, when they can
imagine the Guard?

## Fixed decisions

1. **Benchmark** = MoC's study scenarios (5: `SCENARIO_ORDER`, no hj) and success rule (`is_capture`:
   d_BL < 1 m with d_BG ≥ 80 m throughout, 900 s). The action layer is evaluated
   on the same scenarios.
2. **Output** = imagined outcome + waypoints (not a config surrogate, not a
   controller hand-off).
3. **Guard model** = the agent chooses one of the six bank experts
   (`pd, lqdg, lqdg_defender, sentinel, lqdg_hybrid, zem_dg`). Four MoC
   scenario Guards are outside the bank (defender α 0.3/0.7 vs trained 0.4; gated
   hybrid; hj not in bank). Reported as a finding; retrain only if imagination
   helps in-distribution but fails OOD.

## Components

### 1. `train/imagine.py` — imagined episode (root `.venv`, has torch)

`ImaginedEnv`: same surface as `lbg.Env` as used by `eval_task.run_episode`
(`state()`, `step(u)` → dict with `x_b, x_l, x_g, t, u_b, u_g, done, outcome`,
`a_d`, `b_d`, `u_max`, `t`, `dv`, `simulate_batch` not needed for
`planner="model"`).

- Bandit and Lady: exact `x' = A_d x + B_d u` (Lady u = 0), with `A_d, B_d`
  from `lbg.hcw_discretized` (single source of truth).
- Guard: `u_G = guard_fn(x_b, x_l, x_g)`, then the same propagation. In
  production `guard_fn` is the chosen expert from the planner's own
  `PhysicsRollout.bank`, so the imagined world and the planner's model agree.
  In tests it can be any callable.
- Termination mirrors `lbg.Env`: capture when the B–L segment over the step
  comes within `r_capture` (1 m, `dock_time = 0`, MoC has no dwell);
  intercept when the G–B segment comes within `r_intercept`; timeout at
  `t_max` (900 s). Segment check = closest approach of the linearly
  interpolated relative position.
- `ImaginedEnv` records every state (trajectory for waypoints and
  diagnostics) and holds the wall-clock deadline: past it, `step` returns
  `done=True, outcome="truncated"`, so `run_episode` exits through its normal
  path and nothing is killed mid-plan.
- MoC mapping: `u_max = 0.03` (Params default), `r_intercept = 80 m` — the
  MoC keep-out breach is the imagined loss, so the planner's whole threat /
  avoid machinery (which is relative to `R_INTERCEPT`) scales to it.

`imagine(scenario, guard_model, effort, seed, deadline_s) -> dict`:
runs `eval_task.run_episode(..., planner="model", router="oracle",
env=ImaginedEnv(...))` with the
dogfight arbiter on, logs the trajectory, returns JSON:

```
ok, scenario, guard_model, ckpt, ckpt_sha256, seed, effort,
outcome: capture|intercept|timeout|truncated, t_end_s,
min_d_GB_m, t_inside_80m_s, min_d_BL_m,
fight_s, engagements,               # dogfight arbiter summary
waypoints: [[dx,dy,dz], ...]        # Lady-relative, ≤ 6
path_lady_rel: [[t, dx, dy, dz], ...] # every 10 s, for diagnosis
wall_s, notes: [...]
```

### 2. Path → waypoints (`train/imagine.py::thin_waypoints`)

Bandit position relative to Lady's imagined position, sampled every 1 s.
Ramer–Douglas–Peucker simplification with tolerance growing until ≤ 6 points
remain; drop the start point and everything inside 100 m of Lady (the MPC's
own terminal approach handles that). Empty list = "fly direct" (valid answer).

### 3. `moc/skills/imagine/` — `SKILL.md` + `skill.py`

- Runs `train/imagine.py` as a subprocess under the root venv
  (`$LBG_TRAIN_PYTHON`, default `<repo>/.venv/bin/python`), JSON on stdin,
  JSON on stdout. `moc/.venv` stays torch-free.
- The request sent to `imagine.py` carries the pinned initial states
  explicitly (`x_b, x_l, x_g`), so `train/` never duplicates MoC scenario
  constants; `moc/oracle/evaluate.py::SCENARIOS` stays the single source.
- Agent-facing parameters: `guard_model` (enum of six, required), `effort`
  (`quick|normal`, default `quick`). Scenario and initial states come from the
  pinned scenario (`study_lib.ACTIVE_RECORDER`), never from the agent; outside
  a study run the skill takes a `scenario` name (CLI/tests only).
- Budget: does not touch the simulation counter. Own counter
  `imagine_calls` on the Recorder, cap 5 per run (6th call returns
  `ok: false, error: "imagine budget exhausted"`), wall time logged per call.
- Cache: identical `(scenario, guard_model, effort, seed)` returns the cached
  JSON without re-running (deterministic anyway; saves wall time) and does not
  count again.

### 4. Study factor

`launch_study.py` / `run_one_agent_cell.py` gain `--imagine` (default off).
Mechanism: `SKILL.md` metadata `optional: true`; the registry loads an
optional skill only when its name is in the `MOC_OPTIONAL_SKILLS` environment
variable (comma list), which the cell runner sets. Every registry
construction path (single agent, router/mixture, study) therefore agrees
without extra plumbing; specialists list `imagine` in their skill subsets and
the filter drops it when it was not loaded. The scenario prompt gets one
sentence naming it only when it is loaded. Off: identical to today. Imagine
runs default to separate output dirs (`results/agent_runs_imagine`,
`results/agent_logs_imagine`) so the two arms never mix. Records carry
`imagine_enabled`, `imagine_calls`, `imagine_wall_s`.

## Precautions (known failure points and their guards)

1. **Hard-coded planner constants.** `train/eval_task.py` uses module-level
   `U_MAX = 0.05`, `R_INTERCEPT = 1.0`, `R_CAPTURE = 1.0` in seeds, CEM
   clipping, rollouts and scoring. `imagine.py` sets `U_MAX = 0.03` and
   `R_INTERCEPT = 80.0` on the module before anything is built (process-local:
   it is a subprocess), and passes them explicitly to `PhysicsRollout` (whose
   defaults were bound at definition time). The score globals go through the
   planner's own `_worker_init(args)`, as `eval_task.main` does. `A_BRAKE`
   (braking authority in the race score, 0.06 at u_max 0.05) is scaled by
   0.03/0.05 to 0.036. Test: every executed and every
   candidate control satisfies |u_i| ≤ 0.03; `threat()` evaluates relative to
   80 m.
2. **Imagined env drifts from the real env.** Parity test: `ImaginedEnv` with
   `guard_fn` replaying the true Guard's `u_g` (taken from a parallel
   `lbg.Env` run with the same ICs and Bandit controls) reproduces states to
   1e-9 m and the same outcome and step, on pd and lqdg, including a forced
   capture and a forced intercept.
3. **Planner tuned for a different game.** It was tuned for 240 s / 1 800 s
   episodes at 0.05 m/s² and 1 m intercept. First end-to-end runs (pd/pd,
   lqdg/lqdg) check the imagined outcome against the real MoC sim flown with
   the returned waypoints; any retuning is recorded in the spec's notes, not
   silently.
4. **Latency.** Replanning every 2 s over 900 s is ~450 CEM plans. `effort`
   sets pop/iters (`quick` = smaller); `deadline_s` (default 100 s) makes
   `imagine.py` stop cleanly and return the partial path with
   `outcome: "truncated"`;  stdout inside `imagine.py` is redirected to stderr
  while planning, so only the final JSON line reaches the skill; the skill's subprocess timeout (150 s) is the
   backstop and returns `ok: false`. Measured wall time goes into the
   decision on defaults.
5. **CPU contention in parallel studies.** `torch.set_num_threads(2)` and
   `OMP_NUM_THREADS=2` in the subprocess; the study's `--max-parallel` stays
   ≤ 10.
6. **Wrong or stale checkpoint.** Checkpoint path is explicit
   (`export/guard_moe/checkpoints/guard_moe.pt` by default — the model behind
   the published dogfight results); `ExpertBank.predict` must return one row
   per `GUARD_POLICIES` entry (the checkpoint stores no guard list, so a
   wrong-width model fails here, loudly); the sha256 is returned in every
   result.
7. **Scenario tampering.** The skill reads ICs/guard from the pinned scenario;
   `moc/tests/test_imagine_skill.py` checks that agent-supplied ICs and
   scenario names are ignored during a study run.
8. **Shared contract untouched.** No change to `evaluate()`, `BOUNDS`,
   `SCENARIOS`, the `lbg_simulate` schema or `Params`; the roundtrip test must
   still report |Δ| = 0.
9. **Subprocess failure modes.** Missing interpreter, non-zero exit, invalid
   JSON, timeout → each mapped to `{"ok": false, "error": ...}` with the stderr
   tail; covered by offline tests with a fake interpreter script.
10. **Determinism.** Fixed `seed` (default 0) for CEM; same inputs → same JSON
    (test).
11. **Planner entry points are not injectable today.** `run_episode` builds
    and resets its own `lbg.Env`, and the planner's argument namespace is
    built inside `eval_task.main()`. Two minimal, behaviour-preserving
    refactors: `run_episode(..., env=None)` (when given, skip construction
    and `reset`), and `build_parser()` extracted from `main()` so `imagine.py`
    gets every planner default via `build_parser().parse_args([])` instead of
    a hand-copied namespace that would silently miss future flags. Guard: the
    existing `train/` pytest suite plus one `eval_task` smoke run
    (`--episodes 2`) before/after give identical per-episode output.

## Testing

- `train/tests/test_imagine.py` (pytest, root venv): parity (2), constants (1),
  waypoint thinning on synthetic paths (straight line → [], L-shape → corner,
  ≤ 6 cap, 100 m cut), determinism, deadline truncation, checkpoint assertion.
- `moc/tests/test_imagine_skill.py` (script, moc venv): fake-subprocess
  success, each failure mode, budget cap, cache, pinning.
- Manual end-to-end: pd/pd and lqdg/lqdg on the real checkpoint; record wall
  time and imagined-vs-real outcome in the implementation notes.
- Full existing suites stay green: `moc/tests/*`, `train/` pytest, Rust
  workspace.

## Out of scope

Retraining the Guard bank on MoC variants; a new specialist profile; running
the study battery (separate step after this lands).

## Implementation notes (2026-11-23)

### Effort calibration (Task 5)

MoC ICs (B0 origin, L0 (800, 200, -50), G0 (-500, -200, 100), all at rest),
full 900 s, no deadline, `OMP_NUM_THREADS=2`, `torch.set_num_threads(2)`.

| guard/expert | effort | outcome | t_end (s) | wall (s) | min d_GB (m) | waypoints |
|---|---|---|---|---|---|---|
| pd | quick (planned: 32/2/64/3, replan 25) | capture | 450.2 | 102.4 | 156.1 | 6 |
| pd | normal | capture | 274.6 | 109.8 | 151.6 | 6 |
| lqdg | quick (planned) | intercept | 309.4 | 152.7 | 79.9 | 6 |
| lqdg | normal | capture | 274.6 | 110.3 | 128.3 | 6 |

Profile (cProfile, 30 s of pd/quick): ~95 % of wall is the guard-MoE forward
inside `PhysicsRollout._rollout` (~3 ms per call, overhead-bound: pop size is
nearly free, the number of forwards is the cost). Wall scales with the
number of replans x horizon x iters, and with threat-replan bursts
(threat_pop x threat_iters) whenever the Guard gets close.

Tuning rounds (plan rule: halve pop/threat_pop + replan 50, at most twice;
the rule targets pop, which the profile shows is not the cost driver, so
the rounds varied cadence and threat search instead):

| variant | pd | lqdg |
|---|---|---|
| normal sizes, replan 25 | capture 489.8 s, wall 177.5 | intercept 309.8 s, wall 368.1 |
| plan rule: 16/2/32/3, replan 50 | capture 448.6 s, wall 77.7 | intercept 307.2 s, wall 123.1 |
| normal sizes, replan 50 | capture 500.0 s, wall 149.2 | intercept 311.6 s, wall 363.6 |
| normal sizes, threat 64/3, replan 10 | capture 274.6 s, wall 110.5 | capture 274.6 s, wall 110.6 |
| **32/2, threat 64/3, replan 10 (adopted)** | **capture 272.4 s, wall 79.1** | **capture 272.4 s, wall 78.7 (min d_GB 134.8 m)** |

Findings: replan cadence (10 steps = 2 s) is what beats lqdg; every
slower cadence loses at ~309 s, and losing is also the expensive path
(threat replans). A fast capture is the cheap path.

`EFFORT["quick"] = dict(pop=32, iters=2, threat_pop=64, threat_iters=3, replan=10)`.
It misses the 60 s target (79 s) but is the only tested quick setting that
captures on both; it stays under the 100 s deadline for a ~270 s capture.
A run that does not capture early (up to 900 s simulated) will truncate at
the deadline and return the partial path. `normal` (unchanged, published)
takes ~110 s for a 275 s capture, so it truncates at the 100 s deadline.
Deadline 100 s, subprocess timeout 150 s at this point; raised to 240 s / 300 s after the load test (see "Pre-study checks").

### Waypoint thinning (Task 4)

The growing-tolerance RDP loop collapsed a path whose turns are all of
similar size straight from 9 points to 2 (no waypoints). `thin_waypoints`
keeps `_rdp` (1 m) for the straight-line test and caps the count with greedy
top-down splitting (largest chord deviation first, RDP's own order), stopping
at 6 points or at a deviation of 1 m or less.

### End-to-end (Task 9)

End-to-end (real checkpoint, MoC sim; quick effort; script e2e_imagine.py in scratchpad):

| scenario | expert | imagined outcome / min d_GB | waypoints | real outcome with waypoints (d_BL min, d_BG min) | imagine wall (s) |
|---|---|---|---|---|---|
| pd | pd | capture at 272.4 s / 153.4 m | 6 | fail: keep-out VIOLATED (d_BL 7.6 m, d_BG 20.4 m) | 77.3 |
| lqdg | lqdg | capture at 272.4 s / 134.8 m | 6 | fail: keep-out VIOLATED, no capture (d_BL 203.0 m, d_BG 65.4 m) | 77.8 |

Both experts returned the identical 6 waypoints (the planner raced Lady; the
Guard never came within the threat radius in imagination). `plan_waypoints`
flies them with the skill's default MPC weights.

Diagnostic: the same planner (quick effort, MoC rules) closed-loop in the
REAL env (`lbg.Env`, true Rust guard, r_intercept 80 m, u_max 0.03, 900 s):

| guard | outcome | t_end (s) | min d_GB (m) | Δv_B (m/s) | wall (s) |
|---|---|---|---|---|---|
| pd | capture | 491.0 | 96.4 | 16.57 | 714.3 |
| lqdg | capture | 272.4 | 137.1 | 9.13 | 74.8 |

Finding: imagination is faithful where the expert matches the Guard (lqdg:
real run reproduces the imagined capture time to 0.1 s and min d_GB to 2.3 m);
for pd the real Guard closes more than the pd expert predicts (96 m vs
153 m) but the planner still wins. The failure is the hand-off: Lady-relative
waypoints drop the timing and thrust profile that made the imagined plan
work, and the MPC + ECBF at default weights flies a different, slower
approach that the Guard intercepts. Decision #2 (output = waypoints) needs
revisiting before the study; options for the user, not implemented.
Also: pd closed-loop took 714 s wall (threat-replan bursts while the real
Guard closed in), so real-env wall time can far exceed the imagined 77 s.

## Amendment (2026-11-23): predictor-only output

Fixed decision 2 is replaced. The end-to-end check showed that Lady-relative
waypoints cannot carry the imagined plan into MoC: the MPC's waypoint target
is Lady's predicted full state plus a position offset
(`crates/lbg-moc/src/lib.rs:92-104`), so the Bandit is driven to rest
relative to Lady at every waypoint, and `lbg_simulate` has no waypoint
parameter at all. User decision: `imagine` becomes a **predictor**. It tells
the agent what the planner expects the chosen Guard model to do against a
fast approach; the agent turns that into tactic and MPC/ECBF settings itself.

Agent-facing result (the skill's return value):

```
ok, scenario, guard_model, effort, outcome, t_end_s,
min_d_GB_m, t_min_d_GB_s, d_BL_at_min_d_GB_m,
max_closing_speed_GB_mps,                 # max of -d(d_GB)/dt over the run
t_first_inside_m: {"300": t|null, "150": t|null, "80": t|null},
t_inside_80m_s, min_d_BL_m, fight_s, engagements,
wall_s, notes, imagine_calls_used, imagine_cap, cached?
```

All values rounded (distances/times 0.1, speeds 0.001). `waypoints`,
`path_lady_rel`, `ckpt`, `ckpt_sha256`, `max_abs_u_requested` stay in the
CLI output but go only into `Recorder.imagine_log` (with the agent-facing
fields), never into the agent's context. `thin_waypoints` stays as a
diagnostic.

Also changed with the amendment (final-review fixes):
- A `truncated` result is returned but not cached (the deadline is
  wall-clock, so it is load-dependent); the repeat call runs again and counts.
- `SKILL.md` no longer mentions waypoints, `plan_waypoints` or `lbg_simulate`
  as consumers; it explains the fields and how they map to decisions
  (approach timing, keep-out margin / ECBF settings, whether the chosen Guard
  model threatens a direct race at all).
- `analyze_study.py --agent-dir` so the imagine arm can be analysed.
- Doc corrections: 5 study scenarios (no hj in `SCENARIO_ORDER`); four
  scenario Guards are outside the bank (defender α 0.3, α 0.7, gated hybrid,
  hj); the e2e match holds for lqdg (t_end exact, min d_GB within 2.3 m), while
  for pd the outcome matched but the real Guard came 57 m closer and capture
  took 491 s vs 272 s.

## Pre-study checks (2026-11-23)

Quick effort, MoC ICs, production settings (deadline then 100 s), run alone:

| expert | outcome | t_end (s) | wall (s) | min d_GB (m) | max closing (m/s) | first inside 300 / 150 / 80 m (s) |
|---|---|---|---|---|---|---|
| lqdg_defender | capture | 272.4 | 80.8 | 192.1 | 1.94 | 199.0 / — / — |
| sentinel | truncated | 181.4 | 102.6 | 144.9 | 4.29 | 137.8 / 180.4 / — |
| lqdg_hybrid | capture | 272.4 | 80.5 | 144.9 | 2.23 | 195.2 / 269.8 / — |
| zem_dg | truncated | 213.2 | 101.6 | 168.0 | 5.34 | 184.8 / — / — |

Six quick calls at once (pd, lqdg, lqdg_defender, lqdg_hybrid, pd, lqdg; no
deadline): all capture at 272.4 s, wall 112.6-147.0 s (vs ~80 s alone). With
the 100 s deadline every one of them would have returned `truncated`, so the
result depended on machine load. Fix: `DEADLINE_S = 240`, subprocess timeout
300 s (`moc/skills/imagine/skill.py`; `imagine()` default 240 s). This also
lets `normal` (~110 s alone) finish.

Finding for the write-up: every bank expert that matches a study scenario
predicts the same 272.4 s direct-race capture with the Guard never inside
80 m; the experts differ only in how close the Guard gets (135-192 m) and how
fast it closes (1.9-2.5 m/s). sentinel and zem_dg (not study-scenario Guards)
close faster (4.3-5.3 m/s) and run longer.

Pilot cell (live qwen, `lqdg`, `tactician_no_playbook`, `--imagine`,
sim cap 10, turn cap 12, output in the scratchpad, not `results/`): the
skill loaded, was in the tactician's tool list, the prompt carried the
sentence, and the record had `imagine_enabled: true`, `imagine_calls: 0`,
`imagine_wall_s: 0.0`, `imagine_log: []`. The agent never called it (9 turns,
10 sims, no target). The prompt sentence still said "waypoints" (stale after
the amendment); fixed. Uptake is itself a study outcome: if agents rarely
call `imagine`, the arm measures availability, not usefulness.

## Pilot result (2026-11-23)

Pilot, 1 rep per cell, 25 cells per arm, `--max-parallel 2`, `OLLAMA_NUM_PARALLEL=2`.
Arms: `results/agent_runs_imagine` (imagine on), `results/agent_runs` (off).

| arm | feasible | target | sims | agent wall (sum) | Ollama 500s |
|---|---|---|---|---|---|
| off | 9/25 | 4/25 | 788 | 133 min | 3 |
| imagine | 7/25 | 2/25 | 800 | 217 min | 5 |

- Uptake: 23/25 cells called imagine (26 fresh calls, ~116 s each, 50 min total);
  every call picked the matching Guard model; one agent re-asked 7 times (cache hits).
- No sign of benefit at n=1; per-cell outcomes flip both ways. Consistent with the
  pre-study finding that every matched expert predicts the same race capture, so the
  prediction carries little decision signal.
- Ollama 500s: 6x "no user query found in messages" (conversation exceeds
  `MOC_NUM_CTX` 32768, Ollama drops oldest messages incl. the user prompt, qwen
  template rejects); 2x malformed tool-call XML from the model. Both arms affected,
  late in the run (~turn 28). Pre-existing agent-loop issue, not imagine-specific,
  but imagine adds context so it may raise the rate.
- Fixed after the pilot (2026-11-23): `moc/agent/llm_backend.py` trims context
  client-side before each call and retries once on HTTP 500
  (`moc/tests/test_llm_context_fit.py`). The pilot ran without this fix.

## Pilot rerun with the context fix (2026-11-24)

Same design; first pilot in `results/*_pilot1`, this rerun in `results/*_pilot2`. Off arm finished in two
launches (memory kill after 15 cells; remaining 10 run separately).

| arm | feasible | target | sims | sims_to_target | dBG target | agent wall | errors |
|---|---|---|---|---|---|---|---|
| off | 6/25 | 4/25 | 719 | 12, 12, 22, 42 | 3 | 142 min | 1 |
| imagine | 7/25 | 4/25 | 799 | 13, 15, 17, 35 | 3 | 184 min | 0 |

- Context fix held: zero "no user query" errors in 50 cells; 7 trims; malformed
  tool-call XML 500s rescued by the retry except one early (turn 4, nothing to
  trim, so no retry) in off pd/router.
- Uptake 24/25, 28 calls. Outcomes tie; per-cell flips are as large between two
  runs of the same arm (off feasible 9 -> 6 across pilots) as between arms.
  Verdict at n=1: no measurable effect of `imagine`; it costs ~30% more wall.
