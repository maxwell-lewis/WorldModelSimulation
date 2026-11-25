# Supervisory live control for the MoC Bandit — design

Date: 2026-11-24. Status: approved design, not yet planned.

## Why

In the config-only study the agent tunes the Bandit's MPC + ECBF offline,
then each 900 s flight runs without it. The `imagine` skill (world-model
look-ahead) had no measurable effect there. It takes no controller
configuration, so it cannot rank configs, and an exact `lbg_simulate` is
cheaper (1.5–5 s against 80–150 s) and true to the real Guard.

This arm moves the agent into the flight as a supervisor. It wakes at
checkpoints, looks at the live state, can look ahead, re-sets the controller
and picks its next checkpoint. The MPC + ECBF still fly every 0.2 s step.
The paper gains a placement axis: **config-only (offline) vs supervisory
(live)**, with and without the world model. The category stays the same:
a mixture of LLM specialists for spacecraft proximity operations.

## Research questions

1. Does live supervision by the specialist mixture capture the Lady more
   often in a single flight than deploying a config-only agent's choices?
2. Does `imagine` help when it is the only learned look-ahead and no exact
   simulator is available mid-flight?
3. How does the agent use its freedom: checkpoint spacing, triggers,
   reconfiguration counts, and the router's specialist choice?

## Decisions (from brainstorming)

| Topic | Decision |
| --- | --- |
| Role in paper | New placement axis next to the config-only study |
| Machine budget | ~16 h in total. Main study trimmed to 6 reps for conditions A–D (E keeps 10) to make room |
| Look-ahead mid-flight | No oracle simulator. One live flight per run. Tools: `hcw_propagate`, `analyze_geometry`, `mpc_solve`, `safety_check`, and `imagine` in the imagine arm |
| Checkpoints | Agent-set: next time 20–120 s ahead (default 60) plus optional event triggers; hard cap of 25 per flight |
| Action set | Same knobs as config-only (10 BOUNDS params + waypoints), re-settable at each checkpoint |
| Agent | Router picks a specialist at the start from the goal; that specialist flies the whole flight; no playbook |

## Components

### 1. Rust stateful session — `crates/lbg-moc/src/session.rs`

Refactor the body of `simulate()` (`crates/lbg-moc/src/lib.rs`) into one
`Session::step()` so `simulate()` becomes
`Session::new(p, b0, l0, g0)?.run_to_end()`. Each Session holds:

- `p: MocParams`; the Guard object (built once and never rebuilt, so the
  hybrid Guard's mode and any other internal state carry across segments);
  `a_d`, `b_d`, and the `MpcBuilder`;
- `xb`, `xl`, `xg`, step index `k`, `u_prev`, `wp_idx`;
- the accumulating `Logs` (same fields as today).

API:

- `Session::new(p, b0, l0, g0) -> Result<Session, String>`
- `advance(&mut self, until_s: f64, triggers: &Triggers) -> StopReport`.
  It runs steps until the first of:
  - `time` (until_s reached);
  - `guard_within(R)`: d_BG < R;
  - `lady_within(R)`: d_BL < R;
  - `cbf_engaged` (the projection changed u this step);
  - `capture` (d_BL < 1 m, terminal, same rule as `simulate()`);
  - `horizon` (n_sim reached, terminal).

  A keep-out breach (d_BG < 80 m) is reported in the stop report and logs but
  does not end the flight, which matches `simulate()`.
- `set_params(&mut self, overrides: &json) -> Result<(), String>`. It
  accepts only the 10 BOUNDS keys plus `waypoints` and `wp_radius`, and
  rejects any other key. It rebuilds the `MpcBuilder` when `wL_pos`,
  `wL_vel`, `terminal_factor` or `wU` change. New waypoints reset `wp_idx`
  to 0.
- `StopReport { t, k, reason, x_b, x_l, x_g, d_bl, d_bg, closing_bg,
  closing_bl, cbf_frac_since_last, breach_since_last, terminal }`
- `logs()`, `score()`.

Python binding (`crates/lbg-py`): a `MocSession` class wrapping it, with
`advance(until_s, triggers_json) -> dict`, `set_params(json)`, `logs() -> dict`
(same keys as `moc_simulate`) and `state() -> dict`.

Invariant: a session advanced in arbitrary time segments with no
`set_params` calls produces logs bit-identical to `simulate()` with the same
inputs.

### 2. Live loop — `moc/live/`

- `live_lib.py`:
  - `run_live_flight(scenario, imagine: bool, rep, out_dir) -> record`
    builds the goal prompt from the scenario (same prompt builder as the
    study), calls `agent.router.route(goal)`, records the pick, and runs that
    specialist's prompt bias with the live tool set below.
  - It is one continuing conversation across checkpoints and reuses
    `llm_backend` context fitting.
  - Scenario pinning: the session is created from the pinned scenario only,
    and the agent can only reach `set_params`.
- Live tools (the registry is filtered to these, whatever the specialist's
  skill subset):
  - `set_controller(params?, waypoints?, wp_radius?)`: validates against
    BOUNDS and returns the settings now in force.
  - `continue_flight(next_s, guard_within_m?, lady_within_m?,
    stop_on_cbf?)`: `next_s` is clamped to [20, 120]. It advances the
    session and returns the checkpoint report: time, trigger, the three
    states, d_BL, d_BG, closing speeds, ECBF activity since the last
    checkpoint, breach flag, current settings, and checkpoints used of 25.
  - Read-only: `hcw_propagate`, `analyze_geometry`, `mpc_solve`,
    `safety_check`, fed the live state.
  - `imagine` (imagine arm only): see component 3.
  - Not available: `lbg_simulate`, `sweep_parameters`, `compare_runs`,
    `refine_to_boundary`, `suggest_next_config`, `diagnose_run`,
    `propose_tactic`, `plan_waypoints`, `scenario_classify`. Each of these
    runs exact simulations or depends on finished-run logs.
- Turn discipline:
  - at most 4 LLM turns per checkpoint; past that the loop calls
    `continue_flight(60)` itself with the current settings and tells the
    agent;
  - at most 25 checkpoints;
  - 75 LLM turns per flight in total, after which the flight finishes on the
    current settings with no further agent input.
- The flight always runs to a terminal stop (capture or 900 s), so every run
  produces a real outcome.

### 3. imagine from the live state

`train/imagine.py` already takes arbitrary `x_b`, `x_l`, `x_g` and a `t_max`.
The live variant of the skill (`moc/live/imagine_live.py`, reusing
`skills/imagine/skill.py` internals):

- sends the session's current states;
- `t_max` = a `horizon_s` argument the agent picks, 60–180 s (default 120);
- effort `quick`;
- its own cap of 8 calls per flight;
- no caching (the state differs every call);
- output stays the predictor summary: outcome, threat timeline, no
  waypoints.

Its wall time is measured per call and logged. If a short horizon still
takes over ~60 s, the default horizon drops to 90 s.

### 4. Records

One JSON per flight in `moc/results/live_runs[_imagine]/`:
`{scenario}__live{_imagine}__rep{r}.json`. Fields:

- scenario, arm, rep, specialist (router pick);
- outcome (`capture` | `timeout`), `captured` (d_BL < 1 m AND d_BG_min ≥ 80 m);
- d_BL_min, d_BG_min, t_end;
- the checkpoint log, one entry per checkpoint: t, trigger, settings
  changed, tools used, LLM turns;
- reconfigurations, imagine calls and wall time, llm_turns, elapsed_s,
  error.

## Metrics and comparison

| Quantity | Supervisory arm | Config-only reference |
| --- | --- | --- |
| Single-flight success | capture rate over 6 reps | A–D: share of runs whose **first** sim captures (deploying without tuning) |
| Best achievable | — | A–E: capture within 50 sims (`sims_to_target`) |
| No-agent reference | default `Params()` flight per scenario (1 sim) | same |
| Clearance | d_BG_min of captures | same |
| Behaviour | checkpoint spacing, trigger mix, reconfigurations, router picks | router picks unavailable (not recorded) |

The headline contrast is live supervision with one flight against offline
tuning with up to 50 flights: a different cost model, stated as such in the
paper.

## Runs

- 5 scenarios × {live, live_imagine} × 6 reps = 60 flights.
- Launcher `moc/live/launch_live.py` copies the `launch_study.py`
  robustness: `--skip-existing`, Ollama preflight, abort on infra errors
  (exit 2), `--max-parallel 2`.
- Order: all `live_imagine` flights first (longer), then `live`.
- Starts only after the main study ends (around 22:30). It never runs
  alongside it.
- Estimate ~5 min effective per flight at 2 in parallel, so ~5 h for 60.
- One live smoke flight per arm precedes the launch.

## Build isolation

The main study runs from `moc/.venv` until about 22:30. The new `lbg` wheel
is built and installed into a separate `moc/.venv-live`, never into
`moc/.venv`, while the study runs. The Rust refactor must keep `simulate()`
bit-identical: `cargo test --release -p lbg-moc` (including
`python_parity.rs`) and the segment-equivalence test pass before anything
goes live. Once the study has finished, `moc/.venv` may be updated.

## Tests

- Rust:
  - segment equivalence: random segment splits, no `set_params`,
    bit-identical logs vs `simulate()` on all 5 scenarios;
  - trigger stops at the right step;
  - `set_params` rejects scenario keys;
  - capture is terminal;
  - existing parity tests unchanged.
- Python, offline, with a scripted model
  (`moc/tests/test_live_offline.py`):
  - a full flight through `continue_flight`, with `set_controller` taking
    effect;
  - clamping of `next_s`;
  - checkpoint, per-checkpoint turn and total turn caps;
  - pinned scenario;
  - live tool set excludes the oracle-sim skills;
  - record fields present.
- `imagine` live variant: request carries the current state and `t_max`;
  call cap enforced.

## Risks

- **Per-flight LLM time.** 25 checkpoints × up to 4 turns × ~16 s is up to
  27 min. The turn caps bound it; the smoke flights measure the real figure.
  If the median exceeds 10 min, lower the checkpoint cap to 15 before
  launching.
- **imagine wall time** under contention could exceed the planned budget.
  Mitigation: the horizon default and the 8-call cap; logged per call.
- **Memory.** Firefox and Steam pushed the machine to ~0 GB available today.
  Close them before the live runs.
- **Comparability.** The live arm has no playbook and one flight. The paper
  must not present it as a like-for-like sims-to-capture comparison.

## Out of scope

- Maneuver primitives (coast / burn) and specialist hand-off mid-flight.
- Oracle what-if sims mid-flight.
- Changes to the config-only study beyond the 6-rep trim.
- Recording router picks in the config-only study (a separate small fix).
