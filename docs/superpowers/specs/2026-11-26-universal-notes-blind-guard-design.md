# Universal notes and blind-guard live flights: design

Date: 2026-11-26. Branch: `moe-guard`. Status: approved by the user in conversation.

## Purpose

The held-out-start test showed that per-scenario notes transfer as a method
(14/15 feasible against 0/15 without notes). Two limits remain:

1. The briefing names the Guard policy, so pilots look their Guard up in the
   notes instead of identifying it.
2. Notes are one file per scenario. A pilot facing a Guard no note covers, or a
   Guard that changes law mid-flight, has nothing to read.

This stage gives the pilot one universal notes file, hides the Guard's identity,
adds the tools needed to identify the Guard during the flight (including the
world model), and tests the result on known, unseen and switching Guards.

The user has a separate project that recognises Guard behaviour. This stage
leaves a slot for it (`guard_fit`) and does not try to replace it.

## Components

### 1. Guards (Rust, `crates/lbg-moc/src/guards.rs`)

- **`sentinel` and `zem_dg`**: add arms to `moc_guard_params` so the MoC sim can
  build them. Keyword arguments pass through unchanged; with none given,
  `make_guard`'s defaults apply. These are the unseen Guards: no note mentions
  them.
- **`switching`**: a new MoC-only wrapper policy.
  - Config: `first` and `second`, each `{ "policy": name, "kwargs": {...} }`
    resolved through the same `moc_guard_params` path as a top-level Guard, and
    exactly one trigger: `switch_t_s` (flight time, s) or `switch_range_m`
    (Bandit-Lady distance, m).
  - The switch is one-way and latched: once the trigger fires, `second` stays
    active for the rest of the flight.
  - `compute_acceleration` checks the trigger, then delegates to the active law.
  - `predict_horizon` delegates to the law active at the current state and does
    not predict a future switch.
  - `name()` returns `"switching"`; `describe()` reports both children, the
    trigger and whether it has fired.
  - It is not added to `known_policies()`, so the world-model guard bank is
    unchanged. It is added to `moc_policies()`, with `sentinel` and `zem_dg`.
- **Tests** (same commit as the code):
  - `sentinel` and `zem_dg` build through `build_guard` and return finite
    accelerations inside their clip.
  - `switching` output equals `first` before the trigger and `second` after it,
    for both trigger types; the latch holds when the range grows back.
  - Invalid configs (both triggers, no trigger, unknown child policy, nested
    `switching`) return an error.
  - Existing `python_parity` and guard regression tests still pass.

### 2. Scenarios (`moc/experiments/study_lib.py`, `SCENARIOS`)

Four new entries, each with the `pd` scenario's initial conditions and
`d_min = 80`:

| Name | Guard |
| --- | --- |
| `sentinel` | `sentinel`, defaults |
| `zem_dg` | `zem_dg`, defaults |
| `switch_def_lqdg` | `lqdg_defender` (the `lqdg_defender_easy` kwargs), then `lqdg` when the Bandit is within 400 m of the Lady |
| `switch_pd_hybrid` | `pd`, then `lqdg_hybrid` at t = 300 s |

They are not added to the config-only study's scenario list or to the oracle;
only the live arm flies them.

### 3. Pilot tools (`moc/live/fly_cli.py`)

- **`prompt --blind`**: the briefing drops the `Scenario:` and `Guard policy:`
  lines and adds: "The Guard's policy is not given and may change during the
  flight." The state file stores `"blind": true`; the record stores it too.
- **`imagine --guard-model M [--horizon-s N]`**: wraps `live/imagine_live.py`
  on the current states. The pilot chooses the learned Guard model. Cap 4 calls
  per flight (the in-process arm's cap is 8; the lower cap saves power). Each
  call costs one turn. Because `fly_cli` replays the flight on every call, the
  result of each `imagine` call is stored in the state file and replayed from
  there, never recomputed.
- **`guard_fit [--window-s 60] [--windows 4]`**: uses the replayed trajectory.
  - Estimates the Guard's applied acceleration at each step from consecutive
    Guard states and the HCW model (`u = B_d⁺ (x_{k+1} − A_d x_k)`).
  - For each of the four laws the notes cover (`pd`, `lqdg`, `lqdg_defender`,
    `lqdg_hybrid`, each at its scenario kwargs where a scenario defines them),
    computes the law's commanded acceleration at the same recorded states and
    reports the RMS residual per window, for the last `--windows` windows of
    `--window-s` seconds.
  - Output: per window, the residual of each law, the best-fitting law and the
    Guard's mean acceleration magnitude. No verdict: the pilot reads the
    numbers.
  - `sentinel`, `zem_dg` and `switching` are deliberately not candidates. An
    unseen Guard shows a poor fit for every law; a switching Guard shows the
    best-fitting law change between windows.
  - This is the slot for the user's recogniser: same input (trajectory so far),
    richer output later.
- `CLI_NOTE` lists the two new commands. `propagate` is unchanged.

### 4. Universal notes

File: `moc/results/live_runs_claude_ic/notes_universal.md` (gitignored, like the
other results). One curator agent writes it from the five frozen raw notes
files and the lqdg playbook failure (both playbook pilots braked in front of a
trailing Guard). It must keep the evidence lines (numbers, flight outcomes)
behind each rule; the playbook dropped them and lost `lqdg`. Sections:

- (a) Controller physics that holds for any Guard: per-axis thrust direction
  set by far waypoints, `v²/0.06` braking, the Coriolis term, distance-to-Lady
  stops for switch timing, forward-axis brake to trim a lateral miss.
- (b) Identifying the Guard: what each known law looks like in `guard_fit`, in
  `imagine`, and in the raw motion; when to re-check.
- (c) Safety rules for any Guard, such as no braking while the Guard trails
  within 200 m, and re-running `guard_fit` after each pass.
- (d) Tactics per known Guard, applied once it is identified.
- (e) Procedure against an unknown or switching Guard.
- (f) Open questions.

No command timelines and no absolute switch times. The file states the
checkpoint cap as 32 (the lqdg playbook said 25). The file is frozen for the
test; pilots do not append to it.

### 5. Test

- Arms, both blind: `live_claude_blind` (no notes) and
  `live_claude_blind_notes` (frozen universal notes). Opus 5.5 subagents through
  `fly_fast.sh`, as before.
- Starts: jittered (`ic_seed`), chosen so the default flight is infeasible.
  - 5 known Guards × 1 seed not used before;
  - `sentinel` × 2 seeds, `zem_dg` × 2 seeds;
  - `switch_def_lqdg` × 2 seeds, `switch_pd_hybrid` × 2 seeds.
  - 13 starts × 2 arms = 26 flights, about 3M tokens, in waves of 10.
- Each pilot's final report names the Guard it believed it faced (or
  "unknown", or "changed at about t"). The orchestrator stores this in the
  record (`record --guard-guess TEXT`).
- Records: `moc/results/live_runs_claude_blind/{scen}__{arm}__seed{K}.json`.
- `compare_models.py` gains a "Blind Guard" table: per start, default flight,
  both arms' cells, and each pilot's Guard guess next to the truth.

## Risks

- Whether `zem_dg` (the strongest Guard in the bank) can be beaten under MoC
  rules is unknown; no oracle covers it. A 0/N result there is not evidence the
  notes failed. The report gives closest approach and breaches per Guard
  separately and flags this.
- `imagine` runs the world-model planner (30–90 s wall each). With 10 flights
  in parallel, several may run at once. The cap of 4 per flight bounds it.
- One curator writes one universal file, so the comparison rests on that file.
- The four new scenarios have no default-flight history; seed selection must
  check feasibility of the default flight per scenario first.

## Out of scope

- The user's Guard recogniser.
- Pilots appending to the universal notes (a learning chain) — later.
- Adding the new Guards to the config-only study, the oracle or the
  world-model guard bank.
