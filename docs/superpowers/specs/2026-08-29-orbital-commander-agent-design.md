# Orbital Commander Agent — Design

Date: 2026-08-29
Status: approved, ready for implementation planning

## 1. Problem

The global (whole-planet ECI) LBG game described in
`2026-08-29-global-orbital-sim-design.md` has no Bandit controller. `GlobalEnv`
runs, the Guard is a working four-mode machine, and `global_probe` rolls a
*passive* Bandit that never thrusts — it drifts for twelve orbits and times out
12 304 km from Lady.

The local HCW stack (world model, CEM planner, MPC) only applies inside a box a
few tens of km across. Nothing bridges the 13 400 km spawn gap.

This spec covers that missing layer: a **strategic commander** that plans and
flies the orbital campaign — phasing transfers, plane correction, deception
against the Guard — and hands control to a terminal-guidance controller once
the engagement is inside HCW validity.

The commander is a Claude Code subagent running Sonnet. It makes decisions. It
does no arithmetic: every number it acts on comes from a skill backed by Rust
code that shares the simulator's own physics.

### Non-goals

- PyO3 `GlobalEnv` bindings.
- Handing off to the torch world model (`train/model.py`). The handoff
  interface is designed for it; wiring it is a later spec.
- Batch evaluation across many seeds.
- Any change to `lbg-viz`, `lbg-dynamics`, or the local `Env`.
- Any change to the existing `agent/skills/*` tree. Those fourteen skills were
  copied from another repository, import `lbg_core.*` and `oracle.*` (neither
  exists here), and do not run. They stay as reference material and are left
  untouched.

## 2. Architecture

```
crates/lbg-agent/
├── src/lib.rs           Session, replay engine, run-directory I/O
├── src/directive.rs     Bandit maneuver directives (serde)
├── src/checkpoint.rs    Trip predicates
├── src/bandit.rs        trait BanditPolicy, directive executors, LvlhEndgame
├── src/phasing.rs       Phase geometry and the shooting solver
├── src/guardmodel.rs    Guard mode inference and response prediction
├── src/tactics.rs       Global tactic playbook
└── src/bin/lbg_tool.rs  One binary, subcommands, JSON in → JSON out

.claude/agents/orbital-commander.md      Agent definition (model: sonnet)
.claude/skills/orbital_status/SKILL.md   ┐
.claude/skills/plan_phasing/SKILL.md     │
.claude/skills/assess_guard/SKILL.md     │ seven skills, each a thin
.claude/skills/propose_tactic_global/    │ wrapper over one lbg-tool
.claude/skills/sim_advance/SKILL.md      │ subcommand
.claude/skills/handoff/SKILL.md          │
.claude/skills/run_report/SKILL.md       ┘

agent/runs/<run_id>/session.json         Episode state (gitignored)
```

`lbg-agent` depends on `lbg-orbital`, `lbg-env`, `lbg-policies`,
`lbg-dynamics`, `serde`, `serde_json`, `clap`.

One binary with subcommands rather than seven bins: one build, one invocation
shape for the agent to learn, one place for shared argument parsing.

Skills live in `.claude/skills/` because that is where Claude Code's `Skill`
tool discovers them. `agent/` holds run data only.

### Why the skills are Rust

Three candidate backings were considered. Python skills over new PyO3 bindings
would match the shape of the existing `agent/skills/` template, but no venv,
`pyproject.toml`, or installed `lbg` module exists in this repo today —
`train/eval_task.py`'s `import lbg` already fails — so that route front-loads
packaging work. Pure-Python skills with their own numpy orbital math avoid all
Rust changes but fork the physics: the planner and the simulator would disagree,
which is precisely the failure mode that makes this class of agent untrustworthy.
Rust CLI tools reuse `lbg-orbital` and `GlobalEnv` directly, so a plan is
computed by the same code that will execute it.

## 3. Session model: deterministic replay

`GlobalEnv` cannot be serialized. `OrbitalGuard` holds its mode machine and
threat-prediction cache behind a `Mutex<GuardState>`, `GlobalEnv::max_steps` is
private, and `GlobalGuardPolicy` has no snapshot hook. Adding one would touch
three crates and introduce a class of bug (silently stale cached state) that is
hard to test for.

Measured throughput is **2.47 M steps/s**; a full twelve-orbit episode is 33 322
steps, or **13 ms**. So the session stores no simulator state at all.

`agent/runs/<run_id>/session.json`:

```json
{
  "run_id": "seed0-a1",
  "seed": 0,
  "cfg": { "...": "GlobalEnvConfig, serialized in full" },
  "timeline": [
    {
      "index": 0,
      "t_start": 0.0,
      "t_end": 4820.0,
      "directive": { "kind": "phase_to", "alt_km": 220.0 },
      "until": [{ "kind": "burn_complete" }],
      "tripped": "burn_complete"
    }
  ],
  "cursor_t": 4820.0
}
```

Every tool call that needs simulator state rebuilds the episode: construct
`GlobalEnv` from `cfg`, `reset(seed)`, then step from t=0 applying the timeline's
directives in order, then continue with whatever the call asks for. Because
`GlobalEnv::reset` is seeded through `ChaCha8Rng` and every directive executor is
deterministic, replay is bit-exact.

Consequences that fall out for free:

- No daemon, no snapshot plumbing, no `GlobalEnv` changes.
- The **full trajectory is available on every call**, so any tool can report
  history without the agent having stored it.
- `undo` is trivial: truncate the timeline and replay.
- The phasing solver can shoot against the real simulator (Section 6).

Replay cost is bounded by the episode clock, not by the number of tool calls: a
session with fifty tool calls still replays at most 33 322 steps per call.

## 4. Directives

A directive is what the Bandit does between checkpoints. Each is a controller
evaluated every tick inside Rust, returning an ECI acceleration that
`GlobalEnv::step` then clips and altitude-filters.

Thrust is bounded: `u_max = 0.05 m/s²`. Nothing here is impulsive. A 58 m/s
Hohmann burn is a 1 160 s finite burn, and the solver must account for that
rather than assume an impulse.

```rust
#[derive(Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Directive {
    /// Zero thrust.
    Coast,
    /// Hold the current orbit against drift; bank phase.
    Drift,
    /// Transfer to a circular orbit at `alt_km` and hold it.
    PhaseTo { alt_km: f64 },
    /// Climb or drop back onto Lady's ring, timed to arrive with the phase
    /// gap nulled. `t_ignition` is absolute episode time.
    RendezvousTransfer { t_ignition: f64 },
    /// Burn normal to the orbit plane at the relative node, nulling the
    /// plane error against Lady.
    PlaneCorrect { max_dv: Option<f64> },
    /// Deliberate off-plan burn along an LVLH-about-Lady direction, to bias
    /// the Guard's ballistic threat prediction, then revert.
    Decoy { dir_lvlh: [f64; 3], duration_s: f64 },
    /// Terminal guidance. `advance` rejects this directive; `handoff` is the
    /// only command that may append it.
    Endgame,
}
```

`PhaseTo` and `RendezvousTransfer` are executed as a **continuous transverse
altitude servo**, not as two-burn Hohmann transfers: thrust at `u_max` along
±`t_hat` while the semi-major axis is away from target, cut when it arrives.
For a 400→200 km change the spiral costs 116.0 m/s against Hohmann's 115.7 m/s
— 0.3% — and Δv is not a budgeted resource in this game, only `u_max` and the
clock are. In exchange the servo has no apsis-alignment timing, no coast-arc
bookkeeping, and no two-burn state machine, and its error signal is monotone,
which makes both the controller and the shooting solver far easier to test.

`Drift` is zero thrust. Once the servo has arrived at a near-circular target
orbit, Kepler holds it; J2's effect on `a` over eighteen hours is negligible
next to the phasing margins, so no station-keeping law is warranted.

### Δv budget note

`GlobalEnv` tracks `dv` per craft but does not enforce a budget. The real
constraints are `u_max` and the episode clock, so directive cost is measured in
*burn seconds*, not in Δv. A 375 m/s plane correction is 7 500 s of burning —
11% of the clock. This is the single most expensive maneuver in the game and
the tactics in Section 8 are largely about not paying for it twice.

## 5. Checkpoints

`until` is a list of predicates evaluated after every tick. The advance stops at
the first one that trips.

```rust
#[derive(Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Checkpoint {
    RangeBlBelow { m: f64 },
    RangeGbBelow { m: f64 },
    PhaseGapBelowDeg { deg: f64 },
    BurnComplete,
    GuardModeChange,
    TElapsed { s: f64 },
    TAbsolute { s: f64 },
    PerigeeBelowKm { km: f64 },
    EpisodeDone,
}
```

`advance` always behaves as if `EpisodeDone` and an implicit clock limit are in
the list, so a malformed `until` cannot hang the agent.

`GuardModeChange` is inferred, not read from the Guard's private state: the
tool calls `env.guard().describe()`, which already publishes `mode`.

Every `advance` returns:

```json
{
  "ok": true,
  "tripped": "range_bl_below",
  "t": 51240.0,
  "t_remaining": 15403.0,
  "geometry": {
    "range_bl_m": 48210.0, "range_gb_m": 5120.0, "range_gl_m": 4980.0,
    "closing_speed_bl_ms": -31.2, "phase_gap_deg": 0.41
  },
  "elements": { "bandit": {...}, "lady": {...}, "guard": {...} },
  "altitude": {
    "bandit_km": 398.2, "bandit_perigee_km": 391.0,
    "floor_km": 200.0, "ceiling_km": 2000.0, "margin_km": 50.0,
    "in_soft_band": false
  },
  "guard": { "mode": "engage", "predicted_miss_m": 4102.0, "predicted_t_go_s": 610.0 },
  "dv": { "bandit_ms": 241.7, "guard_ms": 118.2 },
  "dock_progress": 0.0,
  "done": false, "outcome": null,
  "trail": [[t, range_bl, range_gb, alt_b], "... 100 downsampled rows"]
}
```

That block is the agent's entire view of the world. It is the same block
`status` returns, so there is one shape to learn.

## 6. Phase geometry and the phasing solver

### Phase gap

Defined against Lady's orbital plane so it is meaningful even with plane error:

- `ĥ_L = normalize(r_L × v_L)`
- `r_B⊥ = r_B − (r_B · ĥ_L) ĥ_L`
- `φ = atan2((r̂_L × r̂_B⊥) · ĥ_L, r̂_L · r̂_B⊥)`

`φ` is the angle from Lady to the Bandit measured positive along Lady's motion:
`φ > 0` means the Bandit leads. Rendezvous requires `φ → 0` with the range
closing.

### Drift rate

For near-circular orbits, `n = √(μ/a³)` and

`dn/da = −(3/2) n / a`

so a Bandit `da` below Lady drifts `Δφ̇ ≈ (3/2)(n_L/a_L)|da|` in the
phase-gaining direction. At Lady's 400 km, `a_L = 6.778137e6 m` and
`n_L = 1.1305e-3 rad/s`.

**The usable floor is 250 km, not 200 km.** `AltitudeLimits::filter` starts
clamping at `min_alt + margin`, so a plan that targets the hard floor gets its
thrust rewritten mid-burn. At 250 km the drift is only `3.75e-5 rad/s`, needing
**83 680 s** for half a revolution — past the 66 643 s clock. *Descending is
infeasible for a 180° gap.*

The ceiling is where the authority is. The usable band is 1 950 km up versus
150 km down, and `crates/lbg-env/tests/global_env.rs:318` already asserts that
climbing is the faster way round. Raising to 1 000 km gives `1.50e-4 rad/s`:
17 400 s to work off 150°, plus ~12 700 s of burning for the 636 m/s round
trip. So the solver evaluates the **climb branch first** and reports the descent
branch only where the gap is small enough for the 150 km of usable downward
band to close it in time.

### The solver is a shooting method, not a formula

Closed-form phasing assumes impulsive burns, no J2, and a Keplerian drift. None
of those hold here: burns take 1 000+ s, J2 is on, and the altitude filter can
modify thrust inside the soft band. An analytic plan would not be the plan that
executes.

So `plan_phasing`:

1. Computes an **analytic seed** from the equations above — target drift
   altitude, burn Δv, drift duration, return-transfer ignition time.
2. **Shoots** on the real simulator: builds the candidate timeline, replays the
   episode, measures the achieved phase gap and range at arrival, and corrects
   `t_ignition` and drift altitude by secant iteration until the arrival phase
   gap is under 0.1°.
3. Rejects candidates whose perigee enters the soft band, or whose arrival is
   past the clock.

At 13 ms per replay, thirty shooting iterations cost 0.4 s. The Guard is present
during the shoot and is deterministic, so the plan is evaluated against the
opposition it will actually face.

The solver returns both **catch-up-from-behind** (lower, faster) and
**let-Lady-catch-up** (raise, slower) branches when both fit the clock, plus the
`2π − φ` wrap-around variants. Ranking is by arrival-time margin first,
burn-seconds second.

### Plane correction

Plane error is the angle between `ĥ_B` and `ĥ_L`. Spawn gives up to 2° of
inclination and 2° of RAAN offset, combining to ~2.8°, which at LEO speed costs
`2 v sin(θ/2) ≈ 375 m/s`. `PlaneCorrect` burns normal at the relative node,
which is the cheapest single point. Folding the plane change into the transfer
burns is cheaper still but couples the two solvers; v1 keeps them separate and
`plan_phasing` reports the plane cost alongside the phasing cost so the agent
can sequence them.

## 7. Guard model

`assess_guard` reads what the Guard publishes and adds what the agent needs to
plan against it. The thresholds come from `OrbitalGuardParams`:

| Parameter | Default |
|---|---|
| `engage_on` / `engage_off` | 50 km / 80 km |
| `screen_on` / `screen_off` | 300 km / 500 km |
| `station_offset` (LVLH) | `(0, −2000, 0)` m |
| `screen_lead` | 5 000 m |
| `kp` / `kv` / `u_clip` | 1e-4 / 2e-2 / 0.05 |
| `predict_interval` / `predict_dt` | 60 s / 30 s |
| inner policy in Engage | `lqdg_defender` |

The tool reports the current mode, the range to each threshold, and — for a
candidate timeline — replays it to find **when each threshold trips** and what
the Guard's screen direction will be at that moment.

### The exploitable weakness

`OrbitalGuard` was, until 2026-08-30, a three-mode machine that held station
until the Bandit was inside `screen_on` = 300 km, and whose only lookahead
drifted both craft **ballistically** for half of Lady's period. That is no
longer true. See
`2026-08-30-anticipating-guard-and-commander-run-design.md`: the Guard now has a
fourth mode, `Anticipate`, triggered by an estimate of the Bandit's fastest
possible arrival rather than by range, and its threat prediction propagates the
Bandit under that assumed campaign rather than under gravity alone.

What remains exploitable is narrower and more interesting. The estimate searches
24 sampled drift rings and takes the minimum, assumes the Bandit thrusts at the
Guard's own `u_clip`, and ignores plane error. So it is a *lower bound* on
arrival flown under a *specific* assumed profile. A Bandit that flies something
other than the minimum-time campaign is not where the Guard expects, and a
Bandit parked where the minimum-time solution is genuinely slow reads as
patient. The prediction still refreshes only every 60 s and is still acted on
through a `kp = 1e-4` PD law — but in `Anticipate` that law has hours rather
than minutes, which is exactly what it needed.

`assess_guard` reports `mode`, `predicted_miss_m`, `predicted_t_go_s`, the screen
bearing, `eta_s` and `eta_drift_alt_km`, so the agent can see both what the Guard
expects and how much time it thinks it has.

## 8. Tactic playbook

The skill `propose_tactic_global` (so named to avoid colliding with the dead
`agent/skills/propose_tactic`) wraps the `propose_tactic` subcommand. It ranks
tactics for the current geometry and Guard mode,
and returns each one as **concrete directives ready to submit to `advance`** —
the agent chooses, the skill supplies the numbers.

**`eta_masked_approach`** — Hold a drift orbit whose *minimum-time* estimate
reads long while the campaign actually being flown is short. The Guard samples
24 rings and reports the best; a Bandit parked near Lady's own ring, where the
drift rate goes to zero, or above the minimum-time ring, keeps `eta_s` above
`anticipate_on` and the Guard on station. Commit late, from a ring that reads
patient.

**`late_commit_dive`** — Fly the campaign openly, accept that the Guard
anticipates, and win on settling time instead: cross `screen_on` and `engage_on`
in the shortest wall-clock possible, so the Guard's `kp = 1e-4` law is still
converging on its lead point when the terminal run begins. Trades endgame
difficulty for Guard reaction time. Subsumes the former
`late_high_energy_dive`.

**`plane_correction_during_drift`** — Null the plane error while the drift leg
is running, never as a step of its own. Measured on seed 0: 1.52 deg costs
14 276 s of wall clock because the node gate fires over only ~29% of each orbit,
which does not fit the episode clock unless it overlaps the coast.

**`patient_high_ring`** — Sit high, let Lady come round, pay the return transfer
late. Climbing costs more delta-v than diving but is ~6x more time-efficient per
degree of phase, and a high ring keeps the arrival estimate reading long. The
slow branch, for when the clock allows it.

**`decoy_then_reverse`** — Burn to bias the threat prediction toward one side
of Lady, hold long enough for the 60 s prediction refresh plus PD settling to
commit the Guard's 5 km screen lead there, then reverse and approach from the
opposite bearing. Costs burn-seconds; buys a Guard that is 10 km out of position
at the moment of the threshold crossing.

**`plane_split_approach`** — Retain residual cross-track and arrive out of
Lady's plane. The screen lead is a single point on the predicted approach
direction, and the inner `sentinel` anchors its block point on the Lady–Bandit line, so an
out-of-plane arrival splits the two.

Each returned tactic carries `name`, `rationale`, `directives`, `until` lists,
`suitability_score`, estimated burn-seconds, and the predicted threshold-crossing
times from `assess_guard`.

## 9. Endgame controller and handoff

```rust
pub trait BanditPolicy: Send + Sync {
    fn name(&self) -> &'static str;
    fn accel(&self, x_b: &Vec6, x_l: &Vec6, x_g: &Vec6, t: f64) -> Vec3;
    fn describe(&self) -> serde_json::Value;
}
```

`LvlhEndgame` implements it. It converts to LVLH about Lady (Lady is the clean
reference — she never thrusts), tracks a glide-slope reference speed

`v_ref = √(2 · a_brake · max(d − r_capture, 0))`

with `a_brake` defaulting to 0.06 m/s², adds a repulsive term on the Guard
inside a keep-out radius, and clips at `u_max`. Because capture requires
`dock_time = 5.0 s` of continuous dwell inside `r_capture = 25 m`, the
controller must null relative velocity rather than fly by; the glide slope does
that by construction.

Default handoff trigger is `range_bl < 25 km`. That is inside HCW validity and
inside the Guard's `engage_off` = 80 km, so by the time the endgame runs the
Guard is already in Engage on `lqdg_defender`. That is intended: the endgame
fights the validated Hill-frame policy in the regime where that policy is
correct. The agent may override the trigger.

`handoff` appends an `Endgame` directive with `until: [EpisodeDone]` and returns
the terminal outcome. The trait boundary is where the torch world model plugs in
later; nothing in the agent or the skills changes when it does.

## 10. Tool contract

`lbg-tool <subcommand> --json '<object>'`, one JSON object on stdout. Failures
print `{"ok": false, "error": "..."}` and exit 1.

| Subcommand | Input | Output |
|---|---|---|
| `new` | `seed`, optional `run_id`, optional `cfg` overrides | run_id + status block |
| `status` | `run_id` | status block (Section 5) |
| `plan_phasing` | `run_id`, optional `n_candidates`, `arrival_margin_s`, `alt_floor_km` | ranked plans with feasibility |
| `assess_guard` | `run_id`, optional candidate `timeline` | mode, thresholds, trip times, screen bearing |
| `propose_tactic` | `run_id`, optional `n` | ranked tactics with directives |
| `advance` | `run_id`, `directive`, `until` | trip event + status block |
| `handoff` | `run_id`, optional endgame params | terminal outcome + status block |
| `report` | `run_id` | full timeline, events, outcome |
| `undo` | `run_id`, `to_index` | truncated timeline + status block |

`undo` exists because replay makes rewinding free, and an agent that cannot
rewind will instead push a failing plan to the clock limit.

## 11. Agent definition

`.claude/agents/orbital-commander.md`:

```yaml
---
name: orbital-commander
description: >
  Strategic Bandit commander for the global ECI LBG game. Plans and flies the
  orbital campaign — phasing transfers, plane correction, deception against the
  Guard — then hands off to terminal guidance. Use for whole-planet episodes,
  not the local HCW box.
model: sonnet
tools: Bash, Read, Skill
---
```

Body contains:

- The caveman directive, copied verbatim from
  `agent/skills/caveman_mode/SKILL.md`, so its output style matches the rest of
  the session.
- Mission and win conditions: capture is 5 s of dwell inside 25 m; the Guard
  wins on 1 m contact; the altitude band is 200–2 000 km and busting it loses.
- The tool contract, and the rule that makes the design work: **never compute
  orbital mechanics in your head — every number comes from a skill.** A phase
  gap, a drift rate, a burn duration, a threshold-crossing time: all of them are
  tool output.
- Standard operating loop: `status` → `plan_phasing` → `assess_guard` →
  `propose_tactic` → `advance` to the next checkpoint → re-assess → `handoff` →
  `report`.
- Hard rules: keep perigee out of the soft band; leave clock margin for the
  return transfer and endgame; re-run `assess_guard` after every Guard mode
  change; prefer `undo` and replan over pushing a failing plan.

## 12. Testing

Rust tests in `crates/lbg-agent`:

| Test | Asserts |
|---|---|
| `replay_is_bit_identical` | Same timeline replayed twice → identical states, to the bit |
| `phase_gap_matches_true_anomaly_difference` | Coplanar circular case agrees with `Coe::nu` difference |
| `drift_rate_matches_analytic` | Measured `dφ/dt` over one orbit matches `(3/2)(n/a)da` to 1% |
| `phasing_plan_arrives_within_one_degree` | Executing a solver plan lands the phase gap under 1° |
| `phasing_respects_altitude_floor` | No returned plan puts perigee inside the soft band |
| `phasing_reports_infeasible_when_clock_too_short` | Half a revolution with a 6-orbit clock returns no feasible plan |
| `checkpoint_trips_on_exact_tick` | Each predicate stops on the first tick that satisfies it, not the next |
| `guard_mode_inference_matches_env` | Reported mode equals `env.guard().describe()["mode"]` at every tick |
| `plane_correct_nulls_plane_error` | Residual plane angle under 0.01° after the directive |
| `endgame_captures_from_20km_guard_free` | Reaches `dock_time` dwell with the Guard removed |
| `decoy_biases_guard_screen_direction` | Screen bearing after a decoy differs by more than 30° from the no-decoy case |
| `undo_truncates_and_replays` | State after `undo(k)` equals state after replaying the first k entries |

Plus a golden JSON fixture for seed 0 (`status` after a fixed three-directive
timeline) so tool-output shape changes are caught.

Agent smoke test: run `orbital-commander` on seed 0 and require the episode to
end in `capture`, or failing that with `range_bl` below `engage_on` = 50 km —
the passive baseline is 12 304 km, so either is an unambiguous signal the layer
works.

## 13. Build order

1. `lbg-agent` skeleton: session, replay engine, `status`, `new`. Test:
   `replay_is_bit_identical`.
2. Phase geometry and `Drift`/`Coast`/`PhaseTo`. Tests:
   `phase_gap_*`, `drift_rate_matches_analytic`.
3. Checkpoints and `advance`. Test: `checkpoint_trips_on_exact_tick`.
4. Phasing solver and `plan_phasing`. Tests: the three `phasing_*` tests.
5. `PlaneCorrect`. Test: `plane_correct_nulls_plane_error`.
6. `LvlhEndgame`, `BanditPolicy`, `handoff`. Test:
   `endgame_captures_from_20km_guard_free`.
7. `guardmodel.rs` and `assess_guard`. Test: `guard_mode_inference_matches_env`.
8. `Decoy`, `tactics.rs`, `propose_tactic`. Test:
   `decoy_biases_guard_screen_direction`.
9. `undo`, `report`, golden fixture.
10. The seven `SKILL.md` files and the agent definition. Agent smoke test.

Each step is a self-contained commit with its test, matching the project's
existing "never port now, validate later" rule.

## 14. Repository note

This working copy is **not a git repository** (`git rev-parse` fails), so this
document is written but not committed. `agent/runs/` should be added to
`.gitignore` when the repo is initialized.
