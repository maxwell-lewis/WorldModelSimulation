# Anticipating Guard + Orbital Commander Test Run — Design

Date: 2026-08-30
Status: approved, ready for implementation planning

Supersedes nothing. Extends:

- `2026-08-29-global-orbital-sim-design.md` (the global game)
- `2026-08-29-orbital-commander-agent-design.md` (the commander layer)

It amends Section 8 of the commander design — the tactic playbook — because the
Guard changes here kill two of the five tactics outright. See Section 7.

## 1. Problem

Two gaps, one goal.

**The Guard does not play the long game.** `OrbitalGuard` holds a
`(0, −2000, 0)` LVLH station behind Lady until the Bandit is within
`screen_on` = 300 km. On the twelve-orbit (~18.5 h) global episode that is
almost the entire clock spent parked. Its only lookahead is
`OrbitalGuard::predict`, which drifts both craft **ballistically** for half of
Lady's period and refreshes every 60 s. A Bandit that spends seventeen hours
flying a powered phasing campaign is invisible to it: the ballistic forward
propagation shows an arrival that the Bandit does not intend to fly, and the
mode machine does not react at all until the threat is already 300 km out, at
which point a `kp = 1e-4` PD law needs minutes to move a 5 km screen lead.

The commander design's Section 7 names this as "the exploitable weakness" and
Section 8 builds two of its five tactics on top of it. That was the right call
against the Guard as written. It also means the commander has never been tested
against an opponent that plans on the same timescale it does.

**The commander stack is half-built.** `crates/lbg-agent` ships the session and
replay engine, the phase geometry and altitude servo, checkpoints and the
advance loop, the shooting phasing solver, and the node-gated plane correction.
Missing: terminal guidance and handoff, the guard model, the decoy directive and
tactic playbook, the entire `lbg-tool` CLI (`src/bin/lbg_tool.rs` is a six-line
stub that exits 1), and the agent definition with its seven skills. Nothing can
be run.

The goal is a real test: a Sonnet commander flying the Bandit against a Guard
that anticipates, with the strongest available Hill-frame policy at the terminal
end.

### Non-goals

- Batch evaluation across many seeds. One run, reported.
- Any change to `lbg-dynamics`, the local `Env`, `lbg-viz`, or the world model.
- Changing the local HCW game or any of the five Hill-frame policies'
  *own* behavior. Section 6 retunes `sentinel`'s **parameters** for the global
  game; its control law is untouched and its local defaults stay as they are.
- Folding plane change into the transfer burns. Still separate, as in the
  commander design's Section 6.

## 2. Where phase geometry lives

`phase_gap`, `drift_rate`, `drift_rate_for_alt`, `plane_error` and `wrap_pi`
move from `crates/lbg-agent/src/phasing.rs` into a new
`crates/lbg-orbital/src/geometry.rs`, re-exported from the `lbg-orbital` crate
root.

The dependency graph forces this. `lbg-agent` depends on `lbg-policies`; the
Guard now needs the same phase-gap math the commander uses, and a
`lbg-policies` → `lbg-agent` edge would be a cycle. Duplicating the math in both
crates is the failure mode the commander design explicitly rejected for the
skills ("the planner and the simulator would disagree"), and it applies with
more force here: the Guard's ETA estimate and the Bandit's phasing solver must
be reasoning about the *same* angle or the whole anticipation story is fiction.

The functions are pure orbital geometry over two state vectors. They have no
game state, no session, no directive. `lbg-orbital` is where they belong.

`lbg_agent::phasing` re-exports all five under their existing names, so
`crates/lbg-agent/src/phasing.rs`, `checkpoint.rs`, the tests and any future
caller compile unchanged.

## 3. Rendezvous ETA

The Guard's new sense. One function, in `lbg-policies`:

```rust
pub struct EtaEstimate {
    /// Minimum time for the Bandit to null the phase gap, s. Infinite when no
    /// sampled drift orbit closes the gap.
    pub eta: f64,
    /// Semi-major axis of the drift orbit that achieves it, m.
    pub drift_a: f64,
    /// Leg durations of that campaign, s.
    pub t_out: f64,
    pub t_drift: f64,
    pub t_back: f64,
}

pub fn rendezvous_eta(
    x_b: &Vec6,
    x_l: &Vec6,
    u_max: f64,
    a_min: f64,
    a_max: f64,
    samples: usize,
) -> EtaEstimate;
```

It answers: *if the Bandit flew the fastest phasing campaign available to it
right now, when would it arrive?*

The estimate mirrors the analytic seed in the commander design's Section 6 —
deliberately, so the Guard's model of the Bandit is the Bandit's own model of
itself:

- `phi = phase_gap(x_b, x_l)`, `a_B = rv_to_coe(x_b).a`, `a_L = rv_to_coe(x_l).a`.
- Sample `samples` candidate drift semi-major axes uniformly across
  `[a_min, a_max]`.
- For each candidate `a_d`:
  - `t_out = n(a_B) * |a_d - a_B| / (2 * u_max)`, from the transverse servo's
    `da/dt = 2u/n`.
  - `t_back = n(a_d) * |a_L - a_d| / (2 * u_max)`.
  - `dn = n(a_d) - n_L` is the drift rate on the candidate ring.
  - Phase accumulated during the two transfer legs is credited at the mean of
    the endpoint drift rates: `phi_transfer = 0.5*(n(a_B) - n_L + dn)*t_out
    + 0.5*(dn + 0)*t_back`. The Bandit ends on Lady's ring, so the second leg's
    terminal rate is zero by construction.
  - The residual angle the drift leg must supply is
    `need = wrap_to(-phi - phi_transfer, sign(dn))` — the representative of
    `-phi - phi_transfer` modulo `2*pi` that has the same sign as `dn`, so the
    drift always runs the way the ring actually drifts.
  - `t_drift = need / dn`, and `eta = t_out + t_drift + t_back`.
- Candidates whose `dn` is smaller than `1e-9` rad/s are skipped: a ring at
  Lady's own altitude never closes a gap.
- `eta` is the minimum over candidates; `EtaEstimate` carries the winner's legs.

**Bounds are the usable band, not the hard band.** `a_min` and `a_max` are the
hard altitude limits inset by `altitude_margin_km`, matching the commander
design's finding that `AltitudeLimits::filter` rewrites thrust inside the
margin, so a plan targeting the hard floor is not a plan that executes. At the
defaults that is 250 km to 1 950 km.

**Plane error is excluded on purpose.** Nulling it costs the Bandit burn-seconds
(~7 500 s at 2.8°), but it can be paid during the drift leg, which is coasting
anyway. Adding it would inflate the ETA and make the Guard react *late*.
Excluding it makes the Guard's estimate a lower bound on the Bandit's arrival —
conservative in the direction that matters.

Cost is `samples` closed-form evaluations, called at the existing
`predict_interval` of 60 s. Negligible against the RK4 propagation it sits next
to.

## 4. Anticipate mode

`GuardMode` gains a fourth variant, `Anticipate`, between `Station` and
`Screen`. New `OrbitalGuardParams` fields, all `#[serde(default)]` like the rest:

| Field | Default | Meaning |
|---|---|---|
| `anticipate_on` | `3.0` | Enter `Anticipate` when `eta` < this many of Lady's periods |
| `anticipate_off` | `4.5` | Fall back to `Station` when `eta` exceeds this many periods |
| `anticipate_lead` | `10_000.0` | Distance from Lady, m, along the predicted arrival bearing, held in `Anticipate` |
| `eta_alt_samples` | `24` | Candidate drift orbits sampled by `rendezvous_eta` |
| `powered_predict` | `true` | Use the powered threat prediction of Section 5 |
| `assumed_bandit_u_max` | `null` | Bandit thrust the Guard assumes when propagating the powered prediction, m/s^2. `null` means "use my own `u_clip`" |
| `max_powered_orbits` | `6.0` | Cap on the powered prediction horizon, in half-periods of Lady, so a pathological ETA cannot stall the step |

Transitions. Range owns the two close-in boundaries exactly as today; ETA owns
only the far one:

```
Station     -> Engage      range < engage_on
            -> Screen      range < screen_on
            -> Anticipate  eta < anticipate_on * T_L
Anticipate  -> Engage      range < engage_on
            -> Screen      range < screen_on
            -> Station     eta > anticipate_off * T_L
Screen      -> Engage      range < engage_on
            -> Anticipate  range > screen_off and eta < anticipate_on * T_L
            -> Station     range > screen_off
Engage      -> Screen      range > engage_off
```

Range dominates. A Bandit inside 300 km is a threat whatever its ETA reads, and
`Engage` still hands to the Hill-frame policy inside 50 km where that policy is
valid. The ETA only decides how early the Guard stops loitering.

`T_L` is `rv_to_coe(x_l).period()`, so the thresholds are ~16 700 s and
~25 100 s at the 400 km reference.

**What the Guard does in `Anticipate`.** The same `track_lvlh_point` PD law as
`Screen`, targeting `anticipate_lead` metres from Lady along the predicted
arrival bearing. Two differences from `Screen`, both consequences of having
hours rather than minutes:

- The lead is 10 km rather than 5 km. Further out along the approach line means
  the Guard meets the Bandit earlier in its terminal run, and the extra distance
  is affordable only because there is time to cover it.
- It is entered while the Bandit is still thousands of km away, so the
  `kp = 1e-4` law — which needs minutes to move 5 km — has entirely enough time
  to arrive and settle before the Bandit does.

No separate plane-correction logic. The arrival bearing is a full 3-vector; if
the Bandit is arriving out of Lady's plane, the LVLH lead point has a
cross-track component and the Guard flies to it. That covers the
`plane_split_approach` tactic without special-casing it.

The Guard stays anchored to Lady's LVLH frame in every non-`Engage` mode, so it
never leaves Lady to chase, and the altitude guardrails are never in play for
it.

## 5. Powered threat prediction

`OrbitalGuard::predict` gains a powered branch, used when `powered_predict` is
set and the mode is `Station` or `Anticipate`. `Engage` still skips prediction
entirely; `Screen` keeps the ballistic prediction, because inside 300 km the
remaining flight is short, mostly terminal, and the min-time campaign model no
longer describes it.

The powered branch propagates the Bandit forward under gravity **plus the
assumed min-time servo profile** from Section 3's winning candidate:

- Horizon is `eta`, clamped to `[predict_dt, 0.5 * T_L * max_powered_orbits]`
  with `max_powered_orbits = 6.0`, so a pathological ETA cannot make the Guard
  integrate for hours of wall-clock.
- Step `predict_dt` (30 s), `rk4_step` as today, same `GravityModel`.
- Assumed Bandit thrust at each step: `+u_max * t_hat` while
  `t < t_out` if `a_d > a_B` (`−` if below), zero while `t_out <= t < t_out +
  t_drift`, and the opposite sign of the first leg while
  `t >= t_out + t_drift`. `t_hat` is recomputed from the propagated state each
  step, matching `AltServo`'s transverse thrust axis.
- Lady propagates ballistically, as today.
- Closest approach over the horizon gives `dir`, `miss` and `t_go`, exactly the
  existing `Prediction` shape. The degenerate-bearing fallback is unchanged.

The Guard does not know `u_max` for the Bandit. It uses its own `u_clip`, which
equals the game's `u_max` at the defaults; the field is plumbed as
`assumed_bandit_u_max`, defaulting to `u_clip`, so the assumption is explicit
rather than accidental.

This is the direct fix for the commander design's Section 7 weakness. The screen
bearing becomes the bearing of an arrival the Bandit plausibly *would* fly.

**The ballistic path stays.** `powered_predict: false` with `anticipate_on: 0.0`
reproduces today's Guard exactly, and Section 8 asserts that byte-for-byte. That
is both a regression guard and the control arm for measuring whether any of this
helped.

## 6. Inner policy: sentinel at global scale

`OrbitalGuardParams::inner` default changes from `"lqdg_defender"` to
`"sentinel"`.

`sentinel` is a denial-first interceptor: it holds a block point on the
Lady→Bandit line rather than chasing across open space, and switches to
lead-pursuit homing only once the Bandit is committed. That structure is the
right one for this game — the Bandit *must* come to Lady — and its docstring
records ~60% capture denial against the CEM/MPC oracle, the best claim of the
five.

Its defaults are local-game numbers: `r_block = 15 m`, `engage_dist = 50 m`,
gains sized to saturate at ~100 m of error. The LVLH adapter hands it relative
states at kilometre scale when `Engage` opens at 50 km. New `inner_params`
defaults for the global game:

| Param | Local default | Global default |
|---|---|---|
| `r_block` | 15 | 2 000 |
| `engage_dist` | 50 | 8 000 |
| `kp_block` | 3.0e-3 | tuned |
| `kv_block` | 1.1e-1 | tuned |
| `kp_int` | 6.0e-3 | tuned |
| `kv_int` | 1.5e-1 | tuned |
| `t_go_max` | 8.0 | tuned |

The gains are the one part of this design with no reference implementation to
check against. They are **derived, then measured**: sized so the block phase
saturates near 2 km of error at `u_clip = 0.05` and stays near critical damping
(`kv ≈ 2*sqrt(kp)`), then swept over seeds and pinned to whatever actually holds
the block point without limit-cycling. The concrete numbers land with
`sentinel_global_gains_hold_block_point` in the same commit; nothing is asserted
before it is run.

The local `SentinelParams::default()` is not touched — the local game, its
fixtures and the world-model datasets all depend on it. Only the global Guard's
`inner_params` change.

## 7. Amendment to the commander tactic playbook

The commander design's Section 8 ranks five tactics. Sections 4 and 5 here kill
two of them:

- **`below_threshold_phasing`** — "conduct the entire campaign outside
  `screen_on` = 300 km; the Guard stays in Station and never repositions." Dead:
  `Anticipate` triggers on ETA, which is short long before the range is.
- **`ballistic_miss_approach`** — "choose a drift orbit whose ballistic forward
  propagation misses Lady widely." Dead: the prediction is no longer ballistic.

Three survive unchanged: `decoy_then_reverse`, `plane_split_approach`,
`late_high_energy_dive`. Two replace the dead pair:

**`eta_masked_approach`** — Hold a drift orbit whose *min-time* ETA reads long
while the true campaign is short. The Guard samples 24 rings and reports the
best; a Bandit parked where the min-time solution is genuinely slow — near
Lady's own ring, where `dn -> 0`, or above the min-time ring — keeps `eta` above
`anticipate_on` and the Guard in Station. Commit late, from a ring that reads
patient.

**`late_commit_dive`** — Fly the campaign openly, accept that the Guard
anticipates, and win on settling time instead: cross `screen_on` and
`engage_on` in the shortest wall-clock possible so the Guard's PD law is still
converging on its lead point when the terminal run starts. Trades endgame
difficulty for Guard reaction time. This is `late_high_energy_dive` sharpened
against the new Guard, and the two are merged.

`propose_tactic` ranks these five. The playbook is data in `tactics.rs`, not
behavior, so this amendment is a table edit.

## 8. Testing

Existing tests that must keep passing untouched: everything in
`crates/lbg-orbital`, `crates/lbg-policies`, `crates/lbg-env` and
`crates/lbg-agent` today, in particular
`lvlh_matches_hcw_for_small_separations`, the local Hill-frame policy fixture
tests, and `phasing_is_feasible_within_the_default_clock`.

New:

| Test | Crate | Asserts |
|---|---|---|
| `geometry_reexports_match` | `lbg-agent` | `lbg_agent::phasing::phase_gap` and `lbg_orbital::geometry::phase_gap` are the same function on a sample of states |
| `eta_matches_solver_seed` | `lbg-agent` | `rendezvous_eta` agrees with `solve_phasing`'s best feasible plan arrival time within 15% |
| `eta_on_ladys_ring_requires_a_transfer` | `lbg-policies` | A Bandit co-orbital with Lady at a nonzero gap returns a *finite* ETA whose drift ring is off Lady's, and both transfer legs cost time |
| `eta_is_unreachable_without_thrust` | `lbg-policies` | Zero assumed thrust is the only genuinely unreachable case |
| `eta_is_self_consistent_along_its_own_plan` | `lbg-policies` | Flying the exact thrust profile the estimate prescribes counts the estimate down at roughly one second per second (measured: 1.18 s per second on the antipodal geometry) |
| `eta_is_short_for_a_bandit_one_transfer_from_home` | `lbg-policies` | The mid-campaign fixture the Guard tests use reads 1.76 orbits, inside `anticipate_on` |
| `guard_anticipates_before_screen_range` | `lbg-env` | On the seed-0 episode with a commanded phasing campaign, the Guard leaves `Station` while `range_bl > screen_on` |
| `powered_prediction_beats_ballistic` | `lbg-policies` | Angular error between predicted bearing and the actual arrival bearing is smaller with `powered_predict: true` |
| `ballistic_mode_matches_old_behaviour` | `lbg-policies` | `powered_predict: false`, `anticipate_on: 0.0` reproduces the pre-change Guard trajectory bit-for-bit against a stored fixture |
| `anticipate_hysteresis_does_not_chatter` | `lbg-policies` | ETA oscillating across `anticipate_on` does not flip the mode more than once |
| `sentinel_global_gains_hold_block_point` | `lbg-policies` | Rescaled sentinel holds its block point at km scale without limit-cycling |

The original `eta_is_infinite_on_ladys_ring` was wrong. A Bandit on Lady's own
ring at a nonzero gap can close it — by transferring to another ring and
back — so its ETA is finite, just expensive. Zero thrust is the only case that
is genuinely unreachable.

The original `eta_shrinks_as_bandit_closes` was also wrong, for a more
interesting reason. The estimate is **not monotone**: a drift ring turns the
phase gap one way only, so a campaign that just misses closing it has to go
the whole way round, a jump of `TAU/|dn|`. Taking the minimum over 24 rings
smooths most of that away — 12 rings and 96 rings agree to under 3% — but a
Bandit manoeuvring near a wrap boundary can make the estimate rise while it
closes. Measured: from a 1 400 km ring at a 1.1 rad gap, 1 500 s of flying the
estimate's own plan moves it from 9 801 s to 10 683 s. That is a real property
of phasing, and it is exactly what the `eta_masked_approach` tactic trades on.

Plus the commander design's own Section 12 table, which lands with tasks 6–10.

`ballistic_mode_matches_old_behaviour` needs its fixture dumped **before** any
Guard change, from the current `HEAD`. That is the first step of implementation,
not an afterthought.

## 9. Build order

Each step is a commit, each lands with its tests.

1. Dump the pre-change Guard trajectory fixture from current `HEAD`.
2. Move phase geometry to `lbg-orbital::geometry`; re-export from
   `lbg_agent::phasing`.
3. `rendezvous_eta` in `lbg-policies`, with its unit tests.
4. `Anticipate` mode and the mode-machine rewrite.
5. Powered threat prediction.
6. Sentinel global gains: sweep, pin, wire as `inner_params` default.
7. Commander task 6 — terminal guidance, `Directive::Endgame`, `handoff`.
8. Commander task 7 — guard model, extended to report mode, ETA and the
   anticipate thresholds.
9. Commander task 8 — `Decoy` directive and `tactics.rs` with the Section 7
   playbook.
10. Commander task 9 — the `lbg-tool` CLI.
11. Commander task 10 — `.claude/agents/orbital-commander.md` and the seven
    skills.
12. The run: `orbital-commander` on a seed against the upgraded Guard, then
    `report`.

Steps 1–6 are this spec. Steps 7–11 execute the commander design's existing
plan, amended only where Section 7 changes the tactic table and Section 4 adds a
mode for `assess_guard` to report.

## 10. Expected outcome

Sections 4 and 5 together may make capture impossible for the commander on a
first pass. That is a result, not a defect: the passive-Bandit baseline is a
12 304 km timeout, and the commander design's own smoke test accepts
`range_bl < engage_on` as an unambiguous signal that the layer works.

If the run ends in `intercept` or a timeout, `anticipate_on` is the dial. Taking
it from 3.0 toward 0.0 walks the Guard continuously back to today's behavior,
with `0.0` plus `powered_predict: false` recovering it exactly. The run is
reported with whatever it does, and the dial setting is reported with it.
