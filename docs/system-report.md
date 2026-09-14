# The LBG system: what it is, how it runs, and where the LLM sits

*2026-09-14. Every figure here is read from source or from `train/README.md`;
none is recalled.*

## 1. Two games, one codebase

The project simulates Lady–Bandit–Guard satellite pursuit-evasion at two
scales, and the distinction governs everything else.

**The local game** is a 2 km box in the LVLH (Hill) frame around a 400 km
circular reference orbit. Dynamics are Hill-Clohessy-Wiltshire, linearized
and exact at that separation, stepped at `dt = 0.2 s`. Lady drifts without
thrust; Bandit maneuvers to reach her; Guard is one of six scripted policies
trying to touch Bandit first. This is the regime the world model is trained
and scored in.

**The global game** is the whole planet. State is a 6-vector in ECI with the
origin at Earth's centre — positions ~6.8e6 m, speeds ~7.7e3 m/s — propagated
by RK4 with J2 at `dt = 2.0 s`. The episode clock is twelve of Lady's orbital
periods, about 66 643 s (~18.5 h). Bandit spawns roughly 13 400 km from Lady,
at 350–550 km altitude, with up to 2° of inclination and RAAN error. A
passive Bandit times out 12 304 km away.

The two never share constants. `lbg-orbital` uses the WGS84 radius
`R_E = 6378137`; `lbg-dynamics` keeps `6378e3` to stay bit-compatible with the
Python fixtures the Rust ports were validated against. Mixing them is a bug,
and the separation is structural: `lbg-orbital` never calls `lbg-dynamics`.

The bridge between them is `LvlhAdapter`, which converts a global relative
state into the Hill frame so the validated local policies can run inside it.
The test `lvlh_matches_hcw_for_small_separations` is the proof that the
conversion agrees with the local model, and it is the test that catches any
future sign-convention error.

## 2. Winning and losing the global game

- **Win:** 5 s of continuous dwell inside 25 m of Lady (`r_capture: 25.0`,
  `dock_time: 5.0`).
- **Lose:** Guard touches Bandit within 1 m (`r_intercept: 1.0`); or Bandit
  leaves the 200–2000 km altitude band; or the clock expires.

Both proximity checks run on the *segment* between consecutive states, not at
the sample points. A 1 m sphere at 2 s steps would otherwise be trivially
tunneled through.

The altitude band is enforced twice: a thrust filter inside a 50 km soft
margin, and hard termination past the bound. The filter clamps two orthogonal
axes — radial, keyed to current altitude, and in-plane transverse, keyed to
**perigee**. The transverse one matters more: a deorbit burn is transverse, and
a radius-only guardrail fires far too late. The practical consequence for any
planner is that the usable band is 250–1950 km, not 200–2000: inside the margin
your thrust gets rewritten mid-burn.

## 3. The Guard predicts; it does not watch

`OrbitalGuard` is a four-mode machine — Station, Anticipate, Screen, Engage.
Station, Screen and Engage switch on Bandit-to-Lady range with hysteresis
(`engage_on: 50 000 m`, `screen_on: 300 000 m`, each with a separate
`*_off` for the way back out). Station holds a fixed offset
`[0, -2000, 0]` from Lady.

Anticipate is the interesting one. It does not switch on range at all: it
switches on `rendezvous_eta`, an estimate of the Bandit's *fastest possible
phasing campaign*, and fires when that estimate drops below `anticipate_on:
3.0` of Lady's orbital periods. So the Guard repositions hours before any
range threshold would trip. Its threat prediction propagates the Bandit under
that assumed minimum-time campaign rather than ballistically.

This is the single most consequential design fact in the global game, and it
is also the exploitable one. The Guard acts on a prediction, not a
measurement, and the prediction has specific, documented gaps:

- the estimate is a minimum over 24 sampled drift rings and is **not
  monotone** — on seed 0, a dive to the altitude floor moved it from 26 319 s
  *up* to 29 717 s over 45 000 s, tripping nothing;
- it assumes the Bandit thrusts at the Guard's own `u_clip` and ignores plane
  error entirely;
- it refreshes only every `predict_interval: 60.0` s and acts through a
  `kp = 1e-4` PD law, so the defended bearing takes minutes to settle even
  after the Guard has decided.

The opening is therefore never "it cannot see thrust." It is the difference
between the campaign it assumes and the one actually flown.

Only in Engage does the Guard delegate, through `LvlhAdapter`, to `sentinel`
with global-scale gains. That delegation boundary — 50 km — reappears below as
the exact boundary of world-model validity, and that is not a coincidence.

Setting `anticipate_on: 0.0` and `powered_predict: false` restores the
original three-mode ballistic Guard exactly;
`crates/lbg-policies/tests/guard_regression.rs` pins that.

## 4. The world model: learn only what is unknown

The naive world model predicts Δstate for all three craft. This one does not,
and the reason is the project's central design decision.

`(A_d, B_d)` are known exactly. Lady is ballistic. Bandit's control is our own
input. The *single* unknown in the transition function is the Guard's
acceleration. So the model learns exactly that and nothing else:

```
û_g = f(state, guard_onehot)
```

The planner then propagates all three craft through the exact dynamics.
Bandit and Lady prediction error is **zero by construction** — docking
precision stops being model-limited. A network fitted to known linear dynamics
would only add error.

Input is an 18-dim normalized state (three 6-vectors) plus a 6-wide guard
one-hot: 24 dims. Output is `u_g` in units of 0.05 m/s². The six guards are
`pd`, `lqdg`, `lqdg_defender`, `sentinel`, `lqdg_hybrid`, `zem_dg`.

### Where the model is valid, and why the boundary is hard

Inside 50 km the Guard is in Engage, running `sentinel` — a pure function of
the relative state, which is exactly the object a memoryless network can
represent. Outside 50 km the Guard is in Station, Anticipate or Screen, and
those track a *cached* predicted bearing refreshed every 60 s and carrying
hysteresis. The same relative state can produce different commands depending
on history.

Measured, that is ~13% RMS error beyond 50 km against ~6–11% inside it, and
**no amount of training closes it**, because outside Engage the target is not
a function of the input. The planner therefore uses the model where the model
is defined and treats the Guard as ballistic beyond it — honest, and cheap,
since at that range the Guard cannot reach the Bandit inside the planning
horizon anyway.

### Accuracy collapses at 10 km; planning does not care

Held-out per-guard RMS of `u_g` on the wide10k regime, as a percentage of
`u_clip`:

| guard | RMS(err) m/s² | % of `u_clip` | skill |
|---|---|---|---|
| pd | 0.0327 | 65% | 0.11 |
| lqdg | 0.0240 | 48% | 0.12 |
| lqdg_defender | 0.0101 | 20% | 0.19 |
| sentinel | 0.0292 | 58% | −0.08 |
| lqdg_hybrid | 0.0130 | 26% | 0.24 |
| zem_dg | 0.0376 | 75% | −0.30 |

Two guards are predicted *worse than a constant*. The historical model
reached ~1.5% of `u_clip` on the 2 km preset. And yet, at the wide10k
challenge — five seeds from 20000, 1 m dock, 5 s dwell:

| planner | capture | intercept | best run |
|---|---|---|---|
| CEM/MPC over the true simulator | 1/5 | 4/5 | seed 20004, 898.4 s, 51.26 m/s |
| CEM/MPC over `v2_guard6.pt` | 1/5 | 4/5 | seed 20004, 952.2 s, 54.13 m/s |

The learned model matches its own oracle. Action accuracy and task
performance are close to decoupled here, which is why **guard-action accuracy
was made the success criterion for the MoE work rather than capture rate** —
capture rate cannot resolve the difference between these two planners.

### The mixture of experts, and its honest result

The dense `GuardNet` conditions on guard identity through a single additive
256-dim shift at the input layer — 1.1% of its parameters — ahead of a shared
trunk. That cannot represent both a bang-bang law (`zem_dg`, `|u| = 1.0` on
every sample) and a smooth one (`lqdg_defender`) at once, and MSE across the
two drags the trunk to a mean serving neither.

`MoEGuardNet` replaces the trunk with 8 whole expert networks and a learned
gate — `Linear(24→32) → SiLU → Linear(32→8)` — selecting top-2 per sample
with renormalized weights, plus a Switch-Transformer load-balance auxiliary
`N · Σ f_i · P_i`. Dispatch is dense-compute with masking rather than
gather/scatter: at CEM batch sizes (3200 rows) that is simpler and no slower,
and the design is about which *parameters* are active, which masking does not
change.

The pre-registered sizing, B1, was 8 experts × `MLP(24→256→256→3)`, depth 2,
top-2 — 146 990 active parameters, **1.06×** the dense net, so any gain would
be attributable to specialization rather than compute.

**B1 failed.** Routing was not the problem: no collapse at either sizing (max
expert share 16.2%, all 8 experts live) and the routing is genuinely
differentiated — `sentinel` concentrates on e6/e7 (24%/23%), `zem_dg` on e3
(25%), `lqdg_defender` actively avoids e6/e7 (5%/3%). At 1.06× the model
*reallocates* capacity instead of adding it: the two hard guards improve
(`zem_dg` +0.334, `sentinel` crosses to positive) while the two the dense
model already handled well regress (`lqdg_defender` −0.579, `lqdg_hybrid`
−0.278), aggregate roughly flat (50.0% → 48.9% RMS).

What ships is the **depth-3 variant at 2.00× active parameters, explicitly not
B1**. Every one of the six guards improves — the only configuration tried for
which that is true — aggregate RMS falls 50.0% → 43.2%, `sentinel` crosses
−0.161 → +0.141, `zem_dg` closes 89% of its gap to zero, and routing does not
collapse (max share 17.0%, 8 of 8 live).

It ships with its failure stated rather than amended. The pre-registered gate
required `zem_dg` R² > 0; it is **−0.080**, and −0.080 is not greater than
zero. The gate was not relaxed, re-scoped, or re-run against a different
threshold. Two caveats bind any use of the checkpoint: the depth-3 comparison
is **confounded by construction** — at 2.00× compute its gains cannot be
attributed to routing, so it buys accuracy with parameters, not architecture —
and `zem_dg` remains unusable wherever a calibrated magnitude matters. That
last failure is a loss-function mismatch, not a capacity shortfall: MSE
against a direction-only bang-bang target regresses to a near-zero conditional
mean.

## 5. The commander layer: how an LLM flies the campaign

`crates/lbg-agent` exists so a language model can command the global game
without doing orbital mechanics. Its architecture is shaped by one constraint
and one prohibition.

### The session stores no simulator state

A `Session` is a seed, a config, and an ordered list of directives. State is
rebuilt by **replaying from t = 0** whenever it is needed. A full twelve-orbit
episode is 33 322 steps and replays in about 13 ms — cheaper than snapshotting
would be, and `GlobalEnv` cannot be snapshotted anyway, because `OrbitalGuard`
keeps its mode machine and threat-prediction cache behind a private `Mutex`.

Three properties fall out of this and all three matter to the LLM:

- **`undo` is free.** Rewinding is dropping entries off a list.
- **Replay is deterministic.** Every executor is rebuilt from scratch, so a
  session replays to the same trajectory — including the stochastic CEM
  endgame, which carries its seed in the directive.
- **A plan can be evaluated by flying it.** `plan_phasing` returns options
  *already executed* in scratch sessions against the real, deterministic
  Guard, not options estimated by a formula.

### Directives and checkpoints

A directive is a controller evaluated every tick, returning an ECI
acceleration. `GlobalEnv::step` clips it to `u_max` and passes it through the
altitude filter, so a directive may command anything and is told what it
actually got.

| Directive | What it does |
|---|---|
| `Coast` | Zero thrust. |
| `Drift` | Zero thrust, held deliberately to bank phase. Distinct from `Coast` only in intent, which the report reads back. |
| `PhaseTo { alt_km }` | Drive semi-major axis to a circular orbit at `alt_km` and hold it. |
| `PlaneCorrect { max_dv }` | Burn normal to the plane, nulling plane error; thrusts only near the relative node, coasts away from it. |
| `Decoy { dir_lvlh, duration_s }` | Deliberate off-plan burn to bias the Guard's threat prediction. |
| `Endgame { params }` | Analytic terminal guidance. `advance` refuses it; only `handoff` may append it. |
| `EndgameModel { model, cfg, seed }` | Terminal guidance that *plans*: CEM/MPC over the learned guard model. |

The last two are the model's two halves. `LvlhEndgame` is a control law that
knows the answer analytically; `ModelEndgame` knows only physics it can derive
and an opponent it has learned, and searches for a plan.

Rather than stepping a simulator, the commander submits a directive plus a
list of **checkpoints** and gets control back when the first one fires:
`range_bl_below`, `range_gb_below`, `phase_gap_below_deg`, `burn_complete`,
`guard_mode_change`, `t_elapsed`, `t_absolute`, `perigee_below_km`,
`episode_done`. This is the central interaction primitive: the LLM says *what
to do and what to watch for*, and the simulator resolves hours of flight in
one call.

Every entry also carries a free-text `note`. The simulation never reads it. It
exists because a timeline of `phase_to` calls records what happened and none
of the reasoning that produced it — the 3D viewer shows the note beside the
directive.

### The tool surface

`lbg-tool` exposes nine JSON subcommands: `new`, `status`, `plan_phasing`,
`assess_guard`, `propose_tactic`, `advance`, `handoff`, `report`, `undo`.
The `orbital-commander` agent (model: sonnet; tools: Bash, Read, Skill) drives
them in a loop: status → plan → assess → propose → advance → re-assess →
handoff → report.

The prohibition is stated in the agent definition and it is the load-bearing
rule of the whole design:

> **Never compute orbital mechanics in your head. Every number comes from a
> skill.** Phase gaps, drift rates, burn durations, transfer times,
> threshold-crossing times, feasibility — all of it is tool output. You choose
> between options the tools have already evaluated; you do not derive them.

This is a division of labour, not a safety rail. The tools are good at
quantities; the model is good at judgment under a prediction mismatch. So
`plan_phasing` returns ranked campaigns already flown, `assess_guard` returns
the Guard's mode plus the exact absolute time each of its boundaries first
trips under a candidate plan, and `propose_tactic` returns entries from a
curated playbook that each trade on a documented Guard property. The LLM's job
is to compare `predicted_miss_m` against its actual plan and notice when the
Guard is defending a bearing it does not intend to use.

The playbook is curated in both directions: two tactics were **deleted** when
the Guard changed. `below_threshold_phasing` assumed the Guard sleeps until
300 km, and `ballistic_miss_approach` assumed it cannot see thrust. Both
became false when `powered_predict` landed, and offering them would be
advising the agent to plan against a Guard that no longer exists.

### What the tools know that the model cannot derive

Three measured facts, encoded as hard rules, illustrate why the split is drawn
where it is:

1. **Climbing is usually faster.** The usable band is 1950 km up against only
   150 km down; descending cannot close a wide phase gap inside the clock.
2. **Plane error is paid during the drift leg, never as a separate step.** It
   is the most expensive maneuver in the game — 1.5° measured 208 m/s and
   14 276 s of wall clock, because the node gate fires over only ~29% of each
   orbit. Phasing on seed 0 arrives at 55 910 s; *sequenced after* a plane
   correction it is 70 186 s against a 66 643 s clock, and does not fit. Issued
   *during* the drift it overlaps idle coasting, and a cross-track burn barely
   moves the semi-major axis, so the planned drift rate survives.
3. **A plan is a bundle, and correcting the plane invalidates the rest of it.**
   Drift orbit, drift-end time and return altitude were solved against the
   orbit as it was. Measured: reusing the old drift-end time after a correction
   put arrival at 839 960 m instead of 6 749 m. Re-solving predicted 35 698 m
   and delivered 35 698 m.

No language model derives those from first principles mid-episode. Every one
is a tool result or a recorded measurement, which is the point.

### Handing off

`handoff` is the only command that may append a terminal-guidance directive,
and it captures from anywhere inside roughly 200 km (measured: 100 km costs
7 848 s and 295 m/s). The standing instruction is never to close the last tens
of kilometres by hand — relative motion at that range is not a simple periodic
drift, and a manual run lost ~9 000 s of clock oscillating between 30 km and
120 km before `undo` recovered it. The conservative-looking option was the
dangerous one.

## 6. How the pieces compose

```
                 ┌─────────────────────────────────────────┐
   LLM           │ orbital-commander (sonnet)              │
   judgment      │  compares plans, spots prediction gaps  │
                 └───────────────┬─────────────────────────┘
                                 │ JSON, nine subcommands
                 ┌───────────────▼─────────────────────────┐
   quantities    │ lbg-agent: phasing · guardmodel ·        │
   and search    │ tactics · directives · worldmodel        │
                 └───────────────┬─────────────────────────┘
                                 │ replay from t=0, 13 ms
                 ┌───────────────▼─────────────────────────┐
   ground truth  │ lbg-env::global  ×  lbg-policies::global │
                 │ lbg-orbital (ECI, J2, RK4, LVLH)         │
                 └───────────────┬─────────────────────────┘
                                 │ LvlhAdapter, inside 50 km
                 ┌───────────────▼─────────────────────────┐
   local game    │ lbg-dynamics (HCW) · six guard policies  │
                 │ ← the MoE guard model is trained here    │
                 └─────────────────────────────────────────┘
```

Training lives in `train/` (Python/PyTorch) against exported episode data or
the PyO3 bindings in `lbg-py`; `lbg-viz` renders flown sessions in Bevy.

## 7. What the system is actually demonstrating

Stripped of the orbital dressing, three claims:

1. **Learn only the unknown.** Where dynamics are known exactly, fitting them
   costs accuracy. Isolating the one latent object — the opponent's action —
   made docking precision stop being model-limited.
2. **Know where your model is defined.** The world model's validity boundary
   is not a tuning choice; it is the range at which the opponent stops being a
   function of the observable state. The planner respects it and falls back to
   ballistic beyond it.
3. **Give the language model the decisions, not the arithmetic.** Every
   quantity comes from a tool that computed it, usually by flying it. The
   model's contribution is choosing among evaluated options and recognizing
   when the opponent is defending the wrong bearing — which is judgment under
   an adversary's model error, and is the part the tools cannot do.

The MoE result belongs to the same standard. The pre-registered gate failed,
the shipped variant is confounded by construction, and both facts are written
into the README beside the numbers that look good.
