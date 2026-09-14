# Wide 10 km local HCW environment — design

Date: 2026-09-04
Status: approved

## Purpose

The local HCW game today spawns the Bandit 300–1800 m from Lady and gives it
240 s. That box is the *close terminal range*. The global (ECI) game handles
whole-planet phasing. Nothing covers the band between them.

This spec adds a **wide-10 km variant of the existing local `Env`**: the same
crate, the same `dt = 0.2`, the same guard stack, the same world model. It is
the regime the world model and the terminal planner are meant to own, once the
orbital commander has closed to ~10 km and handed off.

It is a *variant*, not a new environment. Everything validated about the local
game — the HCW fixtures, the GARE-derived gains, the guard ports — stays
valid, because none of it changes.

## Parameters

| Param | current default | wide-10 km |
|---|---|---|
| `bandit_range_min` / `max` | 300 / 1800 m | 300 / **10 000 m** |
| `max_separation` | 2000 m | **10 500 m** |
| `t_max` | 240 s | **1800 s** (9000 steps) |
| `r_capture` | 25 m | **1 m** |
| `dock_time` | 5 s | 5 s |
| `r_intercept` | 1 m | 1 m |
| `u_max` | 0.05 m/s² | 0.05 m/s² |
| `guard_u_max` | — (uncapped) | **0.05 m/s²** |
| `guard_jitter` | 100 m | **500 m** |
| `lady_pos_max` / `lady_vel_max` | 50 m / 0.05 m/s | unchanged |
| `bandit_vel_max` | 0.5 m/s | unchanged |
| `guard_frac_min` / `max` | 0.0 / 0.6 | unchanged |
| `guard_vel_max` | 0.2 m/s | unchanged |
| `dt` | 0.2 s | unchanged |
| `altitude_km` | 400 | unchanged |

### Why these numbers

- **10 000 m spawn ceiling.** Matches the handoff scale: the orbital commander's
  `handoff` skill triggers under 25 km, and the Guard's `anticipate_lead` sits
  10 km from Lady. 10 km is where the two games meet.
- **`max_separation = 10 500 m`.** A spawn-rejection margin, not a termination
  bound. 500 m of slack above the spawn ceiling so the rejection sampler is not
  fighting the spawn distribution at its own boundary.
- **1800 s.** Crossing 10 km under bang-bang at `u_max = 0.05 m/s²` costs
  `2·sqrt(d/a) = 894 s`. 1800 s is ~2× that: enough for a real approach plus
  evasion and the docking dwell, not so much that loitering is free.
- **300 m spawn floor kept.** The wide env is a superset of the current box, so
  one env covers both the long approach and the close endgame. Far cases are
  diluted in the spawn distribution; if that turns out to matter for training,
  the fix is a range-stratified sampler, not a second env.
- **1 m capture with a 5 s dwell.** Matches the `sentinel_dock` challenge. A
  10 km → 1 m approach is four orders of magnitude, which is the point: it is a
  real docking problem, not a proximity tag.
- **`guard_jitter = 500 m`.** Scaled with the spawn radius so the Guard's
  initial placement stays a comparable fraction of the geometry.

## HCW validity at 10 km

`CLAUDE.md` states the convention: separations under 2 km, HCW linearization
valid, no nonlinear gravity terms. 10 km stretches that, deliberately, and this
section records what it costs.

The leading neglected term scales as `3n²ρ²/r₀`. At `ρ = 10 km`,
`n = 1.13e-3 rad/s`, `r₀ = 6778 km`:

```
3 · (1.13e-3)² · (1e4)² / 6.778e6  ≈  5.7e-5 m/s²
```

That is ~0.1% of the 0.05 m/s² control authority. Integrated open-loop over the
full 1800 s clock it is ~90 m of position — comparable to the capture radius,
which sounds alarming and is not: **the environment is the ground truth by
definition.** The world model learns whatever the simulator does. The error
matters only if this env's trajectories are compared against an ECI propagator,
which nothing in this spec does.

The convention is not changed. `lbg-dynamics` keeps its constants, keeps its
fixtures, and gains no nonlinear terms. What changes is only how far apart the
craft are allowed to start.

## Rust changes

### `crates/lbg-env/src/lib.rs`

- New field `EnvConfig::guard_u_max: Option<f64>`, default `None`.
  - `None` = uncapped, exactly today's behaviour. Existing episodes stay
    bit-identical.
  - `Some(cap)` = the env applies `clip3(&u_g_raw, cap)` after the policy
    returns its acceleration, in `step()`, symmetric with how `u_b` is already
    clipped at `u_max`.
  - The clip lives in the env, never in the policy. `PdGuard` stays unclipped
    internally — that is what the Python port validates against — and its
    fixture tests are untouched.
- New constructor `EnvConfig::wide_10km()` returning the table above.

Why the env and not the policy: at 10 km the PD law commands
`kp · 10 000 m = 2.0 m/s²`, forty times `u_max`. The LQDG family self-clips at
0.05 and merely saturates. Capping in the env makes the fight symmetric across
all five guards without touching any ported policy's numerics.

### `crates/lbg-data/src/bin/gen_rollouts.rs`

- New `--preset default|wide10k` flag. The binary currently hardcodes
  `EnvConfig::default()`.

### `crates/lbg-py/src/lib.rs`

- Expose `guard_u_max` and `max_separation` on `Env::new`. Neither is reachable
  from Python today.

## Python changes

- `train/challenges/wide10k.json`: the preset in challenge form, so
  `eval_task.py --challenge wide10k` works.
- `train/eval_task.py`: plumb `max_separation` and `guard_u_max` through
  argparse and the `lbg.Env(...)` construction in `run_episode`.

## Tests

In `crates/lbg-env` unless noted.

1. **Regression pin.** `guard_u_max: None` produces a rollout byte-identical to
   the one produced before the field existed. This is the guarantee that the new
   field is inert by default.
2. **Cap is enforced.** `pd` guard, Bandit starting 8 km out, `guard_u_max =
   0.05`: every applied `u_G` satisfies `‖u_G‖_∞ ≤ 0.05`. Without the cap the
   same episode exceeds it, so the test proves the clip fires.
3. **Spawn validity.** 1000 seeded `reset`s under `wide_10km()`: every pairwise
   separation ≤ `max_separation`, every Bandit–Lady range within
   `[300, 10 000]`.
4. **Clock is not vacuous.** A bang-bang Bandit aimed at Lady from a 10 km
   spawn reaches `r < 1 m` inside 1800 s. Without this, the preset could be
   unwinnable and no test would say so.
5. **Determinism.** Same seed → identical rollout, single-threaded.
6. **PyO3 surface.** `guard_u_max` and `max_separation` round-trip through
   `lbg.Env(...)`.

## Non-goals

Mid-episode guard switching, the mixture-of-experts router, expert training, and
the new guard policies are all out of scope here. They are the next pieces of
work and each gets its own spec. This one delivers the environment they will be
trained and evaluated in.
