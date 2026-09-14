# ZEM-DG Guard — design

Date: 2026-09-05
Branch: `orbital-commander`

## Goal

Add a sixth Guard policy, `zem_dg`, based on a Zero-Effort-Miss differential-game
command law; regenerate the wide-10 km rollout corpus with all six guards;
retrain the physics-informed world model and recalibrate the mixture-of-experts
router against the new expert; then record the best Bandit run against `zem_dg`
and publish it as a 3D mission-replay artifact of the local Hill-frame box.

The global (whole-planet) game is out of scope for this work.

## 1. The policy

New crate module `crates/lbg-policies/src/zem_dg.rs`, registered as `zem_dg`.

The law is Lady-blind: the Guard plays a pursuit differential game against the
Bandit alone. Given Guard state `(r_G, v_G)` and Bandit state `(r_B, v_B)` in the
Lady-referenced LVLH frame:

```
dr      = r_B - r_G
dv      = v_B - v_G
closing = -dot(dr, dv) / (|dr| + 1e-6)
t_go    = closing > 1e-3 ? |dr| / closing : sqrt(2 |dr| / rho)
zem     = Phi_rr(n, t_go) dr + Phi_rv(n, t_go) dv
gv      = Phi_rv(n, t_go)^T zem
u_G     = rho * gv / |gv|                     (zero when |gv| < 1e-6)
```

`zem` is the relative position that would obtain at `t_go` if neither craft
thrusts — the zero-effort miss under Clohessy-Wiltshire drift. `Phi_rv^T zem` is
the gradient of the terminal miss with respect to the Guard's acceleration, so
the maximum-principle solution is bang-bang at full authority along it.

### Phi blocks

`Phi_rr` and `Phi_rv` are the position-position and position-velocity blocks of
the CW state-transition matrix. They are read out of the existing
`lbg_dynamics::cw_stm(n, t_go)` rather than rewritten:

```
Phi_rr = cw_stm(n, t_go)[0..3, 0..3]
Phi_rv = cw_stm(n, t_go)[0..3, 3..6]
```

This keeps CLAUDE.md's rule that the CW matrices are built in exactly one place.
The blocks are numerically identical to the hand-written forms in the reference
snippet.

### The one deviation: `t_go` cap

The reference snippet leaves `t_go` unbounded. In the wide 10 km box a
barely-closing geometry (`closing` just above the `1e-3` guard) yields
`t_go` on the order of `1e7 s`, hence `n t_go ~ 1e4 rad`, and the CW STM returns
a meaningless oscillation. `t_go` is therefore capped at the bang-bang value

```
t_go_bang = sqrt(2 |dr| / rho)
t_go      = min(t_go, t_go_bang)
```

The cap is a no-op in the fallback branch (where the two are equal by
construction) and only binds when the closing-rate estimate is optimistically
long. At 10 km with `rho = 0.05` it gives `t_go <= 632 s`, so `n t_go <= 0.7 rad`.
It is exposed as `cap_t_go: bool`, default `true`; setting it `false` restores
the uncapped reference behaviour.

### Parameters

| field | default | meaning |
|---|---|---|
| `rho` | `0.05` | commanded acceleration magnitude, m/s^2 |
| `altitude_km` | `400.0` | reference orbit, used for `n` |
| `n_mean_motion` | `None` | explicit mean motion; overrides `altitude_km` |
| `cap_t_go` | `true` | cap `t_go` at the bang-bang time; see above |
| `closing_eps` | `1e-3` | branch threshold on closing speed, m/s |

Parameter struct shape mirrors `LqdgParams` (serde `default` +
`deny_unknown_fields`).

### Clipping

The command norm is exactly `rho`, so every axis is bounded by `rho` and the
elementwise `clip3` at `u_clip = rho` is a no-op. The policy therefore does not
clip internally; the environment-level `guard_u_max` still applies as it does to
every other policy.

### `predict_horizon`

The fixed spec convention: Bandit frozen at its current state, Lady drifts freely
under `A_d` (and is ignored by this law), Guard rolls its own feedback forward
through `(A_d, B_d)`.

### Tests (same commit as the port)

Behavioural, not fixture-based — there is no Python reference for this policy,
the same status as `sentinel`.

1. Command magnitude equals `rho` for a generic geometry, and each axis is
   within `rho`.
2. Head-on geometry: Guard behind a closing Bandit thrusts toward it.
3. Receding Bandit takes the `sqrt(2 d / rho)` fallback branch.
4. 10 km, near-zero closing rate: `n t_go` stays below 1 rad and `u` is finite —
   the cap regression test.
5. `predict_horizon(.., 50)` returns 50 finite states.
6. Closed loop against a ballistic Bandit strictly reduces the Guard-Bandit
   range over 200 s.
7. Degenerate `|gv| < 1e-6` returns exactly zero.

## 2. Registration

- `crates/lbg-policies/src/lib.rs`: `pub mod zem_dg`, re-export `ZemDgGuard`, arm
  in `make_guard`, append to `known_policies()`.
- `gen-rollouts --guard all` reads `known_policies()`, so it picks the new policy
  up with no change.
- `train/dataset.py: GUARD_POLICIES` grows to six entries. This invalidates every
  five-way checkpoint (`v2_guard5.pt`), so the new checkpoint takes a new name.

## 3. Data

```
gen-rollouts --preset wide10k --guard all --bandit all \
             --episodes 30 --seed 0     --out data_wide10k --transitions
gen-rollouts --preset wide10k --guard all --bandit all \
             --episodes 8  --seed 10000 --out data_wide10k_eval --transitions
```

Six guards x three Bandit kinds (random, pursuit, evasive), so 540 training
episodes and 144 held-out. The wide10k preset is `t_max = 1800 s`,
`r_capture = 1 m`, `dock_time = 5 s`, `guard_u_max = 0.05`, spawns 300 m to
10 km.

The episode counts are set to match the existing `data/` corpus in *transition*
count, not episode count: a wide10k episode runs up to 9000 steps against the
1200 of the default preset, so 540 episodes is roughly 3-4 M transitions against
the old 1.08 M. If generation proves slower than a few minutes, the training
episode count is the knob to turn down; the guard split (all six, all three
Bandit kinds) is not.

## 4. World model

`train/train_guard.py --data data_wide10k --out checkpoints/v2_guard6.pt`.

Physics-informed v2: the network learns only `u_hat_g(state, guard_onehot)`; all
three craft are propagated through the exact `(A_d, B_d)`. Report validation MSE
and per-guard `u_g` RMS as a fraction of `u_clip`, so `zem_dg`'s learnability
sits next to `sentinel`'s known ~16 %.

A bang-bang law is discontinuous in the state — the direction is smooth but the
magnitude saturates everywhere — so the expected failure mode is direction error
near `|gv| -> 0`, not magnitude error.

## 5. Router

`train/calibrate_router.py` produces a residual sigma for `zem_dg`, added to
`train/router.py: load_sigmas`. The recorded numbers join the existing table
(lqdg_defender 0.00282 ... sentinel 0.01714).

Note for interpretation, carried over from the previous router work: sigma is a
temperature knob, so a sigma-only sweep proves nothing about expert quality.
Coverage is reported at the shipped `eps` leak and threshold.

## 6. Best run and the 3D replay

1. `train/eval_task.py` at the wide10k challenge, `--guards zem_dg`, both
   planners (`sim`, `model` with `--model-type physics --ckpt
   checkpoints/v2_guard6.pt`), five seeds from 20000.
2. Best run = docked, then lowest capture time, then lowest delta-v.
3. `train/record_replay.py` on that seed and planner, emitting the replay bundle
   (frames plus imagined plans).
4. Publish as a mission-replay artifact: the local 10 km box only, no Earth, no
   global game.

## Expected outcome, stated in advance — and what actually happened

**Predicted, before any run:** a Lady-blind bang-bang pursuer abandons Lady's
approach corridor to chase the Bandit across open space. Against an
equal-authority evader with a planner this is the losing structure that
`sentinel` was designed to avoid, so the planner was expected to dock on most or
all seeds. `zem_dg` would earn its place as a distinct, highly discriminable
expert for the mixture, not as a strong guard.

**Measured, 2026-09-05:** the prediction was wrong, and not marginally. Against
the scripted Bandits, `zem_dg` allowed zero captures in 90 training episodes and
intercepted in 80 of them (30/30 random, 25/30 pursuit, 25/30 evasive); every
other guard in the bank lets the pursuit Bandit through 5-10 times in 30.
Against the CEM/MPC sim oracle at the wide10k challenge it denies capture 4/5
(seeds 20000-4), matching `sentinel`'s tuned denial rate — and `sentinel` was
purpose-built for denial while this law is three lines of guidance.

The reasoning behind the prediction had a hole in it. Abandoning Lady's corridor
only loses if the Guard cannot convert the chase into an intercept, and two
things make it convert here. The Bandit has to *decelerate* into a 1 m dock and
hold it for 5 s, which pins it to a predictable terminal trajectory; and the
environment checks intercept on the segment between samples, so the very high
closing rates a bang-bang pursuer builds up do not tunnel through the 1 m
sphere. `zem_dg` is both a highly discriminable expert and a strong guard.

Head-on closing rates will be much larger than for the reference guards. The
existing segment-based intercept check (minimum distance over the step, not at
the sample points) is what keeps the 1 m intercept sphere meaningful at those
rates; no change is required, but the replay should be inspected for a near-miss
that the segment check catches.

## Out of scope

- The global ECI game and `lbg-viz`.
- A Lady-aware or defender-point ZEM variant.
- Re-tuning any existing guard.
