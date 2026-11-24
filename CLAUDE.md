# CLAUDE.md — LBG World Model (Rust)

## Project overview

This project trains a **world model** for the Lady–Bandit–Guard (LBG) satellite pursuit-evasion game and implements the simulation environment in **Rust**.

The scenario, in LVLH (Hill) frame coordinates around a circular 400 km LEO reference orbit:

- **Lady** — the target satellite. Non-maneuvering; drifts freely under Hill-Clohessy-Wiltshire (HCW) dynamics. "Doesn't move" means *no thrust*, not zero velocity: her state still evolves under orbital mechanics.
- **Bandit** — our agent. Maneuvers to **capture Lady** (reach within a capture radius) while evading Guard.
- **Guard** — the opponent. Tries to **intercept Bandit** before capture. Guard is scripted with one of the reference policies below (PD, LQDG, LQDG-Defender), which are ports of an existing, validated Python implementation.

The world model learns the environment transition function (and optionally opponent behavior) so Bandit can plan/learn against it (model-based RL: e.g., Dreamer-style latent model, or a deterministic learned dynamics + MPC). The physics simulator is the ground-truth data generator; the guard policies are part of the environment from Bandit's perspective.

## Non-negotiable conventions

These match the existing Python codebase and the `hcw-propagate` skill. Do not change them without explicit instruction:

- **State**: 6-vector `[rx, ry, rz, vx, vy, vz]`, meters and m/s, LVLH frame.
- **Timestep**: `dt = 0.2` s (zero-order-hold discretization).
- **Reference orbit**: altitude 400 km. Mean motion `n = sqrt(mu / r0^3)` with `mu = 3.986004418e14`, `R_E = 6378e3`, `r0 = R_E + altitude_km * 1000`.
- **Control**: per-axis acceleration in m/s², clipped elementwise. Guard default clip `u_clip = 0.05`. System-wide u_max lives in ~0.03–0.05 m/s².
- **Typical separations**: under 2 km — HCW linearization is valid; do not add nonlinear gravity terms.
- **Prediction convention** (used by every guard `predict_horizon`): **Bandit frozen** at its current state, **Lady drifts freely** under `A_d`, Guard rolls its own feedback forward. Keep this exactly; downstream logic (meta-agents, IBR) depends on it.
- Discrete update everywhere: `x_{k+1} = A_d x_k + B_d u_k`.

## HCW dynamics

Continuous HCW with mean motion `n` (x radial, y along-track, z cross-track):

```
ẍ = 3n²x + 2nẏ + ux
ÿ = -2nẋ + uy
z̈ = -n²z + uz
```

Continuous-time matrices:

```
A = [ 0      I3 ]        B = [ 0  ]
    [ K      C  ]            [ I3 ]

K = diag(3n², 0, -n²) with K[0,1..]=0 etc.  (only (0,0)=3n², (2,2)=-n²)
C = [[0, 2n, 0], [-2n, 0, 0], [0, 0, 0]]
```

Discretize with ZOH at `dt`: `A_d = exp(A·dt)`, `B_d = ∫₀^dt exp(Aτ) dτ · B`. Implement via the standard augmented-matrix trick: `expm([[A, B],[0, 0]]·dt)` and read off the blocks, or use the closed-form CW state transition matrix (preferred — it's exact and avoids an expm dependency). Provide `hcw_discretized(n, dt) -> (A_d, B_d)` as the single source of truth; every policy and the simulator must consume it.

## Guard policies (reference specs)

Port these three faithfully. They are the opponents the world model must learn to cope with. The Python originals are the authority for numerical behavior; the Rust ports must match them to tight tolerance (see Testing).

### 1. `pd` — PD-toward-midpoint (baseline)

Guard tracks the midpoint of Bandit and Lady positions:

```
r_mid = 0.5 * (r_B + r_L)
u_G   = kp * (r_mid - r_G) - kv * v_G
```

Defaults: `kp = 2.0e-4`, `kv = 2.0e-3`. Reactive, not strategic. No clip in the original — preserve that.

`predict_horizon`: roll Lady freely; each step recompute `r_mid` from frozen `r_B` and predicted Lady position, apply the PD law, step Guard through `(A_d, B_d)`.

### 2. `lqdg` — Zero-sum linear-quadratic differential game (1-v-1, Lady-blind)

Plays the saddle-point game on the relative state `z = x_B - x_G` with dynamics `z_{k+1} = A_d z + B_d (u_B - u_G)` and per-step cost (Guard minimizes, Bandit maximizes):

```
zᵀQz + u_Gᵀ R_G u_G − γ² u_Bᵀ R_B u_B
```

Stacked form: `~B = [-B_d, B_d]`, `~R = blkdiag(R_G, -γ² R_B)` (indefinite). Solve the discrete game algebraic Riccati equation (GARE):

```
P = A_dᵀ P A_d + Q − A_dᵀ P ~B (~R + ~Bᵀ P ~B)⁻¹ ~Bᵀ P A_d
K = (~R + ~Bᵀ P ~B)⁻¹ ~Bᵀ P A_d,   K = [K_G; K_B]  (top/bottom 3 rows)
```

Runtime policy: `u_G = -K_G (x_B - x_G)`, then per-axis clip at `u_clip`.

Defaults: `q_pos = 1.0`, `q_vel = 100.0` (so `Q = diag([1,1,1,100,100,100])`), `rG_diag = 1e8`, `rB_diag = 1e7`, `γ = 3.0`, `u_clip = 0.05`, `γ_max = 100`.

**γ auto-bump**: if the GARE solve fails at the requested γ, multiply γ by 1.5 (capped at `γ_max`) and retry, up to 20 times; error out if it never succeeds. Smaller γ = more H∞-conservative Guard; there's a finite minimum γ below which no stabilizing solution exists. Record both `gamma_requested` and `gamma_used`.

**Rust GARE solver**: the Python code uses `scipy.linalg.solve_discrete_are` with an indefinite `~R`. In Rust, implement the **fixed-point iteration** `P_{n+1} = RHS(P_n)` starting from `P_0 = Q` (this is the method the module docstring describes; converges in ~10–30 iterations for this 6×6 system). Treat as diverged if `||P||` blows up (e.g., > 1e16) or the inner `(~R + ~Bᵀ P ~B)` solve is singular/ill-conditioned. Validate the resulting `P` and `K_G` against the scipy-produced values from the Python reference (dump them once as fixture data).

`predict_horizon`: Bandit frozen, Guard rolls `u_G(z)` with clip through `(A_d, B_d)`. Lady is ignored by this policy — intentional; it's a 1-v-1 game model.

### 3. `lqdg_defender` — Lady-aware LQDG

Same GARE machinery, but the game is played on the **defender point**:

```
x_def = α·x_B + (1−α)·x_L        (full 6-vector blend; default α = 0.4)
z     = x_G − x_def
z_{k+1} = A_d z + B_d u_G − α B_d u_B
```

The sign of the `u_G` coupling is flipped vs. standard LQDG, so: solve the *same* `solve_lqdg_riccati` (with `rB_diag = 1e8` here, note — different from plain lqdg's `1e7`), then **negate the returned Guard gain** and store `K_G := -K_G_raw` so the runtime formula stays `u_G = -K_G z` with clip. Validate `0 < α < 1` at construction.

Effect: Guard loiters near a point 40% of the way from Lady toward Bandit — clusters near Lady when Bandit is far, chases when Bandit closes in.

`predict_horizon`: Bandit frozen, Lady drifts, defender point recomputed each step from frozen Bandit + predicted Lady.

### Policy trait

```rust
pub trait GuardPolicy: Send + Sync {
    fn name(&self) -> &'static str;
    fn compute_acceleration(&self, x_b: &Vec6, x_l: &Vec6, x_g: &Vec6, t: f64) -> Vec3;
    fn predict_horizon(&self, x_b: &Vec6, x_l: &Vec6, x_g: &Vec6,
                       a_d: &Mat6, b_d: &Mat6x3, hp: usize) -> Vec<Vec6>;
    fn describe(&self) -> serde_json::Value; // params + diagnostics (K_G norm, P norm, gamma_used…)
}
```

Register policies in a name→constructor map (mirrors the Python `register_guard_policy` decorator) so configs can select `"pd" | "lqdg" | "lqdg_defender"` by string.

## Rust workspace layout

```
lbg/
├── Cargo.toml            # workspace
├── crates/
│   ├── lbg-dynamics/     # hcw_discretized, propagation, closed-form CW STM
│   ├── lbg-policies/     # GuardPolicy trait, pd / lqdg / lqdg_defender, GARE solver
│   ├── lbg-env/          # game loop, capture/intercept termination, reward, episode records
│   ├── lbg-data/         # rollout generation, serialization (serde + e.g. .npz/parquet export)
│   └── lbg-py/           # optional PyO3 bindings so Python training code can step the env
├── train/                # world-model training (Python/PyTorch, consumes lbg-py or exported data)
└── tests/fixtures/       # reference values dumped from the Python implementation
```

Crate suggestions: `nalgebra` for fixed-size linear algebra (`SMatrix<f64,6,6>` etc.), `serde`/`serde_json` for configs and `describe()`, `rand`+`rand_chacha` for seeded episode initialization, `rayon` for parallel rollout generation, `pyo3`+`maturin` for bindings. Avoid pulling a full scipy-equivalent; the only nontrivial numerics is the 6×6 GARE iteration and a 9×9 (or closed-form) discretization.

## Environment / game loop

- Episode state: `(x_B, x_L, x_G, t)`. Step order per tick: Guard computes `u_G` from current states; Bandit's `u_B` comes from the agent (clipped to `u_max`); Lady's `u_L = 0`; all three advance through `(A_d, B_d)` simultaneously.
- **Termination**: capture if `||r_B − r_L|| < r_capture` (Bandit wins); intercept if `||r_G − r_B|| < r_intercept` (Guard wins); timeout at `t_max`. Fixed by spec: `t_max = 240 s` (4 minutes = 1200 steps at dt=0.2) and `r_intercept = 1 m`. Keep both as config values but treat these as the defaults; do not change without instruction. `r_capture` is still a tunable placeholder (starting point: 25 m) — it is *not* from the reference code.
- **Tunneling check**: a 1 m intercept sphere is small relative to per-step motion (a 1 m/s closing rate moves 0.2 m/step; higher rates can skip the sphere entirely between samples). Check intercept on the *segment* between consecutive states (min distance from `r_G − r_B` linearly interpolated over the step), not just at the discrete sample points. Apply the same segment check to capture for consistency.
- Initialization: randomized but seeded — Lady near origin, Bandit a few hundred meters to ~2 km out, Guard between them or near Lady. Keep all separations < 2 km for HCW validity; reject/resample initial conditions outside that.
- Optional Δv budget accounting per craft (sum of `||u||·dt`) as an episode metric even if not enforced at first.

## World model

Target design (keep modular; the env must not care which model is used):

1. **Data**: generate rollouts of `(state, u_B, next_state, done, outcome)` against each guard policy, mixed. Include the guard policy id as a context feature or train per-policy models — decide empirically, but log which.
2. **Model v0**: deterministic MLP/GRU predicting `Δstate` for all three craft given full state + `u_B` (the guard's action is *latent* — that's the point: the world model must absorb guard behavior). Normalize inputs (positions /1000 m, velocities /1 m/s is a reasonable start).
3. **Model v1**: latent/stochastic (RSSM-style) if v0's one-step model compounds error over the ~50–100 step horizons Bandit needs for planning.
4. **Evaluation**: k-step open-loop rollout error (positions, all three craft) at k ∈ {1, 5, 25, 100}; and *task-level* evaluation — does an MPC/CEM planner over the learned model achieve capture rates comparable to planning over the true simulator?
5. Training lives in `train/` (Python) against the PyO3-wrapped env or exported datasets. Don't reimplement training in Rust unless asked.

## Testing (do this first, and continuously)

- **Golden fixtures from Python**: dump from the reference implementation — `A_d`, `B_d` for (n@400 km, dt=0.2); `P`, `K_G`, `K_B`, `gamma_used` for `lqdg` and `lqdg_defender` at defaults; a handful of `(x_B, x_L, x_G) → u_G` samples per policy; and full 50-step `predict_horizon` outputs. Store as JSON/npz in `tests/fixtures/`.
- **Tolerances**: dynamics matrices and PD outputs should match to ~1e-12 (same math, same order). GARE-derived quantities compare against scipy's solution to ~1e-6 relative (different solver, same fixed point).
- Property tests: `A_d` at `u=0` matches the closed-form CW STM; energy-free drift is periodic in-plane per CW theory; clip is elementwise and idempotent.
- Determinism: same seed → bit-identical rollouts (single-threaded reference path; rayon only across episodes, never within one).
- Every guard policy port lands with its fixture test in the same PR/commit. Never "port now, validate later."

## Global (whole-planet) simulation — second stage

Everything above describes the **local** game: a 2 km HCW box around one
reference orbit. That game is unchanged and remains what the world model and the
planners are trained against. Alongside it there is now a **global** game played
in ECI over the entire planet. Design doc:
`docs/superpowers/specs/2026-08-29-global-orbital-sim-design.md`.

New crates and modules:

```
crates/lbg-orbital/     ECI two-body + J2, RK4, orbital elements,
                        LVLH transforms, altitude guardrails
crates/lbg-env/global.rs      GlobalEnv, GlobalEnvConfig, GlobalOutcome
crates/lbg-policies/global.rs GlobalGuardPolicy, LvlhAdapter, OrbitalGuard
crates/lbg-viz/         Bevy 0.19 3D view (see its README)
```

Conventions for the global game (do not change without instruction):

- **State**: still a 6-vector `[rx, ry, rz, vx, vy, vz]` in metres and m/s, but
  now **ECI with the origin at Earth's centre**. Positions ~6.8e6 m, speeds
  ~7.7e3 m/s.
- **`lbg-orbital` never touches `lbg-dynamics`.** It uses the WGS84 radius
  `R_E = 6378137`, while `lbg-dynamics` keeps `6378e3` to stay bit-compatible
  with the Python fixtures. The two sets of constants are never mixed.
- **Timestep** `dt = 2.0 s`, RK4, control held constant across the step (ZOH).
- **Episode clock** twelve of Lady's orbital periods (~18.5 h). This is a
  physics constraint, not a preference: working off a 180 degree phase gap in
  LEO needs ~17 h even using the altitude floor. See the
  `phasing_is_feasible_within_the_default_clock` test.
- **Spawn**: Lady circular at 400 km / 51.6 deg; Bandit at `nu_L + U(150, 210)`
  degrees — genuinely the far side, ~13 400 km away — with small inclination and
  RAAN offsets; Guard co-orbital with Lady, 1–20 km off.
- **Altitude band** 200–2000 km, with a 50 km soft margin. Enforced twice: a
  thrust filter inside the margin, and hard termination past the bound. The
  filter clamps **two orthogonal axes** — radial, keyed to current altitude, and
  in-plane transverse, keyed to *perigee*. The transverse one is the important
  one; a deorbit burn is transverse, and a radius-only guardrail never fires
  until it is far too late.
- **Guard**: `OrbitalGuard` is a four-mode machine (Station / Anticipate /
  Screen / Engage). Station, Screen and Engage switch on the Bandit-to-Lady
  range with hysteresis; Anticipate switches on `rendezvous_eta`, an estimate
  of the Bandit's fastest possible phasing campaign, so the Guard repositions
  hours before the range thresholds would fire. Its threat prediction
  propagates the Bandit under that assumed campaign rather than ballistically.
  In Engage it delegates through `LvlhAdapter` to `sentinel` (global-scale
  gains in `inner_params`), which is the only regime where the Hill-frame
  policies are valid. Setting `anticipate_on: 0.0` and `powered_predict: false`
  restores the original three-mode ballistic Guard exactly, and
  `crates/lbg-policies/tests/guard_regression.rs` pins that. Lady is the LVLH
  reference — she never thrusts, so her orbit is a clean frame.

`LvlhAdapter` is what keeps the existing validated policy stack alive. The test
`lvlh_matches_hcw_for_small_separations` in `lbg-orbital` is the proof that the
global frame conversion agrees with the local HCW model; if the LVLH sign
conventions are ever touched, that test is the one that catches it.

Quick headless check: `cargo run --release -p lbg-env --bin global_probe -- <seed>`.

## Mixture-of-Claws stage — `crates/lbg-moc` and `moc/`

The Mixture-of-Claws study (LLM specialist agents tuning a Bandit MPC + ECBF
controller) was moved here from `~/Downloads/MetaAgentTest`, the original
Python reference:

```
crates/lbg-moc/   Bandit lifted-prediction MPC (Clarabel + active-set
                  refinement), hard ECBF projection, closed loop, MoC-named
                  guard construction; tests/python_parity.rs vs the Python
moc/              agent, skills, oracle, BO, experiments (Python), running on
                  the Rust sim via lbg-py (moc_simulate, moc_mpc_step, ...)
                  and a local Ollama model; see moc/CLAUDE.md
```

Conventions specific to this stage (do not change without instruction):

- **The Lady is passive** — HCW drift, no thrust. The Python original's
  evasive impulses and frozen-Lady mode are not ported.
- MoC `Params` (`crates/lbg-moc/src/params.rs`) keep the Python field names
  and defaults; Bandit `u_max = 0.03`, horizon 900 s, Lady reached at 1 m.
- `lqdg_hybrid` gained two opt-in fields (`closing_threshold`,
  `freeze_predict_mode`) that reproduce the MoC Python law; both default off,
  so the world-model guard bank is unchanged. `hj_reachability` (mock value
  function) is built by `make_guard` but kept out of `known_policies()`;
  `moc_policies()` lists the MoC five.
- `imagine` (skill 12) bridges the layers: `train/imagine.py` flies the
  world-model planner in imagination under MoC rules (u_max 0.03, 80 m
  keep-out as the imagined loss, 900 s) and returns a predictor summary
  (outcome + Guard threat timeline, no waypoints). It patches `eval_task` module
  globals, which is safe only because it always runs as its own process.

## Working notes for Claude Code

- The three Python files (`guard_pd.py`, `guard_lqdg.py`, `guard_lqdg_defender.py`) are the behavioral spec. When in doubt about sign conventions (especially the defender gain negation and `~B = [-B_d, B_d]` ordering: Guard occupies the **top** 3 rows of K), re-read the docstrings — the sign bookkeeping is the most likely porting bug.
- `rB_diag` differs between `lqdg` (1e7) and `lqdg_defender` (1e8). Not a typo.
- Keep `hcw_discretized` as the only place `A_d`/`B_d` are built. Policies take them as inputs where the Python interface does (`predict_horizon`) and build their own copies at construction where it does (`__init__`) — mirror that, even though it's redundant, to keep the port comparable.
- The `hcw-propagate` skill is available for quick sanity checks of drift trajectories while developing.
- Prefer small, verifiable commits: dynamics → PD → GARE solver → LQDG → LQDG-Defender → env loop → data gen → bindings → training.
