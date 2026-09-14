# Guard-identity mixture of experts — design (S0 + S1)

Date: 2026-09-04
Status: approved

## The vulnerability, stated precisely

The v2 physics world model is `GuardNet(state, guard_onehot) -> û_g`. The guard
one-hot is an **oracle input**. Training supplies it from
`tr["guard_policy"]`; `eval_task.py` supplies it from the `--guard` flag. At no
point does anything *infer* it.

Two consequences:

1. Against an unknown guard the model has no defensible input to give the
   network, so it must be told the answer.
2. If the guard changes its control law mid-episode, the one-hot is simply
   wrong from that moment on, and every planner rollout is wrong with it. The
   planner does not notice, because nothing measures the disagreement.

Worse, the environment cannot currently *stage* this failure:
`EnvConfig.guard_policy` is a single string, fixed for the episode. The bug is
unreproducible with the tools in the repo.

## The fact the fix rests on

The Guard's action is **exactly recoverable one step later**. The Guard
propagates through the same known dynamics as everything else:

```
x_G(k+1) = A_d x_G(k) + B_d u_G(k)
```

`B_d` is 6x3 with full column rank, and the residual
`x_G(k+1) − A_d x_G(k)` lies exactly in its range, so least squares returns
`u_G(k)` with no approximation. Every 0.2 s the router receives a clean,
unambiguous measurement of precisely the quantity the experts are trying to
predict.

This is why a Bayesian filter is the right first router and a learned one is
the challenger rather than the default: the observation is already exact, so
there is nothing for a network to learn to extract from it. What a network could
add is generalization to guards outside the training set — which is S2's
question, not this spec's.

## Decomposition

This document specs S0 and S1. S2 and S3 get their own specs.

| | Piece | Depends on |
|---|---|---|
| **S0** | Switchable guard in the env | — |
| **S1** | Bayesian router + robust planner | S0 |
| S2 | GRU router challenger, ablated against S1 | S0, S1 |
| S3 | Skill-level second tier | S1 |

S2 is deliberately deferred until S1 has produced numbers, because those numbers
decide whether training a router is worth doing at all. S3's skill vocabulary is
undefined and will be brainstormed separately.

## S0 — switchable guard

### Why it is nearly free

`GuardPolicy::compute_acceleration(&self, ...)` takes `&self`, and most
policies hold only fixed parameters: `PdGuard` two gains, the LQDG family a
precomputed gain matrix. A switch is therefore a pointer swap, and the
discontinuity the Bandit observes is genuine rather than a simulation artifact.

**Correction (2026-09-04, after implementation):** this section originally
claimed every policy in the registry is stateless. That is false —
`lqdg_hybrid` carries an `AtomicBool` hysteresis flag
(`crates/lbg-policies/src/lqdg_hybrid.rs`). Because a switch constructs a fresh
instance, that flag is reset, so a switch *to* `lqdg_hybrid` changes behaviour
even when the policy name is unchanged. The consequence reaches the
measurement: `eval_router.py` excludes same-name switches as undetectable,
which is right for the other four policies and wrong for this one.

### Config

```rust
pub struct GuardSwitch {
    pub t: f64,             // switch time, s
    pub policy: String,
    pub params: serde_json::Value,
}

pub struct SwitchConfig {
    pub mean_interval: f64, // seconds between switches, exponential
    pub pool: Vec<String>,  // policies to draw from
}
```

Two new `EnvConfig` fields, both inert by default:

- `guard_switches: Vec<GuardSwitch>`, default empty — explicit scripted
  schedule, for tests and for reproducible evaluation.
- `guard_switch_random: Option<SwitchConfig>`, default `None` — seeded random
  schedule, for generating training data.

`guard_switch_random` mirrors `LadyEvasion` exactly, including the separate RNG
stream (`seed ^ constant`) so that enabling switching never perturbs the sampled
initial conditions. Reusing that pattern rather than inventing a second one
keeps the seeding story in the crate uniform.

### Env

`Env` holds `guards: Vec<Box<dyn GuardPolicy>>` built at construction (fail fast
on an unknown policy name, as `Env::new` already does) plus an active index. On
`reset`, a random schedule is drawn if configured. In `step`, the index advances
when `t` crosses the next switch time.

`Env::guard()` keeps returning the *active* guard, so existing callers are
unaffected.

### Records

`StepRecord` gains the active guard's name. `EpisodeRecord` gains the realized
switch schedule. `lbg-data`'s `Transition.guard_policy` is currently copied from
`ep.guard_policy` — per episode. It becomes per step.

### The dataset trap this creates

`train/dataset.py` keys episodes for the train/val split as:

```python
eps.append(f"{tr['guard_policy']}:{f.name}:{tr['episode_seed']}")
```

The guard name is part of the key because seeds repeat across guard files. The
moment `guard_policy` varies within an episode, **one switching episode splits
into two or more episode keys**, and the by-episode split can then put the
pre-switch transitions in train and the post-switch transitions in validation.
That is leakage across exactly the boundary the model is being evaluated on.

Fix: `lbg-data` emits an explicit `episode_id`, unique per (guard config, file,
seed), and `dataset.py` keys on that. The guard one-hot keeps coming from the
per-transition `guard_policy`.

## S1 — router and robust planner

Lives in `train/router.py`. No new training: it consumes the existing
`GuardNet` checkpoint's heads as its experts.

### Experts

Expert `i` is the existing network evaluated at guard one-hot `i`. All `N = 5`
are evaluated in one batched forward pass per step, so the router costs one
extra network call per step, not five.

### Filter

A discrete HMM forward filter over guard identity.

**Likelihood.** With `r_i = u_G_observed − û_g^i(x)`:

```
p(u_G | i)  ∝  exp( −‖r_i‖² / (2 σ_i²) )
```

**σ_i must be calibrated**, per expert, from held-out residuals on episodes
where guard `i` really was acting. It is not a tuning knob to be guessed. The
residual contains GuardNet's own approximation error, not only wrong-guard
error; an uncalibrated σ makes the posterior overconfident, and an overconfident
posterior defeats the entire purpose, because the planner will read a converged
belief where none exists.

**Transition prior.** Before each update:

```
b⁻(i) = (1 − ε) b(i) + (ε / (N − 1)) Σ_{j≠i} b(j)
```

`ε` is the per-step switch probability, set from the expected switch rate. This
term is what makes re-acquisition possible: without it the posterior collapses
onto one guard, the losing experts' beliefs underflow, and no amount of
contradicting evidence can revive them. With it, every hypothesis retains a
floor of probability mass.

**Update.** Multiply by the likelihood, renormalize.

### Plausible set

```
P = { i : b(i) > 0.05 }  ∪  { argmax_i b(i) }
```

The union guarantees `P` is never empty, including in the transient right after
a switch when every belief may be below threshold.

### Robust planner

CEM scores each candidate action sequence against the worst plausible guard:

```
J(u) = max_{i ∈ P} J_i(u)
```

Cost is `|P|` model rollouts per candidate instead of one. The important
property is the degenerate case: once the posterior has converged, `|P| = 1` and
the expression is identical to today's planner, at identical cost. The
robustness is paid for only while identity is genuinely uncertain — the early
episode and the window after a switch, which is exactly when a wrong commitment
gets the Bandit intercepted.

The alternatives were considered and rejected. A posterior-weighted mixture
propagates the mean guard action, but the mean of two guards is a guard that
exists in no episode, and the planner can route into a trajectory that neither
real guard permits. MAP-commit is best-case optimal and worst-case exactly the
failure this system exists to remove.

## Evaluation

Three arms, or the numbers mean nothing:

| Arm | Guard one-hot from | Role |
|---|---|---|
| Oracle | ground truth | Upper bound |
| MAP | router argmax | Does inference alone suffice? |
| Robust | router posterior + minimax | The proposal |

Metrics, on switching schedules generated by S0:

- **Switch-detection latency** — steps from a switch until the MAP is the new
  guard *and* `b > 0.9`. Reported as a distribution, not a mean; the tail is
  what kills episodes.
- **Capture rate** and **intercept rate** per arm.
- **Robustness tax** — capture rate of Robust vs Oracle on *non*-switching
  episodes. This is the price of the minimax, and it should be near zero once
  the posterior converges. If it is not, the σ calibration is wrong.

## Tests

Rust (`crates/lbg-env`):

1. Empty `guard_switches` and `guard_switch_random: None` → rollouts
   byte-identical to before the fields existed.
2. Scripted switch at `t = T`: the applied `u_G` matches guard A before `T` and
   guard B after, and differs across the boundary.
3. Random schedule is seeded: same seed → same switch times; a different
   evasion seed does not move them.
4. Switching never perturbs initial conditions (separate RNG stream).

Python (`train/`):

5. Fixed guard: posterior converges to the true guard and stays there for the
   rest of the episode.
6. After a switch, the MAP follows within the latency budget: for switches
   between two guards whose commanded `u_G` separate by more than `2 σ` in the
   geometry at hand, the MAP is correct within 25 steps (5 s) on at least 90% of
   switches. The distinguishability precondition is not a hedge — for guards
   that agree in the current geometry, test 7 governs instead, and being slow to
   "detect" a switch that changes nothing observable is correct.
7. **Non-collapse.** In geometries where two guards command near-identical
   `u_G`, the posterior stays split rather than committing. This is correct
   behaviour, not a bug to tune away, and it is the reason the consumer of the
   posterior is a minimax rather than an argmax. A test that demanded
   confident identification here would be a test demanding the router lie.
8. `|P| = 1` → robust CEM returns bit-identical actions to the current CEM,
   given the same planner RNG seed. CEM is stochastic, so this holds only with
   the sampling stream pinned; the assertion is that the minimax wrapper adds no
   perturbation of its own, not that CEM is deterministic.
9. `episode_id` keying: a switching episode yields exactly one episode key, and
   the train/val split never places transitions from one episode on both sides.

## Non-goals

The GRU router (S2), the skill tier (S3), and the new guard policies are all out
of scope. The new guards are worth noting as a reason the interfaces here stay
open: adding a guard means appending to the registry and to `GUARD_POLICIES`,
regenerating that guard's episodes, retraining `GuardNet`, and recalibrating one
`σ_i`. Nothing in the router's structure changes with `N`.
