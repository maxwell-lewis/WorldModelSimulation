# World-model training (Python)

Consumes transition JSONL exported by the Rust `gen-rollouts` binary.

## Challenge presets — no retraining required

`eval_task.py --challenge <name>` loads `train/challenges/<name>.json`
(explicit CLI flags still win): `paper_flyby`, `midpoint_dock`,
`hybrid_tight`, `evasive_lady`, `sentinel_dock`, `paper_ecbf`, `wide10k`.

`wide10k` is the 10 km variant: 300–10 000 m spawns, a 1800 s clock, 1 m
docking, and the Guard capped at the Bandit's own 0.05 m/s². It is the
regime the terminal planner owns once the orbital commander has handed off.
It deliberately sets no `guards` key, so it inherits the full
`GUARD_POLICIES` list and a newly added guard joins the 10 km benchmark
automatically instead of being silently left out of it.

The physics world model (v2) learns **only** the guard's action
û_g(state | guard one-hot). Capture radius, dock dwell, clocks, initial
geometry, ECBF radius, and the evasive Lady never enter the model —
challenges along those axes run against the same checkpoint. Lady impulses
are unpredictable by construction: the planner propagates the conditional
mean (ballistic Lady) and MPC replanning absorbs realized impulses. Only a
**new guard policy** requires a retrain (append to `GUARD_POLICIES`,
regenerate that guard's episodes, rerun `train_guard.py`).

## Workflow

```bash
# 1. Generate data (from repo root)
cargo run --release -p lbg-data --bin gen-rollouts -- \
    --guard all --bandit all --episodes 500 --transitions --out data

# 2. Train the v0 deterministic delta model
python train/train_v0.py --data data --out train/checkpoints/v0.pt

# 3. Evaluate k-step open-loop rollout error (k ∈ {1, 5, 25, 100})
#    Use a held-out dataset (different --seed at generation) for honest numbers.
python train/eval_rollouts.py --data data_eval --ckpt train/checkpoints/v0.pt

# 4. Task-level eval: CEM/MPC capture rate, learned model vs true simulator
#    (needs the lbg extension: pip install maturin && maturin develop --release
#     from crates/lbg-py). planner=sim is the oracle upper bound.
python train/eval_task.py --ckpt train/checkpoints/v0.pt --episodes 10
```

## Design

- **v0** (`model.py: DeltaMLP`): deterministic MLP predicting `Δstate` (all
  18 dims: Bandit, Lady, Guard) from full state + `u_B`. The guard's action
  is *latent* — the model must absorb guard behavior. Guard policy id is fed
  as a one-hot context feature (empirical question whether per-policy models
  do better; this keeps one model and logs the choice).
- Normalization: positions /1000 m, velocities /1 m/s, actions /0.05 m/s².
- **v1** (future): RSSM-style latent model if v0 compounds error too fast
  over the 50–100 step planning horizons.
- **v2** (`train_guard.py`: `GuardNet`, used via `--model-type physics`):
  physics-informed world model. `(A_d, B_d)` are known exactly and Lady is
  ballistic, so the only unknown in the transition function is the guard's
  action — learn û_g(state, guard_onehot) and propagate everything through
  the exact dynamics. Bandit/Lady prediction is exact by construction,
  which is what 1 m docking precision requires (v0's ~1.5 m open-loop error
  at k=100 straddles the dock radius; v2 closes the capture-rate gap to the
  true-simulator planner entirely).
- **Task eval** (`eval_task.py`): MPC with a CEM planner, replanning every
  `--replan` steps over a `--horizon`-step lookahead. The candidate
  population is seeded with an expert velocity-tracking rendezvous law
  (braking-envelope glide slope `v = √(2·a·d)`) — pure CEM around a zero
  mean cannot discover 200-second coordinated accelerate/brake maneuvers
  from 20-second greedy windows. The expert seed is rolled through the true
  dynamics for `planner=sim` but through the learned model for
  `planner=model`, so the model branch never touches the real simulator.

Requires: `numpy`, `torch`.


## The zem_dg guard, and the world model at 10 km (2026-09-05)

`zem_dg` is the sixth guard: a zero-effort-miss differential-game pursuit law
that commands bang-bang thrust along `Phi_rv^T ZEM` (see
`crates/lbg-policies/src/zem_dg.rs` and the design note at
`docs/superpowers/specs/2026-09-05-zem-dg-guard-design.md`). `GUARD_POLICIES` is
now six-way, so `v2_guard5.pt` and every earlier checkpoint no longer load; the
current checkpoint is `checkpoints/v2_guard6.pt`, trained on 3.72 M pairs from
the six-guard wide10k corpus.

### zem_dg is the strongest guard in the bank

Against the scripted Bandits it allowed zero captures in 90 training episodes
and intercepted in 80 of them (30/30 random, 25/30 pursuit, 25/30 evasive).
Every other guard lets the pursuit Bandit through 5-10 times in 30.

At the wide10k challenge, five seeds from 20000, 1 m dock with a 5 s dwell:

| planner | capture | intercept | best run |
|---|---|---|---|
| CEM/MPC over the true simulator | 1/5 | 4/5 | seed 20004, 898.4 s, 51.26 m/s |
| CEM/MPC over `v2_guard6.pt` | 1/5 | 4/5 | seed 20004, 952.2 s, 54.13 m/s |

That denial rate matches tuned `sentinel`, which was purpose-designed for it.
The prediction written down before the run — that a Lady-blind pursuer would
abandon Lady's corridor and lose — was wrong, and the design note records why:
the Bandit has to decelerate into a 1 m sphere and hold it for 5 s, which pins
it to a predictable terminal trajectory, and the segment-based intercept check
means the high closing rates a bang-bang pursuer builds up do not tunnel through
the sphere.

### Action accuracy collapses at 10 km, and planning does not care

Held-out per-guard RMS of `u_g`, against `RMS(u)` for predicting zero:

| guard | saturated | RMS(err) m/s² | % of `u_clip` | skill |
|---|---|---|---|---|
| pd | 72.0% | 0.0327 | 65% | 0.11 |
| lqdg | 49.3% | 0.0240 | 48% | 0.12 |
| lqdg_defender | 2.8% | 0.0101 | 20% | 0.19 |
| sentinel | 55.2% | 0.0292 | 58% | −0.08 |
| lqdg_hybrid | 13.0% | 0.0130 | 26% | 0.24 |
| zem_dg | 0.0% (per axis) | 0.0376 | 75% | −0.30 |

(The saturation column here is per-axis, and reads 0.0% for `zem_dg`;
`eval_guard_accuracy.py` counts a sample as saturated if *any* axis is at the
limit, which puts `zem_dg` at 0.3%. Same guard, two conventions.)

The historical model reached ~1.5% of `u_clip` on the 2 km preset with no guard
clip. Restricting to the near field does not rescue it (best skill 0.29 at
`d_BL < 500 m`), and `zem_dg` is worse than predicting zero in every band.

And yet the model planner matched the sim oracle outcome-for-outcome on all five
seeds above, three of them agreeing to within 0.4 s. This is the same effect
already documented for `sentinel`: model accuracy is not monotonically good in
adversarial planning, and MPC feedback absorbs a large one-step action error.
Treat `v2_guard6.pt` as task-adequate for planning and as *not* good enough for
the router, whose likelihood is exactly this residual.

## Guard-identity router (mixture of experts)

The physics world model learns `û_g(state | guard one-hot)` — it is *told* which
guard it faces. A guard that changes control law mid-episode therefore corrupts
every planner rollout silently. The router infers the guard instead.

### How it works

The Guard propagates through the same known dynamics as everything else, so
`B_d u_G(k) = x_G(k+1) − A_d x_G(k)`, and `B_d` is 6x3 of rank 3. Least squares
recovers `u_G` exactly — measured max error 2.1e-15. That exactness is why the
router is a Bayesian filter rather than a learned one: nothing is left for a
network to extract from the observation.

`GuardRouter` (`train/router.py`) is a discrete HMM forward filter over guard
identity: log-domain Gaussian likelihood per expert, a transition prior that
lets a hypothesis be re-acquired after a switch, and a probability floor so no
hypothesis reaches exactly zero. `RobustRollout` (`train/robust.py`) makes CEM
score each candidate by its worst plausible guard.

### Calibrated sigmas

> **Checkpoint width.** The commands and tables in this section were measured
> with the five-way `v2_guard5.pt` and `router_sigma.json`, and are kept as the
> record of that measurement. Neither artifact loads against the current
> six-way `GUARD_POLICIES` (see "The zem_dg guard" above). Every tool now
> defaults to `v2_guard6.pt` / `router_sigma6.json`; to re-run any block below,
> drop the explicit `--ckpt` / `--sigma` / `--router-sigma` flags and take the
> defaults. The numbers will not reproduce exactly — a different model in a
> different regime.


Measured on held-out fixed-guard episodes, never guessed — the residual carries
the world model's own error, not only wrong-guard error.

```bash
cargo run --release -p lbg-data --bin gen-rollouts -- \
    --guard all --bandit all --episodes 200 --transitions --seed 1000 --out data_router_fixed
cd train && python calibrate_router.py --data ../data_router_fixed \
    --ckpt checkpoints/v2_guard5.pt --out checkpoints/router_sigma.json; cd ..
```

| guard | sigma (m/s²) | vs `U_SCALE` = 0.05 |
|---|---|---|
| lqdg_defender | 0.00282 | 5.6% |
| pd | 0.00481 | 9.6% |
| lqdg | 0.00563 | 11% |
| lqdg_hybrid | 0.00575 | 12% |
| sentinel | 0.01714 | 34% |

#### The wide10k regime is a different table (2026-09-05)

Recalibrating against `v2_guard6.pt` on the six-guard wide10k corpus
(`checkpoints/router_sigma6.json`) gives sigmas five to ten times larger:

| guard | sigma (m/s²) | vs `U_SCALE` = 0.05 |
|---|---|---|
| lqdg_defender | 0.01050 | 21% |
| lqdg_hybrid | 0.01383 | 28% |
| lqdg | 0.02515 | 50% |
| sentinel | 0.02925 | 59% |
| pd | 0.03235 | 65% |
| zem_dg | 0.03871 | 77% |

Sigma is the world model's own residual, so this is a statement about the model,
not about the guards.

The cause is not saturation. `zem_dg` saturates in 0.3% of its samples and is
the worst guard in the bank at 75.2% RMS; `pd` sits at 52.5% RMS on its
unsaturated samples alone. The mechanism is regression to the conditional mean
under MSE against direction-only targets — `zem_dg` is bang-bang, `|u| = 1.0`
on every one of its 87 016 samples — combined with an architecture in which
only 1.1% of parameters are guard-conditioned. A single shared trunk cannot
represent both a bang-bang and a smooth law, and R² is negative for
`sentinel` (−0.161) and `zem_dg` (−0.701): the model predicts them worse than
a constant would.

The corpus is not at fault: the analytic `pd` law reproduces the stored `u_g` to
exactly 0.0, so the state/action alignment is right. A residual of ~60% of the
command scale does mean the guard-identity likelihood is much weaker here than
in the 2 km regime. (A `tanh`-bounded output head was suggested here as the
obvious first fix — superseded: it follows from the saturation theory, and a
bounded head does not help a model whose problem is one trunk representing two
incompatible function shapes.)

### Three arms, fixed guard

```bash
for arm in oracle map robust; do
  python train/eval_task.py --ckpt train/checkpoints/v2_guard5.pt \
      --model-type physics --guards lqdg --episodes 5 --t-max 1200 --router $arm
done
```

| arm | capture | mean t_capture | mean Δv |
|---|---|---|---|
| oracle (ground-truth one-hot) | 5/5 | 293.5 s | 17.72 m/s |
| map (router argmax) | 5/5 | 293.5 s | 17.72 m/s |
| robust (minimax over plausible) | 5/5 | 293.5 s | 17.72 m/s |

Identical to 0.1 s and 0.01 m/s. Against a fixed guard the posterior converges,
`|P|` collapses to a singleton, `RobustRollout` becomes a pass-through, and the
robustness tax is exactly zero. `--router map|robust` requires
`--model-type physics`: the experts are that model's guard heads.

### Switching episodes

```bash
cargo run --release -p lbg-data --bin gen-rollouts -- \
    --guard all --bandit all --episodes 200 --transitions --seed 2000 \
    --switch-interval 40 --out data_router_switch
python train/eval_router.py --data data_router_switch \
    --ckpt train/checkpoints/v2_guard5.pt \
    --sigma train/checkpoints/router_sigma.json --max-episodes 20
```

```
scheduled switches: 1875
  self-switches (new law == old, nothing to detect): 375 (20.0%)
  detectable: 1500
detected: 1127 / 1500 (75.1% of detectable)
latency steps    median 1  p90 38  max 560
```

Self-switches are excluded from the denominator: the pool draw may equal the
current policy, so there is no change to detect. (Caveat: not strictly true for
`lqdg_hybrid`, which holds an `AtomicBool` hysteresis flag that a fresh
construction resets. A few of the excluded 375 were detectable.)

**Read the two numbers as one distribution, not two findings.** 24.9% of
detectable switches are never detected at all, in the whole remainder of the
episode — those misses are not truncation (0/114 had under 50 steps left,
median 437 remaining). The "median 1 step" and the coverage shortfall below are
the same distribution read at two quantiles.

### Three arms on switching episodes

```bash
for arm in oracle map robust; do
  python train/eval_task.py --ckpt train/checkpoints/v2_guard5.pt \
      --model-type physics --planners model --guards lqdg --episodes 5 \
      --t-max 1200 --switch-interval 40 --router $arm
done
```

| arm | capture | mean t_capture | mean Δv |
|---|---|---|---|
| oracle — **stale** one-hot | 5/5 | 303.3 s | 18.08 m/s |
| map — router argmax | 5/5 | 297.5 s | 17.73 m/s |
| robust — minimax over `P` | 5/5 | 297.5 s | 17.73 m/s |

**`--router oracle` is not an oracle once the guard switches.** It pins the
one-hot for the whole episode while the control law changes underneath, so it
*is* the vulnerability this feature exists to remove — the stale-one-hot
baseline, not an upper bound. Read that way, inferring identity buys 5.8 s and
0.35 m/s (about 1.9% of each).

Capture rate does not discriminate here: all three arms dock 5/5, because a 1 m
intercept sphere means these guards essentially never intercept. Time and fuel
are the metrics with signal.

`robust` is **identical** to `map`, to 0.1 s and 0.01 m/s, because `|P|` is a
singleton at the default operating point — so the minimax is currently inert.
That is the finding below, seen from the task level.

### What the planner actually consumes, and what tunes it

The MAP is not what the planner reads; the plausible set is. Measured 25 steps
(5 s) after each real switch, with `train/router_coverage.py`:

```bash
python train/router_coverage.py --data data_router_switch \
    --sigma-scale 1,3 --switch-rate 0.025,0.5 --threshold 0.05,0.002 \
    --max-episodes 10
```

| sigma | switch_rate | threshold | true guard in `P` | mean `\|P\|` |
|---|---|---|---|---|
| x1 | 0.025 | 0.05 | 65.3% | 1.09 |
| x1 | 0.5 | 0.002 | 78.5% | 1.82 |
| x3 | 0.025 | 0.002 | 82.9% | 2.10 |
| x3 | 0.5 | 0.002 | **94.2%** | 3.27 |

At the shipped defaults (`x1 / 0.025 / 0.05`) the router collapses to a
singleton that **excludes the true guard about a third of the time** — the
overconfidence the design set out to avoid, and the reason `robust` currently
equals `map`.

**This is a hyperparameter problem, not an expert-quality problem**, and the
distinction matters because it points the next piece of work at a different
target. An earlier version of this document concluded the opposite, from a
sweep of `sigma` alone (x1 → 66.2%, x10 → 73.6%). That conclusion was wrong:

- Scaling every `sigma` by `c` divides every log-likelihood by `c²`. It is a
  pure **temperature** change — it never reorders hypotheses and never moves the
  MAP; it can only slide the threshold crossing. It is the weakest of the three
  knobs.
- The two channels that actually re-admit a rejected hypothesis are the `eps`
  leak (the only source of mass for a hypothesis the likelihood is rejecting)
  and the absolute `threshold`. Neither was swept.
- The default result was arithmetically predictable without reference to expert
  quality at all: `eps = switch_rate * dt = 0.025 * 0.2 = 0.005` per step, so
  from the floor the leak reaches only ≈0.03 by step 25 — just under the 0.05
  cut.

Moving `eps` and the threshold reaches 94.2% coverage, and reaches 83.8% at mean
`|P|` 2.07 — better coverage at *lower* planner cost than the best `sigma`-only
point (73.6% at 2.17). The cost of coverage is `|P|`, and `|P|` is the CEM's
multiplier, so this is a genuine accuracy/compute trade rather than a free win.

Whether expert discriminability is *also* a ceiling remains **open**. Settling it
needs the Bayes-optimal one-step classifier over held-out residuals, which
nobody has run.

### The sparse MoE guard model, and its gate

The wide10k section above pinned the accuracy collapse on a single shared
trunk trying to represent both a bang-bang law (`zem_dg`) and smooth ones,
with only 1.1% of parameters guard-conditioned. The direct fix is to give
each guard its own capacity. This section is that experiment: a sparse
mixture of experts, and a pre-registered accuracy gate it was measured
against.

**The gate failed, at both sizings measured.** The depth-3 sizing improved
every one of the six guards over the dense baseline and still failed the
gate, on `zem_dg` alone. Both halves of that hold at once — see the verdict
below.

The architecture: a learned token router selects the top-2 of 8
guard-agnostic experts per sample. The gate is state + guard one-hot
(24-dim) through `Linear(24 -> 32) -> SiLU -> Linear(32 -> 8)` + softmax,
with the top-2 weights renormalised to sum to 1, plus a
Switch-Transformer load-balance auxiliary
term (`N * sum_i f_i * P_i`, weight 0.01). Dispatch is dense-compute — every
expert runs, masked by gate weight — because at CEM batch sizes that's
simpler and no slower than a sparse gather. As elsewhere in this project,
sparsity here buys **capacity, not speed**; no speedup is claimed and none
was measured.

Two sizings were trained, both 40 epochs on 3 721 865 pairs from the
six-guard wide10k corpus:

| sizing | expert | total params | active/sample (incl. gate) | vs dense |
|---|---|---|---|---|
| B1 (depth 2) | `MLP(24->256->256->3)` | 584 768 | 146 990 | 1.06x |
| fallback (depth 3) | `MLP(24->256->256->256->3)` | 1 111 104 | 278 574 | 2.00x |

The dense baseline, `v2_guard6.pt`, is 138 755 parameters.

Measured with `train/eval_guard_accuracy.py` against `data_wide10k_eval`
(1 093 963 held-out pairs), the same tool and corpus behind the wide10k table
above:

```bash
cd train && python eval_guard_accuracy.py \
    --ckpt checkpoints/v2_moe8_d3_best.pt --data ../data_wide10k_eval
```

| guard | dense baseline | MoE depth-2 (1.06x) | MoE depth-3 (2.00x) |
|---|---|---|---|
| pd | 0.212 | 0.150 | 0.352 |
| lqdg | 0.225 | 0.337 | 0.417 |
| lqdg_defender | 0.345 | -0.234 | 0.531 |
| sentinel | -0.161 | 0.115 | 0.141 |
| lqdg_hybrid | 0.424 | 0.146 | 0.590 |
| zem_dg | -0.701 | -0.367 | -0.080 |
| ALL (aggregate RMS) | 50.0% | 48.9% | 43.2% |

RMS, for the two endpoints (baseline and depth-3):

| guard | baseline RMS | depth-3 RMS |
|---|---|---|
| pd | 65.4% | 59.3% |
| lqdg | 47.9% | 41.6% |
| lqdg_defender | 20.1% | 17.0% |
| sentinel | 58.4% | 50.2% |
| lqdg_hybrid | 26.1% | 22.0% |
| zem_dg | 75.2% | 59.9% |

The gate was fixed before either run, three parts, all required: (1)
`zem_dg` R² > 0 **and** `sentinel` R² > 0; (2) no expert collapse — max share
≤ 60%, at least 4 of 8 experts live; (3) no regression on the two guards the
dense model already handles well — `lqdg_defender` R² ≥ 0.345 and
`lqdg_hybrid` R² ≥ 0.424.

- **depth-2**: part 1 fails (`zem_dg` −0.367), part 2 passes, part 3 fails
  (`lqdg_defender` −0.234, `lqdg_hybrid` 0.146).
- **depth-3**: part 2 passes (max share 17.0%, 8/8 experts live), part 3
  passes (0.531 ≥ 0.345; 0.590 ≥ 0.424), part 1 fails on `zem_dg` alone —
  `sentinel` clears it at 0.141, `zem_dg` does not at −0.080.

depth-3 closes 89% of `zem_dg`'s gap to zero (−0.701 → −0.080), but −0.080 is
not greater than zero, and the gate was not relaxed or reinterpreted after
the fact to call it a pass.

### Capacity, not routing, was the wide10k ceiling

Routing matrix for the depth-2 best-val checkpoint (`v2_moe8_best.pt`),
computed over `../data_wide10k_eval` on a 200 000-sample subsample drawn with
`np.random.default_rng(0).choice`, percent of each guard's samples sent to
each expert:

```
                    e0   e1   e2   e3   e4   e5   e6   e7
pd                 12   18   16   11    9    8   15   11
lqdg                8   16   14   15    8   21   14    5
lqdg_defender      10   18   25   12   15   13    5    3
sentinel            9   10   14    7   10    2   24   23
lqdg_hybrid        14   17   14   13   13   21    6    3
zem_dg             10   22    7   25    5    5   17    9

expert share: 10.4% 16.2% 15.8% 12.4% 10.5% 12.3% 13.3% 9.1%
```

Reproduce with `cd train && ../.venv/bin/python tools_route_matrix.py`. The
matrix `train_guard.py` prints at the end of a run is a different measurement
— training-corpus validation split, final-epoch model — so its numbers
(`share: 9.3% 14.7% 9.7% 17.1% ...`) differ from the block above by
construction, not because the block failed to reproduce.

No collapse at either sizing — max share 16.2%, all 8 experts live — and the
routing is genuinely differentiated: `sentinel` concentrates on e6/e7
(24%/23%), `zem_dg` on e3 (25%), and `lqdg_defender` actively avoids e6/e7
(5%/3%).

**Routing was already near-ideal at depth 2, and it did not rescue the
result.** At 1.06x active parameters the model *reallocates* capacity rather
than adding it: the two hard guards improve (`zem_dg` +0.334, `sentinel`
crosses to positive) while the two guards the dense model already handled
well regress (`lqdg_defender` −0.579, `lqdg_hybrid` −0.278), and the
aggregate is roughly flat (50.0% → 48.9% RMS). Only at 2.00x, where there is
more compute to reallocate, does every guard improve. So the wide10k ceiling
identified above is a **capacity** limit, not a specialization or routing
limit — which bears directly on the open router-discriminability question
above: the residual the router keys on is dominated by raw model capacity,
not by expert identity. Note the depth-3 comparison is confounded by
construction (2.00x the active compute, not just different routing), so it's
a diagnostic for where the ceiling sits, not a candidate architecture in its
own right.

### What ships: the depth-3 variant, not B1

The depth-3 model is the delivered guard net, **as a non-B1 variant at 2.00x
the dense net's active parameters** — not as the sizing this effort set out
to validate. B1 (depth 2, 1.06x) is the sizing the gate was written for, and
it failed: it regresses `lqdg_defender` and `lqdg_hybrid` below the dense
baseline while only partly repairing the hard guards.

Depth-3 is shipped on the strength of what it does against the dense
baseline, which is what a consumer actually chooses between:

- every one of the six guards improves — the only configuration tried here
  for which that is true;
- aggregate RMS falls from 50.0% to 43.2%;
- `sentinel` crosses from −0.161 to +0.141, and `zem_dg` closes 89% of its
  gap to zero;
- routing does not collapse (max expert share 17.0%, 8 of 8 experts live).

It ships with its failure stated, not amended: **the pre-registered gate does
not pass.** `zem_dg` R² is −0.080, and −0.080 is not greater than zero. The
gate was not relaxed, re-scoped, or re-run against a different threshold to
manufacture a pass — the decision to ship anyway was made with the failure in
view, by a human, and is recorded as such.

Two caveats bind any use of this checkpoint:

1. **The depth-3 comparison is confounded by construction.** At 2.00x active
   compute, its gains over depth-2 cannot be attributed to specialization or
   routing. The honest summary is that it buys accuracy with parameters, not
   with architecture. The specialization hypothesis that motivated the MoE was
   tested at B1 and was not supported.
2. **`zem_dg` remains unusable for anything that needs a calibrated
   magnitude.** R² is still negative: the model predicts that guard worse
   than a constant would. The cause is a loss-function mismatch, diagnosed
   below, not a capacity shortfall.

Reproduce the shipped checkpoint:

```bash
cd train && ../.venv/bin/python train_guard.py \
    --arch moe --data ../data_wide10k --out checkpoints/v2_moe8_d3_best.pt \
    --depth 3 --hidden 256 --n-experts 8 --top-k 2 --epochs 40 --seed 0
```

Checkpoints are not in the repository (`.gitignore`), so the command above is
the artifact. Score it with `eval_guard_accuracy.py --ckpt
checkpoints/v2_moe8_d3_best.pt --data ../data_wide10k_eval`; the routing
matrix and collapse verdict come from `tools_route_matrix.py` with its
checkpoint path pointed at the depth-3 file.

`zem_dg` R² stayed negative at every setting tried here. It is bang-bang —
`|u| = 1.0` on all 87 016 of its samples — and MSE against a direction-only
target regresses toward the conditional mean, which for a bang-bang law is
near zero. That is a loss-function mismatch, not a capacity one, and no
amount of depth fixes it. The indicated next experiment is a direction-aware
loss (cosine, or a magnitude/direction split); it was deliberately not run
here, since the plan forbids tuning two things — architecture and loss — at
once.

One checkpointing note that affects how to read both runs: best-val
selection picks an early epoch — depth-2's best val (4.084e-02) is at epoch 2
of 40, depth-3's (3.945e-02) around epoch 10 — and training on to epoch 39
makes every guard worse (the depth-2 final-epoch model is negative on 5 of 6
guards). Aggregate validation MSE is dominated by the high-magnitude guards,
which peak early, so it is a poor proxy for the per-guard R² the gate
actually measures; `train_guard.py --save-final` exists to make the
final-epoch model scoreable alongside the best-val one for exactly this
reason.

### A known defect in the likelihood

`GuardRouter` computes `−½‖r‖²/σ_i²` and drops the `(2πσ_i²)^(−3/2)`
normaliser. That factor is expert-dependent and does **not** cancel in the
renormalisation: between `sentinel` (σ 0.01714) and `lqdg_defender` (σ 0.00282)
it is `(6.08)³ ≈ 225`, about 5.4 nats **per step**, systematically favouring the
broad-σ expert.

That artifact is visible in the per-guard latencies — switches *into* sentinel
resolve fastest, switches *into* narrow-σ `lqdg_defender` slowest (p90 341):

| switch INTO | n | median | p90 | max |
|---|---|---|---|---|
| pd | 281 | 3 | 40 | 196 |
| lqdg | 248 | 1 | 4 | 175 |
| lqdg_defender | 119 | 5 | 341 | 561 |
| sentinel | 262 | 1 | 1 | 50 |
| lqdg_hybrid | 216 | 2 | 64 | 311 |

Restoring the normaliser is **not** a straightforward fix — tried, and coverage
*fell* from 75.0% to 68.1% on a 60-episode subset. But the asymmetry is a
consequence of an arbitrary formula choice, and should not be mistaken for a
property of the guards.
