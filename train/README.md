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

> **Superseded (2026-10-13).** The loss-mismatch diagnosis in the next
> paragraph, and caveat 2 above, are wrong. See "The DeepSeek-style MoE, and
> what the ceiling actually was" below: the shipped depth-3 model scores
> `zem_dg` R² 0.830 on its own training corpus and predicts `|u|` 0.955 on the
> held-out one. It is not regressing to zero; it is memorising 90 trajectories.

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

### The DeepSeek-style MoE, and what the ceiling actually was

`DeepSeekMoEGuardNet` (`moe_guard.py`, `--arch dsmoe`) restructures the MoE
along DeepSeekMoE lines and adds output heads that can represent a jump:

- **shared-expert isolation**: one always-on expert `MLP(24->192->192->3)` at
  weight one;
- **fine-grained routing**: 16 routed experts `MLP(24->128->128->3)`, top-5,
  renormalised gate weights, same load-balance auxiliary;
- **output heads**: the mixture produces a latent `z`, and a second gate blends
  `linear` (`z`), `clip` (per-axis clamp to ±1) and `unit` (`z/|z|`) over it.
  `unit` is discontinuous at `z = 0` — a smooth `z` crossing zero flips the
  command outright, which is what a bang-bang law does at its switching
  surface.

145 157 active parameters, **1.05x** the dense net — inside the B1 budget, so
the pre-registered gate applies unchanged. Everything below is best-val
checkpoint, 40 epochs, scored on `data_wide10k_eval`.

**The gate passes, on three seeds of three**, on the original corpus:

| guard | dense | Switch MoE d2 | dsmoe, linear head | dsmoe, 3 heads (seed 0 / 1 / 2) |
|---|---|---|---|---|
| pd | 0.212 | 0.150 | 0.035 | 0.780 / 0.885 / 0.721 |
| lqdg | 0.225 | 0.337 | -0.017 | 0.664 / 0.659 / 0.638 |
| lqdg_defender | 0.345 | -0.234 | -0.504 | 0.517 / 0.646 / 0.584 |
| sentinel | -0.161 | 0.115 | -0.135 | 0.637 / 0.660 / 0.577 |
| lqdg_hybrid | 0.424 | 0.146 | -0.000 | 0.525 / 0.574 / 0.579 |
| zem_dg | -0.701 | -0.367 | -1.064 | 0.140 / 0.032 / 0.147 |
| ALL (aggregate RMS) | 50.0% | 48.9% | 55.5% | 31.4% / 29.5% / 32.7% |

No collapse in any run (max share 8.1-8.9%, 16 of 16 routed experts live).
`zem_dg` clears zero on every seed but by a margin (0.03-0.15) comparable to
its seed spread; it is a pass, not a comfortable one.

Three things the table establishes:

1. **The DeepSeek structure alone does nothing.** With the linear head only,
   the model is worse than the Switch MoE on five of six guards. Shared
   experts and fine-grained routing are not what fixed this.
2. **The heads are the fix, and both are needed.** Seed 0, `zem_dg` R²:
   linear -1.064, linear+clip -0.117, linear+unit -0.417, all three +0.140.
   `clip` carries the five per-axis-clipped guards (`pd` 0.035 -> 0.760);
   `unit` is what gets `zem_dg` over zero.
3. **The head gate finds the right form unsupervised.** Mean head weights on
   the eval corpus: the five clipped guards put ~1.00 on `clip`; `zem_dg` puts
   0.67 on `unit`, 0.31 on `clip`, 0.02 on `linear`. Nothing tells the model
   which guard is bang-bang.

#### The earlier diagnosis was wrong: it is trajectory diversity

The section above blames `zem_dg` on an MSE/bang-bang mismatch that
"regresses toward the conditional mean, near zero". Measured on the shipped
`v2_moe8_d3_best.pt`:

| guard | R² on `data_wide10k` (train) | R² on `data_wide10k_eval` | mean predicted `\|u\|`, eval |
|---|---|---|---|
| zem_dg | 0.830 | -0.080 | 0.955 (target 1.000) |
| sentinel | 0.960 | 0.141 | 0.683 (target 0.705) |

The model fits the law on its training trajectories and predicts a
full-magnitude command off them. That is a generalisation gap, not a loss
mismatch. The cause is the corpus: 3 721 865 pairs, but from **540 episodes —
90 per guard** — sampled 0.2 s apart along each. Seed-to-seed validation MSE
on a 54-episode split ranges 1.6e-2 to 5.9e-2 for the same reason.

The direct test holds the pair count fixed and multiplies the trajectories:
300 episodes per (guard, bandit) from seed 0, every 10th pair kept — 4 143 543
pairs from 5 400 episodes (`data_wide10k_x10/pairs.npz`). Same eval corpus:

| model | active | pd | lqdg | lqdg_def | sentinel | lqdg_hyb | zem_dg | agg. RMS |
|---|---|---|---|---|---|---|---|---|
| dense `GuardNet` | 1.00x | 0.985 | 0.975 | 0.970 | 0.909 | 0.927 | 0.489 | 15.3% |
| Switch MoE d2 | 1.06x | 0.898 | 0.935 | 0.914 | 0.879 | 0.885 | 0.388 | 20.0% |
| dsmoe, linear head | 1.05x | 0.963 | 0.900 | 0.928 | 0.890 | 0.897 | 0.380 | 18.6% |
| dsmoe, 3 heads | 1.05x | 0.997 | 0.996 | 0.970 | 0.948 | 0.906 | 0.525 | 13.5% |
| dsmoe, 3 heads + `--gate-geometry` | 1.05x | 0.998 | 0.998 | 0.992 | 0.966 | 0.964 | 0.551 | **12.2%** |

**The unmodified dense net passes the gate on diverse data, and beats both
MoEs that lack heads.** Aggregate RMS 50.0% -> 15.3% from data alone; the best
architecture takes it to 12.2%. So the ordering of levers is: trajectory
diversity (large), output heads (moderate, and the only thing that passes the
gate on the thin corpus), mixture structure (none measurable). "Capacity, not
routing, was the wide10k ceiling" above should be read in that light — the
depth-3 gains were more memorisation capacity on a 540-episode corpus. One
seed per row here; the 10x rows are not seed-replicated.

`--gate-geometry` feeds the three inter-craft ranges (km and log10 metres) to
both gates and not to the experts. Guard-agnostic. It helps on the 10x corpus
and does nothing on the thin one (`zem_dg` 0.037, aggregate 32.4%).

#### What is still not solved: the inside of the branch

`sentinel` switches law at a Bandit-Lady range of 50 m. RMS error within 5 m
of that surface, % of `u_clip`:

| model | corpus | all | within 5 m of switch | > 50 m from it |
|---|---|---|---|---|
| dense `v2_guard6.pt` | thin | 58.4% | 47.7% | 60.9% |
| dsmoe 3 heads | thin | 32.6% | 49.0% | 33.6% |
| dsmoe 3 heads | 10x | 12.4% | 48.6% | 11.3% |
| dsmoe 3 heads + geometry | 10x | 10.1% | 47.9% | 8.7% |

**Nothing here moved it.** Every gain reported above is away from the switch.
The best model's error by range locates the residue: 23.2% at 50-55 m, 64.7%
at 45-50 m, 53.1% at 40-45 m, 34.7% at 25-40 m, against 3-11% beyond 100 m.
The step across 50 m shows the model does place the boundary; what it cannot
fit is the law on the *inside* — the intercept branch, 2 053 of 199 660 eval
samples (1.0%) between 25 and 50 m. That is a sample-share problem under an
unweighted MSE, and the indicated next experiment is to oversample or
upweight the 25-50 m shell (or generate rollouts that dwell there), not
another architecture. `lqdg_hybrid` near its 250/350 m hysteresis band sits
at 22-24% on the 10x corpus against 4% away from it; that one carries hidden
state and has a floor no memoryless model removes.

#### Oversampling the shell: a partial result

`train_guard.py --range-balance ALPHA` resamples the training set so that
rare ranges are seen more often. Each pair is binned by guard and by
(log10 Bandit-Lady range, log10 Guard-Bandit range) on a 24 x 24 grid, and
drawn with probability proportional to `count(cell) ** -ALPHA` — 0 is uniform,
1 gives every occupied cell equal mass. No guard threshold enters it.
Validation stays unweighted.

Three-head dsmoe with `--gate-geometry`, 10x corpus, seed 0, one run each.
`sentinel` RMS as % of `u_clip`, by Bandit-Lady range:

| range (m) | n | ALPHA 0 | ALPHA 0.5 | ALPHA 1.0 |
|---|---|---|---|---|
| 0-10 | 8 266 | 6.3 | 4.2 | 4.9 |
| 10-25 | 2 783 | 14.6 | 12.9 | 13.7 |
| 25-40 | 1 212 | 34.7 | 27.3 | 26.9 |
| 40-45 | 378 | 53.1 | 43.3 | 40.7 |
| 45-50 | 463 | 64.7 | 51.9 | 58.3 |
| 50-55 | 500 | 23.2 | 28.6 | 28.9 |
| 55-100 | 4 890 | 12-18 | 16-23 | 16-23 |
| 200-500 | 34 145 | 3.3 | 3.7 | 8.3 |
| 500-1000 | 7 043 | 5.1 | 14.3 | 16.3 |
| 3000+ | 73 305 | 11.3 | 14.1 | 20.1 |

| | ALPHA 0 | ALPHA 0.5 | ALPHA 1.0 |
|---|---|---|---|
| `sentinel` within 5 m of switch | 47.9% | 41.4% | 45.5% |
| `sentinel` R² | 0.966 | 0.953 | 0.908 |
| `zem_dg` R² | 0.551 | 0.555 | 0.456 |
| aggregate RMS | 12.2% | 12.5% | 14.9% |
| effective sample size | 3.7M | 1.45M | 29k |

**It moves the shell and does not fix it.** At ALPHA 0.5 error inside the
branch falls by about a fifth (25-50 m: 35-65% down to 27-52%) and is paid
for everywhere outside it — `sentinel` overall gets *worse* (10.1% to 11.8%)
because the far ranges hold the samples. ALPHA 1.0 collapses the effective
sample size to 29 111 and loses on nearly every row. The gate still passes at
both settings.

Reweighting cannot add information: it replays the same few thousand shell
samples more often. The 25-50 m shell is 1% of each `sentinel` rollout, so
the 10x corpus holds roughly 7 000 thinned pairs there. The remaining lever
is data that *dwells* in the shell — rollouts spawned inside 100 m, or the
dense (unthinned) steps of the existing ones in that range — not a larger
ALPHA. ALPHA 0.5 is a reasonable setting if the endgame matters more than the
approach; it is not the default.

#### Dense steps inside 100 m: the shell improves, the boundary blurs

`cache_pairs.py --dense-within R` keeps every pair in which the Bandit is
within R metres of the Lady or the Guard, whatever `--stride` says. Same 5 400
episodes as the 10x corpus (seed 0), `--stride 10 --dense-within 100`:
10.70M pairs against 4.14M, and 109 001 `sentinel` pairs in the 25-50 m shell
against roughly 7 000. The states are the ones real approaches produce; no
spawn range was changed.

The dense corpus is 2.6x larger, so 40 epochs on it is 2.6x the gradient
steps. The control is the thin corpus trained for 103 epochs. Three-head
dsmoe with `--gate-geometry`, seed 0, one run each; `sentinel` RMS as % of
`u_clip` by Bandit-Lady range:

| range (m) | n | thin, 40 ep | thin, 103 ep | dense, 40 ep | dense + ALPHA 0.5 |
|---|---|---|---|---|---|
| 0-10 | 8 266 | 6.3 | 5.4 | 2.0 | 1.6 |
| 10-25 | 2 783 | 14.6 | 14.2 | 11.5 | 11.3 |
| 25-40 | 1 212 | 34.7 | 30.3 | 24.3 | 22.9 |
| 40-45 | 378 | 53.1 | 46.4 | 32.7 | 25.6 |
| 45-50 | 463 | 64.7 | 57.3 | 40.7 | 36.2 |
| 50-55 | 500 | 23.2 | 24.0 | 36.4 | 38.5 |
| 55-60 | 487 | 18.4 | 18.4 | 23.6 | 21.2 |
| 75-100 | 3 019 | 12.1 | 10.3 | 9.8 | 7.2 |
| 200-500 | 34 145 | 3.3 | 2.7 | 2.6 | 5.8 |
| 1000-3000 | 47 841 | 5.6 | 2.8 | 3.7 | 5.0 |
| 3000+ | 73 305 | 11.3 | 5.8 | 5.8 | 8.9 |

| | thin, 40 ep | thin, 103 ep | dense, 40 ep | dense + ALPHA 0.5 |
|---|---|---|---|---|
| `sentinel` within 5 m of switch | 47.9% | 43.3% | 38.5% | 37.4% |
| `sentinel` overall | 10.1% | 7.0% | 6.5% | 8.1% |
| `lqdg_hybrid` within its band | 22.3% | 21.2% | 21.5% | 21.5% |
| `zem_dg` R² | 0.551 | 0.551 | 0.566 | 0.524 |
| aggregate RMS | 12.2% | 11.6% | 11.6% | 12.3% |

Against the step-matched control:

- **The far-range gain is training length, not data.** 3000+ m goes 11.3% to
  5.8% on the thin corpus alone, and the aggregate reaches the same 11.6%.
  The 40-epoch runs above were under-trained.
- **The shell gain is the data.** 25-50 m falls from 30-57% to 24-41%, and
  0-10 m from 5.4% to 2.0%. Longer training on thin data does not do that.
- **It is paid for just outside the switch.** 50-55 m rises from 24.0% to
  36.4%. With 16x the samples on the inside the fit no longer places a sharp
  step at 50 m and misses the inner law; it spreads the transition over
  roughly 45-55 m. Error within 5 m of the surface is 38.5% — better than
  43.3%, nowhere near the 3-10% elsewhere.
- Range balance on top of dense data buys a little more shell and gives the
  far ranges back. Not worth it.

The gate passes on every run in the table. So: more data inside the branch
is the first thing that moved the inside of the branch, it is worth about a
third there, and it does not change the aggregate. What remains at 45-55 m is
not a sample-count problem any more. The head gate is a softmax over a
32-unit MLP and the experts see positions in kilometres; a 50 m threshold is
a feature at 0.05 in input units, and a smooth gate resolves it over metres,
not centimetres. A sharper gate on `range_features` was the next lever; it
is the subsection below. Spawning rollouts inside
100 m was not tried: it needs a `gen-rollouts` flag and starts the Bandit
near rest, which no approach in the eval set does.

#### Learned range steps: the switch is placed, and the branch closes

`--range-steps N` (`RangeSteps` in `moe_guard.py`) gives each of the three
log10(1 + metres) inter-craft ranges N soft steps
`sigmoid(beta * (log_range - theta))`, with `theta` and `beta` trained, and
feeds them to the gates *and* the experts — so the latent itself can jump at
a range, not just the routing. The 16 thresholds per range start evenly
spread from ~2 m to ~20 km with `beta` 30 (a step ~25% of the range wide).
No guard's threshold is built in. It adds 96 step parameters, and the 48
extra inputs widen every expert's and gate's first layer: 188 645 active
parameters, 1.36x the dense net, against 1.05x without it. The size-matched
control below rules that width out as the cause.

Three-head dsmoe, `--gate-geometry --range-steps 16`, each run step-matched
to its baseline. `sentinel` RMS as % of `u_clip`:

| range (m) | thin 103 ep | + steps | dense 40 ep | + steps, seed 0 | seed 1 | seed 2 |
|---|---|---|---|---|---|---|
| 0-10 | 5.4 | 2.8 | 2.0 | 1.4 | 2.2 | 1.7 |
| 10-25 | 14.2 | 12.4 | 11.5 | 11.1 | 11.4 | 10.8 |
| 25-40 | 30.3 | 20.5 | 24.3 | 15.1 | 17.8 | 14.8 |
| 40-45 | 46.4 | 21.5 | 32.7 | 14.8 | 17.8 | 15.2 |
| 45-50 | 57.3 | 24.3 | 40.7 | 15.8 | 18.0 | 15.3 |
| 50-55 | 24.0 | 11.6 | 36.4 | 6.9 | 9.2 | 15.0 |
| 55-60 | 18.4 | 6.5 | 23.6 | 3.5 | 5.4 | 9.1 |
| 75-100 | 10.3 | 4.3 | 9.8 | 3.3 | 4.1 | 8.1 |
| 200-500 | 2.7 | 2.5 | 2.6 | 1.1 | 1.4 | 2.9 |
| 3000+ | 5.8 | 3.7 | 5.8 | 3.6 | 3.7 | 3.8 |

| | thin 103 ep | + steps | dense 40 ep | + steps (seeds 0 / 1 / 2) |
|---|---|---|---|---|
| `sentinel` within 5 m of switch | 43.3% | 18.8% | 38.5% | 12.0 / 14.2 / 15.1% |
| `sentinel` overall | 7.0% | 4.2% | 6.5% | 3.5 / 3.7 / 4.2% |
| `lqdg_hybrid` within its band | 21.2% | 17.6% | 21.5% | 16.1 / 18.7 / 19.8% |
| `zem_dg` R² | 0.551 | 0.568 | 0.566 | 0.555 / 0.499 / 0.560 |
| aggregate RMS | 11.6% | 11.0% | 11.6% | 11.0 / 11.8 / 11.2% |

The gate passes on every run, no expert collapse, no negative R².

**This is the first change that closes the inside of the branch.** Error
within 5 m of `sentinel`'s switch falls from 38.5% to 12-15% on all three
seeds, and the 25-55 m shell from 24-41% to 7-18%. Unlike oversampling and
unlike dense data alone, nothing outside is paid for it: every range row
improves or holds. It works on the thin corpus too (43.3% to 18.8%); dense
data and the steps stack.

**The model found the thresholds itself.** In all three dense seeds one
Bandit-Lady step has moved to 50 m with `beta` 1 000-2 800 (a transition
under a metre wide), and one Guard-Bandit step to 249 m with `beta` 220-270
— `lqdg_hybrid`'s 250 m hysteresis edge. Nothing in the initialisation is
near either value with that sharpness. The 350 m edge was not picked up as
sharply, and `lqdg_hybrid`'s band improves only modestly (21.5% to 16-20%):
that one still carries hidden state no memoryless model sees.

**It is not the extra width.** The 48 step features widen every first
layer, 188 645 active parameters against 145 541. Control: no steps, widened
to 188 389 active (`--hidden 148 --shared-hidden 220`), same dense corpus,
three seeds. `sentinel` within 5 m of the switch: 40.4 / 38.5 / 39.0%, the
45-50 m row 46.7 / 38.1 / 41.5% — indistinguishable from the 145 541-parameter
model (38.5%, 40.7%). Aggregate 12.2 / 11.0 / 12.0%. The capacity alone buys
nothing at the switch.

What does not move: `zem_dg` (R² 0.50-0.57) and the aggregate (11.0-11.8%),
which `zem_dg` dominates at ~38% RMS. That is a separate problem — the
bang-bang direction itself — not a range switch.

Reproduce:

```bash
# 10x-episode corpus (JSONL is ~4 GB per guard; convert and delete as you go)
gen-rollouts --preset wide10k --guard <g> --bandit all --episodes 300 \
    --seed 0 --out data_wide10k_x10/<g>
cd train && python cache_pairs.py --data ../data_wide10k_x10/<g> \
    --out ../data_wide10k_x10/<g>.npz --stride 10      # then concatenate

# dense inside 100 m: add --dense-within 100 to the cache_pairs.py line above

# range steps (best sentinel): add --range-steps 16 to the --gate-geometry run,
# on --data ../data_wide10k_x10/pairs_dense100.npz

# the gate-passing model on the original corpus
python train_guard.py --arch dsmoe --data ../data_wide10k \
    --out checkpoints/v2_dsmoe16_best.pt --n-experts 16 --top-k 5 \
    --hidden 128 --shared-hidden 192 --depth 2 --epochs 40 --seed 0
# best overall: same, --data ../data_wide10k_x10/pairs.npz --gate-geometry
```

`--data` accepts a `.npz` written by `cache_pairs.py`, and `--device cuda`
runs an epoch in ~15 s. The runs above were on GPU; CPU runs with the same
seed will not be bit-identical. Local checkpoints (not in the repository):
`v2_dsmoe16_best.pt`, `v2_dsmoe16_x10_best.pt`, `v2_dsmoe16_x10_geo_best.pt`,
`v2_guard6_x10.pt`, `v2_dsmoe16_x10_geo_e103_best.pt` (thin, 103 epochs),
`v2_dsmoe16_x10_geo_dense100_best.pt`,
`v2_dsmoe16_x10_steps16_dense100{,_s1,_s2}_best.pt`,
`v2_dsmoe16_x10_steps16_e103_best.pt`. No CLI default was moved to any of them.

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

## Capture-seeking reward (`--reward race`, 2026-10-26)

`eval_task.py --reward race` scores CEM candidates with the legacy rendezvous
shaping, but swaps the static 26 m keep-out for a Guard threat that scales
with closing speed (`threat`, `score_race`). A Guard that is parked or
drifting away only counts inside 4 m of the intercept sphere, so a Guard
sitting beside Lady does not hold the Bandit off the dock. The penalty is
capped at `--threat-w`, far below a capture. The planner's intercept check now
uses the segment minimum over each step, the same check the env uses.
`--threat-replan 1` replans every step while the Guard threatens.
`--dodge-seeds` adds four sideways-break seeds. `--workers N` runs episodes
in parallel.

    python train/eval_task.py --challenge wide10k --planners model \
        --model-type physics --ckpt export/guard_moe/checkpoints/guard_moe.pt \
        --reward race --threat-replan 1 --dodge-seeds \
        --threat-pop 256 --threat-iters 6 --pass-window 40 --workers 10

wide10k, GuardMoE world model, captures (5 seeds per guard; zem_dg 10):

| | pd | lqdg | lqdg_defender | sentinel | lqdg_hybrid | zem_dg |
|---|---|---|---|---|---|---|
| legacy reward | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 | 1/10 |
| race reward | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 | 2/10 |
| true-sim planner, legacy | | | | | | 2/10 |
| race + threat-pop 256 | | | | | | 3/10 |
| race + threat-pop 256 + pass-window 40 | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 | **8/10** |
| race + threat-pop 256 + pass-window 25 | | | | | | 7/10 |

No timeouts in any race run. The model planner now matches the true-simulator
planner on zem_dg. That puts the remaining losses on the planner's 10 s
horizon, not on the reward or the model. zem_dg has the same thrust as the
Bandit, so once it is closing it can copy every Bandit manoeuvre.

The obvious fix fails. Penalising a small closest-approach miss projected past
the horizon (`--cpa-w`) only turned intercepts into timeouts (1/10 captures,
2-4 timeouts), so it is off by default.

What does fix it is seeing the pass. The true-sim ceiling on seed 20000 shows
the head-on pass is survivable only if the dodge starts 20-40 s before
contact, well beyond a 10 s horizon. `--pass-window W` stretches the horizon
past the predicted contact (`d_gb / closing + 10 s`, capped at
`--pass-max-h` steps) whenever a closing Guard is under W seconds out, and
replans every `--pass-replan` steps. No penalty is added: the planner just
sees the intercept and the progress beyond it, so it does not turn cautious.
`--threat-pop/--threat-iters` give CEM a bigger budget while threatened.

With pass-window 40, zem_dg went from 3/10 to 8/10 captures (1 intercept, 1
timeout); pass-window 25 gave 7/10 with no timeouts. The other five guards
stay 5/5 with no timeouts. Sentinel's mean capture time rose from 801 s to
898 s; the rest are within 30 s. Threatened plans with long horizons cost
about 10 s each, so zem_dg runs are slow.

## Dogfight mode (`--dogfight`, 2026-11-02)

`dogfight.py` gives the planner two explicit modes. The Guard cannot be
destroyed, so a dogfight is a fight for position: RACE flies at Lady, FIGHT
(`score_fight`, `fight_seeds`) flies to make the Guard miss and open the range.

The world model makes the choice. When a closing Guard is under
`--fight-window` seconds from contact, both modes are planned, and each best
plan is imagined forward against the learned Guard, followed by
`--fight-home` seconds flying home (`PhysicsRollout.imagine_home`). Both are
ranked by `home_value`, which only pays for reaching Lady alive, so FIGHT
cannot win by hiding. `ModeArbiter` adds an entry margin (`--fight-margin`), a
hold time (`--fight-dwell`) and a per-episode limit (`--fight-budget`).

    python train/eval_task.py --challenge wide10k --planners model \
        --model-type physics --ckpt export/guard_moe/checkpoints/guard_moe.pt \
        --reward race --threat-replan 1 --dodge-seeds \
        --threat-pop 256 --threat-iters 6 --pass-window 40 --dogfight --workers 10

zem_dg, on top of pass-window 40 (seeds 21000-21019 were not used for tuning):

| | capture | intercept | timeout | mean t_capture |
|---|---|---|---|---|
| seeds 20000-9, without | 8/10 | 1 | 1 | 735 s |
| seeds 20000-9, dogfight | 9/10 | 0 | 1 | 740 s |
| seeds 21000-19, without | 14/20 | 1 | 5 | 822 s |
| seeds 21000-19, dogfight | 19/20 | 0 | 1 | 948 s |

On the unseen seeds dogfight turned 6 failures into captures and 1 capture into
a timeout (sign test on those 7, p = 0.125), so the gain is promising, not
proven.

The table above used an entry margin of 50 and no stay margin. That
over-fought: on lqdg the planner fought 84-228 s on four of five seeds at a
Guard that never came closer than 26 m, and lqdg mean capture time rose from
798 s to 1094 s. FIGHT now has to win by `--fight-margin` to start and by
`--fight-stay-margin` to continue; both default to 500.

| margin (start = stay) | lqdg mean t_capture | zem_dg 21000-19 | zem_dg mean t_capture | longest zem_dg fight |
|---|---|---|---|---|
| 50, no stay margin | 1094 s | 19/20, 1 timeout | 948 s | 300 s |
| 200 | 1020 s | 20/20 | 937 s | 100 s |
| 500 (default) | 818 s | 20/20 | 955 s | 78 s |

At margin 500 every guard captures 5/5 with no timeouts. Mean capture time,
without dogfight then with: pd 789 -> 838 s, lqdg 798 -> 818 s,
lqdg_defender 815 -> 804 s, sentinel 898 -> 868 s, lqdg_hybrid 790 -> 791 s.
Most episodes against the other guards never fight; one pd seed fights 72 s.

## PPO baseline (`ppo_baseline.py`, 2026-11-19)

A model-free comparison point on the same wide10k challenge. PPO sees symlog
relative positions and velocities of all three craft, a guard one-hot, the
clock and the dock dwell, and holds each action for 5 ticks (1 s). Reward is
+10 capture, -10 intercept or timeout, plus undiscounted potential shaping
(log and linear distance to Lady, dwell progress, a penalty inside 100 m of
the Guard). A curriculum tightens the dock from 50 m to the real 1 m / 5 s;
a stage ends at 50% capture. Training seeds start at 1,000,000.

```
python ppo_baseline.py train --steps 400000000 --out runs/ppo.pt
python ppo_baseline.py eval --ckpt runs/ppo.pt --episodes 100 --seed 30000
```

Getting PPO to learn at all took six failed runs. Each failure, and its fix:

1. Zeroing the potential at episode end paid `-phi0` on any ending, so
   fleeing to a far timeout beat a capture. The true end potential is now kept.
2. Discounted shaping `gamma*phi' - phi` paid `(1-gamma)|phi|` per step for
   being far away. Shaping is now undiscounted.
3. A timeout 30 minutes away was invisible at gamma 0.995. Gamma is now 0.999,
   timeout is -10 and the curriculum was added.
4. Value loss swamped the policy gradient through the shared clip. Rewards are
   now scaled by the return std, and pi and v are clipped separately.
5. About 5k gradient steps per 20M ticks was far too few. The run now uses
   rollout 64, minibatch 1024 and 10 epochs.
6. Action std collapsed from 0.6 to 0.01 of `u_max` and the run sat at stage 0
   for 333M ticks. A std floor of 0.2 (`--min-std`) and entropy 0.005 fixed it.
   Warm-started from that stalled run, it cleared all five curriculum stages
   in 63M ticks.

Final run: 400M env ticks, 2.2 h on 8 CPU threads, about 75k training episodes.

PPO uses its deterministic mean action. The planner uses dogfight at margin 500.

| guard | PPO, planner seeds | planner, same seeds | PPO, 100 seeds (30000+) |
|---|---|---|---|
| pd | 5/5, 986 s | 5/5, 838 s | 93 capture, 0 intercept, 7 timeout |
| lqdg | 5/5, 1109 s | 5/5, 818 s | 88, 0, 12 |
| lqdg_defender | 5/5, 942 s | 5/5, 804 s | 97, 0, 3 |
| sentinel | 4/5, 1168 s | 5/5, 868 s | 79, 11, 10 |
| lqdg_hybrid | 5/5, 1044 s | 5/5, 791 s | 97, 0, 3 |
| zem_dg (21000-21019) | 4/20, 16 intercepts | 20/20, 955 s | 16, 77, 7 |

Against the four reactive guards PPO is a serviceable policy. It docks
13-35% slower than the planner and times out 3-12% of the time; it is never
intercepted. Sentinel is where its misses start to include intercepts.
Against zem_dg it loses outright: 77 of 100 episodes end in intercept, and on
the 16 lost planner seeds the Guard closes to about 1 m.

Beating zem_dg takes the race-or-fight decision. The planner makes it by
imagining both futures against the learned Guard. PPO would have to find that
behaviour by trial in an episode where most trials end in intercept.
PPO is far cheaper to run: one MLP forward per second of flight, so 125
episodes evaluate in about 6 s. The planner runs a 256 x 6 CEM search at each
replan, twice when contested.

## Imagination for the MoC agent (`imagine.py`, 2026-11-23)

`imagine.py` flies the world-model planner in imagination under MoC rules
(`u_max` 0.03, 80 m keep-out as the imagined loss, 900 s) against a learned
Guard model, and returns the predicted outcome plus a Guard threat timeline
(`t_min_d_GB_s`, `d_BL_at_min_d_GB_m`, `max_closing_speed_GB_mps`,
`t_first_inside_m`). The CLI output also carries Lady-relative waypoints and a
sampled path as diagnostics; the MoC skill does not pass those to the agent.
The MoC agent calls it as the optional `imagine` skill. It reads one JSON
request on stdin and writes one JSON result on stdout (run from `train/`):

```bash
print -r -- '{"x_b":[0,0,0,0,0,0],"x_l":[800,200,-50,0,0,0],"x_g":[-500,-200,100,0,0,0],"guard_model":"pd"}' | ../.venv/bin/python imagine.py
```

It patches `eval_task` module globals, so run it only as its own process.
Design, effort levels and the first end-to-end check:
`../docs/superpowers/specs/2026-11-23-imagine-skill-design.md`.
