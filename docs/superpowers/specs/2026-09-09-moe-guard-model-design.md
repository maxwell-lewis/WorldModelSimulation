# Sparse mixture-of-experts guard model

Design note, 2026-09-09. Branch `orbital-commander`.

## Why

The world model v2 is physics-informed: `(A_d, B_d)` are exact, Lady is
ballistic, the Bandit's control is our own input, so the single unknown in the
transition function is the Guard's acceleration. `GuardNet` learns
`û_g = f(state, guard_onehot)` and the planner propagates everything through
exact dynamics.

That model is now failing, and the documented explanation for why is wrong.

Measured on `data_wide10k_eval` (1 093 963 held-out pairs) against
`checkpoints/v2_guard6.pt`, errors in units of `u_max = 0.05 m/s²`:

| guard | n | per-axis sat% | RMS % u_max | R² |
|---|---|---|---|---|
| `lqdg_defender` | 199 287 | 2.8% | 20.1% | 0.345 |
| `lqdg_hybrid` | 202 877 | 13.0% | 26.1% | 0.424 |
| `lqdg` | 197 209 | 49.3% | 47.9% | 0.225 |
| `sentinel` | 199 660 | 55.2% | 58.4% | **−0.161** |
| `pd` | 207 914 | 72.0% | 65.4% | 0.212 |
| `zem_dg` | 87 016 | 0.3% | 75.2% | **−0.701** |
| ALL | 1 093 963 | 35.6% | 50.0% | |

**Two guards have negative R²: the model predicts them worse than a constant
would.** It has not partially learned `sentinel` and `zem_dg` — it has learned
an actively harmful mapping for them.

`train/README.md` currently attributes the collapse to control saturation at
`guard_u_max = 0.05`. The split above refutes that as the mechanism:

- `zem_dg` saturates in 0.3% of samples and is the **worst** guard in the bank.
- `pd` sits at 52.5% RMS on its *unsaturated* samples alone.

The actual mechanism is regression to the conditional mean under MSE against
direction-only targets. `zem_dg` is bang-bang: `|u| ≡ 1.0` on every one of its
87 016 samples, thrust direction only. `sentinel` is a switching law. A single
shared trunk fitted with MSE across all six guards is pulled toward the mean of
irreconcilable targets, and for a direction-only target that mean is near zero.

The architecture makes this unavoidable. `GuardNet` is 138 755 parameters, of
which **1 536 (1.1%) are guard-conditioned** — the six one-hot columns of the
first layer, 256 weights per guard. Every expert is the same 137k-parameter
function shifted by one learned 256-dim vector before three shared nonlinear
layers. Nothing lets a guard change its *functional form*. Bang-bang and smooth
laws cannot both be represented.

Note also that `ExpertBank` in `train/router.py` is called a mixture of experts
but is not one: it holds a single `GuardNet` and evaluates it at all six
one-hots in one batched pass. "Mixture of experts" there names the inference
pattern, not the parameterization. There is no gate and there are no per-expert
weights.

## What this builds

A sparse MoE where a learned gate activates a fraction of a larger parameter
pool, replacing the dense-with-one-hot model.

```
input: [state(18) ‖ guard_onehot(6)] = 24-dim
   │
   ├─→ gate:  Linear(24→32) SiLU Linear(32→8) → softmax → top-2, renormalized
   │
   └─→ 8 experts, each MLP(24 → 256 → 256 → 3), SiLU
   
output = Σ_{i ∈ top2} w_i · expert_i(x)
```

| | parameters |
|---|---|
| per expert | 72 963 |
| 8 experts | 583 704 |
| gate | 1 064 |
| **total** | **584 768** |
| **active per sample (top-2)** | **145 926** |

Active cost is **1.05× the dense net** while the pool is 4.2× larger: 25% of
parameters activated per sample. Equal active capacity is deliberate — it makes
any improvement attributable to specialization rather than to extra FLOPs. A
depth-3 variant (277 510 active, 2.00× dense) was considered and rejected for
confounding those two effects; escalate to it only if depth-2 experts underfit
`zem_dg`.

### Why the gate sees the guard one-hot

A state-only gate was considered and rejected. `zem_dg` and `pd` at the same
state emit different `u_g`, so a state-only gate would route them to the same
expert and force exactly the blending that causes the present failure. With the
one-hot visible the gate *can* dedicate experts to the structurally distinct
laws and share capacity between related ones (`lqdg` / `lqdg_defender`), but
nothing imposes that assignment — it is learned, and the routing matrix reports
what was learned.

A guard-one-hot-only gate degenerates to six separate models, which is not the
goal.

### Sparsity here buys capacity, not speed

Measured: the dense net is 4.75 ms for a full CEM replan (pop 64 × horizon 50 =
3 200 rows) and 0.095 ms for one step. At these batch sizes top-k gather/scatter
overhead exceeds the FLOPs saved, so the MoE will be **no faster and probably
slightly slower**. That is accepted. The win is representational room for
structurally different guard laws. Any claim of a speedup would be false.

## Scope

Entirely within `train/`. `v2_guard*.pt` has no Rust consumer — `lbg-agent`
loads a different network (`train/checkpoints/endgame_guard.json`,
`EndgameGuardNet`) for the global game. No PyO3 rebuild, no Rust forward-pass
port, no `maturin develop`.

## Components

### `train/moe_guard.py` (new)

`MoEGuardNet(nn.Module)` with the same call signature as `GuardNet` —
`forward(state, guard_onehot)` — so it is a drop-in at both consumer sites.

- `Gate`: `Linear(24→32) SiLU Linear(32→n_experts)`, softmax, top-k selected,
  selected weights renormalized to sum to 1.
- `experts`: `nn.ModuleList` of `n_experts` MLPs, `24 → hidden → … → 3`,
  SiLU, `depth` hidden layers.
- `forward` returns predictions; `forward_with_aux` additionally returns the
  load-balance loss term and the per-expert assignment counts, so training can
  use them without the eval path paying for them.

Dispatch is dense-compute (evaluate all experts, mask by gate weight) rather
than a gather/scatter kernel. At these batch sizes it is simpler and no slower;
the parameter *count* activated is what the design is about, and it is
unaffected.

### Checkpoint format

Checkpoints gain an `arch` key:

```python
{"arch": "moe", "state_dict": ..., "n_experts": 8, "top_k": 2,
 "hidden": 256, "depth": 2}
```

Loaders read `obj.get("arch", "dense")`, so every existing checkpoint —
including `v2_guard6.pt` and the legacy raw-`state_dict` files — keeps loading
with no change to its bytes. A shared `train/load_guard_net.py` helper does the
branch once; `eval_task.py:263` and `router.py:127` both call it. Those are the
only two construction sites outside training.

### `train/train_guard.py` (extended)

New flags: `--arch dense|moe` (default `dense`), `--n-experts 8`, `--top-k 2`,
`--balance-weight 0.01`. Everything else — data path, episode-level train/val
split, AdamW, cosine schedule, best-val checkpointing — is untouched, so the
MoE run is directly comparable to the run that produced `v2_guard6.pt`.

Loss is `MSE + λ · balance`, with the Switch-Transformer auxiliary
`N · Σ_i f_i · P_i` where `f_i` is the fraction of samples routed to expert `i`
and `P_i` the mean gate probability for `i`. It is minimized at uniform
utilization.

### Expert collapse must be visible

The known failure mode of a learned gate is collapse: everything routes to one
or two experts and the rest are dead weight. Silent collapse would look like a
merely disappointing result, so it is instrumented:

- per-epoch per-expert utilization histogram,
- per-epoch guard × expert routing matrix (6 × 8),
- an explicit failure call at the end of training if any expert takes more than
  60% of traffic, or if fewer than 4 of 8 experts are ever in a top-2 selection.

A run tripping either check is reported as failed, not shipped.

The routing matrix is also the interpretable payoff: it says directly whether
`zem_dg` and `sentinel` were given their own experts, which is the mechanistic
claim behind the design.

### `train/eval_guard_accuracy.py` (new)

Reproduces the table at the top of this document for any checkpoint: per-guard
n, saturation rate, RMS as % of `u_max`, and R². One command per checkpoint,
so dense-vs-MoE is a direct comparison on identical held-out data.

This tool is also the prerequisite for the still-open question of whether expert
discriminability bounds the router (see `guard-router-moe-state`): the
Bayes-optimal one-step classifier needs exactly these held-out residuals.

## Success criteria

Primary, and falsifiable:

1. **`zem_dg` R² > 0 and `sentinel` R² > 0** on `data_wide10k_eval`. The defect
   is that these are negative; fixing them is the deliverable.
2. **No expert collapse**, by the thresholds above.
3. **No regression on the guards that currently work** — `lqdg_defender` and
   `lqdg_hybrid` R² must not fall.

Secondary, reported but not gating:

4. Aggregate RMS versus the 50.0% baseline. Dominated by `pd`'s sample count,
   so it can move for uninteresting reasons.
5. Task-level capture rate, run once at the end as an observation. **Not a
   gate**: this repo has twice measured planning to be insensitive to model
   accuracy — the `sentinel` finding, where a worse model planned better, and
   the `zem_dg` finding, where 50% action error still matched the sim oracle
   outcome-for-outcome on all five seeds. A flat result here would carry no
   information about the architecture.

## Testing

- Gate: top-k selection returns exactly `k` non-zero weights summing to 1.
- Load-balance loss: minimized at uniform assignment, larger under collapse.
- Checkpoint round-trip for both `arch` values.
- Regression: `v2_guard6.pt` still loads through `eval_task.PhysicsRollout` and
  `router.ExpertBank`, and `ExpertBank.predict` still returns `(6, 3)`.
- `MoEGuardNet` accepts the same `(state, onehot)` shapes as `GuardNet` and
  returns the same output shape.

## Documentation to correct

`train/README.md` states that saturation causes the wide10k accuracy collapse.
The measurements above show that is at best incomplete — `zem_dg` saturates in
0.3% of samples and is the worst guard; `pd` is at 52.5% RMS unsaturated. The
section must be corrected to name regression-to-the-mean against direction-only
targets as the mechanism, with the R² table as evidence.

The same section proposes a `tanh`-bounded output head as the fix. That follows
from the saturation theory and should be marked as superseded: a bounded head
does not help a model whose problem is that one shared trunk must represent both
bang-bang and smooth laws.

## Out of scope

- The GRU router (S2) and the learned guard-identity router. The HMM filter in
  `router.py` is unchanged; `u_g` is exactly recoverable, so identity inference
  is not a learning problem.
- Router coverage and sigma recalibration. A better model changes the sigma
  table, but recalibrating is a follow-on, not part of this.
- Any Rust change.
- The global-game `EndgameGuardNet`.
