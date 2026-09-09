# Sparse MoE Guard Model Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the dense guard model's single shared trunk with 8 sparse experts under a learned top-2 gate, so that `zem_dg` and `sentinel` — currently predicted worse than a constant — become learnable.

**Architecture:** A `MoEGuardNet` with the same `forward(state, guard_onehot)` signature as `GuardNet`, so it drops into both existing consumers. A small gate reads the 24-dim input, softmaxes over 8 experts, keeps the top 2 and renormalizes. Checkpoints gain an `arch` key; a shared loader branches on it so every existing checkpoint keeps loading unchanged.

**Tech Stack:** Python 3.14, PyTorch (CPU), numpy, pytest. Everything lives in `train/`. No Rust, no PyO3 rebuild.

## Global Constraints

- Work in `train/` only. `v2_guard*.pt` has no Rust consumer — `lbg-agent` loads a different network (`train/checkpoints/endgame_guard.json`). Do not touch `crates/`.
- The venv with both torch and `lbg` is `.venv` at the repo root. Run Python as `../.venv/bin/python` from `train/`, or `.venv/bin/python` from the repo root.
- `GUARD_POLICIES` is six-way. Current checkpoint is `checkpoints/v2_guard6.pt`; current sigma table is `checkpoints/router_sigma6.json`. Do not reintroduce the five-way names.
- Existing checkpoints MUST keep loading byte-unchanged. `v2_guard6.pt` has no `arch` key; absence means `"dense"`.
- Units: states are normalized by `_state_scale()` (positions /1000 m, velocities /1 m/s); actions are in units of `U_SCALE = 0.05` m/s². An error of "1.0" means one full `u_max`.
- Held-out evaluation corpus is `../data_wide10k_eval` (1 093 963 pairs, 1.5 GB). Training corpus is `../data_wide10k` (5.6 GB). Loading either takes minutes and several GB of RAM.
- Do not gate any decision on task-level capture rate. See the spec's success criteria for why.

## Baseline to beat

Measured on `../data_wide10k_eval` against `checkpoints/v2_guard6.pt`:

| guard | n | RMS % u_max | R² |
|---|---|---|---|
| `lqdg_defender` | 199 287 | 20.1% | 0.345 |
| `lqdg_hybrid` | 202 877 | 26.1% | 0.424 |
| `lqdg` | 197 209 | 47.9% | 0.225 |
| `sentinel` | 199 660 | 58.4% | **−0.161** |
| `pd` | 207 914 | 65.4% | 0.212 |
| `zem_dg` | 87 016 | 75.2% | **−0.701** |
| ALL | 1 093 963 | 50.0% | |

## File Structure

| File | Responsibility |
|---|---|
| `train/moe_guard.py` (new) | `MoEGuardNet`, `Gate`, `load_balance_loss`. Nothing else. |
| `train/load_guard_net.py` (new) | One function, `load_guard_net(ckpt_path)`, that branches on `arch` and returns a ready `nn.Module`. The single place the branch lives. |
| `train/eval_guard_accuracy.py` (new) | Produces the per-guard RMS/R² table for any checkpoint. |
| `train/train_guard.py` (modify) | `--arch` flag, balance loss, utilization logging, collapse check. |
| `train/eval_task.py` (modify, ~line 260) | Use the shared loader. |
| `train/router.py` (modify, ~line 119) | Use the shared loader. |
| `train/tests/test_moe_guard.py` (new) | Gate, balance loss, shapes. |
| `train/tests/test_guard_checkpoints.py` (new) | Round-trip and back-compat regression. |
| `train/README.md` (modify) | Correct the saturation claim; record results. |

---

### Task 1: The MoE network

**Files:**
- Create: `train/moe_guard.py`
- Test: `train/tests/test_moe_guard.py`

**Interfaces:**
- Consumes: `dataset.GUARD_POLICIES` (list of 6 strings).
- Produces:
  - `MoEGuardNet(n_experts=8, top_k=2, hidden=256, depth=2)`, an `nn.Module`.
  - `MoEGuardNet.forward(state, guard_onehot) -> Tensor` shape `(B, 3)`.
  - `MoEGuardNet.forward_with_aux(state, guard_onehot) -> (pred, balance_loss, counts)` where `pred` is `(B,3)`, `balance_loss` a scalar tensor, `counts` an `int64` tensor of shape `(n_experts,)` holding how many samples selected each expert.
  - `MoEGuardNet.gate_weights(state, guard_onehot) -> Tensor` shape `(B, n_experts)`, the sparse renormalized weights (zeros outside the top-k).

- [ ] **Step 1: Write the failing tests**

Create `train/tests/test_moe_guard.py`:

```python
"""The sparse MoE guard model: gating, load balance, and shapes."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

torch = pytest.importorskip("torch")

from moe_guard import MoEGuardNet


def _batch(n=64, n_guards=6):
    state = torch.randn(n, 18)
    onehot = torch.eye(n_guards)[torch.randint(0, n_guards, (n,))]
    return state, onehot


def test_forward_shape_matches_dense_contract():
    net = MoEGuardNet()
    state, onehot = _batch()
    out = net(state, onehot)
    assert out.shape == (64, 3)
    assert torch.isfinite(out).all()


def test_gate_selects_exactly_top_k_and_renormalizes():
    net = MoEGuardNet(n_experts=8, top_k=2)
    state, onehot = _batch()
    w = net.gate_weights(state, onehot)
    assert w.shape == (64, 8)
    # exactly top_k non-zero entries per row
    assert ((w > 0).sum(dim=1) == 2).all()
    # surviving weights renormalized to sum to 1
    assert torch.allclose(w.sum(dim=1), torch.ones(64), atol=1e-6)
    assert (w >= 0).all()


def test_top_k_equal_n_experts_is_dense_and_sums_to_one():
    net = MoEGuardNet(n_experts=4, top_k=4)
    state, onehot = _batch()
    w = net.gate_weights(state, onehot)
    assert ((w > 0).sum(dim=1) == 4).all()
    assert torch.allclose(w.sum(dim=1), torch.ones(64), atol=1e-6)


def test_output_is_the_gate_weighted_sum_of_selected_experts():
    torch.manual_seed(0)
    net = MoEGuardNet(n_experts=4, top_k=2)
    state, onehot = _batch(n=8)
    w = net.gate_weights(state, onehot)
    x = torch.cat([state, onehot], dim=-1)
    per_expert = torch.stack([e(x) for e in net.experts], dim=1)  # (8, 4, 3)
    expected = (w.unsqueeze(-1) * per_expert).sum(dim=1)
    assert torch.allclose(net(state, onehot), expected, atol=1e-5)


def test_forward_with_aux_counts_sum_to_batch_times_k():
    net = MoEGuardNet(n_experts=8, top_k=2)
    state, onehot = _batch(n=64)
    pred, balance, counts = net.forward_with_aux(state, onehot)
    assert pred.shape == (64, 3)
    assert balance.ndim == 0
    assert counts.shape == (8,)
    assert int(counts.sum()) == 64 * 2


def test_balance_loss_is_lower_when_utilization_is_uniform():
    from moe_guard import load_balance_loss

    n, e = 64, 8
    probs_uniform = torch.full((n, e), 1.0 / e)
    idx_uniform = torch.arange(n).unsqueeze(1) % e
    idx_uniform = torch.cat([idx_uniform, (idx_uniform + 1) % e], dim=1)

    probs_collapsed = torch.zeros(n, e)
    probs_collapsed[:, 0] = 0.9
    probs_collapsed[:, 1:] = 0.1 / (e - 1)
    idx_collapsed = torch.zeros(n, 2, dtype=torch.long)
    idx_collapsed[:, 1] = 1

    uniform = load_balance_loss(probs_uniform, idx_uniform, e)
    collapsed = load_balance_loss(probs_collapsed, idx_collapsed, e)
    assert uniform < collapsed
    # the uniform case is the minimum of the auxiliary, which is 1.0
    assert uniform == pytest.approx(1.0, abs=1e-5)


def test_parameter_budget_matches_the_design():
    net = MoEGuardNet(n_experts=8, top_k=2, hidden=256, depth=2)
    total = sum(p.numel() for p in net.parameters())
    per_expert = sum(p.numel() for p in net.experts[0].parameters())
    assert per_expert == 72_963
    assert total == 584_768
```

- [ ] **Step 2: Run the tests to verify they fail**

```bash
cd train && ../.venv/bin/python -m pytest tests/test_moe_guard.py -q
```

Expected: collection error, `ModuleNotFoundError: No module named 'moe_guard'`.

- [ ] **Step 3: Write the implementation**

Create `train/moe_guard.py`:

```python
"""Sparse mixture-of-experts guard model.

The dense `GuardNet` conditions on guard identity through a single additive
256-dim shift at the input layer -- 1.1% of its parameters -- ahead of a shared
trunk. That cannot represent both a bang-bang law (`zem_dg`, |u| = 1.0 on every
sample) and a smooth one (`lqdg_defender`), and MSE across the two drags the
trunk toward a mean that serves neither: both `zem_dg` and `sentinel` come out
with negative R2, i.e. predicted worse than a constant.

Here each expert is a whole network, and a learned gate over
[state, guard_onehot] picks two of eight per sample. Experts can therefore take
structurally different shapes. Active parameters per sample (145 926) are 1.05x
the dense net, so any improvement is attributable to specialization rather than
to extra compute.

Dispatch is dense-compute -- every expert is evaluated and masked by its gate
weight -- rather than a gather/scatter kernel. At the batch sizes this model
sees (CEM: 3200 rows) that is simpler and no slower. The design is about which
*parameters* are active, and masking does not change that.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from dataset import GUARD_POLICIES

IN_DIM = 18 + len(GUARD_POLICIES)


def _mlp(inp: int, hidden: int, depth: int, out: int) -> nn.Sequential:
    dims = [inp] + [hidden] * depth
    layers: list[nn.Module] = []
    for a, b in zip(dims[:-1], dims[1:]):
        layers += [nn.Linear(a, b), nn.SiLU()]
    layers.append(nn.Linear(hidden, out))
    return nn.Sequential(*layers)


def load_balance_loss(probs: torch.Tensor, top_idx: torch.Tensor,
                      n_experts: int) -> torch.Tensor:
    """Switch-Transformer auxiliary: N * sum_i f_i * P_i.

    `f_i` is the fraction of (sample, slot) selections that landed on expert i,
    `P_i` the mean gate probability assigned to it. Minimized at 1.0 when both
    are uniform; grows as routing concentrates. `f` is not differentiable (it
    comes from a top-k), so the gradient flows through `P` alone -- which is the
    standard formulation and is what pushes probability mass toward starved
    experts.
    """
    counts = torch.bincount(top_idx.reshape(-1), minlength=n_experts).to(probs.dtype)
    f = counts / counts.sum()
    p = probs.mean(dim=0)
    return n_experts * torch.sum(f * p)


class MoEGuardNet(nn.Module):
    """u_g (in units of 0.05 m/s^2) from normalized state + guard one-hot.

    Same call signature as `train_guard.GuardNet`, so it is a drop-in at every
    consumer.
    """

    def __init__(self, n_experts: int = 8, top_k: int = 2,
                 hidden: int = 256, depth: int = 2):
        super().__init__()
        if not 1 <= top_k <= n_experts:
            raise ValueError(f"top_k must be in [1, {n_experts}], got {top_k}")
        self.n_experts = n_experts
        self.top_k = top_k
        self.gate = nn.Sequential(
            nn.Linear(IN_DIM, 32), nn.SiLU(), nn.Linear(32, n_experts)
        )
        self.experts = nn.ModuleList(
            [_mlp(IN_DIM, hidden, depth, 3) for _ in range(n_experts)]
        )

    def _route(self, x: torch.Tensor):
        """-> (sparse weights (B,E), full probs (B,E), top indices (B,k))."""
        probs = torch.softmax(self.gate(x), dim=-1)
        top_w, top_idx = torch.topk(probs, self.top_k, dim=-1)
        top_w = top_w / top_w.sum(dim=-1, keepdim=True)
        weights = torch.zeros_like(probs).scatter(-1, top_idx, top_w)
        return weights, probs, top_idx

    def _combine(self, x: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        stacked = torch.stack([e(x) for e in self.experts], dim=1)  # (B,E,3)
        return (weights.unsqueeze(-1) * stacked).sum(dim=1)

    def forward(self, state: torch.Tensor,
                guard_onehot: torch.Tensor) -> torch.Tensor:
        x = torch.cat([state, guard_onehot], dim=-1)
        weights, _, _ = self._route(x)
        return self._combine(x, weights)

    def forward_with_aux(self, state: torch.Tensor, guard_onehot: torch.Tensor):
        """-> (pred (B,3), balance loss (scalar), selection counts (E,))."""
        x = torch.cat([state, guard_onehot], dim=-1)
        weights, probs, top_idx = self._route(x)
        pred = self._combine(x, weights)
        balance = load_balance_loss(probs, top_idx, self.n_experts)
        counts = torch.bincount(top_idx.reshape(-1), minlength=self.n_experts)
        return pred, balance, counts

    @torch.no_grad()
    def gate_weights(self, state: torch.Tensor,
                     guard_onehot: torch.Tensor) -> torch.Tensor:
        x = torch.cat([state, guard_onehot], dim=-1)
        weights, _, _ = self._route(x)
        return weights
```

- [ ] **Step 4: Run the tests to verify they pass**

```bash
cd train && ../.venv/bin/python -m pytest tests/test_moe_guard.py -q
```

Expected: `7 passed`.

- [ ] **Step 5: Commit**

```bash
git add train/moe_guard.py train/tests/test_moe_guard.py
git commit -m "feat(train): sparse MoE guard network"
```

---

### Task 2: Shared checkpoint loader

**Files:**
- Create: `train/load_guard_net.py`
- Modify: `train/eval_task.py` (the `PhysicsRollout.__init__` block at ~line 260)
- Modify: `train/router.py` (the `ExpertBank.__init__` block at ~line 119)
- Test: `train/tests/test_guard_checkpoints.py`

**Interfaces:**
- Consumes: `moe_guard.MoEGuardNet` (Task 1), `train_guard.GuardNet`.
- Produces: `load_guard_net(ckpt_path) -> nn.Module` — an `eval()`-mode network with a `forward(state, guard_onehot)` signature, whichever architecture the checkpoint names.
- Produces: `save_guard_net(model, path, **meta) -> None` — writes `{"arch", "state_dict", **meta}`.

- [ ] **Step 1: Write the failing tests**

Create `train/tests/test_guard_checkpoints.py`:

```python
"""Checkpoint round-trips, and back-compat with the shipped dense checkpoint."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

torch = pytest.importorskip("torch")

from load_guard_net import load_guard_net, save_guard_net
from moe_guard import MoEGuardNet
from train_guard import GuardNet

CKPT_DIR = Path(__file__).resolve().parents[1] / "checkpoints"


def _batch(n=4, n_guards=6):
    return torch.randn(n, 18), torch.eye(n_guards)[torch.arange(n) % n_guards]


def test_moe_round_trips_through_the_loader(tmp_path):
    net = MoEGuardNet(n_experts=8, top_k=2, hidden=256, depth=2)
    net.eval()
    path = tmp_path / "moe.pt"
    save_guard_net(net, path, n_experts=8, top_k=2, hidden=256, depth=2)

    loaded = load_guard_net(str(path))
    assert isinstance(loaded, MoEGuardNet)
    state, onehot = _batch()
    with torch.no_grad():
        assert torch.allclose(net(state, onehot), loaded(state, onehot))


def test_dense_round_trips_through_the_loader(tmp_path):
    net = GuardNet(hidden=64, depth=2)
    net.eval()
    path = tmp_path / "dense.pt"
    save_guard_net(net, path, hidden=64, depth=2)

    loaded = load_guard_net(str(path))
    assert isinstance(loaded, GuardNet)
    state, onehot = _batch()
    with torch.no_grad():
        assert torch.allclose(net(state, onehot), loaded(state, onehot))


def test_a_checkpoint_without_an_arch_key_loads_as_dense(tmp_path):
    """v2_guard6.pt predates the arch key. Absence must mean dense."""
    net = GuardNet(hidden=64, depth=2)
    path = tmp_path / "legacy.pt"
    torch.save({"state_dict": net.state_dict(), "hidden": 64, "depth": 2}, path)
    assert isinstance(load_guard_net(str(path)), GuardNet)


def test_the_shipped_six_way_checkpoint_still_loads():
    ckpt = CKPT_DIR / "v2_guard6.pt"
    if not ckpt.exists():
        pytest.skip(f"no checkpoint at {ckpt}")
    net = load_guard_net(str(ckpt))
    assert isinstance(net, GuardNet)
    state, onehot = _batch()
    with torch.no_grad():
        assert net(state, onehot).shape == (4, 3)


def test_expert_bank_still_works_on_the_shipped_checkpoint():
    ckpt = CKPT_DIR / "v2_guard6.pt"
    if not ckpt.exists():
        pytest.skip(f"no checkpoint at {ckpt}")
    from dataset import GUARD_POLICIES
    from router import ExpertBank

    import numpy as np

    bank = ExpertBank(str(ckpt))
    state = np.concatenate([
        [500.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [200.0, 50.0, 0.0, 0.0, 0.0, 0.0],
    ])
    preds = bank.predict(state)
    assert preds.shape == (len(GUARD_POLICIES), 3)


def test_expert_bank_accepts_an_moe_checkpoint(tmp_path):
    from dataset import GUARD_POLICIES
    from router import ExpertBank

    import numpy as np

    net = MoEGuardNet(n_experts=4, top_k=2, hidden=32, depth=2)
    path = tmp_path / "moe.pt"
    save_guard_net(net, path, n_experts=4, top_k=2, hidden=32, depth=2)

    bank = ExpertBank(str(path))
    preds = bank.predict(np.zeros(18))
    assert preds.shape == (len(GUARD_POLICIES), 3)
```

- [ ] **Step 2: Run the tests to verify they fail**

```bash
cd train && ../.venv/bin/python -m pytest tests/test_guard_checkpoints.py -q
```

Expected: collection error, `ModuleNotFoundError: No module named 'load_guard_net'`.

- [ ] **Step 3: Write the loader**

Create `train/load_guard_net.py`:

```python
"""One place that turns a checkpoint file into a guard network.

Checkpoints carry an `arch` key. Files written before the MoE existed do not,
and for those absence means "dense" -- `checkpoints/v2_guard6.pt` and every
earlier checkpoint must keep loading with their bytes unchanged.
"""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn


def load_guard_net(ckpt_path: str) -> nn.Module:
    """Return an eval-mode network with a forward(state, guard_onehot)."""
    from moe_guard import MoEGuardNet
    from train_guard import GuardNet

    obj = torch.load(ckpt_path, map_location="cpu")
    if not (isinstance(obj, dict) and "state_dict" in obj):
        # Legacy raw state_dict checkpoints, dense at default width.
        net = GuardNet()
        net.load_state_dict(obj)
        net.eval()
        return net

    arch = obj.get("arch", "dense")
    if arch == "dense":
        net = GuardNet(hidden=obj["hidden"], depth=obj["depth"])
    elif arch == "moe":
        net = MoEGuardNet(
            n_experts=obj["n_experts"], top_k=obj["top_k"],
            hidden=obj["hidden"], depth=obj["depth"],
        )
    else:
        raise ValueError(
            f"{ckpt_path}: unknown arch {arch!r}; expected 'dense' or 'moe'"
        )
    net.load_state_dict(obj["state_dict"])
    net.eval()
    return net


def save_guard_net(model: nn.Module, path: str | Path, **meta) -> None:
    """Write a checkpoint that `load_guard_net` can read back."""
    from moe_guard import MoEGuardNet

    arch = "moe" if isinstance(model, MoEGuardNet) else "dense"
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"arch": arch, "state_dict": model.state_dict(), **meta}, path)
```

- [ ] **Step 4: Point both consumers at it**

In `train/eval_task.py`, replace the eight-line load block inside
`PhysicsRollout.__init__` (it begins `from train_guard import GuardNet` and ends
`self.net.eval()`) with:

```python
        from load_guard_net import load_guard_net
        self.net = load_guard_net(ckpt)
```

In `train/router.py`, inside `ExpertBank.__init__`, replace the same eight-line
block (from `from train_guard import GuardNet` through `self.net.eval()`, but
keep the `from dataset import ...` line above it) with:

```python
        from load_guard_net import load_guard_net

        self.net = load_guard_net(ckpt_path)
```

- [ ] **Step 5: Run the tests to verify they pass**

```bash
cd train && ../.venv/bin/python -m pytest tests/test_guard_checkpoints.py -q
```

Expected: `6 passed`.

- [ ] **Step 6: Run the whole Python suite for regressions**

```bash
cd train && ../.venv/bin/python -m pytest tests -q
```

Expected: `28 passed` (15 existing + 7 from Task 1 + 6 new). Any failure in `test_router.py` or
`test_robust_planner.py` means the loader swap changed behaviour — fix before
committing.

- [ ] **Step 7: Commit**

```bash
git add train/load_guard_net.py train/tests/test_guard_checkpoints.py \
        train/eval_task.py train/router.py
git commit -m "feat(train): one loader for both guard-net architectures"
```

---

### Task 3: The accuracy table

**Files:**
- Create: `train/eval_guard_accuracy.py`

**Interfaces:**
- Consumes: `load_guard_net` (Task 2), `train_guard.load_pairs`, `dataset.GUARD_POLICIES`.
- Produces: a CLI printing per-guard n, saturation %, RMS as % of `u_max`, and R². This is the primary success gate for Task 5, and the tool the still-open router-discriminability question needs.

`load_pairs(data_dir)` returns a 4-tuple of numpy arrays: `states (N,18)
float32` already normalized, `onehots (N,6) float32`, `u_gs (N,3) float32` in
units of `U_SCALE`, and `eps (N,)` string episode keys.

- [ ] **Step 1: Write the script**

Create `train/eval_guard_accuracy.py`:

```python
"""Per-guard accuracy for any guard checkpoint, dense or MoE.

R2 is the number that matters. A negative R2 means the model predicts that
guard worse than its own mean would -- not underfitting but an actively harmful
mapping. On `data_wide10k_eval`, `checkpoints/v2_guard6.pt` scores -0.161 on
`sentinel` and -0.701 on `zem_dg`.

Usage:
    python eval_guard_accuracy.py --ckpt checkpoints/v2_guard6.pt \
        --data ../data_wide10k_eval
"""
from __future__ import annotations

import argparse

import numpy as np
import torch

from dataset import GUARD_POLICIES
from load_guard_net import load_guard_net
from train_guard import load_pairs


def evaluate(ckpt: str, data: str, batch: int = 65536) -> dict:
    net = load_guard_net(ckpt)
    states, onehots, u_gs, _ = load_pairs(data)
    preds = np.empty_like(u_gs)
    with torch.no_grad():
        for i in range(0, len(states), batch):
            sl = slice(i, i + batch)
            preds[sl] = net(
                torch.as_tensor(states[sl]), torch.as_tensor(onehots[sl])
            ).numpy()
    err = preds - u_gs
    guard = onehots.argmax(1)
    sat = (np.abs(u_gs) > 0.999).any(1)

    rows = {}
    for i, name in enumerate(GUARD_POLICIES):
        m = guard == i
        if not m.any():
            continue
        ss = ((u_gs[m] - u_gs[m].mean(0)) ** 2).sum()
        rows[name] = {
            "n": int(m.sum()),
            "sat": float(sat[m].mean()),
            "rms": float(np.sqrt((err[m] ** 2).mean())),
            "r2": float(1.0 - (err[m] ** 2).sum() / ss),
        }
    rows["ALL"] = {
        "n": int(len(guard)),
        "sat": float(sat.mean()),
        "rms": float(np.sqrt((err ** 2).mean())),
        "r2": float("nan"),
    }
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/v2_guard6.pt")
    ap.add_argument("--data", default="../data_wide10k_eval")
    args = ap.parse_args()

    rows = evaluate(args.ckpt, args.data)
    print(f"{args.ckpt} on {args.data}\n")
    print(f"{'guard':16s} {'n':>9s} {'sat%':>6s} {'RMS %u_max':>11s} {'R2':>8s}")
    for name, r in rows.items():
        r2 = "" if name == "ALL" else f"{r['r2']:8.3f}"
        print(f"{name:16s} {r['n']:9d} {100*r['sat']:5.1f}% "
              f"{100*r['rms']:10.1f}% {r2:>8s}")
    bad = [n for n, r in rows.items() if n != "ALL" and r["r2"] < 0]
    print(f"\nnegative R2: {bad if bad else 'none'}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Reproduce the documented baseline**

```bash
cd train && ../.venv/bin/python eval_guard_accuracy.py \
    --ckpt checkpoints/v2_guard6.pt --data ../data_wide10k_eval
```

Expected, matching the baseline table at the top of this plan to the printed
precision: `zem_dg` RMS 75.2% R² −0.701; `sentinel` 58.4% / −0.161;
`lqdg_defender` 20.1% / 0.345; ALL 1 093 963 rows at 50.0%. The final line must
read `negative R2: ['sentinel', 'zem_dg']`.

If the numbers differ, stop — either the loader from Task 2 changed behaviour
or the corpus is not the one the baseline was measured on. Do not proceed with
a mismatched baseline; the whole plan is graded against it.

This takes a few minutes and several GB of RAM.

- [ ] **Step 3: Commit**

```bash
git add train/eval_guard_accuracy.py
git commit -m "feat(train): per-guard accuracy and R2 for any checkpoint"
```

---

### Task 4: Train the MoE

**Files:**
- Modify: `train/train_guard.py`

**Interfaces:**
- Consumes: `MoEGuardNet.forward_with_aux` (Task 1), `save_guard_net` (Task 2).
- Produces: `checkpoints/v2_moe8.pt`, an `arch: "moe"` checkpoint loadable by `load_guard_net`.

- [ ] **Step 1: Add the flags**

In `main()` of `train/train_guard.py`, after the existing `--depth` argument,
add:

```python
    ap.add_argument("--arch", choices=["dense", "moe"], default="dense")
    ap.add_argument("--n-experts", type=int, default=8)
    ap.add_argument("--top-k", type=int, default=2)
    ap.add_argument("--balance-weight", type=float, default=0.01)
```

- [ ] **Step 2: Build the right model**

Replace the line `model = GuardNet(hidden=args.hidden, depth=args.depth)` with:

```python
    if args.arch == "moe":
        from moe_guard import MoEGuardNet
        model = MoEGuardNet(n_experts=args.n_experts, top_k=args.top_k,
                            hidden=args.hidden, depth=args.depth)
        meta = {"n_experts": args.n_experts, "top_k": args.top_k,
                "hidden": args.hidden, "depth": args.depth}
    else:
        model = GuardNet(hidden=args.hidden, depth=args.depth)
        meta = {"hidden": args.hidden, "depth": args.depth}
    if args.arch == "moe":
        # The gate runs on every sample, so it counts as active.
        n_active = (
            sum(p.numel() for p in model.experts[0].parameters()) * args.top_k
            + sum(p.numel() for p in model.gate.parameters())
        )
    else:
        n_active = sum(p.numel() for p in model.parameters())
    print(f"arch {args.arch}: {sum(p.numel() for p in model.parameters()):,} "
          f"parameters, {n_active:,} active per sample")
```

- [ ] **Step 3: Add the balance loss and utilization tracking to the epoch loop**

In the training loop, replace the four lines from `pred = model(...)` through
`loss = torch.mean(...)` with:

```python
            sb = torch.as_tensor(tr[0][j])
            ob = torch.as_tensor(tr[1][j])
            if args.arch == "moe":
                pred, balance, counts = model.forward_with_aux(sb, ob)
                mse = torch.mean((pred - torch.as_tensor(tr[2][j])) ** 2)
                loss = mse + args.balance_weight * balance
                epoch_counts += counts
            else:
                pred = model(sb, ob)
                loss = torch.mean((pred - torch.as_tensor(tr[2][j])) ** 2)
```

Immediately before `losses = []` in each epoch, add:

```python
        epoch_counts = torch.zeros(args.n_experts, dtype=torch.long)
```

- [ ] **Step 4: Log utilization each epoch**

After the existing per-epoch `print(...)` call, add:

```python
        if args.arch == "moe":
            util = (epoch_counts.double() / epoch_counts.sum()).numpy()
            print("    expert util " +
                  " ".join(f"{100*u:4.1f}%" for u in util), flush=True)
```

- [ ] **Step 5: Save through the shared helper**

Replace the `torch.save({...}, args.out)` call with:

```python
            from load_guard_net import save_guard_net
            save_guard_net(model, args.out, **meta)
```

- [ ] **Step 6: Report the routing matrix and check for collapse**

After the final `print(f"best val_mse ...")` line, add:

```python
    if args.arch == "moe":
        model.eval()
        counts = torch.zeros(len(GUARD_POLICIES), args.n_experts, dtype=torch.long)
        with torch.no_grad():
            for i in range(0, len(va[0]), 65536):
                sl = slice(i, i + 65536)
                w = model.gate_weights(va[0][sl], va[1][sl])
                g = va[1][sl].argmax(1)
                for e in range(args.n_experts):
                    sel = (w[:, e] > 0).long()
                    counts[:, e] += torch.bincount(
                        g, weights=sel.double(), minlength=len(GUARD_POLICIES)
                    ).long()
        print("\nrouting matrix (val), % of each guard's samples per expert:")
        print(" " * 16 + " ".join(f"  e{e}" for e in range(args.n_experts)))
        for gi, name in enumerate(GUARD_POLICIES):
            row = counts[gi].double()
            row = 100 * row / max(row.sum().item(), 1)
            print(f"{name:16s} " + " ".join(f"{v:4.0f}" for v in row))

        share = counts.sum(0).double() / counts.sum().double()
        live = int((share > 0).sum())
        print(f"\nexpert share: " + " ".join(f"{100*s:.1f}%" for s in share))
        if share.max() > 0.60 or live < 4:
            print(f"COLLAPSE: max share {100*share.max():.1f}% (limit 60%), "
                  f"{live} experts live (minimum 4). This run FAILED.")
        else:
            print("no collapse: max share "
                  f"{100*share.max():.1f}%, {live} experts live")
```

- [ ] **Step 7: Smoke-test on the small corpus**

```bash
cd train && ../.venv/bin/python train_guard.py --arch moe --data ../data \
    --depth 2 --epochs 2 --out /tmp/moe_smoke.pt
```

Expected: prints `arch moe: 584,768 parameters, 146,990 active per sample`, two
epoch lines each followed by an `expert util` line, then a routing matrix and a
collapse verdict. Two epochs on the small corpus proves the wiring, not the
result.

- [ ] **Step 8: Verify the smoke checkpoint loads back**

```bash
cd train && ../.venv/bin/python -c "
from load_guard_net import load_guard_net
from moe_guard import MoEGuardNet
net = load_guard_net('/tmp/moe_smoke.pt')
assert isinstance(net, MoEGuardNet), type(net)
print('loads as', type(net).__name__)
"
```

Expected: `loads as MoEGuardNet`.

- [ ] **Step 9: Commit the training changes**

```bash
git add train/train_guard.py
git commit -m "feat(train): train the MoE guard model with load balancing"
```

- [ ] **Step 10: Run the real training**

```bash
cd train && ../.venv/bin/python train_guard.py --arch moe \
    --data ../data_wide10k --depth 2 --epochs 40 --out checkpoints/v2_moe8.pt \
    2>&1 | tee /tmp/moe_train.log
```

`--depth 2` is not optional. `--depth` defaults to 3, which is the dense net's
depth; at depth 3 an expert is 138 755 parameters and top-2 activates 278 574,
2.00x the dense net. The approved design is depth-2 experts precisely so that
active parameters stay at 1.05x and any accuracy gain is attributable to
specialization rather than to extra compute. Omitting the flag silently trains
the confounded variant.

This is long — the corpus is 5.6 GB and the dense run that produced
`v2_guard6.pt` used the same 40 epochs. Watch the `expert util` lines: if one
expert exceeds 60% within the first few epochs and stays there, stop and raise
`--balance-weight` to 0.05 before burning the full run.

Record the final val MSE, the routing matrix, and the collapse verdict.

---

### Task 5: Measure, and decide

**Files:**
- Produces: a results table. No committed artifact unless the gate passes.

**Interfaces:**
- Consumes: `checkpoints/v2_moe8.pt` (Task 4), `eval_guard_accuracy.py` (Task 3).

- [ ] **Step 1: Score the MoE on held-out data**

```bash
cd train && ../.venv/bin/python eval_guard_accuracy.py \
    --ckpt checkpoints/v2_moe8.pt --data ../data_wide10k_eval
```

- [ ] **Step 2: Apply the gate**

The run passes only if all three hold:

1. `zem_dg` R² > 0 **and** `sentinel` R² > 0 — the final line reads
   `negative R2: none`.
2. No collapse, from Task 4 Step 6: max expert share ≤ 60% and ≥ 4 experts live.
3. No regression on the guards that already work: `lqdg_defender` R² ≥ 0.345
   and `lqdg_hybrid` R² ≥ 0.424.

Report aggregate RMS against the 50.0% baseline as secondary information.

- [ ] **Step 3: If the gate fails, diagnose before retrying**

Read the routing matrix first. The two failure shapes are different:

- **Collapse** (one expert dominating): raise `--balance-weight` to 0.05 or 0.1
  and retrain. The gate is being ignored.
- **No collapse but `zem_dg` R² still negative**: experts are being used but are
  too small to represent bang-bang. Escalate to depth-3 experts
  (`--depth 3`), which the spec allows as the named fallback — 277 510 active
  parameters, 2.00x the dense net. Note in the results that the comparison is
  then confounded between specialization and extra FLOPs.

Do not tune both at once, and do not change the gate.

- [ ] **Step 4: Record the outcome honestly**

Whether it passed or failed, write the measured table. A negative result here is
informative: it would say the ceiling is not architectural, which directly bears
on the open router-discriminability question.

---

### Task 6: Documentation

**Files:**
- Modify: `train/README.md`

- [ ] **Step 1: Correct the saturation claim**

The section "The wide10k regime is a different table (2026-09-05)" attributes
the accuracy collapse to control saturation. Replace that explanation with the
measured one, keeping the existing sigma table intact:

> The cause is not saturation. `zem_dg` saturates in 0.3% of its samples and is
> the worst guard in the bank at 75.2% RMS; `pd` sits at 52.5% RMS on its
> unsaturated samples alone. The mechanism is regression to the conditional mean
> under MSE against direction-only targets — `zem_dg` is bang-bang, `|u| = 1.0`
> on every one of its 87 016 samples — combined with an architecture in which
> only 1.1% of parameters are guard-conditioned. A single shared trunk cannot
> represent both a bang-bang and a smooth law, and R² is negative for
> `sentinel` (−0.161) and `zem_dg` (−0.701): the model predicts them worse than
> a constant would.

Mark the `tanh`-bounded-head suggestion in that section as superseded: it
follows from the saturation theory, and a bounded head does not help a model
whose problem is one trunk representing two incompatible function shapes.

- [ ] **Step 2: Add the R² table and the MoE result**

Add a new section documenting: the baseline table from the top of this plan, the
MoE architecture and its parameter counts (584 768 total; 145 926 in the two
selected experts, 146 990 including the gate; 1.06x dense), the measured result from Task 5, the routing matrix, and
`eval_guard_accuracy.py` as the tool that produces the comparison.

State plainly whether the gate passed. If it did not, say so and say what the
routing matrix showed.

- [ ] **Step 3: Commit**

```bash
git add train/README.md
git commit -m "docs(train): the MoE guard model, and why saturation was the wrong diagnosis"
```

---

## Notes for the implementer

- **The baseline in Task 3 Step 2 is a gate, not a formality.** If those numbers
  do not reproduce, something upstream is wrong and every later measurement is
  meaningless.
- **Sparsity here buys capacity, not speed.** Measured: the dense net is 4.75 ms
  for a full CEM replan (3200 rows) and 0.095 ms for one step. The MoE will be
  no faster and probably slightly slower, because at these batch sizes routing
  overhead exceeds the FLOPs saved. Do not report a speedup; there will not be
  one.
- **Do not judge this on capture rate.** This repo has twice measured planning
  to be insensitive to guard-model accuracy: the `sentinel` finding, where a
  *worse* model planned *better*, and the `zem_dg` finding, where 50% action
  error still matched the sim oracle outcome-for-outcome on all five seeds. A
  flat capture rate would say nothing about the architecture.
- **`ExpertBank` is not a mixture of experts** despite the name. It evaluates
  one network at all six one-hots in a batch. The name predates this work; do
  not "fix" it, and do not confuse it with `MoEGuardNet`.
- Both consumers loaded checkpoints with byte-identical eight-line blocks, which
  is why Task 2 extracts one helper rather than editing two.
- If `pytest` cannot import `lbg`, the venv is wrong. Use `../.venv/bin/python`
  from `train/`; `~/ml-env` has torch but not `lbg`.
