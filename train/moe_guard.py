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
