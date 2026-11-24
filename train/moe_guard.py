"""Sparse mixture-of-experts guard model.

The dense `GuardNet` conditions on guard identity through a single additive
256-dim shift at the input layer -- 1.1% of its parameters -- ahead of a shared
trunk. That cannot represent both a bang-bang law (`zem_dg`, |u| = 1.0 on every
sample) and a smooth one (`lqdg_defender`), and MSE across the two drags the
trunk toward a mean that serves neither: both `zem_dg` and `sentinel` come out
with negative R2, i.e. predicted worse than a constant.

Here each expert is a whole network, and a learned gate over
[state, guard_onehot] picks two of eight per sample. Experts can therefore take
structurally different shapes. Active parameters per sample (146 990) are 1.06x
the dense net, so any improvement is attributable to specialization rather than
to extra compute.

Dispatch is dense-compute -- every expert is evaluated and masked by its gate
weight -- rather than a gather/scatter kernel. At the batch sizes this model
sees (CEM: 3200 rows) that is simpler and no slower. The design is about which
*parameters* are active, and masking does not change that.
"""
from __future__ import annotations

import math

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
    `P_i` the mean gate probability assigned to it. Equals 1.0 under uniform
    routing; grows as routing concentrates. `f` is not differentiable (it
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


HEAD_KINDS = ("linear", "clip", "unit")


def apply_head(kind: str, z: torch.Tensor) -> torch.Tensor:
    """Map the mixture's 3-vector `z` to a command, in units of u_max.

    `linear` is the identity. `clip` is the per-axis clip every saturating
    guard applies. `unit` is z / |z|: discontinuous at z = 0, which is the
    shape of a bang-bang law at its switching surface -- a smooth `z` crossing
    zero flips the command outright instead of ramping through it.
    """
    if kind == "linear":
        return z
    if kind == "clip":
        return z.clamp(-1.0, 1.0)
    if kind == "unit":
        return z / z.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    raise ValueError(f"unknown head {kind!r}; expected one of {HEAD_KINDS}")


def range_features(state: torch.Tensor) -> torch.Tensor:
    """The three inter-craft ranges, linear (km) and log10(1 + metres).

    Guard-agnostic: no threshold or gain of any guard appears here. Every
    branch in the guard bank is taken on one of these ranges, and a gate fed
    raw coordinates has to synthesise a norm to metre resolution out of inputs
    scaled to kilometres before it can place a routing boundary on one.
    """
    r_b, r_l, r_g = state[..., 0:3], state[..., 6:9], state[..., 12:15]
    d = torch.stack([(r_b - r_l).norm(dim=-1), (r_g - r_b).norm(dim=-1),
                     (r_g - r_l).norm(dim=-1)], dim=-1)
    return torch.cat([d, torch.log10(1.0 + 1000.0 * d)], dim=-1)


class RangeSteps(nn.Module):
    """Learned soft step functions of the three log inter-craft ranges.

    Each of the three log10(1 + metres) ranges gets `n` steps
    sigmoid(beta * (log_range - theta)), with `theta` and `beta` trained. A
    guard that changes law at a range threshold is discontinuous there; an
    MLP on positions in kilometres sees a 50 m threshold as a feature at 0.05
    input units and resolves it over metres. A step whose `beta` has grown
    resolves it in one parameter. Thresholds start evenly spread from ~2 m to
    20 km; no guard's threshold is built in.
    """

    def __init__(self, n: int, lo: float = 0.5, hi: float = 4.3,
                 beta: float = 30.0):
        super().__init__()
        self.n = n
        self.theta = nn.Parameter(torch.linspace(lo, hi, n).repeat(3, 1))
        self.log_beta = nn.Parameter(torch.full((3, n), math.log(beta)))

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        log_d = range_features(state)[..., 3:]                       # (B,3)
        steps = torch.sigmoid(self.log_beta.exp()
                              * (log_d.unsqueeze(-1) - self.theta))  # (B,3,n)
        return steps.flatten(-2)


class DeepSeekMoEGuardNet(nn.Module):
    """DeepSeekMoE-style guard model with discontinuity-capable output heads.

    Two things differ from `MoEGuardNet`:

    - shared-expert isolation and fine-grained routing: `n_shared` experts run
      on every sample at weight one and carry what the guards have in common,
      while `n_routed` smaller experts are selected top-k by the gate and add
      a residual to it;
    - the mixture produces a latent `z`, and a second gate blends output heads
      over it (see `apply_head`). With `heads=("linear",)` this is plain
      DeepSeekMoE and every output is a continuous function of the state
      between routing changes.

    `gate_geometry` appends `range_features` to the input of both gates, and
    of the gates only: the experts still see the raw state.

    `range_steps` > 0 appends `RangeSteps(range_steps)` -- learned sharp steps
    on the log ranges -- to the input of the gates *and* the experts, so the
    latent itself can jump across a range threshold.

    Same call signature as `train_guard.GuardNet`.
    """

    def __init__(self, n_shared: int = 1, n_routed: int = 16, top_k: int = 5,
                 hidden: int = 128, shared_hidden: int = 192, depth: int = 2,
                 heads: tuple[str, ...] = HEAD_KINDS,
                 gate_geometry: bool = False, range_steps: int = 0):
        super().__init__()
        if not 1 <= top_k <= n_routed:
            raise ValueError(f"top_k must be in [1, {n_routed}], got {top_k}")
        heads = tuple(heads)
        if not heads or any(h not in HEAD_KINDS for h in heads):
            raise ValueError(f"heads must be a non-empty subset of {HEAD_KINDS}, "
                             f"got {heads}")
        self.n_experts = n_routed  # routed count: what the gate ranges over
        self.top_k = top_k
        self.heads = heads
        self.gate_geometry = gate_geometry
        self.steps = RangeSteps(range_steps) if range_steps > 0 else None
        n_step = 3 * range_steps
        expert_in = IN_DIM + n_step
        gate_in = IN_DIM + (6 if gate_geometry else 0) + n_step
        self.gate = nn.Sequential(
            nn.Linear(gate_in, 32), nn.SiLU(), nn.Linear(32, n_routed)
        )
        self.head_gate = None if len(heads) == 1 else nn.Sequential(
            nn.Linear(gate_in, 32), nn.SiLU(), nn.Linear(32, len(heads))
        )
        self.shared = nn.ModuleList(
            [_mlp(expert_in, shared_hidden, depth, 3) for _ in range(n_shared)]
        )
        self.routed = nn.ModuleList(
            [_mlp(expert_in, hidden, depth, 3) for _ in range(n_routed)]
        )

    def active_params(self) -> int:
        """Parameters touched per sample: shared, top-k routed, gates, steps."""
        count = lambda m: sum(p.numel() for p in m.parameters())
        return (count(self.shared) + self.top_k * count(self.routed[0])
                + count(self.gate)
                + (count(self.head_gate) if self.head_gate is not None else 0)
                + (count(self.steps) if self.steps is not None else 0))

    @property
    def range_steps(self) -> int:
        return 0 if self.steps is None else self.steps.n

    def _route(self, x: torch.Tensor):
        """-> (sparse weights (B,E), full probs (B,E), top indices (B,k))."""
        probs = torch.softmax(self.gate(self._gate_input(x)), dim=-1)
        top_w, top_idx = torch.topk(probs, self.top_k, dim=-1)
        top_w = top_w / top_w.sum(dim=-1, keepdim=True)
        weights = torch.zeros_like(probs).scatter(-1, top_idx, top_w)
        return weights, probs, top_idx

    def _gate_input(self, x: torch.Tensor) -> torch.Tensor:
        parts = [x]
        if self.gate_geometry:
            parts.append(range_features(x[..., :18]))
        if self.steps is not None:
            parts.append(self.steps(x[..., :18]))
        return parts[0] if len(parts) == 1 else torch.cat(parts, dim=-1)

    def _expert_input(self, x: torch.Tensor) -> torch.Tensor:
        if self.steps is None:
            return x
        return torch.cat([x, self.steps(x[..., :18])], dim=-1)

    def latent(self, x: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        xe = self._expert_input(x)
        routed = torch.stack([e(xe) for e in self.routed], dim=1)  # (B,E,3)
        z = (weights.unsqueeze(-1) * routed).sum(dim=1)
        for e in self.shared:
            z = z + e(xe)
        return z

    def _head_probs(self, x: torch.Tensor) -> torch.Tensor:
        if self.head_gate is None:
            return x.new_ones(x.shape[0], 1)
        return torch.softmax(self.head_gate(self._gate_input(x)), dim=-1)

    def _emit(self, x: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        z = self.latent(x, weights)
        pi = self._head_probs(x)
        return sum(pi[:, k:k + 1] * apply_head(h, z)
                   for k, h in enumerate(self.heads))

    def forward(self, state: torch.Tensor,
                guard_onehot: torch.Tensor) -> torch.Tensor:
        x = torch.cat([state, guard_onehot], dim=-1)
        weights, _, _ = self._route(x)
        return self._emit(x, weights)

    def forward_with_aux(self, state: torch.Tensor, guard_onehot: torch.Tensor):
        """-> (pred (B,3), balance loss (scalar), selection counts (E,))."""
        x = torch.cat([state, guard_onehot], dim=-1)
        weights, probs, top_idx = self._route(x)
        pred = self._emit(x, weights)
        balance = load_balance_loss(probs, top_idx, self.n_experts)
        counts = torch.bincount(top_idx.reshape(-1), minlength=self.n_experts)
        return pred, balance, counts

    @torch.no_grad()
    def gate_weights(self, state: torch.Tensor,
                     guard_onehot: torch.Tensor) -> torch.Tensor:
        x = torch.cat([state, guard_onehot], dim=-1)
        weights, _, _ = self._route(x)
        return weights

    @torch.no_grad()
    def head_weights(self, state: torch.Tensor,
                     guard_onehot: torch.Tensor) -> torch.Tensor:
        return self._head_probs(torch.cat([state, guard_onehot], dim=-1))
