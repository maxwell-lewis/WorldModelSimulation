"""The guard model: predict a guard's acceleration from the game state.

Everything in the Lady-Bandit-Guard transition is known exactly except the
guard's control. This network learns it: `u_g = f(state, guard_onehot)`.
A planner then propagates all three craft through the exact HCW dynamics.

The guards in the bank are hard to fit for three reasons, and the model has
one component aimed at each.

1. **Different guards have structurally different laws.** Some are smooth
   linear feedback; `zem_dg` is bang-bang (|u| = u_max on every sample).
   A DeepSeekMoE-style mixture handles this: one always-on *shared* expert
   carries what all guards have in common, and the gate adds the top-k of
   many small *routed* experts per sample.

2. **Several guards are discontinuous.** They switch law at a range
   threshold (`sentinel` at 50 m Bandit-Lady, `lqdg_hybrid` at 250/350 m
   Guard-Bandit), and bang-bang laws flip direction across a switching
   surface. An MLP is continuous, so it smears every jump. Two things fix it:

   - **output heads** (`apply_head`): the mixture produces a latent `z`, and
     a head gate blends `z` (linear), `clip(z, -1, 1)` and `z / |z|` (unit).
     The unit head jumps when `z` crosses zero.
   - **range steps** (`RangeSteps`): learned sigmoid steps on the log
     inter-craft ranges, fed to the gates and the experts. Each step's
     position and sharpness are trained; in practice one moves to 50 m with
     a sub-metre transition, without being told where to go.

3. **Some guards steer on a predicted miss.** `zem_dg` thrusts along the
   miss it expects at `t_go = d / closing speed`, which is a small
   difference of two large vectors. An MLP cannot form that ratio and that
   cancellation precisely. **Lookahead** (`Lookahead`) does it in float64:
   for each craft pair it propagates the relative state under exact CW drift
   over several horizons and returns the miss direction, the thrust
   direction that most changes it, and their sizes. Two horizons are fixed
   at the guidance time-to-go estimates `d / closing` and `sqrt(2 d / u_max)`
   (`guidance="fixed"`); the rest are learned functions of range and
   closing speed.

Inputs are normalised (see `data.py`); outputs are in units of u_max = 0.05.
"""
from __future__ import annotations

import math
from pathlib import Path

import torch
import torch.nn as nn

from .data import N_GUARDS, POS_SCALE, STATE_DIM, STATE_SCALE, U_SCALE

IN_DIM = STATE_DIM + N_GUARDS
HEAD_KINDS = ("linear", "clip", "unit")


def mlp(inp: int, hidden: int, depth: int, out: int) -> nn.Sequential:
    dims = [inp] + [hidden] * depth
    layers: list[nn.Module] = []
    for a, b in zip(dims[:-1], dims[1:]):
        layers += [nn.Linear(a, b), nn.SiLU()]
    layers.append(nn.Linear(hidden, out))
    return nn.Sequential(*layers)


def apply_head(kind: str, z: torch.Tensor) -> torch.Tensor:
    if kind == "linear":
        return z
    if kind == "clip":
        return z.clamp(-1.0, 1.0)
    if kind == "unit":
        return z / z.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    raise ValueError(f"unknown head {kind!r}; expected one of {HEAD_KINDS}")


def range_features(state: torch.Tensor) -> torch.Tensor:
    r_b, r_l, r_g = state[..., 0:3], state[..., 6:9], state[..., 12:15]
    d = torch.stack([(r_b - r_l).norm(dim=-1),
                     (r_g - r_b).norm(dim=-1),
                     (r_g - r_l).norm(dim=-1)], dim=-1)
    return torch.cat([d, torch.log10(1.0 + POS_SCALE * d)], dim=-1)


class RangeSteps(nn.Module):

    def __init__(self, n: int, lo: float = 0.5, hi: float = 4.3, beta: float = 30.0):
        super().__init__()
        self.n = n
        self.theta = nn.Parameter(torch.linspace(lo, hi, n).repeat(3, 1))
        self.log_beta = nn.Parameter(torch.full((3, n), math.log(beta)))

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        log_range = range_features(state)[..., 3:]
        steps = torch.sigmoid(self.log_beta.exp()
                              * (log_range.unsqueeze(-1) - self.theta))
        return steps.flatten(-2)

    def learned_thresholds(self) -> list[list[tuple[float, float]]]:
        metres = (10 ** self.theta.detach() - 1.0).tolist()
        betas = self.log_beta.detach().exp().tolist()
        return [list(zip(m, b)) for m, b in zip(metres, betas)]


N_MEAN = math.sqrt(3.986004418e14 / (6378e3 + 400e3) ** 3)
PAIRS = ((0, 6), (0, 12), (6, 12))
LOOK_FEATURES = 8


def cw_blocks(t: torch.Tensor):
    x = N_MEAN * t
    s, c = torch.sin(x), torch.cos(x)
    omc = 2.0 * torch.sin(0.5 * x) ** 2
    xms = x - s
    z, one = torch.zeros_like(t), torch.ones_like(t)
    rr = torch.stack([4 - 3 * c, z, z, -6 * xms, one, z, z, z, c], -1)
    rv = torch.stack([s, 2 * omc, z, -2 * omc, s - 3 * xms, z, z, z, s], -1) / N_MEAN
    return rr.unflatten(-1, (3, 3)), rv.unflatten(-1, (3, 3))


class Lookahead(nn.Module):

    GUIDANCE = ("fixed", "init", "none")

    def __init__(self, k: int, tau_lo: float = 5.0, tau_hi: float = 1000.0,
                 guidance: str = "fixed"):
        super().__init__()
        if guidance not in self.GUIDANCE:
            raise ValueError(f"guidance must be one of {self.GUIDANCE}, got {guidance!r}")
        if guidance != "none" and k < 2:
            raise ValueError("guidance horizons need lookahead >= 2")
        self.k = k
        self.n_fixed = 2 if guidance == "fixed" else 0
        n_free = k - self.n_fixed
        guide_w = torch.tensor([[1.0, -1.0, 0.0], [0.5, 0.0, 0.0]])
        guide_b = torch.tensor([0.0, 0.5 * math.log(2.0 / U_SCALE)])
        self.register_buffer("guide_w", guide_w, persistent=False)
        self.register_buffer("guide_b", guide_b, persistent=False)
        self.tau_net = nn.ModuleList(nn.Sequential(
            nn.Linear(3, 16), nn.SiLU(), nn.Linear(16, n_free)) for _ in PAIRS if n_free)
        self.tau_skip = nn.ModuleList(nn.Linear(3, n_free) for _ in PAIRS if n_free)
        with torch.no_grad():
            for net, skip in zip(self.tau_net, self.tau_skip):
                nn.init.zeros_(skip.weight)
                skip.bias.copy_(torch.linspace(math.log(tau_lo), math.log(tau_hi), n_free))
                if guidance == "init":
                    net[-1].weight.mul_(0.01)
                    net[-1].bias.zero_()
                    skip.weight[:2] = guide_w
                    skip.bias[:2] = guide_b

    def _pairs(self, state: torch.Tensor):
        x = state.double() * state.new_tensor(STATE_SCALE).double()
        for i, (a, b) in enumerate(PAIRS):
            dr, dv = x[..., a:a + 3] - x[..., b:b + 3], x[..., a + 3:a + 6] - x[..., b + 3:b + 6]
            d = dr.norm(dim=-1)
            closing = -(dr * dv).sum(-1) / (d + 1e-6)
            f = torch.stack([d.clamp_min(1e-3).log(), closing.clamp_min(1e-3).log(),
                             (-closing).clamp_min(1e-3).log()], -1)
            parts = []
            if self.n_fixed:
                parts.append(f @ self.guide_w.double().T + self.guide_b.double())
            if len(self.tau_net):
                parts.append((self.tau_net[i](f.float()) + self.tau_skip[i](f.float())).double())
            yield dr, dv, torch.cat(parts, -1).clamp(-3.0, 10.0)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        out = []
        for dr, dv, log_tau in self._pairs(state):
            rr, rv = cw_blocks(log_tau.exp())
            m = (rr @ dr.unsqueeze(-2).unsqueeze(-1)).squeeze(-1) \
                + (rv @ dv.unsqueeze(-2).unsqueeze(-1)).squeeze(-1)
            g = (rv.transpose(-1, -2) @ m.unsqueeze(-1)).squeeze(-1)
            m_norm = m.norm(dim=-1, keepdim=True)
            out.append(torch.cat([
                m / m_norm.clamp_min(1e-9),
                g / g.norm(dim=-1, keepdim=True).clamp_min(1e-9),
                torch.log10(1.0 + m_norm),
                log_tau.unsqueeze(-1) / 5.0], -1).float())
        return torch.cat(out, -2).flatten(-2)

    @torch.no_grad()
    def horizons(self, state: torch.Tensor) -> torch.Tensor:
        return torch.stack([lt.exp() for _, _, lt in self._pairs(state)], -2)


def load_balance_loss(probs: torch.Tensor, top_idx: torch.Tensor,
                      n_experts: int) -> torch.Tensor:
    counts = torch.bincount(top_idx.reshape(-1), minlength=n_experts).to(probs.dtype)
    f = counts / counts.sum()
    return n_experts * torch.sum(f * probs.mean(dim=0))


class GuardMoE(nn.Module):

    def __init__(self, n_shared: int = 1, n_routed: int = 16, top_k: int = 5,
                 hidden: int = 128, shared_hidden: int = 192, depth: int = 2,
                 heads: tuple[str, ...] = HEAD_KINDS,
                 gate_geometry: bool = True, range_steps: int = 16,
                 lookahead: int = 4, guidance: str = "fixed"):
        super().__init__()
        heads = tuple(heads)
        if not 1 <= top_k <= n_routed:
            raise ValueError(f"top_k must be in [1, {n_routed}], got {top_k}")
        if not heads or any(h not in HEAD_KINDS for h in heads):
            raise ValueError(f"heads must be a non-empty subset of {HEAD_KINDS}")

        self.config = dict(n_shared=n_shared, n_routed=n_routed, top_k=top_k,
                           hidden=hidden, shared_hidden=shared_hidden, depth=depth,
                           heads=list(heads), gate_geometry=gate_geometry,
                           range_steps=range_steps, lookahead=lookahead,
                           guidance=guidance)
        self.n_experts = n_routed
        self.top_k = top_k
        self.heads = heads
        self.gate_geometry = gate_geometry
        self.steps = RangeSteps(range_steps) if range_steps > 0 else None
        self.look = Lookahead(lookahead, guidance=guidance) if lookahead > 0 else None

        n_step = 3 * range_steps + len(PAIRS) * lookahead * LOOK_FEATURES
        expert_in = IN_DIM + n_step
        gate_in = IN_DIM + (6 if gate_geometry else 0) + n_step

        self.gate = nn.Sequential(nn.Linear(gate_in, 32), nn.SiLU(),
                                  nn.Linear(32, n_routed))
        self.head_gate = None if len(heads) == 1 else nn.Sequential(
            nn.Linear(gate_in, 32), nn.SiLU(), nn.Linear(32, len(heads)))
        self.shared = nn.ModuleList(
            [mlp(expert_in, shared_hidden, depth, 3) for _ in range(n_shared)])
        self.routed = nn.ModuleList(
            [mlp(expert_in, hidden, depth, 3) for _ in range(n_routed)])


    def _gate_input(self, x: torch.Tensor) -> torch.Tensor:
        parts = [x]
        if self.gate_geometry:
            parts.append(range_features(x[..., :STATE_DIM]))
        parts += self._learned_features(x)
        return torch.cat(parts, dim=-1)

    def _learned_features(self, x: torch.Tensor) -> list[torch.Tensor]:
        state = x[..., :STATE_DIM]
        return [m(state) for m in (self.steps, self.look) if m is not None]

    def _expert_input(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cat([x] + self._learned_features(x), dim=-1)


    def _route(self, x: torch.Tensor):
        probs = torch.softmax(self.gate(self._gate_input(x)), dim=-1)
        top_w, top_idx = torch.topk(probs, self.top_k, dim=-1)
        top_w = top_w / top_w.sum(dim=-1, keepdim=True)
        weights = torch.zeros_like(probs).scatter(-1, top_idx, top_w)
        return weights, probs, top_idx

    def _latent(self, x: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        xe = self._expert_input(x)
        routed = torch.stack([e(xe) for e in self.routed], dim=1)
        z = (weights.unsqueeze(-1) * routed).sum(dim=1)
        for e in self.shared:
            z = z + e(xe)
        return z

    def _head_probs(self, x: torch.Tensor) -> torch.Tensor:
        if self.head_gate is None:
            return x.new_ones(x.shape[0], 1)
        return torch.softmax(self.head_gate(self._gate_input(x)), dim=-1)

    def _emit(self, x: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        z = self._latent(x, weights)
        pi = self._head_probs(x)
        return sum(pi[:, k:k + 1] * apply_head(h, z) for k, h in enumerate(self.heads))


    def forward(self, state: torch.Tensor, guard_onehot: torch.Tensor) -> torch.Tensor:
        x = torch.cat([state, guard_onehot], dim=-1)
        weights, _, _ = self._route(x)
        return self._emit(x, weights)

    def forward_with_aux(self, state: torch.Tensor, guard_onehot: torch.Tensor):
        x = torch.cat([state, guard_onehot], dim=-1)
        weights, probs, top_idx = self._route(x)
        balance = load_balance_loss(probs, top_idx, self.n_experts)
        counts = torch.bincount(top_idx.reshape(-1), minlength=self.n_experts)
        return self._emit(x, weights), balance, counts

    @torch.no_grad()
    def gate_weights(self, state: torch.Tensor, guard_onehot: torch.Tensor) -> torch.Tensor:
        return self._route(torch.cat([state, guard_onehot], dim=-1))[0]

    @torch.no_grad()
    def head_weights(self, state: torch.Tensor, guard_onehot: torch.Tensor) -> torch.Tensor:
        return self._head_probs(torch.cat([state, guard_onehot], dim=-1))

    def active_params(self) -> int:
        count = lambda m: 0 if m is None else sum(p.numel() for p in m.parameters())
        return (count(self.shared) + self.top_k * count(self.routed[0])
                + count(self.gate) + count(self.head_gate) + count(self.steps)
                + count(self.look))


def save(model: GuardMoE, path: str | Path, **extra) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({**extra, "arch": "dsmoe", **model.config,
                "state_dict": model.state_dict()}, path)


def load(path: str | Path) -> GuardMoE:
    obj = torch.load(path, map_location="cpu")
    if obj.get("arch") != "dsmoe":
        raise ValueError(f"{path}: arch {obj.get('arch')!r} is not a GuardMoE checkpoint")
    model = GuardMoE(n_shared=obj["n_shared"], n_routed=obj["n_routed"],
                     top_k=obj["top_k"], hidden=obj["hidden"],
                     shared_hidden=obj["shared_hidden"], depth=obj["depth"],
                     heads=tuple(obj["heads"]),
                     gate_geometry=obj.get("gate_geometry", False),
                     range_steps=obj.get("range_steps", 0),
                     lookahead=obj.get("lookahead", 0),
                     guidance=obj.get("guidance", "init" if obj.get("guidance_init", True) else "none"))
    model.load_state_dict(obj["state_dict"])
    return model.eval()
