"""World model v0: deterministic MLP predicting normalized Δstate."""
from __future__ import annotations

import torch
import torch.nn as nn

STATE_DIM = 18
ACTION_DIM = 3
CONTEXT_DIM = 3  # guard-policy one-hot


class DeltaMLP(nn.Module):
    """delta = f(state, u_B, guard_onehot); guard's action is latent."""

    def __init__(self, hidden: int = 256, depth: int = 3):
        super().__init__()
        dims = [STATE_DIM + ACTION_DIM + CONTEXT_DIM] + [hidden] * depth
        layers: list[nn.Module] = []
        for a, b in zip(dims[:-1], dims[1:]):
            layers += [nn.Linear(a, b), nn.SiLU()]
        layers.append(nn.Linear(hidden, STATE_DIM))
        self.net = nn.Sequential(*layers)

    def forward(self, state, u_b, guard_onehot):
        return self.net(torch.cat([state, u_b, guard_onehot], dim=-1))

    @torch.no_grad()
    def rollout(self, state0, u_b_seq, guard_onehot):
        """Open-loop k-step rollout. u_b_seq: (k, B, 3). Returns (k, B, 18)."""
        out = []
        s = state0
        for u in u_b_seq:
            s = s + self.forward(s, u, guard_onehot)
            out.append(s)
        return torch.stack(out)
