"""Guard-identity router.

The Guard propagates through the same known dynamics as everything else:

    x_G(k+1) = A_d x_G(k) + B_d u_G(k)

`B_d` is 6x3 with full column rank and the residual lies exactly in its
range, so least squares returns `u_G(k)` with no approximation. The router
therefore receives a clean measurement of precisely the quantity its experts
predict, every 0.2 s. That is why the first router here is a Bayesian filter
rather than a learned one: there is nothing left to learn to extract.
"""
from __future__ import annotations

import numpy as np


def recover_u_g(x_g, x_g_next, a_d, b_d) -> np.ndarray:
    """The acceleration that took the Guard from `x_g` to `x_g_next`.

    Exact, not approximate: least squares on a full-column-rank `b_d` against
    a residual that lies in its range.
    """
    a_d = np.asarray(a_d, dtype=np.float64)
    b_d = np.asarray(b_d, dtype=np.float64)
    resid = np.asarray(x_g_next, dtype=np.float64) - a_d @ np.asarray(x_g, dtype=np.float64)
    u, *_ = np.linalg.lstsq(b_d, resid, rcond=None)
    return u


class GuardRouter:
    """Discrete HMM forward filter over guard identity.

    Likelihood `p(u_G | i) ∝ exp(−‖u_G − û_g^i‖² / 2σ_i²)`, computed in the
    log domain so a long run of confident steps cannot underflow.

    `σ_i` is *calibrated* per expert from held-out residuals, never guessed.
    The residual carries the world model's own approximation error, not only
    wrong-guard error; an uncalibrated σ produces a posterior that reads
    converged when it is not, and the planner would then commit on evidence
    that was never there.

    The transition prior is what makes re-acquisition possible. Without it the
    posterior collapses onto one guard, the losing hypotheses underflow, and no
    amount of contradicting evidence can revive them.
    """

    def __init__(
        self,
        n_guards: int,
        sigmas,
        switch_rate: float = 1.0 / 40.0,
        dt: float = 0.2,
        floor: float = 1e-6,
    ):
        if n_guards < 1:
            raise ValueError("n_guards must be >= 1")
        self.n = int(n_guards)
        self.sigmas = np.asarray(sigmas, dtype=np.float64).reshape(self.n)
        if not np.all(self.sigmas > 0):
            raise ValueError("every sigma must be positive")
        # Per-step probability that the guard has changed law.
        self.eps = float(np.clip(switch_rate * dt, 0.0, 0.5))
        self.floor = float(floor)
        self.belief = np.full(self.n, 1.0 / self.n)

    def reset(self) -> None:
        self.belief = np.full(self.n, 1.0 / self.n)

    def update(self, u_obs, preds) -> np.ndarray:
        u_obs = np.asarray(u_obs, dtype=np.float64).reshape(3)
        preds = np.asarray(preds, dtype=np.float64).reshape(self.n, 3)

        # Predict: mass leaks uniformly to the other hypotheses.
        if self.n > 1 and self.eps > 0.0:
            b = (1.0 - self.eps) * self.belief + (self.eps / (self.n - 1)) * (
                self.belief.sum() - self.belief
            )
        else:
            b = self.belief

        # Update, in logs.
        resid = preds - u_obs[None, :]
        log_lik = -0.5 * np.einsum("ij,ij->i", resid, resid) / (self.sigmas ** 2)
        log_post = np.log(np.maximum(b, 1e-300)) + log_lik
        log_post -= log_post.max()
        post = np.exp(log_post)
        post /= post.sum()

        # Floor and renormalize: a hypothesis at exactly zero is unrecoverable.
        post = np.maximum(post, self.floor)
        post /= post.sum()
        self.belief = post
        return self.belief

    @property
    def map_index(self) -> int:
        return int(np.argmax(self.belief))

    def plausible(self, threshold: float = 0.05) -> list[int]:
        """Guards worth planning against.

        The MAP is always included, so the set is never empty -- which matters
        in the transient right after a switch, when every belief can sit below
        the threshold at once.
        """
        idx = {i for i in range(self.n) if self.belief[i] > threshold}
        idx.add(self.map_index)
        return sorted(idx)


class ExpertBank:
    """The trained `GuardNet` evaluated at every guard one-hot at once.

    All `N` experts go through in a single batched forward pass, so the router
    costs one network call per step rather than `N`.
    """

    def __init__(self, ckpt_path: str):
        import torch

        from dataset import GUARD_POLICIES, U_SCALE, _state_scale
        from train_guard import GuardNet

        obj = torch.load(ckpt_path, map_location="cpu")
        if isinstance(obj, dict) and "state_dict" in obj:
            self.net = GuardNet(hidden=obj["hidden"], depth=obj["depth"])
            self.net.load_state_dict(obj["state_dict"])
        else:  # legacy raw state_dict checkpoints
            self.net = GuardNet()
            self.net.load_state_dict(obj)
        self.net.eval()
        self.torch = torch
        self.guards = list(GUARD_POLICIES)
        self.u_scale = U_SCALE
        self.scale = _state_scale()
        self.onehots = torch.eye(len(self.guards), dtype=torch.float32)

    def predict(self, state18) -> np.ndarray:
        """û_g for every guard, m/s², shape (n_guards, 3)."""
        with self.torch.no_grad():
            s = np.asarray(state18, dtype=np.float64) / self.scale
            st = self.torch.as_tensor(s, dtype=self.torch.float32).repeat(
                len(self.guards), 1
            )
            out = self.net(st, self.onehots).numpy().astype(np.float64)
        return out * self.u_scale


def load_sigmas(path: str, guard_policies) -> np.ndarray:
    """Per-expert residual sigmas, in the order of `guard_policies`."""
    import json

    with open(path) as fh:
        table = json.load(fh)
    missing = [g for g in guard_policies if g not in table]
    if missing:
        raise KeyError(
            f"{path} has no sigma for {missing}; rerun train/calibrate_router.py"
        )
    return np.array([float(table[g]) for g in guard_policies], dtype=np.float64)
