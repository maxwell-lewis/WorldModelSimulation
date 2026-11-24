"""
Lady-Bandit-Guard MPC + CBF simulation — Python front end of the Rust
simulator (``crates/lbg-moc``, imported as the ``lbg`` module).

- Lady is PASSIVE: no thrust, she drifts under HCW.
- Guard is one of the MoC policies, selected by ``Params.guard_policy``.
- Bandit runs MPC (soft predictive KOZ vs Guard) + hard ECBF projection.

Score:
    score = d_BL_min^2 + 1e6 / (d_BG_min + 0.1)

The API (``Params``, ``Logs``, ``simulate``) is the one the original Python
simulator exposed, so the oracle, BO, skills and harness are unchanged. The
numerics now live in Rust and are validated against the original Python
(``crates/lbg-moc/tests/python_parity.rs``). Two deliberate differences from
the original:

* The Lady never fires impulses and is never frozen. ``lady_static=True`` or
  ``lady_impulse_prob > 0`` raises instead of being silently ignored.
* The MPC QP is solved to its exact optimum (Clarabel + an active-set
  refinement) instead of OSQP at 1e-3, whose solutions moved a 900 s
  trajectory by up to ~86 m. Scores therefore differ from archived
  DeepSeek/Claude-era results; rerun the oracle before comparing.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, fields

import numpy as np

import lbg

# Python-only fields: kept so existing callers can still set them, but they
# have no Rust counterpart. The Lady ones must stay at their passive values.
_PY_ONLY = {"lady_impulse_a", "lady_impulse_len", "lady_impulse_prob",
            "lady_static", "seed"}


# -----------------------------------------------------------------------------
# Parameters
# -----------------------------------------------------------------------------

@dataclass
class Params:
    """All tunable simulation inputs (orbit, MPC weights, CBF gains, guard policy).

    The defaults define the canonical scenario; the oracle/BO search a subset of
    these fields. Treat the numerical defaults as frozen; they are part of the
    reproducibility contract (mirrored in crates/lbg-moc/src/params.rs).
    """
    # Earth / orbit:
    mu_E: float = 3.986004418e14          # [m^3/s^2]
    R_E: float = 6378e3                   # [m]
    h_ref: float = 400e3                  # [m]

    # Sim time:
    dt: float = 0.2                       # [s]
    T_sim: float = 60 * 15                # [s]

    # MPC horizons:
    Hp: int = 60
    Hu: int = 12
    Kkoz: int = 8

    # Cost weights:
    wL_pos: float = 30.0
    wL_vel: float = 5.0
    wU: float = 5e-5
    wKOZ: float = 1e8
    terminal_factor: float = 8.0          # multiplies last block of Qbar

    # Constraints:
    u_max: float = 0.03                   # [m/s^2]
    du_max: float = 0.02
    d_min: float = 80.0                   # [m]
    buffer_extra: float = 60.0            # add to d_min for KOZ activation

    # KOZ linearization slope:
    gammaK: float = 2.0

    # Hard CBF gains (relative-degree-2):
    cbf_k0: float = 2.0
    cbf_k1: float = 3.0
    use_CBF: bool = True

    # Lady: PASSIVE (HCW drift, no thrust). These fields exist only for
    # call-site compatibility; any non-passive value raises in simulate().
    lady_impulse_a: float = 2e-3
    lady_impulse_len: float = 1.0
    lady_impulse_prob: float = 0.0
    lady_static: bool = False

    # Guard policy selection: pd | lqdg | lqdg_defender | lqdg_hybrid |
    # hj_reachability (lbg.MOC_GUARD_POLICIES), kwargs in the MoC spelling.
    guard_policy: str = "pd"
    guard_policy_kwargs: dict = field(default_factory=dict)

    # Legacy PD-policy parameters (used when guard_policy == "pd" and no
    # explicit kp/kv are passed in guard_policy_kwargs):
    guard_kp: float = 2.0e-4
    guard_kv: float = 2.0e-3

    # Misc: kept for compatibility; the passive-Lady simulator draws no
    # random numbers, so the seed has no effect.
    seed: int = 7

    # Waypoint Navigation:
    waypoints: list[list[float]] = field(default_factory=list)  # [x, y, z] offsets from Lady
    wp_radius: float = 10.0  # how close to get before switching to the next waypoint

    @property
    def r0(self) -> float:
        """Reference orbit radius [m] (Earth radius + reference altitude)."""
        return self.R_E + self.h_ref

    @property
    def n_mean_motion(self) -> float:
        """Orbital mean motion [rad/s] of the reference orbit."""
        return float(np.sqrt(self.mu_E / self.r0**3))

    @property
    def N_sim(self) -> int:
        """Number of simulation timesteps (T_sim / dt, rounded)."""
        return int(round(self.T_sim / self.dt))

    def to_json(self) -> str:
        """Serialize the Rust-facing fields (rejects a non-passive Lady)."""
        if self.lady_static:
            raise ValueError("lady_static=True is not supported: the Lady is passive "
                             "(HCW drift, no thrust) in the Rust simulator")
        if self.lady_impulse_prob and self.lady_impulse_prob > 0:
            raise ValueError("lady_impulse_prob > 0 is not supported: the Lady is "
                             "passive (no evasive impulses) in the Rust simulator")
        out = {}
        for f in fields(self):
            if f.name in _PY_ONLY:
                continue
            v = getattr(self, f.name)
            if f.name in ("Hp", "Hu", "Kkoz"):
                v = int(round(float(v)))
            elif f.name == "waypoints":
                v = [[float(c) for c in wp] for wp in (v or [])]
            elif isinstance(v, (bool, np.bool_)):
                v = bool(v)
            elif isinstance(v, (int, float, np.integer, np.floating)):
                v = float(v)
            out[f.name] = v
        return json.dumps(out, default=_json_default)


def _json_default(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"not JSON serializable: {type(o).__name__}")


# -----------------------------------------------------------------------------
# Simulation
# -----------------------------------------------------------------------------

@dataclass
class Logs:
    """Per-timestep trajectory and diagnostic arrays returned by :func:`simulate`."""
    X_B: np.ndarray = field(default=None)   # (6, N+1)
    X_L: np.ndarray = field(default=None)
    X_G: np.ndarray = field(default=None)
    U_B: np.ndarray = field(default=None)   # (3, N)
    d_BL: np.ndarray = field(default=None)
    d_BG: np.ndarray = field(default=None)
    cbf_active: np.ndarray = field(default=None)
    qp_failures: int = 0                    # steps where the MPC fallback flew


_DEFAULT_B0 = [0., 0., 0., 0., 0., 0.]
_DEFAULT_L0 = [800., 200., -50., 0., 0., 0.]
_DEFAULT_G0 = [-500., -200., 100., 0., 0., 0.]


def _state(x, default) -> list[float]:
    v = default if x is None else np.asarray(x, dtype=float).reshape(-1).tolist()
    if len(v) != 6:
        raise ValueError("initial states must be 6-vectors")
    return [float(c) for c in v]


def simulate(params: Params | None = None,
             B0: np.ndarray | None = None,
             L0: np.ndarray | None = None,
             G0: np.ndarray | None = None,
             verbose: bool = False) -> tuple[Logs, float]:
    """Run the LBG closed-loop simulation and return ``(Logs, score)``.

    Args:
        params: simulation/controller configuration (defaults to ``Params()``).
        B0, L0, G0: optional initial states (6-vectors) for Bandit/Lady/Guard;
            ``None`` uses the scenario defaults.
        verbose: print a one-line summary.

    Returns:
        ``(logs, score)`` where ``score = d_BL_min**2 + 1e6/(d_BG_min + 0.1)``.
    """
    if params is None:
        params = Params()
    out = lbg.moc_simulate(params.to_json(), _state(B0, _DEFAULT_B0),
                           _state(L0, _DEFAULT_L0), _state(G0, _DEFAULT_G0))
    logs = Logs(
        X_B=np.asarray(out["X_B"]).T, X_L=np.asarray(out["X_L"]).T,
        X_G=np.asarray(out["X_G"]).T, U_B=np.asarray(out["U_B"]).T.reshape(3, -1),
        d_BL=np.asarray(out["d_BL"]), d_BG=np.asarray(out["d_BG"]),
        cbf_active=np.asarray(out["cbf_active"], dtype=bool),
        qp_failures=int(out["qp_failures"]),
    )
    if verbose:
        print(f"[simulate] {params.guard_policy}: d_BL_min {logs.d_BL.min():.2f} m, "
              f"d_BG_min {logs.d_BG.min():.2f} m, CBF {int(logs.cbf_active.sum())}, "
              f"QP fallbacks {logs.qp_failures}")
    return logs, float(out["score"])


def describe_guard(params: Params) -> dict:
    """The Guard's own description (gains, gamma_used, ...) from Rust."""
    return json.loads(lbg.moc_describe_guard(params.to_json()))


if __name__ == "__main__":
    p = Params()
    logs, score = simulate(p, verbose=False)

    print("\n=== Simulation done ===")
    print(f"Min d_BL = {np.min(logs.d_BL):.1f} m")
    print(f"Min d_BG = {np.min(logs.d_BG):.1f} m")
    print(f"CBF activations: {int(np.sum(logs.cbf_active))}")
    print(f"Score = d_BL_min^2 + 1e6/(d_BG_min + 0.1) = {score:.3f}")
