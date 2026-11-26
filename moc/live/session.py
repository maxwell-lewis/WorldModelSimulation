"""Python front end for lbg.MocSession, the stateful closed loop.

A session is always built from a pinned study scenario: Guard, initial
states and d_min come from oracle.evaluate.SCENARIOS, and the controller
starts at the Params() defaults. Only the tunable knobs can change mid-flight
(enforced in Rust, crates/lbg-moc/src/session.rs).

With ``ic_seed`` the Lady's and Guard's initial positions are shifted by a
seeded uniform offset (``IC_JITTER_M`` per axis), so a memorised command
timeline from one flight does not carry over to the next. The Bandit stays
at the origin; the Guard type and the bars are unchanged.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

import lbg  # noqa: E402
from lbg_core.simulate import Params  # noqa: E402
from oracle.evaluate import PARAM_NAMES, SCENARIOS, _params_from_config  # noqa: E402


IC_JITTER_M = 150.0          # per-axis uniform shift of Lady and Guard positions
IC_MIN_D_BG0_M = 300.0       # resample if the Guard starts closer than this
IC_D_BL0_RANGE_M = (600.0, 1100.0)


def jittered_ics(ic_seed: int) -> dict[str, list[float]]:
    """Seeded initial states: the pinned ICs with the Lady and Guard moved."""
    base = SCENARIOS["pd"]          # every scenario shares the same FIXED_ICS
    rng = np.random.default_rng(ic_seed)
    b0 = np.asarray(base["B0"], float)
    while True:
        l0 = np.asarray(base["L0"], float)
        g0 = np.asarray(base["G0"], float)
        l0[:3] += rng.uniform(-IC_JITTER_M, IC_JITTER_M, 3)
        g0[:3] += rng.uniform(-IC_JITTER_M, IC_JITTER_M, 3)
        d_bl = float(np.linalg.norm(l0[:3] - b0[:3]))
        d_bg = float(np.linalg.norm(g0[:3] - b0[:3]))
        if d_bg >= IC_MIN_D_BG0_M and IC_D_BL0_RANGE_M[0] <= d_bl <= IC_D_BL0_RANGE_M[1]:
            return {"B0": b0.round(1).tolist(), "L0": l0.round(1).tolist(),
                    "G0": g0.round(1).tolist()}


def default_config() -> dict:
    p = Params()
    return {n: getattr(p, n) for n in PARAM_NAMES}


class LiveSession:
    def __init__(self, scenario_name: str, ic_seed: int | None = None):
        if scenario_name not in SCENARIOS:
            raise ValueError(f"unknown scenario {scenario_name!r}; choices: {list(SCENARIOS)}")
        scen = SCENARIOS[scenario_name]
        self.scenario_name = scenario_name
        self.ic_seed = ic_seed
        self.ics = ({k: list(scen[k]) for k in ("B0", "L0", "G0")} if ic_seed is None
                    else jittered_ics(ic_seed))
        self.params = _params_from_config(default_config(), scen, seed=0)
        self._s = lbg.MocSession(self.params.to_json(), self.ics["B0"],
                                 self.ics["L0"], self.ics["G0"])

    @property
    def t(self) -> float:
        return self._s.t

    @property
    def terminal(self) -> bool:
        return self._s.terminal

    def peek(self) -> dict:
        return json.loads(self._s.peek())

    def advance(self, until_s: float, guard_within: float | None = None,
                lady_within: float | None = None, stop_on_cbf: bool = False) -> dict:
        trig: dict = {"stop_on_cbf": bool(stop_on_cbf)}
        if guard_within is not None:
            trig["guard_within"] = float(guard_within)
        if lady_within is not None:
            trig["lady_within"] = float(lady_within)
        return json.loads(self._s.advance(float(until_s), json.dumps(trig)))

    def set_params(self, overrides: dict) -> None:
        self._s.set_params(json.dumps(overrides))

    def logs(self) -> dict:
        return self._s.logs()
