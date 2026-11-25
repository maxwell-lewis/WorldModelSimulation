"""Python front end for lbg.MocSession, the stateful closed loop.

A session is always built from a pinned study scenario: Guard, initial
states and d_min come from oracle.evaluate.SCENARIOS, and the controller
starts at the Params() defaults. Only the tunable knobs can change mid-flight
(enforced in Rust, crates/lbg-moc/src/session.rs).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import lbg  # noqa: E402
from lbg_core.simulate import Params  # noqa: E402
from oracle.evaluate import PARAM_NAMES, SCENARIOS, _params_from_config  # noqa: E402


def default_config() -> dict:
    p = Params()
    return {n: getattr(p, n) for n in PARAM_NAMES}


class LiveSession:
    def __init__(self, scenario_name: str):
        if scenario_name not in SCENARIOS:
            raise ValueError(f"unknown scenario {scenario_name!r}; choices: {list(SCENARIOS)}")
        scen = SCENARIOS[scenario_name]
        self.scenario_name = scenario_name
        self.params = _params_from_config(default_config(), scen, seed=0)
        self._s = lbg.MocSession(self.params.to_json(), list(scen["B0"]),
                                 list(scen["L0"]), list(scen["G0"]))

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
