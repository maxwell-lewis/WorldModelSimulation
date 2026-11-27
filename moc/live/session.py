"""Python front end for lbg.MocSession, the stateful closed loop.

A session is always built from a pinned study scenario: Guard, initial
states and d_min come from oracle.evaluate.SCENARIOS, and the controller
starts at the Params() defaults. Only the tunable knobs can change mid-flight
(enforced in Rust, crates/lbg-moc/src/session.rs).

With ``ic_seed`` the Lady's and Guard's initial positions are shifted by a
seeded uniform offset (``IC_JITTER_M`` per axis), so a memorised command
timeline from one flight does not carry over to the next. The Bandit stays
at the origin; the Guard type and the bars are unchanged. ``geometry="between"``
(with a seed) starts the Guard between the Bandit and the Lady instead of behind
the Bandit.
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


_ICS = {k: SCENARIOS["pd"][k] for k in ("B0", "L0", "G0")}

# Guards only the live arm flies (not in the oracle, BO or the config-only
# study, which iterate oracle.evaluate.SCENARIOS). `sentinel` and `zem_dg` are
# laws no pilot note covers; the `switch_*` Guards change law once, mid-flight.
LIVE_SCENARIOS: dict[str, dict] = {
    "sentinel": {"guard_policy": "sentinel", "guard_policy_kwargs": {}, "d_min": 80.0, **_ICS},
    "zem_dg": {"guard_policy": "zem_dg", "guard_policy_kwargs": {}, "d_min": 80.0, **_ICS},
    "switch_def_lqdg": {
        "guard_policy": "switching",
        "guard_policy_kwargs": {
            "first": {"policy": "lqdg_defender", "kwargs": {"alpha": 0.3}},
            "second": {"policy": "lqdg", "kwargs": {}},
            "switch_range_m": 400.0,
        },
        "d_min": 80.0, **_ICS,
    },
    "switch_pd_hybrid": {
        "guard_policy": "switching",
        "guard_policy_kwargs": {
            "first": {"policy": "pd", "kwargs": {}},
            "second": {"policy": "lqdg_hybrid", "kwargs": {"alpha": 0.3}},
            "switch_t_s": 300.0,
        },
        "d_min": 80.0, **_ICS,
    },
}


def _switch(first: tuple[str, dict], second: tuple[str, dict], **trigger: float) -> dict:
    return {"guard_policy": "switching",
            "guard_policy_kwargs": {"first": {"policy": first[0], "kwargs": first[1]},
                                    "second": {"policy": second[0], "kwargs": second[1]},
                                    **trigger},
            "d_min": 80.0, **_ICS}


# Early switches: the law changes before a first fast pass can reach the Lady
# (those passes arrive at about 220-250 s), so the pilot has to notice and adapt.
LIVE_SCENARIOS.update({
    "switch_pd_lqdg_t80": _switch(("pd", {}), ("lqdg", {}), switch_t_s=80.0),
    "switch_def_lqdg_t80": _switch(("lqdg_defender", {"alpha": 0.3}), ("lqdg", {}), switch_t_s=80.0),
    "switch_lqdg_def_t100": _switch(("lqdg", {}), ("lqdg_defender", {"alpha": 0.7}), switch_t_s=100.0),
    "switch_pd_zem_t100": _switch(("pd", {}), ("zem_dg", {}), switch_t_s=100.0),
    # Known law first, then the unseen Lady-racer: it reaches the Lady at about
    # the time a first fast pass does, so a pilot who stops watching meets it there.
    "switch_def_sentinel_t80": _switch(("lqdg_defender", {"alpha": 0.3}), ("sentinel", {}), switch_t_s=80.0),
    "switch_lqdg_sentinel_t80": _switch(("lqdg", {}), ("sentinel", {}), switch_t_s=80.0),
    # Known law first, then the norm-capped interceptor, early enough to matter.
    "switch_def_zem_t80": _switch(("lqdg_defender", {"alpha": 0.3}), ("zem_dg", {}), switch_t_s=80.0),
    "switch_lqdg_zem_t80": _switch(("lqdg", {}), ("zem_dg", {}), switch_t_s=80.0),
})
ALL_SCENARIOS: dict[str, dict] = {**SCENARIOS, **LIVE_SCENARIOS}

IC_JITTER_M = 150.0          # per-axis uniform shift of Lady and Guard positions
IC_MIN_D_BG0_M = 300.0       # resample if the Guard starts closer than this
IC_D_BL0_RANGE_M = (600.0, 1100.0)
# Start geometries. "behind": the pinned layout, the Guard 440-750 m behind the
# Bandit. "between": the Guard on the Bandit-Lady line, 35-65 % of the way to
# the Lady, shifted up to IC_BETWEEN_LATERAL_M per axis.
GEOMETRIES = ("behind", "between")
IC_BETWEEN_FRACTION = (0.35, 0.65)
IC_BETWEEN_LATERAL_M = 100.0
IC_MIN_D_GL0_M = 200.0       # "between" only: the Guard must not start on the Lady


def jittered_ics(ic_seed: int, geometry: str = "behind") -> dict[str, list[float]]:
    """Seeded initial states: the pinned ICs with the Lady and Guard moved."""
    if geometry not in GEOMETRIES:
        raise ValueError(f"unknown geometry {geometry!r}; choices: {GEOMETRIES}")
    base = SCENARIOS["pd"]          # every scenario shares the same FIXED_ICS
    rng = np.random.default_rng(ic_seed)
    b0 = np.asarray(base["B0"], float)
    while True:
        l0 = np.asarray(base["L0"], float)
        g0 = np.asarray(base["G0"], float)
        l0[:3] += rng.uniform(-IC_JITTER_M, IC_JITTER_M, 3)
        g0[:3] += rng.uniform(-IC_JITTER_M, IC_JITTER_M, 3)
        if geometry == "between":   # extra draws, so "behind" seeds are unchanged
            frac = rng.uniform(*IC_BETWEEN_FRACTION)
            g0[:3] = (b0[:3] + frac * (l0[:3] - b0[:3])
                      + rng.uniform(-IC_BETWEEN_LATERAL_M, IC_BETWEEN_LATERAL_M, 3))
            if float(np.linalg.norm(g0[:3] - l0[:3])) < IC_MIN_D_GL0_M:
                continue
        d_bl = float(np.linalg.norm(l0[:3] - b0[:3]))
        d_bg = float(np.linalg.norm(g0[:3] - b0[:3]))
        if d_bg >= IC_MIN_D_BG0_M and IC_D_BL0_RANGE_M[0] <= d_bl <= IC_D_BL0_RANGE_M[1]:
            return {"B0": b0.round(1).tolist(), "L0": l0.round(1).tolist(),
                    "G0": g0.round(1).tolist()}


def default_config() -> dict:
    p = Params()
    return {n: getattr(p, n) for n in PARAM_NAMES}


class LiveSession:
    def __init__(self, scenario_name: str, ic_seed: int | None = None,
                 geometry: str = "behind"):
        if scenario_name not in ALL_SCENARIOS:
            raise ValueError(f"unknown scenario {scenario_name!r}; choices: {list(ALL_SCENARIOS)}")
        scen = ALL_SCENARIOS[scenario_name]
        self.scenario_name = scenario_name
        self.ic_seed = ic_seed
        if ic_seed is None and geometry != "behind":
            raise ValueError("geometry other than 'behind' needs an ic_seed")
        self.geometry = geometry
        self.ics = ({k: list(scen[k]) for k in ("B0", "L0", "G0")} if ic_seed is None
                    else jittered_ics(ic_seed, geometry))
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
