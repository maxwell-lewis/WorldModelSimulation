"""Dogfight mode for the Bandit planner.

The Guard cannot be destroyed, so a dogfight here is a fight for position:
manoeuvre until the Guard overshoots or its pursuit geometry is spoiled, then
go back to Lady. RACE flies at Lady; FIGHT flies against the Guard.

The world model makes the choice. Each mode's best plan is imagined forward
with the learned Guard, followed by a fly-home leg, and both are ranked by
`home_value`. That yardstick is the same for both modes and only pays for
reaching Lady alive, so FIGHT cannot win by hiding from the Guard.
"""
from __future__ import annotations

import numpy as np

RACE = "race"
FIGHT = "fight"


def home_value(captured, intercepted, d_bl, threat_end, threat_w=1000.0) -> float:
    """Value of an imagined future, for comparing modes. Later intercepts beat
    earlier ones, so hopeless choices still prefer the longer survival."""
    if intercepted is not None:
        return -1e5 + float(intercepted)
    if captured is not None:
        return 1e5 - 10.0 * float(captured)
    return -float(d_bl) - threat_w * float(threat_end)


class ModeArbiter:
    """Holds the current mode and the rules for changing it.

    Entering FIGHT needs a `margin` better imagined value, and staying in it
    needs `stay_margin`; once FIGHT stops winning by that much, RACE returns.
    A mode is held `dwell` seconds, and `budget`
    seconds of fighting end the option for the episode, which is the hard stop
    on the planner dogfighting until timeout.
    """

    def __init__(self, margin: float, dwell: float, budget: float, stay_margin: float = 0.0):
        self.margin, self.dwell, self.budget = margin, dwell, budget
        self.stay_margin = stay_margin
        self.mode = RACE
        self.next_decide = 0.0
        self.fight_s = 0.0
        self.engagements = 0
        self.decisions = 0

    @property
    def allowed(self) -> bool:
        return self.fight_s < self.budget

    def due(self, t: float) -> bool:
        return t >= self.next_decide

    def decide(self, t: float, v_race: float, v_fight: float) -> str:
        self.decisions += 1
        if not self.allowed:
            self.mode = RACE
        elif self.mode == RACE and v_fight > v_race + self.margin:
            self.mode = FIGHT
            self.engagements += 1
        elif self.mode == FIGHT and v_fight <= v_race + self.stay_margin:
            self.mode = RACE
        self.next_decide = t + self.dwell
        return self.mode

    def tick(self, dt: float) -> None:
        if self.mode == FIGHT:
            self.fight_s += dt
            if not self.allowed:
                self.mode = RACE

    def summary(self) -> dict:
        return {"fight_s": self.fight_s, "engagements": self.engagements,
                "decisions": self.decisions}


def fight_seeds(x_b, x_g, horizon: int, u_max: float) -> list[np.ndarray]:
    """Basic fight manoeuvres relative to the Guard line of sight. CEM refines
    them: a break each way, a jink that reverses at half time, a late break
    held for the final third, and an extension straight away from the Guard."""
    los = np.asarray(x_g[:3], dtype=float) - np.asarray(x_b[:3], dtype=float)
    n = np.linalg.norm(los)
    if n < 1e-9:
        return []
    los = los / n
    a = np.cross(los, [0.0, 0.0, 1.0])
    if np.linalg.norm(a) < 1e-6:
        a = np.cross(los, [1.0, 0.0, 0.0])
    a = a / np.linalg.norm(a)
    b = np.cross(los, a)

    def full(d):
        return np.clip(u_max * d / np.abs(d).max(), -u_max, u_max)

    half, late = horizon // 2, 2 * horizon // 3
    seeds = [np.tile(full(-los), (horizon, 1))]
    for d in (a, -a, b, -b):
        u = full(d)
        seeds.append(np.tile(u, (horizon, 1)))
        jink = np.tile(u, (horizon, 1))
        jink[half:] = -u
        seeds.append(jink)
        break_late = np.zeros((horizon, 3))
        break_late[late:] = u
        seeds.append(break_late)
    return seeds
