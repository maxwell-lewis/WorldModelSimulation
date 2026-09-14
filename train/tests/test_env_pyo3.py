"""Plan A: `guard_u_max` and `max_separation` round-trip through the PyO3 `Env`.

Constructor kwargs that only ever get set at construction time (never touched
again after `Env::new`) are easy to wire up wrong in the bindings — nothing
downstream fails loudly if the value silently never reaches the Rust
`EnvConfig`. This pins that a capped run's max |u_g| stays under the cap and
an uncapped run's exceeds it, on the same seed, so the two configs are
provably not aliasing to the same clip.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import lbg

SEED = 11
_COMMON = dict(
    guard_policy="pd",
    t_max=60.0,
    bandit_range_min=8000.0,
    bandit_range_max=8000.0,
    # Above the default 2000.0 max_separation: an 8 km spawn is rejected by
    # the default bound, so this also pins that max_separation round-trips.
    max_separation=10_500.0,
)


def _max_abs_ug(guard_u_max):
    env = lbg.Env(guard_u_max=guard_u_max, **_COMMON)
    env.reset(seed=SEED)
    max_ug = 0.0
    for _ in range(300):
        r = env.step([0.0, 0.0, 0.0])
        max_ug = max(max_ug, max(abs(v) for v in r["u_g"]))
        if r["done"]:
            break
    return max_ug


def test_guard_u_max_and_max_separation_round_trip():
    max_capped = _max_abs_ug(0.05)
    max_uncapped = _max_abs_ug(0.0)  # 0.0 = uncapped, per the lady_evasion_* convention

    assert max_capped <= 0.05 + 1e-9, f"capped run exceeded its limit: {max_capped}"
    assert max_uncapped > 0.05, (
        f"test is vacuous unless the uncapped guard exceeds 0.05: {max_uncapped}"
    )
