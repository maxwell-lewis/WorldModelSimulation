import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.transfer_bo import best_dbl_at_budget


def row(d_bl, d_bg):
    return {"d_BL_min": d_bl, "d_BG_min": d_bg}


def main():
    trace = [row(50.0, 100.0), row(3.0, 70.0), row(8.0, 90.0), row(1.0, 85.0)]
    # budget 3: rows 0..2; row1 violates keep-out -> best safe d_BL = 8.0
    assert best_dbl_at_budget(trace, 3) == 8.0
    # budget 4: row3 safe with 1.0
    assert best_dbl_at_budget(trace, 4) == 1.0
    # no safe eval within budget 0 / unsafe-only trace -> None
    assert best_dbl_at_budget(trace, 0) is None
    assert best_dbl_at_budget([row(2.0, 10.0)], 5) is None
    # boundary: d_BG exactly 80 counts as safe (>= threshold)
    assert best_dbl_at_budget([row(4.0, 80.0)], 5) == 4.0
    print("PASS — matched-budget metric")


if __name__ == "__main__":
    main()
