"""Sensitivity of the recorded results to two properties of the inherited controller code.

    LBG_MOC_ECBF_GUARD_SIGN=+1 python live/sign_check.py     -> results/live_sign_check.json
    LBG_MOC_KOZ_ROW=barrier python live/sign_check.py        -> results/live_koz_check.json
    (both set)                                               -> results/live_sign_koz_check.json

Sign: the flown filter bounds n.u_B from below by -n.a_G - k1*hdot - k0*h; the derivation gives
+n.a_G (crates/lbg-moc/src/session.rs, `ecbf_guard_sign`). Keep-out row: the flown MPC row is
n.(r_B - r_G) + gammaK*h0 + s >= 0, slack whenever the predicted separation is positive; the
variant is the first-order barrier condition hdot + gammaK*h + s >= 0
(crates/lbg-moc/src/mpc.rs, `koz_row_is_barrier`). This script flies everything again with the
variant and compares with results/live_delta_v.json, which holds the same flights as flown:
every agent flight is replayed with its recorded command timeline (same settings at the same
times, so the supervisor does not react to the changed trajectory), and the scripted pass, the
default controller and one winning hindsight leg per start are flown closed-loop.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from live.delta_v import fly_all  # noqa: E402


def main() -> None:
    variant = "_".join(name for name, on in (
        ("sign", os.environ.get("LBG_MOC_ECBF_GUARD_SIGN") in ("+1", "1")),
        ("koz", os.environ.get("LBG_MOC_KOZ_ROW") == "barrier")) if on)
    if not variant:
        sys.exit("set LBG_MOC_ECBF_GUARD_SIGN=+1 and/or LBG_MOC_KOZ_ROW=barrier")
    key = lambda r: (r["kind"], r["arm"], r["scenario"], r["ic_seed"], r["geometry"])  # noqa: E731
    flown = {key(r): r for r in json.loads((ROOT / "results" / "live_delta_v.json").read_text())}
    out = []
    for m in fly_all():
        r = flown[key(m)]
        if r["kind"] == "agent" and not r["reproduced"]:
            continue
        out.append({"kind": r["kind"], "arm": r["arm"], "scenario": r["scenario"],
                    "ic_seed": r["ic_seed"], "geometry": r["geometry"],
                    "flown": {k: r[k] for k in ("feasible", "d_BL_min", "d_BG_min")},
                    "derived": {k: m[k] for k in ("feasible", "d_BL_min", "d_BG_min")}})
    (ROOT / "results" / f"live_{variant}_check.json").write_text(json.dumps(out, indent=1))
    move = lambda q: max(abs(q["flown"][k] - q["derived"][k]) for k in ("d_BL_min", "d_BG_min"))  # noqa: E731
    moved = [q for q in out if move(q) > 1e-4]
    feas = [q for q in out if q["flown"]["feasible"]]
    print(f"{variant}: {len(out)} flights; moved by more than 0.1 mm: {len(moved)}, of which breached as flown "
          f"{sum(q['flown']['d_BG_min'] < 80 for q in moved)}; feasible as flown {len(feas)}, of which moved "
          f"{sorted(round(move(q), 4) for q in feas if move(q) > 1e-4)}")
    for kind in ("agent", "scripted", "default", "hindsight"):
        rs = [q for q in out if q["kind"] == kind]
        flips = [q for q in rs if q["flown"]["feasible"] != q["derived"]["feasible"]]
        print(f"{kind}: {len(rs)} flights, feasible {sum(q['flown']['feasible'] for q in rs)} flown / "
              f"{sum(q['derived']['feasible'] for q in rs)} variant, {len(flips)} change outcome, "
              f"largest shift d_BL_min {max(abs(q['flown']['d_BL_min'] - q['derived']['d_BL_min']) for q in rs):.3g} m, "
              f"d_BG_min {max(abs(q['flown']['d_BG_min'] - q['derived']['d_BG_min']) for q in rs):.3g} m")
        for q in flips:
            print("   ", q["arm"], q["scenario"], q["ic_seed"], q["flown"], "->", q["derived"])


if __name__ == "__main__":
    main()
