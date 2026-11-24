"""
Post-hoc utility: re-derive corrected self-efficiency stats and rebuild
summary.json from already-saved per-scenario oracle JSONs.

Why this exists
---------------
The running oracle process loads its code once at startup and cannot pick up
fixes mid-run.  If a stat formula is corrected after the oracle has been
running for hours, its in-flight files keep the old (buggy) field.  The
*trace* in each per-scenario file is the source of truth; this script
recomputes the dependent stats from that trace without touching the simulator.

What it does
------------
For every oracle_results/<scenario>.json (excluding summary.json):
  - reads the saved trace
  - recomputes the corrected `self_efficiency_warm_started` stat via
    run_oracle._compute_self_efficiency
  - removes the legacy `evals_to_within_5pct_of_best` field if present
  - writes the file back atomically (write tmp + rename)

Then rebuilds oracle_results/summary.json from those files so it reflects
the corrected fields and includes the warm-start warning.

Usage
-----
  python -m oracle.recompute_stats              # process oracle_results/
  python -m oracle.recompute_stats --dir DIR    # alternate directory
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path
from typing import Any

from oracle.run_oracle import _compute_self_efficiency


def atomic_write_json(path: Path, payload: Any) -> None:
    """Write JSON via temp file + rename so partial writes can't corrupt files."""
    tmp_fd, tmp_path = tempfile.mkstemp(
        prefix=path.name + ".", suffix=".tmp", dir=str(path.parent)
    )
    try:
        with os.fdopen(tmp_fd, "w") as f:
            json.dump(payload, f, indent=2, default=str)
        os.replace(tmp_path, path)
    except Exception:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise


def recompute_one(path: Path) -> dict[str, Any]:
    """Read, recompute, write back. Returns the patched record (for summary)."""
    rec = json.loads(path.read_text())
    trace = rec.get("trace") or []
    se = _compute_self_efficiency(trace, tol_pct=0.05)
    rec["self_efficiency_warm_started"] = se
    rec.pop("evals_to_within_5pct_of_best", None)
    atomic_write_json(path, rec)
    return rec


def rebuild_summary(records: list[dict[str, Any]],
                    out_path: Path,
                    objective: str | None,
                    budget: int | None,
                    restarts: int | None) -> None:
    """Re-derive ``summary.json`` from per-scenario records (corrected stats)."""
    summary = {
        "_warning": (
            "Oracle self-efficiency stats are WARM-STARTED: the first CMA "
            "restart's x0 is the default-config midpoint. Do NOT use them as "
            "an uninformed-search baseline against the agent. The oracle is "
            "the TARGET-SETTER for the efficiency comparison; BO "
            "(bo_results/) provides the uninformed-baseline numbers."
        ),
        "objective": objective,
        "budget": budget,
        "restarts": restarts,
        "scenarios": {
            r["scenario"]: {
                "best_raw_score":  r["best"]["raw_score"],
                "best_score":      r["best"]["score"],
                "best_d_BL_min":   r["best"]["d_BL_min"],
                "best_d_BG_min":   r["best"]["d_BG_min"],
                "best_feasible":   r["best"]["feasible"],
                "best_config":     r["best"]["config"],
                "n_evals":         r["n_evals"],
                "self_efficiency_warm_started": r.get(
                    "self_efficiency_warm_started"
                ),
                "best_capture_d_BG_min": (r.get("self_efficiency_warm_started")
                                          or {}).get("best_capture_d_BG_min"),
                "elapsed_s":       r.get("elapsed_s"),
            }
            for r in records
        },
    }
    atomic_write_json(out_path, summary)


def main():
    """CLI: rebuild ``oracle_results/summary.json`` from saved per-scenario JSONs."""
    ap = argparse.ArgumentParser(
        description="Recompute corrected oracle self-efficiency stats from saved traces."
    )
    ap.add_argument("--dir", default=str(Path(__file__).resolve().parent.parent
                                         / "oracle_results"),
                    help="Directory holding the per-scenario JSONs and summary.json.")
    args = ap.parse_args()

    out_dir = Path(args.dir)
    if not out_dir.exists():
        raise SystemExit(f"Directory not found: {out_dir}")

    files = sorted(p for p in out_dir.glob("*.json") if p.name != "summary.json")
    if not files:
        print(f"[recompute] no per-scenario files in {out_dir}")
        return

    print(f"[recompute] processing {len(files)} file(s) in {out_dir}")
    records: list[dict[str, Any]] = []
    # Collect a few fields from the first valid record to seed the rebuilt summary.
    objective: str | None = None
    budget: int | None = None
    restarts: int | None = None
    for p in files:
        try:
            rec = recompute_one(p)
        except Exception as e:
            print(f"  [recompute] SKIP {p.name}: {e}")
            continue
        se = rec.get("self_efficiency_warm_started", {}) or {}
        print(f"  [recompute] {p.name}: 1stCap={se.get('sims_to_first_capture')}  "
              f"nCap={se.get('n_captures')}  "
              f"capBG={se.get('best_capture_d_BG_min')}  "
              f"5%BG={se.get('sims_to_within_pct_of_best_capture_d_BG')}")
        records.append(rec)
        if objective is None:
            objective = rec.get("objective")
            budget = rec.get("budget")
            restarts = rec.get("n_restarts_used")

    summary_path = out_dir / "summary.json"
    rebuild_summary(records, summary_path, objective, budget, restarts)
    print(f"[recompute] wrote corrected summary -> {summary_path}")


if __name__ == "__main__":
    main()
