"""Smoke test for the upgraded sweep_parameters skill.

Covers:
  - No silent Infinity / NaN results (the regression that caused the agent to
    abandon systematic sweeps).
  - log-scale + explore mode wire correctly.
  - At least one feasible run found in a wide bracketing sweep on lqdg_hybrid.
  - The saturation diagnostic flips correctly when the optimum is at the
    high end of the sweep range.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import importlib.util


def _load_skill():
    spec = importlib.util.spec_from_file_location(
        "sweep_parameters_skill", ROOT / "skills" / "sweep_parameters" / "skill.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    skill = _load_skill()

    # Log-scale explore over wL_vel on lqdg_hybrid. Default wL_vel is 5; values
    # log10-multipliers [-1, 0, 1, 2, 3] → [0.5, 5, 50, 500, 5000]. Spans 4
    # orders of magnitude, reaches the regime where the controller can settle
    # rather than overshoot.
    out = skill.run(
        parameter_name="wL_vel",
        values=[-1.0, 0.0, 1.0, 2.0, 3.0],
        scale="log",
        mode="explore",
        base_kwargs={"scenario": "lqdg_hybrid"},
        sweep_label="smoke_lqdg_hybrid",
    )

    print("=== sweep_parameters smoke test on lqdg_hybrid ===")
    for k in ("parameter_name", "values", "scale", "mode", "objective",
              "reference_value", "scores", "raw_scores", "d_BL_min",
              "d_BG_min", "feasible", "run_ids", "best_value",
              "best_score", "monotone", "saturation", "recommendation",
              "error_count", "summary"):
        print(f"  {k}: {out.get(k)}")

    # --- assertions ---
    assert out.get("ok"), f"skill returned ok=False: {out}"

    # No Inf/NaN in numeric arrays:
    for field in ("scores", "d_BL_min", "d_BG_min"):
        for v in out[field]:
            if v is None:
                continue
            assert math.isfinite(v), f"{field} contains non-finite {v}: {out[field]}"

    # At least one feasible result.
    feas = out["feasible"]
    assert any(f for f in feas if f), f"no feasible value in sweep: feasible={feas}"

    # The known-best-at-this-config regime: wL_vel >> default gives d_BL ≈ 0.5,
    # so constrained-objective score = d_BL_min < 100 (penalty mode would give
    # 100000+, so this also confirms feasibility was picked).
    best_score = out["best_score"]
    assert best_score is not None and best_score < 100.0, (
        f"best_score={best_score} expected < 100"
    )

    # Saturation: the best should be at the upper endpoint (high wL_vel).
    assert out["saturation"] is True, f"expected saturation=True, got {out['saturation']}"
    assert out["best_value"] == max(out["values"]), (
        f"best_value={out['best_value']} expected max of {out['values']}"
    )

    # Recommendation should mention the upper endpoint.
    assert "upper endpoint" in out["recommendation"], (
        f"recommendation lacks 'upper endpoint': {out['recommendation']}"
    )

    # No silent errors.
    assert out["error_count"] == 0, f"error_count={out['error_count']}: {out.get('errors')}"

    print("\nPASS — sweep_parameters smoke test")
    return 0


if __name__ == "__main__":
    sys.exit(main())
