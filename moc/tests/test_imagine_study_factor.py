"""--imagine study factor: prompt, specialists, registry gating, launcher.
Run: python tests/test_imagine_study_factor.py"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agent.registry import SkillRegistry  # noqa: E402
from agent.specialists import ALL_SPECIALISTS  # noqa: E402
from experiments import launch_study, run_one_agent_cell  # noqa: E402
from experiments.study_lib import IMAGINE_PROMPT, build_prompt  # noqa: E402


def _names() -> set[str]:
    reg = SkillRegistry(ROOT / "skills")
    reg.load_all()
    return set(reg.skills)


def main() -> int:
    fails = 0

    def check(name, cond):
        nonlocal fails
        print(("PASS " if cond else "FAIL ") + name)
        fails += 0 if cond else 1

    check("prompt off unchanged", IMAGINE_PROMPT not in build_prompt("pd"))
    check("prompt on adds sentence", build_prompt("pd", imagine=True).endswith(IMAGINE_PROMPT))
    check("every specialist lists imagine",
          all("imagine" in s.skill_subset for s in ALL_SPECIALISTS.values()))

    saved = os.environ.pop("MOC_OPTIONAL_SKILLS", None)
    try:
        check("registry off: no imagine", "imagine" not in _names())
        run_one_agent_cell.apply_imagine_env(True)
        check("cell env set", "imagine" in os.environ["MOC_OPTIONAL_SKILLS"].split(","))
        check("registry on: imagine loaded", "imagine" in _names())
        run_one_agent_cell.apply_imagine_env(True)
        check("idempotent", os.environ["MOC_OPTIONAL_SKILLS"].split(",").count("imagine") == 1)
    finally:
        os.environ.pop("MOC_OPTIONAL_SKILLS", None)
        if saved is not None:
            os.environ["MOC_OPTIONAL_SKILLS"] = saved

    saved = os.environ.pop("MOC_OPTIONAL_SKILLS", None)
    try:
        os.environ["MOC_OPTIONAL_SKILLS"] = "imagine,other"
        run_one_agent_cell.apply_imagine_env(False)
        check("off strips inherited imagine, keeps others",
              os.environ.get("MOC_OPTIONAL_SKILLS") == "other")
        os.environ["MOC_OPTIONAL_SKILLS"] = "imagine"
        run_one_agent_cell.apply_imagine_env(False)
        check("off deletes empty var", "MOC_OPTIONAL_SKILLS" not in os.environ)
    finally:
        os.environ.pop("MOC_OPTIONAL_SKILLS", None)
        if saved is not None:
            os.environ["MOC_OPTIONAL_SKILLS"] = saved

    d = run_one_agent_cell.default_out_dir
    check("cell default out dir suffix",
          d(None, True).name == "agent_runs_imagine" and d(None, False).name == "agent_runs"
          and str(d("/z", True)) == "/z")

    on = launch_study.cell_cmd("pd", "tactician", 0, Path("/x"), 50, 30, None, True)
    off = launch_study.cell_cmd("pd", "tactician", 0, Path("/x"), 50, 30, None, False)
    check("launcher passes --imagine", "--imagine" in on and "--imagine" not in off)

    print("\nALL PASS" if not fails else f"\n{fails} FAILED")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
