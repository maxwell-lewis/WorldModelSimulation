"""Optional skills load only when MOC_OPTIONAL_SKILLS names them.
Run: python tests/test_optional_skills.py"""
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agent.registry import SkillRegistry, enabled_optional_skills  # noqa: E402

SKILL_MD = """---
name: {name}
description: test skill {name}
metadata:
  optional: {optional}
---
body
"""


def _make(tmp: Path, name: str, optional: bool) -> None:
    d = tmp / name
    d.mkdir()
    (d / "SKILL.md").write_text(SKILL_MD.format(name=name, optional=str(optional).lower()))
    (d / "skill.py").write_text("def run(**kw):\n    return {'x': 1}\n")


def _load(tmp: Path) -> set[str]:
    reg = SkillRegistry(tmp)
    reg.load_all()
    return set(reg.skills)


def main() -> int:
    fails = 0

    def check(name, cond):
        nonlocal fails
        print(("PASS " if cond else "FAIL ") + name)
        fails += 0 if cond else 1

    saved = os.environ.pop("MOC_OPTIONAL_SKILLS", None)
    try:
        with tempfile.TemporaryDirectory() as t:
            tmp = Path(t)
            _make(tmp, "always", False)
            _make(tmp, "extra", True)
            check("default: optional skipped", _load(tmp) == {"always"})
            os.environ["MOC_OPTIONAL_SKILLS"] = " extra , other"
            check("parse env", enabled_optional_skills() == {"extra", "other"})
            check("enabled: optional loaded", _load(tmp) == {"always", "extra"})
            os.environ["MOC_OPTIONAL_SKILLS"] = ""
            check("empty env: skipped", _load(tmp) == {"always"})
    finally:
        os.environ.pop("MOC_OPTIONAL_SKILLS", None)
        if saved is not None:
            os.environ["MOC_OPTIONAL_SKILLS"] = saved
    print("\nALL PASS" if not fails else f"\n{fails} FAILED")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
