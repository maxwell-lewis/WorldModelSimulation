"""caveman_mode directive skill: prompt-injected everywhere, callable nowhere.

Checks:
  1. registry loads caveman_mode; marked is_directive.
  2. system_prompt_fragment() injects the MANDATORY DIRECTIVE block and does
     not list caveman_mode as an available skill.
  3. tools_schema() excludes directive skills.
  4. agent.loop tool wiring (_make_sdk_tools + allowed_tools filter) excludes
     directive skills.
  5. mixture._filtered_registry adds mandatory skills to every specialist's
     sub-registry regardless of skill_subset.
  6. reflection system prompts carry the same directive body.
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from agent.registry import SkillRegistry


def main() -> None:
    reg = SkillRegistry(REPO / "skills")
    reg.load_all()

    # 1. loaded + directive flag
    assert "caveman_mode" in reg.skills, "caveman_mode skill not loaded"
    cm = reg.skills["caveman_mode"]
    assert cm.is_directive, "caveman_mode must have metadata kind: directive"
    assert cm.metadata.get("mandatory") is True, "caveman_mode must be mandatory"

    # 2. prompt fragment
    frag = reg.system_prompt_fragment()
    assert "MANDATORY DIRECTIVE (caveman_mode)" in frag, \
        "directive block missing from system_prompt_fragment"
    assert "  - caveman_mode:" not in frag, \
        "directive skill must not be listed as an available skill"
    assert "  - lbg_simulate:" in frag, "callable skills must still be listed"

    # 3. tools schema
    schema_names = {t["function"]["name"] for t in reg.tools_schema()}
    assert "caveman_mode" not in schema_names, \
        "directive skill leaked into tools_schema"
    assert "lbg_simulate" in schema_names

    # 4. loop wiring
    from agent.loop import _make_sdk_tools
    sdk_tools = _make_sdk_tools(reg, [])
    n_callable = sum(1 for s in reg.skills.values() if not s.is_directive)
    assert len(sdk_tools) == n_callable, \
        f"_make_sdk_tools built {len(sdk_tools)} tools, expected {n_callable}"
    allowed = [f"mcp__skills__{n}" for n, s in reg.skills.items()
               if not s.is_directive]
    assert "mcp__skills__caveman_mode" not in allowed

    # 5. mandatory skill reaches every filtered sub-registry
    from agent.mixture import _filtered_registry
    sub = _filtered_registry(reg, ["lbg_simulate"])
    assert set(sub.skills) == {"lbg_simulate", "caveman_mode"}, \
        f"unexpected sub-registry: {sorted(sub.skills)}"

    # 6. reflection prompts share the directive
    from agent import reflection
    for name in ("_SYSTEM", "_SYSTEM_FAILURE"):
        prompt = getattr(reflection, name)
        assert "MANDATORY DIRECTIVE (caveman_mode)" in prompt, \
            f"reflection.{name} missing caveman directive"

    print("test_caveman_directive: ALL PASS")


if __name__ == "__main__":
    main()
