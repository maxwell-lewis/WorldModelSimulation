"""
Skill registry and runtime.

A Skill is a folder under skills/ that contains:
    SKILL.md          -- YAML frontmatter (name, description, parameters) + body
    skill.py          -- defines  run(**kwargs) -> dict

The registry walks the skills directory, parses each SKILL.md, imports the
adjacent skill.py, and exposes a `tools_schema()` method that produces the
JSON-schema list expected by OpenAI/DeepSeek-style function-calling APIs.
The agent loop calls invoke(name, args) to run a skill.

Why this design:
  - SKILL.md is human-readable and AgentSkills.io-compatible (you can lift
    the same folders into OpenClaw later without changes).
  - skill.py gives us full Python power and zero serialization overhead.
  - The frontmatter holds the *parameter schema* so we don't duplicate it
    in two places.
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import yaml


def enabled_optional_skills() -> set[str]:
    """Names of `optional: true` skills to load, from MOC_OPTIONAL_SKILLS
    (comma-separated). Optional skills are study factors (e.g. `imagine`):
    absent unless the run asks for them, so the default tool list is unchanged."""
    raw = os.environ.get("MOC_OPTIONAL_SKILLS", "")
    return {s.strip() for s in raw.split(",") if s.strip()}


# -----------------------------------------------------------------------------
# Frontmatter parsing
# -----------------------------------------------------------------------------

_FM_RE = re.compile(r"^---\n(.*?)\n---\n(.*)$", re.DOTALL)


def parse_skill_md(text: str) -> tuple[dict, str]:
    """Return (frontmatter_dict, body_markdown)."""
    m = _FM_RE.match(text)
    if not m:
        raise ValueError("SKILL.md must start with YAML frontmatter delimited by ---")
    fm = yaml.safe_load(m.group(1)) or {}
    body = m.group(2)
    return fm, body


# -----------------------------------------------------------------------------
# Skill object
# -----------------------------------------------------------------------------

@dataclass
class Skill:
    """One loaded skill: its metadata, parameter schema, instructions, and ``run`` callable."""
    name: str
    description: str
    parameters: dict          # JSON-schema for the run() arguments
    body: str                 # the markdown body of SKILL.md (instructions)
    folder: Path              # where the skill lives
    run_fn: Callable          # the imported run() callable
    metadata: dict = field(default_factory=dict)

    @property
    def is_directive(self) -> bool:
        """Directive skills are prompt-injected instructions, never callable tools."""
        return self.metadata.get("kind") == "directive"

    def invoke(self, args: dict) -> dict:
        """Run the skill, catching exceptions so a buggy skill can't crash the loop."""
        try:
            result = self.run_fn(**args)
            if not isinstance(result, dict):
                result = {"result": result}
            return {"ok": True, **result}
        except Exception as e:
            return {"ok": False, "error": f"{type(e).__name__}: {e}"}

    def tool_schema(self) -> dict:
        """OpenAI/DeepSeek-style tools[] entry."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


# -----------------------------------------------------------------------------
# Registry
# -----------------------------------------------------------------------------

class SkillRegistry:
    """Discovers skills under ``skills_dir`` and exposes them to the agent loop.

    Parses each ``SKILL.md`` frontmatter, imports the adjacent ``skill.py``, and
    produces the OpenAI/DeepSeek ``tools=[...]`` schema via :meth:`tools_schema`.
    Consumed by :mod:`agent.loop` and :mod:`agent.mixture`.
    """

    def __init__(self, skills_dir: Path | str):
        self.skills_dir = Path(skills_dir)
        self.skills: dict[str, Skill] = {}

    def load_all(self) -> None:
        """Walk skills_dir and load every subfolder containing SKILL.md."""
        if not self.skills_dir.exists():
            raise FileNotFoundError(f"Skills dir not found: {self.skills_dir}")

        for skill_md in sorted(self.skills_dir.glob("*/SKILL.md")):
            try:
                self._load_one(skill_md.parent)
            except Exception as e:
                print(f"  [registry] FAILED to load {skill_md.parent.name}: {e}")

    def _load_one(self, folder: Path) -> None:
        text = (folder / "SKILL.md").read_text(encoding="utf-8")
        fm, body = parse_skill_md(text)

        name = fm.get("name")
        description = fm.get("description")
        parameters = fm.get("parameters") or {
            "type": "object", "properties": {}, "required": []
        }
        if not name or not description:
            raise ValueError("SKILL.md frontmatter must have 'name' and 'description'")
        if (fm.get("metadata") or {}).get("optional") and name not in enabled_optional_skills():
            print(f"  [registry] skipped optional skill: {name}")
            return

        # Import the adjacent skill.py:
        skill_py = folder / "skill.py"
        if not skill_py.exists():
            raise FileNotFoundError(f"{folder.name}/skill.py is missing")

        spec = importlib.util.spec_from_file_location(
            f"skill_{name}", skill_py
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        if not hasattr(module, "run"):
            raise AttributeError(f"{folder.name}/skill.py must define run(**kwargs)")

        # A skill module may export PARAMETERS to take ownership of its JSON
        # schema in Python (e.g., to derive it from a shared source of truth).
        # When present, it wins over SKILL.md's frontmatter so the two can't
        # drift apart.
        if hasattr(module, "PARAMETERS"):
            parameters = module.PARAMETERS

        skill = Skill(
            name=name,
            description=description,
            parameters=parameters,
            body=body,
            folder=folder,
            run_fn=module.run,
            metadata=fm.get("metadata", {}),
        )
        self.skills[name] = skill
        print(f"  [registry] loaded skill: {name}")

    def tools_schema(self) -> list[dict]:
        """Return the ``tools=[...]`` list (one entry per callable skill;
        directive skills are prompt-only and excluded)."""
        return [s.tool_schema() for s in self.skills.values()
                if not s.is_directive]

    def invoke(self, name: str, args: dict) -> dict:
        """Run skill ``name`` with ``args``; returns ``{ok: False, ...}`` if unknown."""
        if name not in self.skills:
            return {"ok": False, "error": f"Unknown skill: {name}"}
        return self.skills[name].invoke(args)

    def system_prompt_fragment(self) -> str:
        """A compact description of available skills, for the system prompt.

        Callable skills are listed by name/description; directive skills
        (metadata ``kind: directive``) have their full SKILL.md body injected
        as a mandatory instruction block instead of appearing as tools.
        """
        if not self.skills:
            return ""
        lines = ["You have access to the following skills:"]
        for s in self.skills.values():
            if not s.is_directive:
                lines.append(f"  - {s.name}: {s.description}")
        for s in self.skills.values():
            if s.is_directive:
                lines.append(
                    f"\nMANDATORY DIRECTIVE ({s.name}) — always follow:\n"
                    f"{s.body.strip()}"
                )
        return "\n".join(lines)


# -----------------------------------------------------------------------------
# Quick test
# -----------------------------------------------------------------------------

if __name__ == "__main__":
    repo_root = Path(__file__).resolve().parent.parent
    reg = SkillRegistry(repo_root / "skills")
    reg.load_all()
    print()
    print("Tools schema:")
    print(json.dumps(reg.tools_schema(), indent=2))
    print()
    print("System prompt fragment:")
    print(reg.system_prompt_fragment())
