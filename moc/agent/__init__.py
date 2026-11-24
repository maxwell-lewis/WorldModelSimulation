"""Agent package: the meta-agent loop, skill registry, and Mixture-of-Claudes orchestrator.

This package contains the *test-time computation* half of the project — the
LLM-driven reasoning over skills. It consumes:
  - ``skills/``  (loaded at runtime by :class:`~agent.registry.SkillRegistry`)
  - ``lbg_core`` (indirectly, via the skills the agent invokes)
  - ``lbg_core.playbook_memory`` (the persistent winning-config store)

Modules
-------
- :mod:`agent.loop`        -- the single-agent meta-loop (``run_agent``, ``AgentConfig``)
- :mod:`agent.registry`    -- skill discovery + invocation (``SkillRegistry``)
- :mod:`agent.router`      -- single-call specialist router (``route``)
- :mod:`agent.specialists` -- tactician / tuner / geometer profiles
- :mod:`agent.mixture`     -- Mixture-of-Claudes orchestrator (``run_mixture``)

Consumed by the ``experiments/`` entry-point scripts and ``tests/``.
"""

from __future__ import annotations

from .loop import run_agent, AgentConfig, TraceStep
from .registry import SkillRegistry
from .router import route
from .specialists import ALL_SPECIALISTS, SpecialistProfile
from .mixture import run_mixture

__all__ = [
    "run_agent",
    "AgentConfig",
    "TraceStep",
    "SkillRegistry",
    "route",
    "ALL_SPECIALISTS",
    "SpecialistProfile",
    "run_mixture",
]
