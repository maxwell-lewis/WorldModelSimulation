"""
Router agent: classifies a goal and picks one specialist to handle it.
Single LLM call, no tool use.
"""
from __future__ import annotations
import asyncio

from .llm_backend import DEFAULT_MODEL, query, ClaudeAgentOptions

from .specialists import ALL_SPECIALISTS

on_llm_turn = None   # counter hook, same contract as agent.loop.on_llm_turn


ROUTER_PROMPT = """You are a ROUTER. You receive a user's goal for a spacecraft pursuit-evasion problem and decide which specialist agent should handle it.

The available specialists are:
{descriptions}

Read the user's goal carefully. You must output EXACTLY ONE word from this list: [{names}]. Do not include code blocks, do not explain your reasoning, and do not use punctuation. Respond terse. One word.
"""


def route(goal: str, model: str = DEFAULT_MODEL) -> str:
    """Classify ``goal`` and return one specialist name (single LLM call,
    no tools); falls back to ``"tactician"``."""
    descriptions = "\n\n".join(
        f"- {s.name}: {s.description}" for s in ALL_SPECIALISTS.values()
    )
    names = ", ".join(ALL_SPECIALISTS.keys())
    prompt = ROUTER_PROMPT.format(descriptions=descriptions, names=names)

    async def _ask() -> str:
        options = ClaudeAgentOptions(
            model=model, system_prompt=prompt, max_turns=1, allowed_tools=[],
            tools=[],
        )
        texts = []
        async for msg in query(prompt=goal, options=options):
            kind = type(msg).__name__
            if kind == "AssistantMessage":
                if on_llm_turn is not None:
                    on_llm_turn()
                texts += [b.text for b in msg.content if hasattr(b, "text")]
            elif kind == "ResultMessage":
                r = getattr(msg, "result", None)
                if r:
                    texts.append(r)
        return " ".join(texts)

    raw = asyncio.run(_ask()).strip().lower()
    for name in ALL_SPECIALISTS:
        if name in raw:
            return name
    return "tactician"
