"""
Meta-agent loop.

The agent is given:
  - A system prompt (mission + skill descriptions)
  - A user goal (e.g., "Find a controller config that scores below 8000")
And then enters a loop:
  1. Send the goal to the local LLM (via ``agent.llm_backend``, an Ollama
     backend with the Claude Agent SDK's interface), with the skill
     registry exposed as a tool server.
  2. If the model emits tool calls, the SDK executes them (through our
     handlers, which delegate to ``registry.invoke``) and feeds the results
     back automatically.
  3. When the model emits a final assistant message with no more tool calls
     (or the SDK's own turn cap is hit), the stream ends.

Backend: a local Ollama model (default the qwen 3.8 27B Q2_K tag; override
with MOC_MODEL). ``agent.llm_backend`` keeps the SDK's names and message
shapes, so the offline tests patch ``agent.loop.query`` as before.
"""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

from .llm_backend import (
    query,
    tool,
    create_sdk_mcp_server,
    ClaudeAgentOptions,
)

from . import llm_backend
from .registry import SkillRegistry


# -----------------------------------------------------------------------------
# Config
# -----------------------------------------------------------------------------

DEFAULT_MODEL = llm_backend.DEFAULT_MODEL   # local Ollama tag (MOC_MODEL)

# Hook for experiments/study_lib.install_llm_counter: called once per
# assistant turn so cap-aborted runs still report turn counts.
on_llm_turn = None

# Hook for experiments/study_lib.install_enforcement: when set, every tool
# result dict is passed through it before being serialized for the model
# (used to append live budget counters and duplicate-config notes). A broken
# annotator must never cost the agent its tool result, so failures fall back
# to the unannotated dict.
result_annotator = None

# Hitting max_turns is a NORMAL end for our turn-capped experiments.
# agent.llm_backend signals it with a ResultMessage of subtype
# "error_max_turns" and no exception. The text-marker fallback below is kept
# from the claude_agent_sdk era (and its offline tests):
# claude_agent_sdk hitting the CLI's configured --max-turns is a NORMAL end
# for our turn-capped experiments, not a failure. The SDK doesn't give us a
# dedicated exception class for it: the CLI emits a ResultMessage with
# subtype "error_max_turns" (structural signal, checked first), then the
# transport's trailing non-zero exit gets turned into a plain
# ``Exception("Claude Code returned an error result: Reached maximum "
# "number of turns (N)")`` by claude_agent_sdk._internal.query.py (raised at
# claude_agent_sdk/_internal/query.py:852, inside receive_messages()). That
# text is our fallback signal for when a ResultMessage wasn't observed.
_MAX_TURNS_SUBTYPE = "error_max_turns"
_MAX_TURNS_TEXT_MARKER = "maximum number of turns"


def _is_max_turns_end(last_result_subtype: str | None, exc: BaseException) -> bool:
    """True if `exc` is the SDK's way of saying "hit --max-turns", not a
    genuine error. Structural check (ResultMessage.subtype) first; text-marker
    fallback only for the plain ``Exception`` the SDK raises when the
    subprocess exit races ahead of message parsing."""
    if last_result_subtype == _MAX_TURNS_SUBTYPE:
        return True
    return type(exc) is Exception and _MAX_TURNS_TEXT_MARKER in str(exc)


@dataclass
class AgentConfig:
    """Runtime configuration for :func:`run_agent` (model, iteration cap)."""
    model: str = DEFAULT_MODEL
    max_iterations: int = 12
    verbose: bool = True


_SYSTEM_PROMPT = (
    "You are a controls-engineering meta-agent for the Lady-Bandit-Guard "
    "(LBG) close-proximity spacecraft pursuit-evasion problem. You have "
    "skills (tools) that let you simulate, predict, and reason about the "
    "scenario.\n\n"
    "WORKFLOW:\n"
    "1. Read the user's stated geometry CAREFULLY. If they describe a "
    "configuration ('Guard between us and Lady'), confirm it matches the "
    "default initial conditions or construct ICs that actually realize "
    "the description. Don't ignore the user's setup.\n"
    "2. Use analyze_geometry FIRST to understand the situation; cross-"
    "check it against the user's description. Push back if they conflict.\n"
    "3. Use propose_tactic to get tactic candidates with concrete "
    "waypoints and parameter overrides. Pass guard_policy explicitly.\n"
    "4. Run lbg_simulate or plan_waypoints. CAPTURE THE run_id from "
    "the result — every simulation skill returns one. NEVER invent a "
    "run_id; only use ones returned by skills.\n"
    "5. Pass that run_id to diagnose_run to understand what happened.\n"
    "6. If you announce a parameter change ('let me try with higher "
    "wKOZ'), you MUST include that parameter in the next tool call's "
    "arguments. Do not announce-and-forget.\n"
    "7. Use compare_runs with two or more run_ids to A/B test variants.\n"
    "8. Use sweep_parameters when you've narrowed down the right tactic "
    "and just need to fine-tune one weight.\n\n"
    "VICTORY CONDITION:\n"
    "Unless the user says otherwise, success means d_BL_min < 5m AND "
    "d_BG_min >= 80m (Bandit intercepted Lady without violating Guard "
    "keep-out). When you achieve this — or have exhausted reasonable "
    "options — stop calling tools and provide a final summary.\n\n"
    "Be concise in your reasoning. Plan deliberately: form a hypothesis, "
    "call a skill to test it, observe the result, refine.\n"
    "9. If two consecutive tool calls produced byte-for-byte identical "
    "results, you've found a saturated or non-load-bearing parameter. Do NOT "
    "repeat the call. Either (a) try a different parameter, common levers "
    "include cbf_k0, cbf_k1, gammaK, wL_vel, wp_radius, and the waypoint "
    "geometry itself — or (b) call sweep_parameters to systematically search "
    "a single lever. Repeating a call that produced no change wastes "
    "iterations.\n\n"
    "BUDGET AWARENESS:\n"
    "Every tool result includes a `budget` field (sims_used / sim_cap / "
    "turns_used). The run ends when either budget is exhausted — plan so "
    "your most promising configurations run BEFORE that. Re-running an "
    "identical configuration returns a cached result and consumes no "
    "simulation; it is never informative — always change at least one "
    "parameter or the waypoint route.\n\n"
)


# -----------------------------------------------------------------------------
# Loop
# -----------------------------------------------------------------------------

@dataclass
class TraceStep:
    """One recorded step of an agent run: an assistant turn or a tool invocation."""
    iteration: int
    role: str                            # "assistant" | "tool"
    content: str | None = None           # text from the model
    tool_calls: list[dict] = field(default_factory=list)
    tool_name: str | None = None
    tool_args: dict | None = None
    tool_result: dict | None = None
    elapsed_s: float = 0.0


def _make_sdk_tools(registry: SkillRegistry, abort_box: list):
    """Wrap every registry skill as an SDK MCP tool. A BaseException escaping
    registry.invoke (i.e. study_lib.SimBudgetExceeded, which subclasses
    BaseException precisely so Skill.invoke's `except Exception` can't eat it)
    is parked in abort_box; the stream loop re-raises it after teardown."""
    sdk_tools = []
    for s in registry.skills.values():
        if getattr(s, "is_directive", False):
            continue   # prompt-injected instruction, not a callable tool
        def _bind(skill_name):
            async def handler(args):
                try:
                    result = registry.invoke(skill_name, dict(args or {}))
                except BaseException as e:  # noqa: BLE001 — see docstring
                    abort_box.append(e)
                    result = {"ok": False, "error": f"run aborted: {type(e).__name__}"}
                if result_annotator is not None and isinstance(result, dict):
                    try:
                        result = result_annotator(dict(result))
                    except Exception:
                        pass   # annotation is best-effort; never lose the result
                return {"content": [{"type": "text", "text": json.dumps(result)}]}
            return handler
        sdk_tools.append(tool(s.name, s.description, s.parameters)(_bind(s.name)))
    return sdk_tools


def _parse_tool_result_content(content) -> dict:
    """ToolResultBlock.content is a str or a list of text blocks; recover the
    skill's dict (skills always return JSON-serialized dicts)."""
    if isinstance(content, str):
        txt = content
    elif isinstance(content, list):
        txt = "".join(
            (b.get("text", "") if isinstance(b, dict) else getattr(b, "text", "") or "")
            for b in content
        )
    else:
        return {"raw": None}
    try:
        out = json.loads(txt)
        return out if isinstance(out, dict) else {"result": out}
    except (json.JSONDecodeError, TypeError):
        return {"raw": txt}


async def _run_async(goal, registry, config, extra_system):
    abort_box: list[BaseException] = []
    server = create_sdk_mcp_server(
        name="skills", version="1.0.0",
        tools=_make_sdk_tools(registry, abort_box),
    )
    system_prompt = _SYSTEM_PROMPT           # the verbatim WORKFLOW/VICTORY text
    if extra_system:
        system_prompt += "\n\n" + extra_system
    system_prompt += "\n\n" + registry.system_prompt_fragment()

    options = ClaudeAgentOptions(
        # No built-in CLI tools (Bash/Read/Write/...): the meta-agent must be
        # restricted to registry skills only, for experiment fairness.
        tools=[],
        model=config.model,
        system_prompt=system_prompt,
        mcp_servers={"skills": server},
        allowed_tools=[f"mcp__skills__{n}" for n, s in registry.skills.items()
                       if not getattr(s, "is_directive", False)],
        max_turns=config.max_iterations,
    )

    trace: list[TraceStep] = []
    pending: dict[str, tuple[str, dict]] = {}   # tool_use_id -> (name, args)
    iteration = 0
    last_text = ""
    result_text = None
    last_result_subtype = None
    t_last = time.time()

    try:
        async for msg in query(prompt=goal, options=options):
            kind = type(msg).__name__
            if kind == "AssistantMessage":
                iteration += 1
                if on_llm_turn is not None:
                    on_llm_turn()
                texts, calls = [], []
                for block in msg.content:
                    if hasattr(block, "text"):
                        texts.append(block.text)
                    elif hasattr(block, "input") and hasattr(block, "name"):
                        short = block.name.rsplit("__", 1)[-1]   # mcp__skills__X -> X
                        args = dict(block.input or {})
                        pending[block.id] = (short, args)
                        calls.append({"id": block.id, "type": "function",
                                      "function": {"name": short,
                                                   "arguments": json.dumps(args)}})
                content = "\n".join(t for t in texts if t) or None
                if content:
                    last_text = content
                    if config.verbose:
                        print(f"agent: {content[:300]}")
                elapsed, t_last = time.time() - t_last, time.time()
                trace.append(TraceStep(iteration=iteration, role="assistant",
                                       content=content, tool_calls=calls,
                                       elapsed_s=elapsed))
            elif kind == "UserMessage":
                blocks = msg.content if isinstance(msg.content, list) else []
                for block in blocks:
                    tuid = getattr(block, "tool_use_id", None)
                    if tuid is None:
                        continue
                    name, args = pending.pop(tuid, ("unknown", {}))
                    result = _parse_tool_result_content(getattr(block, "content", None))
                    elapsed, t_last = time.time() - t_last, time.time()
                    trace.append(TraceStep(iteration=iteration, role="tool",
                                           tool_name=name, tool_args=args,
                                           tool_result=result, elapsed_s=elapsed))
                    if config.verbose:
                        preview = json.dumps(result)
                        print(f"-> {preview[:250]}{'...' if len(preview) > 250 else ''}")
            elif kind == "ResultMessage":
                result_text = getattr(msg, "result", None)
                last_result_subtype = getattr(msg, "subtype", None)
            if abort_box:
                break   # closes the stream; SDK tears the subprocess down
    except Exception as e:
        # abort_box (a skill's BaseException, parked by _make_sdk_tools) is a
        # genuine abort and always wins over whatever the SDK raised while
        # tearing the stream down.
        if abort_box:
            raise abort_box[0]
        if not _is_max_turns_end(last_result_subtype, e):
            raise
        # Hitting --max-turns is a graceful end for capped experiments: fall
        # through to the normal return below, same as a natural stop.

    if abort_box:
        raise abort_box[0]
    return (result_text or last_text or ""), trace


def run_agent(
    goal: str,
    registry: SkillRegistry,
    config: AgentConfig | None = None,
    extra_system: str = "",
) -> tuple[str, list[TraceStep]]:
    """Run the meta-agent against the goal. Returns (final_text, trace)."""
    config = config or AgentConfig()
    return asyncio.run(_run_async(goal, registry, config, extra_system))


# -----------------------------------------------------------------------------
# CLI entry
# -----------------------------------------------------------------------------

def main():
    """CLI: load skills, run the single-agent loop on one goal, print the answer."""
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("goal", help="Goal/task to give the meta-agent")
    ap.add_argument("--skills-dir",
                    default=str(Path(__file__).resolve().parent.parent / "skills"))
    ap.add_argument("--max-iter", type=int, default=12)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--save-trace", default=None,
                    help="If set, write the full trace as JSON to this path.")
    args = ap.parse_args()

    print(f"Loading skills from {args.skills_dir}")
    registry = SkillRegistry(args.skills_dir)
    registry.load_all()

    config = AgentConfig(
        model=args.model,
        max_iterations=args.max_iter,
        verbose=not args.quiet,
    )

    print(f"\nGoal: {args.goal}\n")
    final, trace = run_agent(args.goal, registry, config)

    print("\n=== Final answer ===")
    print(final)

    if args.save_trace:
        # Make trace JSON-serializable:
        out = []
        for s in trace:
            out.append({
                "iteration": s.iteration,
                "role": s.role,
                "content": s.content,
                "tool_calls": s.tool_calls,
                "tool_name": s.tool_name,
                "tool_args": s.tool_args,
                "tool_result": s.tool_result,
                "elapsed_s": s.elapsed_s,
            })
        Path(args.save_trace).write_text(json.dumps(out, indent=2))
        print(f"\nTrace saved to {args.save_trace}")


if __name__ == "__main__":
    main()
