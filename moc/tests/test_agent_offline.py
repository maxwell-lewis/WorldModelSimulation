"""Offline tests of the meta-agent loop with a scripted fake LLM.

We don't need the Claude API to verify the plumbing: we monkey-patch
``agent.loop.query`` (the claude-agent-sdk entry point) with a fake async
generator that emits a known sequence of assistant turns and executes the
requested skills for real via the registry.

Run directly (no network / no login required):
    python tests/test_agent_offline.py
"""

import json
import sys
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agent.registry import SkillRegistry
from agent.loop import run_agent, AgentConfig


# --- SDK-shaped fakes (duck-typed: loop.py matches on class NAME + attrs) ---

class TextBlock:
    def __init__(self, text): self.text = text

class ToolUseBlock:
    def __init__(self, id, name, input):
        self.id, self.name, self.input = id, name, input

class ToolResultBlock:
    def __init__(self, tool_use_id, content):
        self.tool_use_id, self.content = tool_use_id, content

class AssistantMessage:
    def __init__(self, content): self.content = content

class UserMessage:
    def __init__(self, content): self.content = content

class ResultMessage:
    def __init__(self, result, subtype="success"):
        self.result, self.subtype = result, subtype


def make_tool_call(call_id, name, args):
    # loop.py sees SDK tool names as mcp__skills__<name>
    return ToolUseBlock(call_id, f"mcp__skills__{name}", args)


def make_fake_query(scripted, registry):
    """Fake claude_agent_sdk.query: yields the scripted assistant turns and,
    for each tool call, executes the real skill and yields its result."""
    async def fake_query(*, prompt, options):
        final_text = None
        for step in scripted:
            blocks = []
            if step.get("content"):
                blocks.append(TextBlock(step["content"]))
                final_text = step["content"]
            for cid, name, args in step.get("tool_calls", []):
                blocks.append(make_tool_call(cid, name, args))
            yield AssistantMessage(blocks)
            for cid, name, args in step.get("tool_calls", []):
                result = registry.invoke(name, args)
                yield UserMessage([ToolResultBlock(cid, json.dumps(result))])
        yield ResultMessage(final_text)
    return fake_query


def _run_scripted(goal: str, scripted: list):
    registry = SkillRegistry(ROOT / "skills")
    registry.load_all()
    with patch("agent.loop.query", make_fake_query(scripted, registry)):
        cfg = AgentConfig(max_iterations=5, verbose=True)
        return run_agent(goal, registry, cfg)


# -----------------------------------------------------------------------------
# Flow 1: single skill used twice (CBF on vs. off).
# -----------------------------------------------------------------------------

def single_skill_flow():
    """Agent calls ``lbg_simulate`` with default params, then with CBF off, then concludes."""
    scripted = [
        {"content": "Let me try the default configuration first.",
         "tool_calls": [("c1", "lbg_simulate", {})]},
        {"content": "Now let me try without the CBF safety layer to compare.",
         "tool_calls": [("c2", "lbg_simulate", {"use_CBF": False})]},
        {"content": ("Done. With CBF on, score is around 16,500. With CBF off, score "
                     "changes only slightly because the soft KOZ in MPC also helps.")},
    ]
    final, trace = _run_scripted(
        "Compare the LBG controller with and without the CBF safety layer.",
        scripted,
    )
    print("\n========== single_skill_flow FINAL ==========")
    print(final)
    print(f"\n{len(trace)} trace steps")
    for i, s in enumerate(trace):
        if s.role == "tool":
            ok = "OK" if s.tool_result.get("ok") else "FAIL"
            print(f"  [{i}] tool {s.tool_name}: {ok}  "
                  f"(score={s.tool_result.get('score', 'n/a')})")
        else:
            print(f"  [{i}] assistant: {(s.content or '')[:80]}")
    return final, trace


# -----------------------------------------------------------------------------
# Flow 2: two skills composed (predict, then simulate).
# -----------------------------------------------------------------------------

def two_skill_flow():
    """Agent predicts Lady's position via ``hcw_propagate``, then runs ``lbg_simulate``."""
    scripted = [
        {"content": "First, let me see where Lady will be in 60 seconds.",
         "tool_calls": [("c1", "hcw_propagate", {
             "state": [800, 200, -50, 0, 0, 0],
             "duration": 60.0,
         })]},
        {"content": "Lady drifts noticeably. Let me run a full sim with the standard config.",
         "tool_calls": [("c2", "lbg_simulate", {})]},
        {"content": ("The free-drift propagation showed Lady moves several meters along-track "
                     "in 60s. The full simulation gave score=16585 with d_BG_min=64m, violating "
                     "the keep-out. Recommend increasing wKOZ further.")},
    ]
    final, trace = _run_scripted(
        "Predict Lady's position in 60s, then run a full LBG sim and tell me how "
        "the controller does. Be concise.",
        scripted,
    )
    print("\n========== two_skill_flow FINAL ==========")
    print(final)
    return final, trace


# -----------------------------------------------------------------------------
# Flow 3: on_llm_turn hook + tool-name unprefixing.
# -----------------------------------------------------------------------------

def hook_flow():
    """on_llm_turn fires once per assistant turn; tool names are unprefixed."""
    import agent.loop as loop_mod
    counter = {"n": 0}
    loop_mod.on_llm_turn = lambda: counter.__setitem__("n", counter["n"] + 1)
    try:
        scripted = [
            {"content": "one sim", "tool_calls": [("c1", "lbg_simulate", {})]},
            {"content": "done"},
        ]
        final, trace = _run_scripted("Run one sim.", scripted)
    finally:
        loop_mod.on_llm_turn = None
    assert counter["n"] == 2, f"expected 2 assistant turns, got {counter['n']}"
    tool_steps = [s for s in trace if s.role == "tool"]
    assert tool_steps and tool_steps[0].tool_name == "lbg_simulate", tool_steps
    assert tool_steps[0].tool_result.get("ok") is True
    print("[offline] hook_flow OK")


# -----------------------------------------------------------------------------
# Flow 4: abort_box path — a skill raising a BaseException subclass.
# -----------------------------------------------------------------------------

def abort_flow():
    """A skill raising a BaseException subclass must (a) be parked in the
    abort box by the SDK tool handler and (b) re-raise out of run_agent.

    Both checks go through the REAL ``agent.loop._make_sdk_tools`` handler
    (and, for (b), the real ``agent.llm_backend.query`` tool loop that
    ``_run_async`` drives) rather than a stand-in — this is exercising
    exception plumbing across the backend boundary, so simulating the
    handler defeats the point of the test.
    """
    import asyncio
    import agent.loop as loop_mod

    class FakeBudgetExceeded(BaseException):
        pass

    class RaisingRegistry:
        """Minimal registry double: one skill whose invoke raises."""
        def __init__(self):
            self.skills = {"boom": type("S", (), {
                "name": "boom", "description": "raises", "parameters":
                {"type": "object", "properties": {}, "required": []}})()}
        def invoke(self, name, args):
            raise FakeBudgetExceeded("cap hit")
        def system_prompt_fragment(self):
            return "skills: boom"

    registry = RaisingRegistry()

    # (a) Call the real _make_sdk_tools handler directly: it must park the
    # exception in abort_box and return an error payload, not raise.
    abort_box: list[BaseException] = []
    tools = loop_mod._make_sdk_tools(registry, abort_box)
    assert len(tools) == 1
    handler = tools[0].handler   # SdkTool.handler: async (args) -> dict

    async def _call_direct():
        return await handler({})

    direct_result = asyncio.run(_call_direct())
    assert len(abort_box) == 1 and isinstance(abort_box[0], FakeBudgetExceeded)
    payload = json.loads(direct_result["content"][0]["text"])
    assert payload == {"ok": False, "error": "run aborted: FakeBudgetExceeded"}, payload

    # (b) End-to-end through the REAL backend loop (agent.llm_backend.query,
    # which dispatches to the same _make_sdk_tools handler run_agent wires
    # up), with only the model call scripted: turn 1 asks for `boom`.
    scripted = iter([{"content": "", "tool_calls": [
        {"id": "c1", "function": {"name": "boom", "arguments": {}}}]},
        {"content": "done"}])

    try:
        with patch("agent.llm_backend.chat", lambda model, messages, tools=None: next(scripted)):
            loop_mod.run_agent("go", registry, AgentConfig(max_iterations=3, verbose=False))
        raise AssertionError("run_agent should have re-raised FakeBudgetExceeded")
    except FakeBudgetExceeded:
        pass
    print("[offline] abort_flow OK")


# -----------------------------------------------------------------------------
# Flow 5: SDK max-turns end is graceful, not an error.
#
# Diagnosed from the installed SDK (.venv/lib/python3.14/site-packages/
# claude_agent_sdk/): the CLI process yields a normal ResultMessage with
# subtype "error_max_turns" (is_error=True) on the message stream, then the
# transport's non-zero exit gets turned into a plain
# ``Exception("Claude Code returned an error result: Reached maximum "
# "number of turns (N)")`` raised at
# claude_agent_sdk/_internal/query.py:852 (``receive_messages``:
# ``raise Exception(message.get("error", "Unknown error"))``). There is no
# dedicated exception subclass for this — these fakes reproduce that exact
# shape: a ResultMessage(subtype="error_max_turns") followed by a plain
# Exception with the matching text.
# -----------------------------------------------------------------------------

def max_turns_flow():
    """run_agent must return gracefully (last assistant text + intact trace)
    when the SDK's max-turns condition fires, instead of raising."""

    def fake_query(*, prompt, options):
        async def gen():
            yield AssistantMessage([TextBlock("Let me try one thing.")])
            yield ResultMessage(None, subtype="error_max_turns")
            raise Exception(
                "Claude Code returned an error result: "
                "Reached maximum number of turns (30)"
            )
        return gen()

    with patch("agent.loop.query", fake_query):
        cfg = AgentConfig(max_iterations=30, verbose=False)
        registry = SkillRegistry(ROOT / "skills")
        registry.load_all()
        final, trace = run_agent("Do something bounded.", registry, cfg)

    assert final == "Let me try one thing.", final
    assert len(trace) == 1 and trace[0].role == "assistant", trace
    print("[offline] max_turns_flow OK (graceful end, no raise)")


def generic_sdk_error_flow():
    """A genuine SDK error (not max-turns) must still propagate out of
    run_agent — the graceful-end handling must not swallow real failures."""

    def fake_query(*, prompt, options):
        async def gen():
            yield AssistantMessage([TextBlock("Starting up.")])
            raise Exception(
                "Claude Code returned an error result: "
                "process exited unexpectedly (auth failure)"
            )
        return gen()

    registry = SkillRegistry(ROOT / "skills")
    registry.load_all()
    try:
        with patch("agent.loop.query", fake_query):
            cfg = AgentConfig(max_iterations=30, verbose=False)
            run_agent("Do something.", registry, cfg)
        raise AssertionError("run_agent should have raised the generic SDK error")
    except AssertionError:
        raise
    except Exception as e:
        assert "auth failure" in str(e), e
    print("[offline] generic_sdk_error_flow OK (genuine error still raises)")


def annotator_flow():
    """agent.loop.result_annotator, when set, must be applied to every tool
    result the model sees (i.e. inside the real _make_sdk_tools handler),
    and must be bypassed cleanly when None or when it raises."""
    import asyncio
    import agent.loop as loop_mod

    class OneSkillRegistry:
        def __init__(self):
            self.skills = {"probe": type("S", (), {
                "name": "probe", "description": "returns ok", "parameters":
                {"type": "object", "properties": {}, "required": []}})()}
        def invoke(self, name, args):
            return {"ok": True, "value": 7}
        def system_prompt_fragment(self):
            return "skills: probe"

    registry = OneSkillRegistry()

    def call_handler():
        tools = loop_mod._make_sdk_tools(registry, [])
        handler = tools[0].handler
        return json.loads(asyncio.run(handler({}))["content"][0]["text"])

    # annotator set -> injected fields visible in the payload
    loop_mod.result_annotator = lambda r: {**r, "budget": {"sims_used": 3, "sim_cap": 50}}
    try:
        payload = call_handler()
        assert payload["ok"] is True and payload["value"] == 7
        assert payload["budget"] == {"sims_used": 3, "sim_cap": 50}, payload

        # a broken annotator must not eat the tool result
        loop_mod.result_annotator = lambda r: 1 / 0
        payload = call_handler()
        assert payload == {"ok": True, "value": 7}, payload
    finally:
        loop_mod.result_annotator = None

    # annotator None -> untouched
    payload = call_handler()
    assert payload == {"ok": True, "value": 7}, payload
    print("[offline] annotator_flow OK")


def backend_flow():
    """The real Ollama backend loop (agent.llm_backend.query) with only the
    HTTP call scripted: the model asks for a real skill, gets its result fed
    back as a tool message, then answers; a model that never stops calling
    tools ends gracefully at max_turns."""
    registry = SkillRegistry(ROOT / "skills")
    registry.load_all()
    seen = []

    def chat(model, messages, tools=None):
        seen.append([dict(m) for m in messages])
        if len(seen) == 1:
            return {"content": "Propagate first.", "tool_calls": [{"id": "", "function": {
                "name": "hcw_propagate",
                "arguments": json.dumps({"state": [100, 0, 0, 0, 0, 0], "duration": 60})}}]}
        return {"content": "Done."}

    with patch("agent.llm_backend.chat", chat):
        final, trace = run_agent("propagate", registry, AgentConfig(max_iterations=4, verbose=False))
    assert final == "Done.", final
    tool_steps = [t for t in trace if t.role == "tool"]
    assert len(tool_steps) == 1 and tool_steps[0].tool_name == "hcw_propagate", trace
    tool_msg = seen[1][-1]
    assert tool_msg["role"] == "tool" and tool_msg["tool_name"] == "hcw_propagate", tool_msg
    result = json.loads(tool_msg["content"])
    assert "error" not in result and result.get("ok", True), result

    calls = [0]

    def never_stops(model, messages, tools=None):
        calls[0] += 1
        return {"content": "", "tool_calls": [{"function": {"name": "hcw_propagate",
                "arguments": {"state": [100, 0, 0, 0, 0, 0], "duration": 10}}}]}

    with patch("agent.llm_backend.chat", never_stops):
        final, trace = run_agent("loop", registry, AgentConfig(max_iterations=3, verbose=False))
    assert calls[0] == 3, calls
    print("[offline] backend_flow OK")


def main():
    backend_flow()
    single_skill_flow()
    two_skill_flow()
    hook_flow()
    abort_flow()
    max_turns_flow()
    generic_sdk_error_flow()
    annotator_flow()
    print("\n[offline] all flows completed without error.")


if __name__ == "__main__":
    main()
