"""Client-side context fitting in agent/llm_backend.py.

Ollama silently drops the OLDEST messages when a prompt exceeds num_ctx. That
removed the user prompt in the 2026-11-23 pilot, and the qwen template then
failed every request with "no user query found in messages" (HTTP 500). The
backend now trims before each call: old tool results become short stubs, then
whole old turns are dropped, and the system + user prompt are never touched.

Run: .venv/bin/python tests/test_llm_context_fit.py
"""
import json
import os
import sys
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import asyncio

from agent import llm_backend as lb


def _conv(n_turns: int, tool_chars: int, text_chars: int = 20) -> list[dict]:
    msgs = [{"role": "system", "content": "SYS " * 50},
            {"role": "user", "content": "USER PROMPT: tune the controller"}]
    for i in range(n_turns):
        msgs.append({"role": "assistant", "content": f"turn {i} " + "t" * text_chars,
                     "tool_calls": [{"function": {"name": "run_simulation", "arguments": {"i": i}}}]})
        msgs.append({"role": "tool", "tool_name": "run_simulation",
                     "content": json.dumps({"i": i, "blob": "x" * tool_chars})})
    return msgs


async def _collect(agen):
    return [m async for m in agen]


def main() -> int:
    fails = 0

    def check(name, cond):
        nonlocal fails
        print(("PASS " if cond else "FAIL ") + name)
        fails += 0 if cond else 1

    num_ctx = 32768
    budget = lb.context_budget(num_ctx)
    check("budget leaves room for the reply", 0 < budget < num_ctx)

    # 1. Under budget: untouched.
    small = _conv(3, 500)
    before = json.dumps(small)
    check("under budget: no trims", lb.fit_context(small, None, num_ctx) == 0)
    check("under budget: unchanged", json.dumps(small) == before)

    # 2. Over budget, stubbing old tool results is enough.
    big = _conv(30, 6000)
    head = json.dumps(big[:2])
    last_tools = json.dumps([m for m in big if m["role"] == "tool"][-lb.KEEP_RECENT_TOOL:])
    n = lb.fit_context(big, None, num_ctx)
    check("over budget: trimmed", n > 0)
    check("fits under low-water mark",
          lb.estimate_tokens(big, None) <= lb.LOW_WATER * budget)
    check("system + user prompt kept verbatim", json.dumps(big[:2]) == head)
    check("recent tool results kept verbatim",
          json.dumps([m for m in big if m["role"] == "tool"][-lb.KEEP_RECENT_TOOL:]) == last_tools)
    old_tools = [m for m in big if m["role"] == "tool"][:-lb.KEEP_RECENT_TOOL]
    stubbed = [m["content"].startswith(lb.STUB_MARK) for m in old_tools]
    k = sum(stubbed)
    check("oldest tool results stubbed first (a prefix)", k > 0 and stubbed == [True] * k + [False] * (len(stubbed) - k))
    check("stubs keep tool_name", all(m.get("tool_name") == "run_simulation" for m in old_tools))
    check("no turns dropped when stubs suffice", len(big) == 2 + 60)

    # Hysteresis: a small new turn after a trim needs no further trim.
    big.append({"role": "assistant", "content": "next"})
    check("hysteresis: no immediate re-trim", lb.fit_context(big, None, num_ctx) == 0)

    # Stubbing is idempotent (a stub never grows).
    stub = old_tools[0]["content"]
    check("stub idempotent", lb._stub(stub) == stub)

    # 3. Stubs not enough (long assistant texts): drop whole old turns.
    wordy = _conv(30, 200, text_chars=6000)
    n = lb.fit_context(wordy, None, num_ctx)
    check("wordy: fits", lb.estimate_tokens(wordy, None) <= budget)
    check("wordy: system + user kept", wordy[0]["role"] == "system"
          and wordy[1]["content"].startswith("USER PROMPT"))
    check("wordy: no orphan tool result after the prompt", wordy[2]["role"] != "tool")
    check("wordy: latest turn kept", wordy[-1]["content"].startswith(json.dumps({"i": 29})[:-1]))
    check("wordy: something dropped", len(wordy) < 2 + 60)

    # Tool specs count toward the budget.
    specs = [{"type": "function", "function": {"name": "s", "description": "d" * 30000,
                                               "parameters": {}}}]
    check("tool specs counted",
          lb.estimate_tokens(small, specs) > lb.estimate_tokens(small, None) + 0.9 * 30000 / lb.CHARS_PER_TOKEN)

    # 4. Through the real query() loop: every request keeps the user prompt and fits.
    seen = []

    async def huge_tool(args):
        return {"content": [{"type": "text", "text": "y" * 20000}]}

    server = lb.create_sdk_mcp_server("skills", tools=[lb.SdkTool("big", "returns a lot", {}, huge_tool)])
    opts = lb.ClaudeAgentOptions(system_prompt="sys", mcp_servers={"skills": server}, max_turns=12)

    def chat(model, messages, tools=None):
        seen.append((messages[1]["content"], lb.estimate_tokens(messages, tools)))
        return {"content": "", "tool_calls": [{"function": {"name": "big", "arguments": {}}}]}

    async def drive():
        return [m async for m in lb.query(prompt="the user prompt", options=opts)]

    saved = os.environ.get("MOC_NUM_CTX")
    os.environ["MOC_NUM_CTX"] = "16384"
    try:
        with patch("agent.llm_backend.chat", chat):
            asyncio.run(drive())
    finally:
        if saved is None:
            os.environ.pop("MOC_NUM_CTX", None)
        else:
            os.environ["MOC_NUM_CTX"] = saved
    b16 = lb.context_budget(16384)
    check("query: 12 requests made", len(seen) == 12)
    check("query: user prompt present in every request",
          all(p == "the user prompt" for p, _ in seen))
    check("query: every request within budget", all(t <= b16 for _, t in seen))

    # Digits are one token each for qwen: a float-heavy result must count more.
    check("digits weigh more than letters",
          lb._text_tokens("1234567890" * 30) > lb._text_tokens("abcdefghij" * 30))

    # 5. Safety net: an HTTP 500 triggers one harder trim and a single retry.
    import urllib.error
    calls = []

    def flaky(model, messages, tools=None):
        calls.append(lb.estimate_tokens(messages, tools))
        if len(calls) == 1:
            raise urllib.error.HTTPError("u", 500, "Internal Server Error", {}, None)
        return {"content": "done"}

    opts2 = lb.ClaudeAgentOptions(system_prompt="sys", max_turns=2)
    msgs = _conv(30, 3000)  # history worth trimming

    async def drive2():
        return [m async for m in lb._run(msgs, opts2)]

    with patch("agent.llm_backend.chat", flaky):
        out = asyncio.run(drive2())
    check("retry: second call made", len(calls) == 2)
    check("retry: second request smaller", calls[1] < calls[0])
    check("retry: finished normally", type(out[-1]).__name__ == "ResultMessage"
          and out[-1].result == "done")

    n500 = [0]

    def always_500(model, messages, tools=None):
        n500[0] += 1
        raise urllib.error.HTTPError("u", 500, "Internal Server Error", {}, None)

    tiny = _conv(0, 0)
    raised = False
    with patch("agent.llm_backend.chat", always_500):
        try:
            asyncio.run(_collect(lb._run(tiny, opts2)))
        except urllib.error.HTTPError:
            raised = True
    check("retry: persistent 500 propagates after exactly one retry", raised and n500[0] == 2)

    # A malformed tool call early in a run (nothing to trim) is still retried:
    # the model's output varies between attempts.
    early = []

    def flaky_early(model, messages, tools=None):
        early.append(1)
        if len(early) == 1:
            raise urllib.error.HTTPError("u", 500, "Internal Server Error", {}, None)
        return {"content": "ok"}

    with patch("agent.llm_backend.chat", flaky_early):
        out = asyncio.run(_collect(lb._run(_conv(0, 0), opts2)))
    check("retry: early 500 with nothing to trim is retried", len(early) == 2
          and out[-1].result == "ok")

    def not_found(model, messages, tools=None):
        raise urllib.error.HTTPError("u", 404, "Not Found", {}, None)

    raised = False
    with patch("agent.llm_backend.chat", not_found):
        try:
            asyncio.run(_collect(lb._run(_conv(0, 0), opts2)))
        except urllib.error.HTTPError:
            raised = True
    check("retry: non-500 errors are not retried", raised)

    print("\nALL PASS" if not fails else f"\n{fails} FAILED")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
