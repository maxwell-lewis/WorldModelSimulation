# Agent Notability Pilots Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Port the LBG meta-agent from DeepSeek to the Claude Agent SDK (subscription auth), fix the transfer-experiment metric to a matched-budget comparison, and run two pilots (agent→BO hybrid; waypoint action space) on the held-out interposed scenarios.

**Architecture:** `agent/loop.py` keeps its public signature `run_agent(goal, registry, config, extra_system) -> (final_text, list[TraceStep])` but internally drives `claude_agent_sdk.query()` with the 11 skills exposed as an in-process MCP server; everything downstream (`mixture.py`, `study_lib.py`, `transfer_lib.py`) consumes the same TraceStep schema. Sim-cap enforcement stays in `experiments/study_lib.py`'s patched `simulate` (unchanged); a budget abort raised inside a tool handler is captured in an abort box and re-raised after the SDK stream closes. Pilots are new scripts under `experiments/` that write run JSONs schema-compatible with `results/transfer/runs/`.

**Tech Stack:** Python 3.14 (`.venv/bin/python`), `claude-agent-sdk` (wraps the installed Claude Code CLI, subscription login), scikit-optimize (BO), existing `lbg_core` simulator.

## Global Constraints

- **Reproducibility contract:** `oracle/evaluate.py`, `oracle/run_oracle.py`, `bo/run_bo.py`, `skills/lbg_simulate/`, `lbg_core/simulate.py`, `lbg_core/dynamics.py` must not change behavior. After any task touching `experiments/`, run `.venv/bin/python tests/test_oracle_agent_roundtrip.py` — must PASS with `|ΔdBL|=|ΔdBG|=0.00e+00` on every scenario.
- **Interpreter:** always `.venv/bin/python` (repo venv). Tests are plain scripts, not pytest.
- **Models:** default `"haiku"` everywhere; `"sonnet"` only via explicit config/CLI flag. Record the model string in every run artifact.
- **Auth:** Claude Code CLI login (subscription). No API keys in code or env. `agent/reflection.py` stays on DeepSeek (legacy, only used by the already-frozen playbook builder) — do not port it.
- **Fairness:** the scenario-pinning + sim-counting enforcement in `experiments/study_lib.py` (`install_enforcement`, `Recorder`) is the accounting source of truth; never bypass it in agent conditions.
- Live-LLM smoke steps consume subscription quota — keep them to ≤3 turns each.

---

### Task 1: Install claude-agent-sdk and verify its API surface

**Files:**
- Modify: `requirements.txt`
- Create: `/tmp/claude-1000/-home-maxwell-Downloads-MetaAgentTest/baeb74fe-3377-4761-ae03-ee932c140d5d/scratchpad/sdk_probe.py` (scratch, not committed)

**Interfaces:**
- Produces: installed `claude_agent_sdk` package exposing `query`, `tool`, `create_sdk_mcp_server`, `ClaudeAgentOptions`; verified kwarg names used by Tasks 2–3 (`model`, `system_prompt`, `mcp_servers`, `allowed_tools`, `max_turns`); verified message class names `AssistantMessage`, `UserMessage`, `ResultMessage` and block attrs (`.text`; `.id`/`.name`/`.input`; `.tool_use_id`/`.content`).

- [ ] **Step 1: Install the SDK**

Run: `.venv/bin/pip install claude-agent-sdk`
Expected: installs cleanly (requires the `claude` CLI on PATH — already present, we're in Claude Code).

- [ ] **Step 2: Probe the import surface**

```python
# scratchpad/sdk_probe.py
import inspect
import claude_agent_sdk as sdk

print("version:", getattr(sdk, "__version__", "?"))
for name in ["query", "tool", "create_sdk_mcp_server", "ClaudeAgentOptions",
             "AssistantMessage", "UserMessage", "ResultMessage",
             "TextBlock", "ToolUseBlock", "ToolResultBlock"]:
    print(f"{name}: {'OK' if hasattr(sdk, name) else 'MISSING'}")
print(inspect.signature(sdk.tool))
print([f.name for f in __import__('dataclasses').fields(sdk.ClaudeAgentOptions)])
```

Run: `.venv/bin/python <scratchpad>/sdk_probe.py`
Expected: all names OK; `ClaudeAgentOptions` fields include `model`, `system_prompt`, `mcp_servers`, `allowed_tools`, `max_turns`. **If any name differs, note the actual name and use it consistently in Tasks 2–3 — do not guess.**

- [ ] **Step 3: Live 1-turn smoke (subscription auth)**

```python
# append to sdk_probe.py or run inline
import anyio
from claude_agent_sdk import query, ClaudeAgentOptions

async def main():
    opts = ClaudeAgentOptions(model="haiku", max_turns=1, allowed_tools=[])
    async for msg in query(prompt="Reply with exactly: OK", options=opts):
        print(type(msg).__name__, getattr(msg, "result", None) or getattr(msg, "content", None))

anyio.run(main)
```

Expected: an `AssistantMessage`/`ResultMessage` containing "OK". If auth fails, stop and report — user must be logged into Claude Code.

- [ ] **Step 4: Record dependency**

Add to `requirements.txt` under a new section:

```
# --- Agent LLM backend (Claude Agent SDK; auth = local Claude Code login) ---
claude-agent-sdk>=0.1
```

Keep the existing `openai` line (still used by `agent/reflection.py`, legacy playbook builder); update its comment to say so.

- [ ] **Step 5: Commit**

```bash
git add requirements.txt
git commit -m "deps: add claude-agent-sdk for agent backend port"
```

---

### Task 2: Port `agent/loop.py` to the Agent SDK (offline test first)

**Files:**
- Modify: `tests/test_agent_offline.py` (full rewrite of the fake-LLM layer; keep both flows)
- Modify: `agent/loop.py` (full rewrite of internals)

**Interfaces:**
- Consumes: `SkillRegistry` (unchanged): `.skills: dict[str, Skill]` where `Skill` has `.name`, `.description`, `.parameters` (JSON schema), and `registry.invoke(name, args) -> dict`; `registry.system_prompt_fragment() -> str`.
- Produces (unchanged public API, relied on by `mixture.py`, `study_lib.py`, `transfer_lib.py`, tests):
  - `run_agent(goal: str, registry: SkillRegistry, config: AgentConfig | None = None, extra_system: str = "") -> tuple[str, list[TraceStep]]`
  - `AgentConfig(model: str = "haiku", max_iterations: int = 12, verbose: bool = True)` — **`base_url`, `api_key_env`, `temperature` removed**
  - `TraceStep` dataclass unchanged (fields: `iteration, role, content, tool_calls, tool_name, tool_args, tool_result, elapsed_s`)
  - New module global `on_llm_turn: Callable[[], None] | None = None` — called once per assistant turn (Task 4's counter hooks this)
  - `run_agent` re-raises any `BaseException` a skill raised (so `SimBudgetExceeded` still propagates to the harness)

- [ ] **Step 1: Rewrite the offline test's fake layer**

Replace the OpenAI-mock helpers in `tests/test_agent_offline.py` with SDK-shaped fakes. The two scripted flows (`single_skill_flow`, `two_skill_flow`) keep their scripts and assertions; only the plumbing changes. The fake executes real skills via `registry.invoke`, preserving the test's value.

```python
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
    def __init__(self, result): self.result = result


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
```

Rewrite the two flows to the dict script shape, e.g. `single_skill_flow`'s script becomes:

```python
    scripted = [
        {"content": "Let me try the default configuration first.",
         "tool_calls": [("c1", "lbg_simulate", {})]},
        {"content": "Now let me try without the CBF safety layer to compare.",
         "tool_calls": [("c2", "lbg_simulate", {"use_CBF": False})]},
        {"content": ("Done. With CBF on, score is around 16,500. With CBF off, score "
                     "changes only slightly because the soft KOZ in MPC also helps.")},
    ]
```

(`two_skill_flow` analogous: `hcw_propagate` with the same state/duration args, then `lbg_simulate`, then the concluding text.) Keep the existing print/assert structure — it checks `s.role == "tool"`, `s.tool_result.get("ok")`, `s.tool_name`.

Add a third flow asserting turn-hook + tool-name mapping:

```python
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
```

Call it from `main()`.

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python tests/test_agent_offline.py`
Expected: FAIL — `agent.loop` has no attribute `query` (still imports `OpenAI`).

- [ ] **Step 3: Rewrite `agent/loop.py`**

Keep the module docstring spirit, the system prompt text **verbatim**, `TraceStep`, and `main()` CLI (change `--model` default to `"haiku"`, drop nothing else). Replace config + loop:

```python
from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

from claude_agent_sdk import (
    query,
    tool,
    create_sdk_mcp_server,
    ClaudeAgentOptions,
)

from .registry import SkillRegistry

DEFAULT_MODEL = "haiku"   # subscription alias; "sonnet" for the bigger model

# Hook for experiments/study_lib.install_llm_counter: called once per
# assistant turn so cap-aborted runs still report turn counts.
on_llm_turn = None


@dataclass
class AgentConfig:
    """Runtime configuration for :func:`run_agent` (model, iteration cap)."""
    model: str = DEFAULT_MODEL
    max_iterations: int = 12
    verbose: bool = True
```

(`TraceStep` unchanged.) Tool bridge — skills raise through, budget aborts escape via the box:

```python
def _make_sdk_tools(registry: SkillRegistry, abort_box: list):
    """Wrap every registry skill as an SDK MCP tool. A BaseException escaping
    registry.invoke (i.e. study_lib.SimBudgetExceeded, which subclasses
    BaseException precisely so Skill.invoke's `except Exception` can't eat it)
    is parked in abort_box; the stream loop re-raises it after teardown."""
    sdk_tools = []
    for s in registry.skills.values():
        def _bind(skill_name):
            async def handler(args):
                try:
                    result = registry.invoke(skill_name, dict(args or {}))
                except BaseException as e:  # noqa: BLE001 — see docstring
                    abort_box.append(e)
                    result = {"ok": False, "error": f"run aborted: {type(e).__name__}"}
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
```

The stream loop (replaces the OpenAI for-loop; system prompt assembly order identical to the old code: base + `extra_system` + registry fragment):

```python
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
        model=config.model,
        system_prompt=system_prompt,
        mcp_servers={"skills": server},
        allowed_tools=[f"mcp__skills__{n}" for n in registry.skills],
        max_turns=config.max_iterations,
    )

    trace: list[TraceStep] = []
    pending: dict[str, tuple[str, dict]] = {}   # tool_use_id -> (name, args)
    iteration = 0
    last_text = ""
    result_text = None
    t_last = time.time()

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
        if abort_box:
            break   # closes the stream; SDK tears the subprocess down

    if abort_box:
        raise abort_box[0]
    return (result_text or last_text or ""), trace


def run_agent(goal, registry, config=None, extra_system=""):
    """Run the meta-agent against the goal. Returns (final_text, trace)."""
    config = config or AgentConfig()
    return asyncio.run(_run_async(goal, registry, config, extra_system))
```

Move the old system-prompt string literal into module constant `_SYSTEM_PROMPT` (byte-identical text). Delete the OpenAI import, `DEEPSEEK_BASE_URL`, the api-key check, and the forced-final-summary block (SDK `max_turns` ends the run; `result_text` covers the summary case).

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/bin/python tests/test_agent_offline.py`
Expected: both flows print final answers, `hook_flow OK`, exit 0. If block-attribute names from Task 1's probe differed, reconcile loop + fakes to the real names.

- [ ] **Step 5: Commit**

```bash
git add agent/loop.py tests/test_agent_offline.py
git commit -m "feat: port agent loop from DeepSeek/OpenAI to Claude Agent SDK"
```

---

### Task 3: Port `agent/router.py`

**Files:**
- Modify: `agent/router.py`
- Create: `tests/test_router_offline.py`

**Interfaces:**
- Produces: `route(goal: str, model: str = "haiku") -> str` (same name-matching fallback to `"tactician"`); module global `on_llm_turn` (same contract as loop's).

- [ ] **Step 1: Write the failing test**

```python
# tests/test_router_offline.py
"""Offline router test: patch agent.router.query with a scripted reply."""
import sys
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


class TextBlock:
    def __init__(self, text): self.text = text

class AssistantMessage:
    def __init__(self, content): self.content = content


def fake_query_returning(text):
    async def fake_query(*, prompt, options):
        yield AssistantMessage([TextBlock(text)])
    return fake_query


def main():
    from agent import router

    with patch("agent.router.query", fake_query_returning("tuner")):
        assert router.route("tune wKOZ please") == "tuner"

    with patch("agent.router.query", fake_query_returning("The best is: GEOMETER.")):
        assert router.route("orbital mechanics question") == "geometer"

    with patch("agent.router.query", fake_query_returning("no idea")):
        assert router.route("???") == "tactician"   # fallback

    print("PASS — router offline test")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python tests/test_router_offline.py`
Expected: FAIL — `agent.router` has no attribute `query`.

- [ ] **Step 3: Rewrite `agent/router.py`**

Keep `ROUTER_PROMPT` verbatim. Replace the OpenAI call:

```python
from __future__ import annotations
import asyncio

from claude_agent_sdk import query, ClaudeAgentOptions

from .specialists import ALL_SPECIALISTS

on_llm_turn = None   # counter hook, same contract as agent.loop.on_llm_turn


def route(goal: str, model: str = "haiku") -> str:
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
```

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/bin/python tests/test_router_offline.py`
Expected: `PASS — router offline test`

- [ ] **Step 5: Commit**

```bash
git add agent/router.py tests/test_router_offline.py
git commit -m "feat: port router to Claude Agent SDK"
```

---

### Task 4: Fix the LLM counter, purge DeepSeek residue, live smoke

**Files:**
- Modify: `experiments/study_lib.py` (`install_llm_counter` only)
- Modify: `experiments/transfer_lib.py` (add backend field to record)

**Interfaces:**
- Consumes: `agent.loop.on_llm_turn`, `agent.router.on_llm_turn` (Tasks 2–3).
- Produces: `install_llm_counter(rec)` increments `rec.llm_turns` per assistant turn; transfer records gain `"llm_backend": "claude-agent-sdk/<model>"`.

- [ ] **Step 1: Rewrite `install_llm_counter`**

Replace the OpenAI-wrapper class stack (`study_lib.py:196-229`) with:

```python
def install_llm_counter(rec: Recorder) -> None:
    """Count every LLM assistant turn (loop + router) without depending on the
    run's return value (so cap-aborted runs still report turns). Sets the
    turn hooks exposed by agent.loop / agent.router."""
    import agent.loop as _loop
    import agent.router as _router

    def _bump() -> None:
        rec.llm_turns += 1

    _loop.on_llm_turn = _bump
    _router.on_llm_turn = _bump
```

- [ ] **Step 2: Add backend field to transfer records**

In `experiments/transfer_lib.py`, `run_transfer_agent`: after `cfg = AgentConfig(...)` add nothing; in the `record` dict add one line after `"specialist"`:

```python
        "llm_backend": f"claude-agent-sdk/{cfg.model}",
```

(place `cfg = AgentConfig(max_iterations=turn_cap, verbose=verbose)` above the record construction — it already is).

- [ ] **Step 3: Residue grep**

Run: `grep -rn "OpenAI\|DEEPSEEK\|deepseek" agent/ experiments/ tests/ --include="*.py" | grep -v reflection`
Expected: no hits outside comments/docstrings describing history. Fix any live code hit (e.g. stale imports). `agent/reflection.py` hits are allowed (documented legacy exception).

- [ ] **Step 4: Run the full offline test suite + contract gate**

Run:
```bash
.venv/bin/python tests/test_agent_offline.py
.venv/bin/python tests/test_router_offline.py
.venv/bin/python tests/test_sweep_parameters.py
.venv/bin/python tests/test_oracle_agent_roundtrip.py
```
Expected: all PASS; roundtrip shows `|Δ|=0.00e+00` everywhere.

- [ ] **Step 5: Live end-to-end smoke (one short run, haiku)**

Run: `.venv/bin/python experiments/run_agent.py "The guard is a pd guard. Run one simulation with default parameters and report d_BL_min and d_BG_min." --no-playbook` with turn budget kept small — if `run_agent.py` exposes `--max-iter`, pass `--max-iter 3`.
Expected: router picks a specialist, ≥1 `lbg_simulate` tool call executes, final text reports the two distances. This confirms subscription auth + MCP bridge end-to-end.

- [ ] **Step 6: Commit**

```bash
git add experiments/study_lib.py experiments/transfer_lib.py
git commit -m "feat: SDK-based LLM turn counter; record llm_backend in transfer runs"
```

---

### Task 5: Matched-budget transfer metric

**Files:**
- Modify: `experiments/transfer_bo.py` (add helper + per-seed field)
- Modify: `experiments/analyze_transfer.py` (headline table)
- Create: `tests/test_matched_budget_metric.py`

**Interfaces:**
- Produces: `best_dbl_at_budget(trace: list[dict], budget: int) -> float | None` in `experiments/transfer_bo.py` — best (lowest) `d_BL_min` among the first `budget` evals that respect the keep-out (`d_BG_min >= 80`); `None` if no safe eval. Works on both BO traces (`eval_index` rows) and agent `Recorder.trace` rows (`sim_idx` rows) — both are chronological lists with `d_BL_min`/`d_BG_min` keys.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_matched_budget_metric.py
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.transfer_bo import best_dbl_at_budget


def row(d_bl, d_bg):
    return {"d_BL_min": d_bl, "d_BG_min": d_bg}


def main():
    trace = [row(50.0, 100.0), row(3.0, 70.0), row(8.0, 90.0), row(1.0, 85.0)]
    # budget 3: rows 0..2; row1 violates keep-out -> best safe d_BL = 8.0
    assert best_dbl_at_budget(trace, 3) == 8.0
    # budget 4: row3 safe with 1.0
    assert best_dbl_at_budget(trace, 4) == 1.0
    # no safe eval within budget 0 / unsafe-only trace -> None
    assert best_dbl_at_budget(trace, 0) is None
    assert best_dbl_at_budget([row(2.0, 10.0)], 5) is None
    print("PASS — matched-budget metric")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python tests/test_matched_budget_metric.py`
Expected: ImportError — `best_dbl_at_budget` not defined.

- [ ] **Step 3: Implement in `experiments/transfer_bo.py`**

Below `sims_to_feasible`:

```python
def best_dbl_at_budget(trace: list[dict], budget: int) -> float | None:
    """Best (lowest) d_BL_min among the first ``budget`` evals that respect the
    keep-out (d_BG_min >= 80). None if no keep-out-safe eval in budget. This is
    the matched-budget headline metric: unlike binary sims-to-feasible@cap it
    is comparable across methods with different budgets."""
    safe = [r["d_BL_min"] for r in trace[:budget] if r["d_BG_min"] >= D_BG_FEASIBLE]
    return float(min(safe)) if safe else None
```

In `run_bo_condition`, inside the per-seed dict add:

```python
            "best_dbl_at_50": best_dbl_at_budget(trace, 50),
```

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/bin/python tests/test_matched_budget_metric.py`
Expected: PASS.

- [ ] **Step 5: Headline table in `analyze_transfer.py`**

Add after the existing imports: `from experiments.transfer_bo import best_dbl_at_budget` (and `sys.path.insert` already puts ROOT first). Add two stat helpers next to `_agent_stats`/`_bo_stats`:

```python
MATCH_BUDGET = 50


def _agent_dbl50(reps: list[dict]) -> list:
    return [best_dbl_at_budget(r.get("trace", []), MATCH_BUDGET) for r in reps]


def _bo_dbl50(bo: dict) -> list:
    return [best_dbl_at_budget(p["trace"], MATCH_BUDGET) for p in bo["per_seed"]]
```

In `main()`, extend each `summary[scen][method]` dict with `"best_dbl_at_50_raw": <list>` and `"median_best_dbl_at_50": float(np.median([v for v in vals if v is not None])) if any(v is not None for v in vals) else None`, and emit a **new first table** in the markdown titled `## Headline: best d_BL at matched budget (50 sims, keep-out-safe)` with one row per scenario, cells `median (n_safe/n)`. Keep the censored sims-to-feasible table below it labelled `## Secondary: sims-to-feasible (censored)`.

- [ ] **Step 6: Re-run analysis on existing data + contract gate**

Run: `.venv/bin/python experiments/analyze_transfer.py` (uses existing `results/transfer/transfer_results.json`; if that file is missing agent trace rows, the helper returns None cells — acceptable, the pilots regenerate it).
Then: `.venv/bin/python tests/test_oracle_agent_roundtrip.py`
Expected: analysis writes summary files without crashing; roundtrip PASS `|Δ|=0`.

- [ ] **Step 7: Commit**

```bash
git add experiments/transfer_bo.py experiments/analyze_transfer.py tests/test_matched_budget_metric.py
git commit -m "feat: matched-budget transfer metric (best d_BL@50, keep-out-safe)"
```

---

### Task 6: Pilot B — agent→BO hybrid

**Files:**
- Create: `experiments/pilot_hybrid.py`
- Uses (unchanged): `experiments/transfer_bo.py` (`run_bo_condition`), `lbg_core/playbook_memory.py` (`query_reasoning`, `format_reasoning_for_prompt`), `experiments/transfer_scenarios.py` (`make_signature`, scenario registration), `results/transfer/reasoning_playbook_frozen.json`, `results/transfer/train_best_configs.json`.

**Interfaces:**
- Produces: `agent_prior(scenario_name: str, model: str = "haiku") -> list[dict]` — 4 seed configs (full 10-param dicts within BOUNDS); run files `results/transfer/runs/<scen>__bo_warm_agent.json` in the same schema as existing `__bo_warm.json` files but `"mode": "warm_agent"`.

- [ ] **Step 1: Write `experiments/pilot_hybrid.py`**

```python
#!/usr/bin/env python
"""Pilot B: agent->BO hybrid. One agent reasoning pass per held-out scenario
emits 4 seed configs; BO warm-starts from them. Compared against bo_cold and
bo_warm(banked train configs) under the matched-budget metric.

Usage:
  .venv/bin/python experiments/pilot_hybrid.py --scenarios lqdg_interposed_near \
      lqdg_interposed_mid lqdg_interposed_far --bo-seeds 0 1 2 3 4 --budget 300
"""
from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import experiments.transfer_scenarios  # noqa: F401  (registers held-out SCENARIOS)
from claude_agent_sdk import query, ClaudeAgentOptions

from oracle.evaluate import BOUNDS, PARAM_NAMES
from experiments.transfer_bo import run_bo_condition
from experiments.transfer_scenarios import make_signature
from lbg_core.playbook_memory import query_reasoning, format_reasoning_for_prompt

OUT = ROOT / "results" / "transfer" / "runs"
FROZEN = ROOT / "results" / "transfer" / "reasoning_playbook_frozen.json"

PRIOR_PROMPT = """You are a controls engineer for the Lady-Bandit-Guard spacecraft
pursuit-evasion problem. A new scenario is described below, together with lessons
learned on RELATED training scenarios. Propose exactly 4 controller configurations
likely to achieve feasibility (Bandit within 5 m of Lady while keeping Bandit-Guard
distance >= 80 m). Diversify the 4 guesses across plausible strategies.

The 10 tunable parameters and their allowed ranges:
{bounds_block}

New scenario signature:
{signature}

Lessons from training scenarios:
{lessons}

Reply with ONLY a JSON array of 4 objects, each containing all 10 parameters.
No prose, no markdown fence."""


def _bounds_block() -> str:
    lines = []
    for n in PARAM_NAMES:
        lo, hi, scale = BOUNDS[n]
        lines.append(f"- {n}: [{lo}, {hi}] ({scale})")
    return "\n".join(lines)


def _clip(cfg: dict) -> dict:
    """Clip a proposed config into BOUNDS; coerce Kkoz-style integer params."""
    out = {}
    for n in PARAM_NAMES:
        lo, hi, scale = BOUNDS[n]
        v = float(cfg[n])
        v = min(max(v, lo), hi)
        out[n] = int(round(v)) if scale == "integer" else v
    return out


def agent_prior(scenario_name: str, model: str = "haiku") -> list[dict]:
    """One no-tools LLM call -> 4 seed configs (clipped into BOUNDS)."""
    sig = make_signature(scenario_name)
    entries = query_reasoning(sig, k=3, path=FROZEN)
    prompt = PRIOR_PROMPT.format(
        bounds_block=_bounds_block(),
        signature=json.dumps(sig, indent=1),
        lessons=format_reasoning_for_prompt(entries) or "(none)",
    )

    async def _ask() -> str:
        options = ClaudeAgentOptions(model=model, max_turns=1, allowed_tools=[])
        texts = []
        async for msg in query(prompt=prompt, options=options):
            if type(msg).__name__ == "AssistantMessage":
                texts += [b.text for b in msg.content if hasattr(b, "text")]
            elif type(msg).__name__ == "ResultMessage":
                r = getattr(msg, "result", None)
                if r:
                    texts.append(r)
        return " ".join(texts)

    raw = asyncio.run(_ask())
    m = re.search(r"\[.*\]", raw, re.DOTALL)
    if not m:
        raise ValueError(f"agent prior returned no JSON array:\n{raw[:500]}")
    configs = json.loads(m.group(0))
    if len(configs) != 4:
        configs = configs[:4]
    return [_clip(c) for c in configs]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenarios", nargs="*", required=True)
    ap.add_argument("--bo-seeds", type=int, nargs="*", default=[0, 1, 2, 3, 4])
    ap.add_argument("--budget", type=int, default=300)
    ap.add_argument("--model", default="haiku")
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    for scen in args.scenarios:
        seeds_path = OUT / f"{scen}__agent_prior_configs.json"
        if seeds_path.exists():                      # checkpoint: reuse prior
            configs = json.loads(seeds_path.read_text())["configs"]
            print(f"[hybrid] {scen}: reusing saved prior ({len(configs)} configs)")
        else:
            configs = agent_prior(scen, model=args.model)
            seeds_path.write_text(json.dumps(
                {"scenario": scen, "model": args.model, "configs": configs}, indent=2))
            print(f"[hybrid] {scen}: agent proposed {len(configs)} configs")

        out_path = OUT / f"{scen}__bo_warm_agent.json"
        if out_path.exists():                        # checkpoint: skip done cells
            print(f"[hybrid] {scen}: bo_warm_agent already done, skipping")
            continue
        res = run_bo_condition(scen, "warm", args.budget, args.bo_seeds,
                               x0_configs=configs)
        res["mode"] = "warm_agent"
        res["prior_model"] = args.model
        out_path.write_text(json.dumps(res, indent=2))
        print(f"[hybrid] {scen}: wrote {out_path.name}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Dry-run the prior pass only (1 scenario, no BO)**

Run: `.venv/bin/python -c "import sys; sys.path.insert(0,'.'); import experiments.transfer_scenarios; from experiments.pilot_hybrid import agent_prior; import json; print(json.dumps(agent_prior('lqdg_interposed_near'), indent=1))"`
Expected: 4 configs, all 10 params each, values within BOUNDS. (One subscription LLM call.) If the model returns malformed JSON, inspect and tighten `PRIOR_PROMPT` — do not hand-edit the returned configs.

- [ ] **Step 3: Fill missing `mid` BO baselines, then run the hybrid battery (background)**

`results/transfer/runs/` has cold/warm for `near` and `far` only. Run in background (each BO seed ≈ 300 sims × ~3 s ≈ 15–20 min; three scenarios × 5 seeds ≈ several hours):

```bash
nohup .venv/bin/python experiments/run_transfer_bo_cell.py --scenario lqdg_interposed_mid --mode cold > run_logs/pilotB_mid_cold.log 2>&1 &
nohup .venv/bin/python experiments/run_transfer_bo_cell.py --scenario lqdg_interposed_mid --mode warm > run_logs/pilotB_mid_warm.log 2>&1 &
nohup .venv/bin/python experiments/pilot_hybrid.py --scenarios lqdg_interposed_near lqdg_interposed_mid lqdg_interposed_far > run_logs/pilotB_hybrid.log 2>&1 &
```

(Check `experiments/run_transfer_bo_cell.py --help` for the exact flag names before launching; it exists and wraps `run_bo_condition` per cell.)
Expected: three `__bo_warm_agent.json` files + mid cold/warm files appear in `results/transfer/runs/`.

- [ ] **Step 4: Gate check**

For each scenario compare `bo_warm_agent` vs `bo_warm` on (a) `median_sims_to_feasible`, (b) median `best_dbl_at_50` (Task 5 field, present in per-seed dicts). Gate: agent-reasoned beats banked on ≥2/3 scenarios on either metric. Report the table to the user — the gate decision (scale up / drop) is theirs.

- [ ] **Step 5: Commit**

```bash
git add experiments/pilot_hybrid.py
git commit -m "feat: pilot B agent->BO hybrid (LLM prior seeds warm-start BO)"
```

(Result JSONs under `results/` are committed only if the user's existing convention says so — `results/` is currently tracked, so include the new run files in a separate `results:` commit.)

---

### Task 7: Pilot C — waypoint action space

**Files:**
- Modify: `experiments/transfer_lib.py` (new condition `"agent_waypoints"`)
- Create: `experiments/pilot_waypoints_bo.py` (BO counterpart with +6 waypoint dims)
- Uses: `skills/plan_waypoints/skill.py` (already loads pinned simulate via `install_enforcement` — it imports `lbg_core.simulate` inside `run()`).

**Interfaces:**
- Consumes: `run_transfer_agent(scenario_name, condition, rep, ...)` (Task 4 shape), `study_lib.SCENARIOS`-style scenario dicts via `oracle.evaluate.SCENARIOS` after `experiments.transfer_scenarios` import.
- Produces: agent condition `"agent_waypoints"` (tactician forced, waypoint-mechanics bias — mechanics only, no strategy hint); `results/transfer/runs/<scen>__bo_waypoints.json` (same per-seed schema, `"mode": "waypoints"`).

- [ ] **Step 1: Add the agent condition to `transfer_lib.py`**

Extend `AGENT_CONDITIONS`:

```python
AGENT_CONDITIONS = ["agent_frozen_reasoning", "agent_no_memory", "agent_waypoints"]

# Mechanics-only nudge for the waypoint condition: tells the agent HOW the
# waypoint tool works, not WHAT route to fly (strategy stays the agent's).
_WAYPOINT_BIAS = (
    "The plan_waypoints skill is available. Waypoints are [x, y, z] offsets "
    "in meters RELATIVE TO THE LADY's position; the Bandit visits them in "
    "order (switching within wp_radius) before closing on the Lady. Routes "
    "that cannot be expressed by the 10 controller weights alone CAN be "
    "expressed as waypoint sequences."
)
```

In `run_transfer_agent`, change the two condition-dependent lines:

```python
    use_reasoning = (condition == "agent_frozen_reasoning")
    use_waypoints = (condition == "agent_waypoints")
```

and after `extra_system = specialist.system_prompt_bias`:

```python
    if use_waypoints:
        extra_system += "\n\n" + _WAYPOINT_BIAS
```

and make the specialist forced for this condition (before the `route(...)` call):

```python
    if use_waypoints and force_specialist is None:
        force_specialist = "tactician"   # subset includes plan_waypoints
```

- [ ] **Step 2: Write the BO waypoint counterpart**

```python
#!/usr/bin/env python
"""Pilot C BO baseline: BO over the 10 BOUNDS params + 2 relative waypoints
(6 extra dims). Same pinned-scenario semantics as study_lib's enforcement
(lady_static, T_sim=900, seed=7, scenario ICs), same constrained objective.

  .venv/bin/python experiments/pilot_waypoints_bo.py --scenario lqdg_interposed_near \
      --opt-seeds 0 1 2 3 4 --budget 300
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from skopt import gp_minimize
from skopt.space import Real

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import experiments.transfer_scenarios  # noqa: F401  (registers SCENARIOS)
from oracle.evaluate import (
    SCENARIOS, BOUNDS, PARAM_NAMES, composite_score, _objective,
)
from bo.run_bo import make_skopt_space, _coerce_config
from experiments.transfer_bo import sims_to_feasible, best_dbl_at_budget
from lbg_core.simulate import Params, simulate

WP_RANGE = 400.0          # waypoint offsets (m), relative to Lady
D_BG_FEASIBLE = 80.0
OUT = ROOT / "results" / "transfer" / "runs"


def eval_with_waypoints(cfg: dict, wps: list[float], scen: dict) -> dict:
    """Mirror study_lib._make_pinned_simulate semantics exactly, plus waypoints."""
    p = Params()
    for k, v in cfg.items():
        setattr(p, k, v)
    p.guard_policy = scen["guard_policy"]
    p.guard_policy_kwargs = dict(scen.get("guard_policy_kwargs", {}))
    p.d_min = float(scen.get("d_min", 80.0))
    p.lady_static = True
    p.lady_impulse_prob = 0.0
    p.seed = 7
    p.T_sim = 900.0
    p.use_CBF = True
    p.waypoints = [list(wps[:3]), list(wps[3:])]
    p.wp_radius = 10.0
    logs, _ = simulate(p,
                       B0=np.asarray(scen["B0"], float),
                       L0=np.asarray(scen["L0"], float),
                       G0=np.asarray(scen["G0"], float))
    d_BL = float(np.min(logs.d_BL))
    d_BG = float(np.min(logs.d_BG))
    raw = composite_score(d_BL, d_BG)
    obj = float(_objective(d_BL, d_BG, raw, "constrained"))
    return {"score": obj, "raw_score": raw, "d_BL_min": d_BL, "d_BG_min": d_BG,
            "feasible": bool(d_BG >= D_BG_FEASIBLE)}


def run_bo_waypoints_once(scenario_name: str, budget: int, opt_seed: int) -> list[dict]:
    scen = SCENARIOS[scenario_name]
    space = make_skopt_space() + [
        Real(-WP_RANGE, WP_RANGE, name=f"wp{i}") for i in range(6)
    ]
    trace: list[dict] = []

    def objective_fn(x: list) -> float:
        cfg = _coerce_config(x[:len(PARAM_NAMES)])
        wps = [float(v) for v in x[len(PARAM_NAMES):]]
        res = eval_with_waypoints(cfg, wps, scen)
        prev = trace[-1]["best_so_far_score"] if trace else math.inf
        trace.append({
            "eval_index": len(trace),
            "config": {**cfg, "waypoints": [wps[:3], wps[3:]]},
            **res,
            "best_so_far_score": float(min(prev, res["score"])),
        })
        return float(res["score"])

    gp_minimize(func=objective_fn, dimensions=space, n_calls=budget,
                n_initial_points=12, acq_func="EI",
                initial_point_generator="random",
                random_state=int(opt_seed), base_estimator="GP", n_jobs=1)
    return trace


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", required=True)
    ap.add_argument("--opt-seeds", type=int, nargs="*", default=[0, 1, 2, 3, 4])
    ap.add_argument("--budget", type=int, default=300)
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    out_path = OUT / f"{args.scenario}__bo_waypoints.json"
    done = json.loads(out_path.read_text()) if out_path.exists() else {
        "scenario": args.scenario, "mode": "waypoints", "budget": args.budget,
        "opt_seeds": [], "per_seed": [],
    }
    for seed in args.opt_seeds:
        if seed in done["opt_seeds"]:      # checkpoint: per-seed resume
            continue
        trace = run_bo_waypoints_once(args.scenario, args.budget, seed)
        best = trace[int(np.argmin([r["score"] for r in trace]))]
        done["per_seed"].append({
            "opt_seed": seed, "n_evals": len(trace),
            "sims_to_feasible": sims_to_feasible(trace),
            "best_dbl_at_50": best_dbl_at_budget(trace, 50),
            "best_d_BL_min": float(best["d_BL_min"]),
            "best_d_BG_min": float(best["d_BG_min"]),
            "trace": trace,
        })
        done["opt_seeds"].append(seed)
        out_path.write_text(json.dumps(done, indent=2))
        print(f"[bo-wp] {args.scenario} seed={seed}: "
              f"s2f={done['per_seed'][-1]['sims_to_feasible']} "
              f"dbl@50={done['per_seed'][-1]['best_dbl_at_50']}", flush=True)


if __name__ == "__main__":
    main()
```

- [ ] **Step 3: Sanity: 5-eval micro-run**

Run: `.venv/bin/python experiments/pilot_waypoints_bo.py --scenario lqdg_interposed_near --opt-seeds 0 --budget 5` then delete the tiny output file.
Expected: 5 eval lines, no exceptions, trace rows carry `waypoints` in config. (Verify `_objective` and `composite_score` import names against `oracle/evaluate.py` before running; adjust imports if the module spells them differently.)

- [ ] **Step 4: Agent condition smoke (1 rep, live)**

Run one rep via the existing cell runner: `.venv/bin/python experiments/run_one_agent_cell.py --help` to get flags, then run one `agent_waypoints` rep on `lqdg_interposed_near` with `sim_cap 50 turn_cap 30`. If the cell runner doesn't accept arbitrary conditions, call `transfer_lib.run_transfer_agent("lqdg_interposed_near", "agent_waypoints", rep=0)` from a small `-c` snippet and write the record JSON to `results/transfer/runs/lqdg_interposed_near__agent_waypoints__rep0.json`.
Expected: run completes, record has `llm_backend`, ≥1 `plan_waypoints` call in the trace (check `rec.trace` nonempty and llm trace tool names).

- [ ] **Step 5: Launch the battery (background)**

Agent: 5 reps × 3 scenarios `agent_waypoints` (each ≤50 sims ≈ minutes/run; subscription-window-bound — the per-run JSON files are the checkpoints; rerun the launcher after a window reset to fill missing reps).
BO: `pilot_waypoints_bo.py` for the three scenarios × 5 seeds via `nohup ... > run_logs/pilotC_*.log 2>&1 &`.
Gate: waypoint agent reaches feasibility on `lqdg_interposed_near` (any method first) or cuts `far` median sims-to-feasible vs `bo_cold`. Report table; user decides scale-up.

- [ ] **Step 6: Run offline tests + contract gate, then commit**

```bash
.venv/bin/python tests/test_agent_offline.py
.venv/bin/python tests/test_oracle_agent_roundtrip.py
git add experiments/transfer_lib.py experiments/pilot_waypoints_bo.py
git commit -m "feat: pilot C waypoint action space (agent condition + BO counterpart)"
```

---

### Task 8 (conditional — only if Pilots B/C leave the transfer question open): Pilot A — seeded reasoning transfer

**Files:**
- Modify: `experiments/transfer_lib.py`

**Interfaces:**
- Produces: condition `"agent_frozen_reasoning_seeded"` — same as `agent_frozen_reasoning` plus the nearest banked train config injected as a recommended first simulation.

- [ ] **Step 1: Add the condition**

In `transfer_lib.py`:

```python
AGENT_CONDITIONS = ["agent_frozen_reasoning", "agent_no_memory",
                    "agent_waypoints", "agent_frozen_reasoning_seeded"]
```

In `run_transfer_agent`:

```python
    use_reasoning = condition in ("agent_frozen_reasoning",
                                  "agent_frozen_reasoning_seeded")
    use_seed_config = (condition == "agent_frozen_reasoning_seeded")
```

After the reasoning-injection block, add:

```python
    if use_seed_config:
        import json as _json
        cfgs = _json.loads((ROOT / "results" / "transfer"
                            / "train_best_configs.json").read_text())
        entries = query_reasoning(make_signature(scenario_name), k=1,
                                  path=reasoning_path)
        seed_cfg = None
        if entries:
            scen_key = entries[0].get("train_scenario") if isinstance(entries[0], dict) \
                else getattr(entries[0], "train_scenario", None)
            seed_cfg = cfgs.get(scen_key) if isinstance(cfgs, dict) else None
        if seed_cfg is None and isinstance(cfgs, dict) and cfgs:
            seed_cfg = next(iter(cfgs.values()))
        if seed_cfg:
            extra_system += (
                "\n\nSEED CONFIG (banked from the most similar training "
                "scenario — run this EXACT config as your FIRST simulation, "
                "then adapt from what you observe):\n"
                + _json.dumps(seed_cfg)
            )
```

(Verify `train_best_configs.json` top-level shape — dict keyed by scenario vs list — with `head -5` before wiring; adjust the two `isinstance` branches to the real shape.)

- [ ] **Step 2: One live rep smoke, then battery, gate, commit**

Same smoke/battery/gate pattern as Task 7 steps 4–5 (condition `agent_frozen_reasoning_seeded`, `reasoning_path` = frozen playbook). Gate: beats `agent_no_memory` AND matches/beats `bo_warm` on best-d_BL@50 on ≥2/3 scenarios.

```bash
git add experiments/transfer_lib.py
git commit -m "feat: pilot A seeded reasoning-transfer condition"
```

---

### Task 9: Pilot analysis + report

**Files:**
- Create: `experiments/analyze_pilots.py`
- Create (generated): `results/transfer/PILOTS.md`

**Interfaces:**
- Consumes: all `results/transfer/runs/*.json` (agent rep files with `trace`; BO files with `per_seed[].trace`), `best_dbl_at_budget` from Task 5.

- [ ] **Step 1: Write the aggregator**

`analyze_pilots.py` walks `results/transfer/runs/`, groups by scenario × method (`bo_cold`, `bo_warm`, `bo_warm_agent`, `bo_waypoints`, `agent_no_memory`, `agent_frozen_reasoning`, `agent_waypoints`, `agent_frozen_reasoning_seeded` — include only those present), and emits one markdown file with two tables (median best-d_BL@50 with n_safe/n; censored median sims-to-feasible with reach-rate) plus a per-gate verdict line for Pilots B and C computed from the tables (B: `bo_warm_agent` vs `bo_warm`; C: `agent_waypoints`/`bo_waypoints` vs `bo_cold` and the `near` solve check). Reuse `_censored_median` from `analyze_transfer.py` (import it) and `best_dbl_at_budget`. For agent files the trace rows are `record["trace"]`; the budget cap is `record["sim_cap"]`; every record also carries `llm_backend` — print the set of backends seen so mixed-backend data is impossible to miss.

- [ ] **Step 2: Run on whatever runs exist**

Run: `.venv/bin/python experiments/analyze_pilots.py`
Expected: `results/transfer/PILOTS.md` written; missing methods simply absent from tables (no crash on partial data).

- [ ] **Step 3: Commit**

```bash
git add experiments/analyze_pilots.py
git commit -m "feat: pilot aggregation + gate verdicts (PILOTS.md)"
```

---

## Self-review notes (already applied)

- Spec workstream 0 → Tasks 1–4; workstream 1 → Task 5; Pilot B → Task 6; Pilot C → Task 7; Pilot A → Task 8 (conditional per spec); analysis/reporting → Task 9.
- `install_llm_counter` rewrite is load-bearing: the old version patches `agent.loop.OpenAI`, which no longer exists after Task 2 — Task 4 must land before any transfer run.
- SDK symbol names are verified in Task 1 before Tasks 2–3 use them; if the probe shows different names, use the real ones consistently (the fakes in tests mirror whatever loop.py matches on).
- Contract files are never modified; roundtrip gate is re-run in Tasks 4, 5, 7.
