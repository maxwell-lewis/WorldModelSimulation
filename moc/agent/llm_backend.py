"""Local LLM backend: Ollama's native chat API behind the Claude Agent SDK's
duck-typed interface.

``agent/loop.py`` and ``agent/router.py`` were written against
``claude_agent_sdk`` (``query``, ``tool``, ``create_sdk_mcp_server``,
``ClaudeAgentOptions``). This module provides the same names with the same
message shapes (``AssistantMessage`` / ``UserMessage`` / ``ResultMessage``
carrying ``TextBlock`` / ``ToolUseBlock`` / ``ToolResultBlock``), but drives a
local model through Ollama's ``/api/chat`` and runs the tool loop itself. The
offline tests patch ``agent.loop.query`` / ``agent.router.query`` exactly as
before.

The native API is used rather than Ollama's OpenAI-compatible endpoint
because only the native one accepts ``options.num_ctx`` and the ``think``
switch from the client; the default context is too small for the skill
schemas plus simulation results.

Configuration (environment):
  MOC_MODEL        model tag (default: the local qwen 3.8 27B Q2_K)
  OLLAMA_HOST      server URL (default http://localhost:11434)
  MOC_NUM_CTX      context window in tokens (default 32768)
  MOC_THINK        "1" to let the model think before answering (default off)
  MOC_TEMPERATURE  sampling temperature (default 0.2)
  MOC_LLM_TIMEOUT  per-request timeout, seconds (default 600)
"""
from __future__ import annotations

import json
import os
import re
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Callable

DEFAULT_MODEL = os.environ.get("MOC_MODEL", "RefinedNeuro/qwen3.8-27b-noslop:q2_k_m")
MCP_PREFIX = "mcp__skills__"


def _host() -> str:
    return os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/")


# --- SDK-shaped message types (loop.py matches on class name + attributes) ---

@dataclass
class TextBlock:
    text: str


@dataclass
class ToolUseBlock:
    id: str
    name: str
    input: dict


@dataclass
class ToolResultBlock:
    tool_use_id: str
    content: Any


@dataclass
class AssistantMessage:
    content: list


@dataclass
class UserMessage:
    content: list


@dataclass
class ResultMessage:
    result: str | None
    subtype: str = "success"


# --- Tool / server / options --------------------------------------------------

@dataclass
class SdkTool:
    name: str
    description: str
    parameters: dict
    handler: Callable


def tool(name: str, description: str, parameters: dict):
    """Decorator matching ``claude_agent_sdk.tool``."""
    def wrap(handler):
        return SdkTool(name, description, parameters, handler)
    return wrap


@dataclass
class SdkServer:
    name: str
    version: str
    tools: list


def create_sdk_mcp_server(name: str, version: str = "1.0.0", tools: list | None = None) -> SdkServer:
    return SdkServer(name, version, list(tools or []))


@dataclass
class ClaudeAgentOptions:
    model: str | None = None
    system_prompt: str = ""
    mcp_servers: dict = field(default_factory=dict)
    allowed_tools: list = field(default_factory=list)
    tools: list = field(default_factory=list)
    max_turns: int = 12


# --- Ollama client ------------------------------------------------------------

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)


def resolve_model(model: str | None) -> str:
    """Map the SDK's subscription aliases (haiku/sonnet/opus) onto the local model."""
    if not model or model in ("haiku", "sonnet", "opus"):
        return DEFAULT_MODEL
    return model


def chat(model: str, messages: list[dict], tools: list[dict] | None = None) -> dict:
    """One non-streaming /api/chat call; returns the response ``message`` dict."""
    body = {
        "model": resolve_model(model),
        "messages": messages,
        "stream": False,
        "think": os.environ.get("MOC_THINK", "0") == "1",
        "options": {
            "num_ctx": int(os.environ.get("MOC_NUM_CTX", "32768")),
            "temperature": float(os.environ.get("MOC_TEMPERATURE", "0.2")),
        },
    }
    if tools:
        body["tools"] = tools
    req = urllib.request.Request(
        _host() + "/api/chat",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    timeout = float(os.environ.get("MOC_LLM_TIMEOUT", "600"))
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        out = json.loads(resp.read())
    if "error" in out:
        raise RuntimeError(f"ollama: {out['error']}")
    msg = out["message"]
    msg["content"] = _THINK_RE.sub("", msg.get("content") or "").strip()
    return msg


def _tool_specs(options: ClaudeAgentOptions) -> tuple[list[dict], dict[str, SdkTool]]:
    allowed = set(options.allowed_tools)
    specs, by_name = [], {}
    for server_name, server in options.mcp_servers.items():
        for t in server.tools:
            full = f"mcp__{server_name}__{t.name}"
            if allowed and full not in allowed:
                continue
            by_name[t.name] = t
            specs.append({"type": "function", "function": {
                "name": t.name, "description": t.description, "parameters": t.parameters}})
    return specs, by_name


def _parse_args(raw) -> dict:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        try:
            out = json.loads(raw) if raw.strip() else {}
            return out if isinstance(out, dict) else {"value": out}
        except json.JSONDecodeError:
            return {"_unparsed": raw}
    return {}


async def query(*, prompt: str, options: ClaudeAgentOptions):
    """Agent loop with the SDK's streaming shape.

    Yields an ``AssistantMessage`` per model turn, a ``UserMessage`` of
    ``ToolResultBlock`` s after running the requested tools, and a final
    ``ResultMessage``. Hitting ``max_turns`` ends with subtype
    ``"error_max_turns"``, which loop.py treats as a normal end.
    """
    specs, by_name = _tool_specs(options)
    messages = [{"role": "system", "content": options.system_prompt},
                {"role": "user", "content": prompt}]
    last_text = None
    for turn in range(max(1, options.max_turns)):
        msg = chat(options.model, messages, specs or None)
        calls = msg.get("tool_calls") or []
        blocks: list = []
        if msg["content"]:
            blocks.append(TextBlock(msg["content"]))
            last_text = msg["content"]
        uses = []
        for i, c in enumerate(calls):
            fn = c.get("function", {})
            cid = c.get("id") or f"call_{turn}_{i}"
            uses.append(ToolUseBlock(cid, MCP_PREFIX + fn.get("name", ""), _parse_args(fn.get("arguments"))))
        blocks += uses
        yield AssistantMessage(blocks)
        messages.append({"role": "assistant", "content": msg["content"],
                         **({"tool_calls": calls} if calls else {})})
        if not uses:
            yield ResultMessage(last_text)
            return
        results = []
        for u in uses:
            short = u.name[len(MCP_PREFIX):]
            t = by_name.get(short)
            if t is None:
                text = json.dumps({"ok": False, "error": f"unknown tool {short!r}"})
            elif "_unparsed" in u.input:
                text = json.dumps({"ok": False, "error": "tool arguments were not valid JSON"})
            else:
                out = await t.handler(u.input)
                text = "".join(b.get("text", "") for b in out.get("content", []))
            results.append(ToolResultBlock(u.id, [{"type": "text", "text": text}]))
            messages.append({"role": "tool", "content": text, "tool_name": short})
        yield UserMessage(results)
    yield ResultMessage(last_text, subtype="error_max_turns")
