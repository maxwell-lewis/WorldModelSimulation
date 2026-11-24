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
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agent.llm_backend import query, ClaudeAgentOptions

from oracle.evaluate import BOUNDS, PARAM_NAMES
from experiments.transfer_bo import run_bo_condition
from experiments.transfer_scenarios import make_signature, register_transfer_scenarios
from lbg_core.playbook_memory import query_reasoning, format_reasoning_for_prompt

register_transfer_scenarios()   # inject held-out scenarios into SCENARIOS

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
        options = ClaudeAgentOptions(model=model, max_turns=1,
                                     tools=[], allowed_tools=[])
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
    # ResultMessage.result can duplicate the assistant text, so a greedy
    # [.*] regex may span two copies of the array. raw_decode from the first
    # '[' parses exactly one complete JSON array and ignores trailing data.
    start = raw.find("[")
    if start < 0:
        raise ValueError(f"agent prior returned no JSON array:\n{raw[:500]}")
    configs, _ = json.JSONDecoder().raw_decode(raw[start:])
    if len(configs) > 4:
        print(f"[hybrid] WARNING: agent returned {len(configs)} configs, expected 4")
        configs = configs[:4]
    elif len(configs) < 4:
        print(f"[hybrid] WARNING: agent returned {len(configs)} configs, expected 4")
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
