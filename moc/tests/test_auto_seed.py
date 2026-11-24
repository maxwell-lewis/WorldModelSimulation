"""Offline test for the agent_seeded_auto condition: the harness must run the
banked seed config as counted sim #1 BEFORE the agent's first turn, and the
agent's system prompt must carry the seed config, its result (with run_id),
and the do-not-rerun instruction. No network: agent.loop.query is faked and
the router is bypassed via force_specialist.

Run directly:
    python tests/test_auto_seed.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


class TextBlock:
    def __init__(self, text): self.text = text


class AssistantMessage:
    def __init__(self, content): self.content = content


class ResultMessage:
    def __init__(self, result): self.result = result


def main():
    from experiments.transfer_scenarios import register_transfer_scenarios
    register_transfer_scenarios()
    import experiments.transfer_lib as tl

    captured = {}

    def fake_query(*, prompt, options):
        captured["system_prompt"] = options.system_prompt
        # sim_count at the moment the agent would start thinking:
        captured["sims_before_agent"] = captured["rec"].sim_count

        async def gen():
            yield AssistantMessage([TextBlock("seed looks close; done.")])
            yield ResultMessage("done")
        return gen()

    # Recorder is created inside run_transfer_agent; intercept it via the
    # enforcement installer so the fake can read live counters.
    real_install = tl.install_enforcement

    def spying_install(rec):
        captured["rec"] = rec
        real_install(rec)

    with patch.object(tl, "install_enforcement", spying_install), \
         patch("agent.loop.query", fake_query):
        record, rec, trace = tl.run_transfer_agent(
            "lqdg_interposed_near", "agent_seeded_auto", rep=99,
            sim_cap=5, turn_cap=3, force_specialist="tuner",
            reasoning_path=str(ROOT / "results" / "transfer"
                               / "reasoning_playbook_frozen.json"))

    sp = captured["system_prompt"]
    assert captured["sims_before_agent"] == 1, (
        f"seed sim not run before agent start: {captured['sims_before_agent']}")
    assert "SEED SIMULATION ALREADY RUN" in sp
    assert '"run_id"' in sp, "seed result (with run_id) missing from prompt"
    assert "Do NOT re-run this exact config" in sp
    banked = json.loads((ROOT / "results" / "transfer"
                         / "train_best_configs.json").read_text())
    assert any(str(cfg["wL_vel"]) in sp for cfg in banked.values()), (
        "seed config values missing from prompt")

    # the seed sim is on the record like any other counted sim
    assert record["sims"] == 1 and len(record["trace"]) == 1
    assert record["condition"] == "agent_seeded_auto"
    print("PASS — agent_seeded_auto runs the seed as counted sim #1 pre-agent")


if __name__ == "__main__":
    main()
