"""Offline test for agent_v4: harness runs seed (sim 1) + mechanical shrunk-box
warm burst (sims 2-10) BEFORE the agent's first turn; prompt carries the burst
summary and the surrogate-first workflow. No network, no real sims.

Run directly:
    python tests/test_v4_warmburst.py
"""
from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


class TextBlock:
    def __init__(self, text): self.text = text


class AssistantMessage:
    def __init__(self, content): self.content = content


class ResultMessage:
    def __init__(self, result): self.result = result


class FakeLogs:
    def __init__(self, d_bl, d_bg):
        self.d_BL = np.array([d_bl, d_bl + 1.0])
        self.d_BG = np.array([d_bg, d_bg + 1.0])


def fake_orig_simulate(params, B0=None, L0=None, G0=None, verbose=False):
    return FakeLogs(25.0, 88.0), 700.0


def main():
    from experiments.transfer_scenarios import register_transfer_scenarios
    register_transfer_scenarios()
    import experiments.transfer_lib as tl
    import experiments.study_lib as sl

    captured = {}

    def fake_query(*, prompt, options):
        captured.setdefault("system_prompt", options.system_prompt)
        captured.setdefault("sims_before_agent", captured["rec"].sim_count)

        async def gen():
            yield AssistantMessage([TextBlock("burst looks solid; done.")])
            yield ResultMessage("done")
        return gen()

    real_install = tl.install_enforcement

    def spying_install(rec):
        captured["rec"] = rec
        real_install(rec)

    with patch.object(tl, "install_enforcement", spying_install), \
         patch.object(sl, "_ORIG_SIMULATE", fake_orig_simulate), \
         patch("agent.loop.query", fake_query):
        record, rec, trace = tl.run_transfer_agent(
            "lqdg_interposed_near", "agent_v4", rep=99,
            sim_cap=50, turn_cap=3, force_specialist="tuner",
            max_continuations=0,
            reasoning_path=str(ROOT / "results" / "transfer"
                               / "reasoning_playbook_frozen.json"))

    sp = captured["system_prompt"]
    assert captured["sims_before_agent"] == 10, (
        f"expected seed+9 burst sims pre-agent, got "
        f"{captured['sims_before_agent']}")
    assert "SEED SIMULATION ALREADY RUN" in sp
    assert "WARM BURST ALREADY RUN" in sp
    assert "suggest_next_config" in sp and "center_config" in sp
    assert record["condition"] == "agent_v4"
    assert record["sims"] == 10 and len(record["trace"]) == 10
    # burst configs distinct from the seed and from each other
    keys = {tuple(sorted((k, round(float(v), 9)) for k, v in t["config"].items()))
            for t in record["trace"]}
    assert len(keys) == 10, f"burst produced duplicate configs: {len(keys)}"
    print("PASS — agent_v4 warm burst runs seed + 9 local sims pre-agent")


if __name__ == "__main__":
    main()
