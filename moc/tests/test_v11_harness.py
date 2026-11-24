"""Offline test for agent_v11 harness wiring: warm burst passes
deficit_ladder=true + dual_basin=true + refine_gate=true and the
continuation workflow prompt names all three. No
network/real sims.

Run directly:
    python tests/test_v9_harness.py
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
            yield AssistantMessage([TextBlock("deficit ladder from here.")])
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
            "lqdg_interposed_near", "agent_v11", rep=99,
            sim_cap=50, turn_cap=3, force_specialist="tuner",
            max_continuations=0,
            reasoning_path=str(ROOT / "results" / "transfer"
                               / "reasoning_playbook_frozen.json"))

    sp = captured["system_prompt"]
    assert captured["sims_before_agent"] == 10, (
        f"expected seed+9 adaptive burst pre-agent, got "
        f"{captured['sims_before_agent']}")
    assert "WARM BURST ALREADY RUN" in sp
    assert ("adaptive=true, boundary=true, merit_anchor=true, "
            "deficit_ladder=true, dual_basin=true, refine_gate=true") in sp, \
        "v11 workflow missing"
    assert "gradient_boundary=true" not in sp, \
        "v11 prompt must not carry the superseded v8 flag"
    assert "widening to a global search on plateau" in sp
    assert record["condition"] == "agent_v11"
    assert record["sims"] == 10 and len(record["trace"]) == 10
    print("PASS — agent_v11 harness wiring")


if __name__ == "__main__":
    main()
