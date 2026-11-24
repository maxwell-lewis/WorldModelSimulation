"""Offline test for agent_v3 turn-cap continuation: a run that ends with sims
left is relaunched on the SAME Recorder with a condensed CONTINUATION prompt,
until sim cap / max_continuations / zero-progress. No network (agent.loop.query
faked), no real sims (study_lib._ORIG_SIMULATE faked).

Run directly:
    python tests/test_v3_continuation.py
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
    # never feasible-to-target: d_BL stays high so convergence stop can't fire
    return FakeLogs(30.0, 90.0), 900.0


def run_case(sims_per_launch: list[int], sim_cap: int, max_continuations: int):
    """Drive run_transfer_agent('agent_v3'); launch i consumes
    sims_per_launch[i] fake sims (distinct configs). Returns (record,
    captured system prompts, captured options)."""
    from experiments.transfer_scenarios import register_transfer_scenarios
    register_transfer_scenarios()
    import experiments.transfer_lib as tl
    import experiments.study_lib as sl

    prompts: list[str] = []
    opts: list = []
    counter = {"cfg": 0}

    def fake_query(*, prompt, options):
        launch_idx = len(prompts)
        prompts.append(options.system_prompt)
        opts.append(options)
        n = sims_per_launch[min(launch_idx, len(sims_per_launch) - 1)]
        import lbg_core.simulate as _sim
        for _ in range(n):
            counter["cfg"] += 1
            p = _sim.Params()
            p.wL_pos = 10.0 + counter["cfg"]    # distinct → no dedup hit
            _sim.simulate(p)                    # pinned: counted sim

        async def gen():
            yield AssistantMessage([TextBlock("iterating…")])
            yield ResultMessage("done")
        return gen()

    with patch.object(sl, "_ORIG_SIMULATE", fake_orig_simulate), \
         patch("agent.loop.query", fake_query):
        record, rec, trace = tl.run_transfer_agent(
            "lqdg_interposed_near", "agent_v3", rep=99,
            sim_cap=sim_cap, turn_cap=3, force_specialist="tuner",
            max_continuations=max_continuations,
            reasoning_path=str(ROOT / "results" / "transfer"
                               / "reasoning_playbook_frozen.json"))
    return record, prompts, opts


def main():
    # A) relaunches until max_continuations; history carried in prompt
    record, prompts, opts = run_case(sims_per_launch=[2], sim_cap=20,
                                     max_continuations=2)
    assert record["n_launches"] == 3, record["n_launches"]
    assert record["sims"] == 1 + 3 * 2, record["sims"]   # seed + 2/launch
    assert "CONTINUATION" not in prompts[0]
    assert all("CONTINUATION" in p for p in prompts[1:]), "carry-over missing"
    assert "sims already used" in prompts[1]
    assert "SEED SIMULATION ALREADY RUN" in prompts[0]
    assert all("mcp__skills__suggest_next_config" in o.allowed_tools
               for o in opts), "v3 surrogate skill not exposed"
    assert "suggest_next_config" in prompts[0], "v3 bias missing"
    print("  (A) max_continuations + carry-over OK")

    # B) sim cap exactly consumed -> no relaunch, capped=sim_cap
    record, prompts, _ = run_case(sims_per_launch=[2], sim_cap=3,
                                  max_continuations=4)
    assert record["n_launches"] == 1, record["n_launches"]
    assert record["sims"] == 3
    assert record["capped"] == "sim_cap", record["capped"]
    print("  (B) sim-cap stop OK")

    # C) zero-progress continuation stops the loop
    record, prompts, _ = run_case(sims_per_launch=[2, 0], sim_cap=20,
                                  max_continuations=4)
    assert record["n_launches"] == 2, record["n_launches"]
    assert record["sims"] == 3          # seed + 2 + 0
    print("  (C) zero-progress stop OK")

    print("PASS — agent_v3 continuation loop")


if __name__ == "__main__":
    main()
