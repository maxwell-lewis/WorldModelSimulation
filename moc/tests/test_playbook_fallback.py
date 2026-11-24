"""router_with_playbook must actually write its playbook.

agent/mixture.py saves a playbook entry only when the run's LAST simulation
succeeded, and not at all when the run hits the sim cap (SimBudgetExceeded
propagates out of run_mixture before the save). In the pilots that left most
E chains with an empty playbook, so condition E barely tested the playbook.
The study now saves the run's best successful sim from the Recorder whenever
mixture saved nothing.

Run: .venv/bin/python tests/test_playbook_fallback.py
"""
import json
import os
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments import study_lib as sl
from lbg_core.playbook_memory import load_playbook


def _sim(rec, d_BL, d_BG, tag):
    rec.record({"tag": tag}, sl_score(d_BL, d_BG), 0.0, d_BL, d_BG, d_BG >= 80)


def sl_score(d_BL, d_BG):
    # lower is better; captures (<1) rank by clearance, as the study objective does
    return 0.5 * 80 / d_BG if d_BL < 1 and d_BG >= 80 else max(d_BL, 1.0)


def main() -> int:
    fails = 0

    def check(name, cond):
        nonlocal fails
        print(("PASS " if cond else "FAIL ") + name)
        fails += 0 if cond else 1

    goal = sl.build_prompt("pd")

    rec = sl.Recorder("pd", 50, None)
    _sim(rec, 300.0, 120.0, "far")
    _sim(rec, 3.0, 85.0, "feasible")
    _sim(rec, 0.8, 130.0, "capture")
    _sim(rec, 0.5, 60.0, "unsafe")      # close but violates keep-out
    _sim(rec, 40.0, 100.0, "last")      # run ends on a failure
    e = sl.playbook_fallback_entry(rec, goal)
    check("picks the best successful sim", e is not None and e.winning_config == {"tag": "capture"})
    check("metrics from that sim", e.success_metrics["d_BL_min"] == 0.8
          and e.success_metrics["d_BG_min"] == 130.0)
    check("guard key matches what mixture queries", e.guard_policy == "pd")

    rec2 = sl.Recorder("pd", 50, None)
    _sim(rec2, 0.5, 60.0, "unsafe")
    _sim(rec2, 30.0, 100.0, "far")
    check("no successful sim -> no entry", sl.playbook_fallback_entry(rec2, goal) is None)

    # End to end through run_one_cell: the run hits the sim cap after a success.
    with tempfile.TemporaryDirectory() as t:
        os.environ["PLAYBOOK_PATH"] = str(Path(t) / "pb.json")

        holder = {}

        real_recorder = sl.Recorder

        class SpyRecorder(real_recorder):
            def __init__(self, *a, **k):
                super().__init__(*a, **k)
                holder["rec"] = self

        def fake_run(condition, prompt, turn_cap):
            r = holder["rec"]
            _sim(r, 2.0, 90.0, "win")
            _sim(r, 60.0, 100.0, "worse")
            raise sl.SimBudgetExceeded("cap")

        with patch.object(sl, "Recorder", SpyRecorder), \
             patch.object(sl, "_run_condition", fake_run), \
             patch.object(sl, "install_enforcement", lambda rec: None), \
             patch.object(sl, "install_llm_counter", lambda rec: None):
            out = sl.run_one_cell("pd", "router_with_playbook", 0, Path(t))
        pb = load_playbook()
        check("capped E run still writes the playbook", len(pb) == 1
              and pb[0].winning_config == {"tag": "win"})
        check("record notes the fallback save", out.get("playbook_fallback_saved") is True)

        # A non-E condition never writes the playbook.
        with patch.object(sl, "Recorder", SpyRecorder), \
             patch.object(sl, "_run_condition", fake_run), \
             patch.object(sl, "install_enforcement", lambda rec: None), \
             patch.object(sl, "install_llm_counter", lambda rec: None):
            sl.run_one_cell("pd", "tuner_no_playbook", 0, Path(t))
        check("non-E conditions untouched", len(load_playbook()) == 1)
        os.environ.pop("PLAYBOOK_PATH", None)

    print("\nALL PASS" if not fails else f"\n{fails} FAILED")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
