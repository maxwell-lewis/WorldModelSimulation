"""Live flight end to end with a scripted model (agent.llm_backend.chat
patched): router pick recorded, set_controller takes effect, checkpoints
logged, oracle-sim skills absent, flight always finished, record written,
infra errors recorded with their class name.

Run: .venv-live/bin/python tests/test_live_offline.py
"""
import json
import os
import sys
import tempfile
import urllib.error
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.pop("MOC_OPTIONAL_SKILLS", None)

from agent import loop as loop_mod  # noqa: E402
from live import live_lib  # noqa: E402
from live.flight import Flight  # noqa: E402
from live.session import LiveSession  # noqa: E402

ORIG_PROMPT, ORIG_HOOK = loop_mod._SYSTEM_PROMPT, loop_mod.on_llm_turn

FORBIDDEN = {"lbg_simulate", "sweep_parameters", "compare_runs", "refine_to_boundary",
             "suggest_next_config", "diagnose_run", "propose_tactic", "plan_waypoints",
             "scenario_classify"}


def call(name, args):
    return {"content": "", "tool_calls": [{"id": "", "function": {"name": name,
                                                                  "arguments": json.dumps(args)}}]}


def main() -> int:
    fails = 0

    def check(name, cond):
        nonlocal fails
        print(("PASS " if cond else "FAIL ") + name)
        fails += 0 if cond else 1

    # Flow 1: a short, well-behaved supervisor.
    script = iter([
        call("set_controller", {"params": {"wL_pos": 60}}),
        call("continue_flight", {"next_s": 60}),
        call("continue_flight", {"next_s": 5, "guard_within_m": 100}),
        call("hcw_propagate", {"state": [100, 0, 0, 0, 0, 0], "duration": 30}),
        call("lbg_simulate", {}),
    ])
    seen_tools = []
    seen_text = []

    def chat(model, messages, tools=None):
        if "ROUTER" in messages[0]["content"]:
            return {"content": "geometer"}
        seen_text.append(json.dumps(messages))
        seen_tools.append(sorted(t["function"]["name"] for t in (tools or [])))
        return next(script, {"content": "Done."})

    with tempfile.TemporaryDirectory() as d, patch("agent.llm_backend.chat", chat):
        rec = live_lib.run_live_flight("pd", imagine=False, rep=0, out_dir=Path(d), verbose=False)
        path = live_lib.record_path(Path(d), "pd", False, 0)
        check("record written", path.exists() and json.loads(path.read_text())["scenario"] == "pd")
    check("router pick recorded", rec["specialist"] == "geometer")
    check("no error", rec["error"] is None)
    check("set_controller applied", rec["final_settings"]["wL_pos"] == 60.0 and rec["reconfigurations"] == 1)
    check("first checkpoint at 60 s", abs(rec["checkpoints"][0]["t"] - 60.0) < 1e-6)
    check("second next_s clamped to 20", rec["checkpoints"][1]["next_s"] == 20.0)
    check("flight finished", rec["t_end_s"] > 0 and rec["d_BL_min"] is not None)
    tools = set(seen_tools[0])
    check("exact live tool set", tools == {"set_controller", "continue_flight", "hcw_propagate",
                                           "analyze_geometry", "mpc_solve", "safety_check"})
    check("caveman not a tool", "caveman_mode" not in tools)
    check("live system prompt used", "You supervise a Bandit" in seen_text[0])
    check("live bias used", "Use hcw_propagate on the current states" in seen_text[0])
    check("unknown tool counted", rec["unknown_tool_calls"] == 1)
    check("tool trace", any(t["tool"] == "set_controller" and t["ok"] for t in rec["tool_trace"]))
    check("outcome field", rec["outcome"] in ("capture", "timeout") and rec["router_turns"] == 1)
    check("oracle-sim skills absent", not (tools & FORBIDDEN))
    check("imagine absent in the off arm", "imagine" not in tools)
    check("arm and enable flag", rec["arm"] == "live" and rec["imagine_enabled"] is False)

    # Flow 2: a model that never continues: per-checkpoint cap forces progress,
    # the total turn cap ends the conversation, the driver finishes the flight.
    def chatty(model, messages, tools=None):
        if "ROUTER" in messages[0]["content"]:
            return {"content": "tuner"}
        seen2.append(sorted(t["function"]["name"] for t in (tools or [])))
        return call("hcw_propagate", {"state": [100, 0, 0, 0, 0, 0], "duration": 10})
    seen2 = []

    with tempfile.TemporaryDirectory() as d, patch("agent.llm_backend.chat", chatty):
        rec2 = live_lib.run_live_flight("pd", imagine=True, rep=1, out_dir=Path(d), total_turns=12,
                                        verbose=False)
    check("auto-continue fired", rec2["auto_continues"] >= 1)
    check("flight finished despite chatty model", rec2["t_end_s"] > 0)
    check("imagine offered", "imagine" in seen2[0])
    check("llm_turns == 12", rec2["llm_turns"] == 12)
    check("flight terminal", rec2["t_end_s"] > 0 and rec2["outcome"] in ("capture", "timeout"))
    check("imagine arm named", rec2["arm"] == "live_imagine" and rec2["imagine_enabled"] is True)

    # Flow 3: LLM server down -> infra error recorded by class name.
    def down(model, messages, tools=None):
        raise urllib.error.URLError("connection refused")

    with tempfile.TemporaryDirectory() as d, patch("agent.llm_backend.chat", down):
        rec3 = live_lib.run_live_flight("pd", imagine=False, rep=2, out_dir=Path(d), verbose=False)
        check("flow3 record written", live_lib.record_path(Path(d), "pd", False, 2).exists())
    check("flow3 flight finished", rec3["t_end_s"] > 0)
    check("infra error recorded", (rec3["error"] or "").startswith("URLError"))

    # Flow 4: recording itself fails (flight.finish raises) -> minimal record with
    # an `error` field is still written; an earlier agent error is joined in.
    def quiet(model, messages, tools=None):
        if "ROUTER" in messages[0]["content"]:
            return {"content": "geometer"}
        return {"content": "Done."}

    for label, chat_fn, prior in (("clean agent", quiet, None), ("agent also failed", down, "URLError")):
        with tempfile.TemporaryDirectory() as d, patch("agent.llm_backend.chat", chat_fn), \
                patch.object(Flight, "finish", side_effect=RuntimeError("finish blew up")):
            rec4 = live_lib.run_live_flight("pd", imagine=False, rep=3, out_dir=Path(d), verbose=False)
            p4 = live_lib.record_path(Path(d), "pd", False, 3)
            on_disk = json.loads(p4.read_text()) if p4.exists() else None
        check(f"flow4 ({label}): minimal record written", on_disk is not None and on_disk["scenario"] == "pd"
              and on_disk["rep"] == 3 and on_disk["arm"] == "live")
        check(f"flow4 ({label}): error field names the failure",
              "RuntimeError: finish blew up" in (rec4["error"] or "") and on_disk["error"] == rec4["error"])
        check(f"flow4 ({label}): record is minimal", "checkpoints" not in rec4 and "outcome" not in rec4
              and rec4["turn_cap"] == live_lib.TOTAL_TURNS)
        if prior:
            check("flow4: prior error joined", (rec4["error"] or "").startswith(prior) and " | " in rec4["error"])

    check("system prompt restored", loop_mod._SYSTEM_PROMPT == ORIG_PROMPT)
    check("on_llm_turn restored", loop_mod.on_llm_turn is ORIG_HOOK)

    # Objective text identical to the config-only study, minus its last line.
    from experiments.study_lib import build_prompt as study_prompt
    sv = Flight(LiveSession("lqdg")).start_view()
    goal = live_lib.build_live_prompt("lqdg", sv, imagine=False)
    study_lines = study_prompt("lqdg", imagine=False).split("\n")
    shared = "\n".join(study_lines[:-1])
    check("goal starts with study prompt minus last line", goal.startswith(shared))
    check("study last line absent", "Find a controller configuration" not in goal)
    check("capture sentence removed", "Reaching 1 m captures" not in goal)
    check("live paragraph follows", goal[len(shared):].lstrip().startswith("The flight is paused"))
    sp = live_lib.live_system_prompt()
    check("system prompt: closing sign + u_prev", "positive when the distance is shrinking" in sp
          and "u_B_last" in sp and "guard_state" in sp)

    from live.analyze_live import ended_early
    cps = [{"t": 60.0}, {"t": 120.0}]
    check("ended_early: last checkpoint before end", ended_early({"checkpoints": cps, "t_end_s": 900.0}))
    check("ended_early: terminal checkpoint", not ended_early({"checkpoints": cps, "t_end_s": 120.0}))
    check("ended_early: cap hit", not ended_early({"checkpoints": cps + [{"t": 900.0, "auto": "cap"}],
                                                   "t_end_s": 900.0}))
    check("ended_early: n >= cap", not ended_early({"checkpoints": cps, "checkpoint_cap": 2, "t_end_s": 900.0}))

    print("\nALL PASS" if not fails else f"\n{fails} FAILED")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
