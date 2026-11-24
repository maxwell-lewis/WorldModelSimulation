#!/usr/bin/env python
"""
Build the FROZEN reasoning playbook from TRAIN scenarios only.

THE WALL (enforced here AND in playbook_memory.save_reasoning_entry):
  - This builder takes an explicit --train list and iterates ONLY over it.
  - It refuses to reflect on / save an entry for any scenario not in that list.
  - Test (held-out) scenarios are never touched, so they cannot leak into the
    frozen playbook.

For each train scenario it:
  1. Solves the scenario COLD with the agent (no reasoning injected), reusing the
     study_lib enforcement (scenario pinning, sim accounting, 50-sim/30-turn cap).
     Retries up to --reps-per-train times and keeps the best feasible solve.
  2. Extracts the best feasible 10-param config + evidence and the diagnostics.
  3. Calls the R1 REFLECTION step to distill transferable reasoning.
  4. Writes a ReasoningEntry to the frozen playbook (wall-checked).

Side outputs:
  - <out>/reasoning_playbook_frozen.json : the frozen reasoning playbook.
  - <out>/train_best_configs.json        : {scenario: winning_config}, the
                                           agent-banked train configs reused by
                                           the BO-warm control and the 2B screen.
  - <out>/build_log.json                 : per-scenario build provenance.

Usage:
  python experiments/build_playbook.py --reps-per-train 2 --build-specialist tuner
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from oracle.evaluate import SCENARIOS
from lbg_core.playbook_memory import ReasoningEntry, save_reasoning_entry
from experiments.transfer_scenarios import TRAIN_SCENARIOS, make_signature
from experiments.transfer_lib import (
    run_transfer_agent, _best_feasible_config, _collect_diagnostics,
    _best_valuable_failure,
)
from agent.reflection import reflect_on_run


def _guard_summary(scenario_name: str) -> str:
    scen = SCENARIOS[scenario_name]
    return (f"guard_policy={scen['guard_policy']}, "
            f"kwargs={json.dumps(scen.get('guard_policy_kwargs', {}))}")


def build_one(scenario_name: str, reps: int, sim_cap: int, turn_cap: int,
              build_specialist: str | None, reasoning_path: Path,
              train_set: list[str]) -> dict:
    """Solve one train scenario, reflect, and save a ReasoningEntry. Returns
    build provenance for the log."""
    best_cfg = None
    best_ev = None
    best_diag: list[str] = []
    best_trace: list[dict] = []
    sims_used = []
    all_traces: list[list[dict]] = []   # every rep's full trace (for failure mining)
    all_diags: list[list[str]] = []     # per-rep diagnostics, aligned to all_traces
    for rep in range(reps):
        print(f"  [build] {scenario_name} solve attempt rep={rep} ...", flush=True)
        record, rec, llm_trace = run_transfer_agent(
            scenario_name, condition="agent_build", rep=rep,
            sim_cap=sim_cap, turn_cap=turn_cap,
            force_specialist=build_specialist, verbose=False,
        )
        sims_used.append(record["sims"])
        all_traces.append(rec.trace)
        all_diags.append(_collect_diagnostics(llm_trace))
        cfg, ev = _best_feasible_config(rec)
        print(f"     -> reached_feasible={record['reached_feasible']} "
              f"sims={record['sims']} best_dBL={record['final_best_d_BL_min']}",
              flush=True)
        if cfg is not None and (best_ev is None or ev["d_BL_min"] < best_ev["d_BL_min"]):
            best_cfg, best_ev = cfg, ev
            best_diag = _collect_diagnostics(llm_trace)
            best_ev["specialist"] = record["specialist"]
            best_trace = rec.trace

    sig = make_signature(scenario_name)
    guard_summary = _guard_summary(scenario_name)
    prov: dict = {"scenario": scenario_name, "sims_used": sims_used}

    # --- SUCCESS entry: the feasible solve, distilled into how-to-win reasoning ---
    if best_cfg is None:
        print(f"  [build] WARNING: {scenario_name} never reached feasibility in "
              f"{reps} attempt(s); no success entry.", flush=True)
        prov["status"] = "no_feasible_solve"
    else:
        print(f"  [build] reflecting on {scenario_name} SUCCESS (R1) ...", flush=True)
        reasoning = reflect_on_run(
            scenario_signature=sig, guard_summary=guard_summary,
            sim_trace=best_trace, winning_config=best_cfg,
            evidence=best_ev, diagnostics=best_diag, mode="success",
        )
        entry = ReasoningEntry(
            entry_id=f"{scenario_name}#0",
            train_scenario=scenario_name,
            scenario_signature=sig,
            failure_mode_observed=reasoning.get("failure_mode_observed", ""),
            binding_constraint=reasoning.get("binding_constraint", ""),
            winning_tactic=reasoning.get("winning_tactic", ""),
            key_params=reasoning.get("key_params", {}),
            transfer_note=reasoning.get("transfer_note", ""),
            winning_config=best_cfg,
            evidence=best_ev,
            entry_type="success",
        )
        # THE WALL: refuses if scenario_name not in train_set.
        save_reasoning_entry(entry, path=reasoning_path, allowed_train=train_set)
        print(f"  [build] saved SUCCESS entry for {scenario_name} "
              f"(d_BL={best_ev['d_BL_min']:.3g}m, sims_to_feasible={best_ev['sims_to_feasible']})",
              flush=True)
        prov["status"] = "ok" if "reflection_error" not in reasoning else "ok_reflection_error"
        prov["winning_config"] = best_cfg
        prov["evidence"] = best_ev
        prov["reflection_error"] = reasoning.get("reflection_error")

    # --- FAILURE entry: the most instructive one-axis near-miss, if any ---
    fail_cfg, fail_ev, fail_ti = _best_valuable_failure(all_traces)
    if fail_cfg is not None:
        print(f"  [build] reflecting on {scenario_name} FAILURE near-miss (R1): "
              f"d_BL={fail_ev['d_BL_min']:.3g} d_BG={fail_ev['d_BG_min']:.3g} "
              f"({fail_ev['failure_axis']}) ...", flush=True)
        f_reasoning = reflect_on_run(
            scenario_signature=sig, guard_summary=guard_summary,
            sim_trace=all_traces[fail_ti], winning_config=fail_cfg,
            evidence=fail_ev, diagnostics=all_diags[fail_ti], mode="failure",
        )
        fail_entry = ReasoningEntry(
            entry_id=f"{scenario_name}#fail0",
            train_scenario=scenario_name,
            scenario_signature=sig,
            failure_mode_observed=f_reasoning.get("failure_mode_observed", ""),
            binding_constraint=f_reasoning.get("binding_constraint", ""),
            winning_tactic=f_reasoning.get("winning_tactic", ""),
            key_params=f_reasoning.get("key_params", {}),
            transfer_note=f_reasoning.get("transfer_note", ""),
            winning_config=fail_cfg,
            evidence=fail_ev,
            entry_type="failure",
        )
        save_reasoning_entry(fail_entry, path=reasoning_path, allowed_train=train_set)
        print(f"  [build] saved FAILURE (cautionary) entry for {scenario_name}.",
              flush=True)
        prov["failure_entry"] = {"evidence": fail_ev,
                                 "reflection_error": f_reasoning.get("reflection_error")}
    else:
        print(f"  [build] no valuable one-axis near-miss for {scenario_name}; "
              f"no failure entry.", flush=True)
        prov["failure_entry"] = None

    if "status" not in prov:
        prov["status"] = "ok"
    return prov


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", nargs="*", default=TRAIN_SCENARIOS,
                    help="Train scenarios to build the playbook from.")
    ap.add_argument("--reps-per-train", type=int, default=2)
    ap.add_argument("--sim-cap", type=int, default=50)
    ap.add_argument("--turn-cap", type=int, default=30)
    ap.add_argument("--build-specialist", default=None,
                    choices=[None, "tactician", "tuner", "geometer"],
                    help="Force a specialist for the build solves (default: router).")
    ap.add_argument("--out", default=str(ROOT / "results" / "transfer"))
    args = ap.parse_args()

    # WALL: the builder only ever sees train scenarios.
    train = list(args.train)
    leaked = [s for s in train if s not in SCENARIOS]
    if leaked:
        raise SystemExit(f"Unknown train scenarios: {leaked}")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    reasoning_path = out_dir / "reasoning_playbook_frozen.json"
    if reasoning_path.exists():
        reasoning_path.unlink()   # build fresh

    print(f"[build] train set = {train}")
    print(f"[build] frozen playbook -> {reasoning_path}")

    log = []
    train_configs = {}
    for scen in train:
        prov = build_one(scen, args.reps_per_train, args.sim_cap, args.turn_cap,
                         args.build_specialist, reasoning_path, train)
        log.append(prov)
        if prov.get("winning_config"):
            train_configs[scen] = prov["winning_config"]

    (out_dir / "train_best_configs.json").write_text(json.dumps(train_configs, indent=2))
    (out_dir / "build_log.json").write_text(json.dumps(log, indent=2, default=str))
    print(f"\n[build] done. {len(train_configs)}/{len(train)} train scenarios "
          f"produced a feasible config + entry.")
    print(f"[build] train configs -> {out_dir / 'train_best_configs.json'}")


if __name__ == "__main__":
    main()
