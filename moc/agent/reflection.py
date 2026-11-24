"""
Post-run REFLECTION: distill a successful train solve into transferable reasoning.

After the agent solves a TRAIN scenario, :func:`reflect_on_run` calls an LLM
(the local Ollama model, ``agent.llm_backend``; thinking enabled) with the
run's trace — the ordered simulation attempts (config -> metrics), any
diagnose_run outputs, and the winning config — and asks it to produce the four
transferable reasoning fields + key_params of a ReasoningEntry.

The scenario_signature, winning_config, evidence and train_scenario are filled
programmatically by the caller (the playbook builder); the LLM only authors the
reasoning. Output is strict JSON, validated, with one retry.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from . import llm_backend
from .registry import parse_skill_md


REFLECTION_MODEL = llm_backend.DEFAULT_MODEL


def _caveman_directive() -> str:
    """Shared caveman_mode directive (skills/caveman_mode/SKILL.md body),
    applied to the prose values of the reflection JSON; empty if unreadable."""
    md = Path(__file__).resolve().parent.parent / "skills" / "caveman_mode" / "SKILL.md"
    try:
        _, body = parse_skill_md(md.read_text(encoding="utf-8"))
    except Exception:
        return ""
    return (
        "\n\nMANDATORY DIRECTIVE (caveman_mode) — apply to every JSON string "
        "value you write (keys and structure stay exactly as specified):\n"
        + body.strip()
    )

_REQUIRED_KEYS = [
    "failure_mode_observed", "binding_constraint",
    "winning_tactic", "key_params", "transfer_note",
]

_LBG_PREAMBLE = (
    "In LBG, a Bandit spacecraft must reach within 5 m of a static Lady while "
    "keeping its distance from an adversarial Guard >= 80 m, controlling ONLY 10 "
    "MPC/CBF parameters (wL_pos, wL_vel, wU, wKOZ, terminal_factor, gammaK, Kkoz, "
    "buffer_extra, cbf_k0, cbf_k1). "
)

_SYSTEM = (
    "You are a controls-research analyst distilling a SOLVED Lady-Bandit-Guard "
    "(LBG) run into transferable insight. " + _LBG_PREAMBLE + "You are "
    "given the full solve trace: failed/intermediate attempts (config -> resulting "
    "d_BL_min / d_BG_min / feasible), any diagnostics, and the winning config.\n\n"
    "Produce the CAUSAL STORY of why the winning approach worked, phrased "
    "generally enough to guide a DIFFERENT but related scenario (a different guard "
    "alpha, a firmer guard, or a guard interposed on the Bandit->Lady line). Do "
    "NOT merely restate numbers — explain the MECHANISM. Be explicit about when "
    "the lesson would NOT transfer.\n\n"
    "Output STRICT JSON (no markdown, no code fences) with EXACTLY these keys:\n"
    '  "failure_mode_observed": str  — what went wrong in early attempts and why.\n'
    '  "binding_constraint": str     — the real limiting factor (e.g. closing '
    "velocity into the keep-out vs lateral position).\n"
    '  "winning_tactic": str         — what change fixed it and WHY (causal).\n'
    '  "key_params": object          — map of param_name -> {"direction": '
    '"high"|"low"|"moderate", "approx": number, "why": str}; include ONLY knobs '
    "that actually mattered.\n"
    '  "transfer_note": str          — when this generalizes vs. when it would '
    "break (name the geometry/guard regimes).\n"
) + _caveman_directive()

# Cautionary-lesson distillation for a run that did NOT reach feasibility but
# came close on one axis (a "valuable failure"). Same output keys, but the
# semantics shift: winning_tactic becomes an explicitly UNTESTED corrective
# hypothesis, and transfer_note says when the CAUTION applies.
_SYSTEM_FAILURE = (
    "You are a controls-research analyst distilling a FAILED but INSTRUCTIVE "
    "Lady-Bandit-Guard (LBG) run into a transferable cautionary lesson. "
    + _LBG_PREAMBLE +
    "This run did NOT reach the mission objective: its best attempt missed "
    "feasibility on ONE axis — either it closed on the Lady (d_BL <= 5 m) but cut "
    "inside the Guard keep-out (d_BG < 80 m), or it stayed safe (d_BG >= 80 m) but "
    "never closed (d_BL > 5 m). You are given the run trace (config -> d_BL_min / "
    "d_BG_min / feasible), any diagnostics, and the best NEAR-MISS config plus "
    "which axis it failed on.\n\n"
    "Explain the MECHANISM of the failure so a DIFFERENT but related scenario (a "
    "different guard alpha, a firmer guard, or a guard interposed on the "
    "Bandit->Lady line) can AVOID repeating it. Do not merely restate numbers.\n\n"
    "Output STRICT JSON (no markdown, no code fences) with EXACTLY these keys:\n"
    '  "failure_mode_observed": str  — what the run did and why it missed the '
    "objective on its failing axis.\n"
    '  "binding_constraint": str     — the real limiting factor the miss exposed '
    "(e.g. closing velocity into the keep-out vs lateral position).\n"
    '  "winning_tactic": str         — an explicitly UNTESTED corrective '
    "HYPOTHESIS: what change would likely fix it and WHY (causal). Begin with "
    '"Untested:".\n'
    '  "key_params": object          — map of param_name -> {"direction": '
    '"high"|"low"|"moderate", "approx": number, "why": str}; ONLY the knobs whose '
    "setting caused or would fix the miss.\n"
    '  "transfer_note": str          — when this CAUTION applies vs. when it is '
    "irrelevant (name the geometry/guard regimes).\n"
) + _caveman_directive()


def _format_attempts(sim_trace: list[dict], max_rows: int = 40) -> str:
    """Render the ordered simulation attempts (from study_lib Recorder.trace)."""
    rows = []
    for r in sim_trace[:max_rows]:
        cfg = r.get("config", {})
        cfg_s = ", ".join(f"{k}={_fmt(v)}" for k, v in cfg.items())
        rows.append(
            f"  sim {r.get('sim_idx')}: d_BL={_fmt(r.get('d_BL_min'))}m "
            f"d_BG={_fmt(r.get('d_BG_min'))}m feasible={r.get('feasible')} | {cfg_s}"
        )
    return "\n".join(rows) if rows else "  (no simulation attempts recorded)"


def _format_diagnostics(diagnostics: list[str], max_n: int = 6) -> str:
    if not diagnostics:
        return "  (none captured)"
    return "\n".join(f"  - {d[:400]}" for d in diagnostics[:max_n])


def _fmt(v) -> str:
    if isinstance(v, float):
        return f"{v:.4g}"
    return str(v)


def _validate(obj: dict) -> bool:
    if not isinstance(obj, dict):
        return False
    if any(k not in obj for k in _REQUIRED_KEYS):
        return False
    return isinstance(obj["key_params"], dict)


def _extract_json(text: str) -> dict | None:
    """Parse JSON, tolerating accidental ```json fences or surrounding prose."""
    if not text:
        return None
    s = text.strip()
    if s.startswith("```"):
        s = s.split("```", 2)[1]
        if s.startswith("json"):
            s = s[4:]
        s = s.strip()
    try:
        return json.loads(s)
    except Exception:
        # Last resort: grab the outermost {...}
        i, j = s.find("{"), s.rfind("}")
        if 0 <= i < j:
            try:
                return json.loads(s[i:j + 1])
            except Exception:
                return None
    return None


def reflect_on_run(scenario_signature: dict,
                   guard_summary: str,
                   sim_trace: list[dict],
                   winning_config: dict,
                   evidence: dict,
                   diagnostics: list[str] | None = None,
                   model: str = REFLECTION_MODEL,
                   max_tokens: int = 4000,
                   mode: str = "success") -> dict:
    """Distill one run into the four reasoning fields + key_params.

    ``mode="success"`` distills a feasible solve (how it was won). ``mode="failure"``
    distills a valuable NON-feasible near-miss into a cautionary lesson (the
    ``winning_config``/``evidence`` then describe the best near-miss and which axis
    it failed on; ``evidence`` should carry ``failure_axis`` and ``margin``).

    Returns a dict with keys failure_mode_observed / binding_constraint /
    winning_tactic / key_params / transfer_note. On repeated parse failure,
    returns a dict with a ``reflection_error`` marker (the caller decides whether
    to store it) rather than raising.
    """

    if mode == "failure":
        system = _SYSTEM_FAILURE
        user = (
            f"Scenario signature: {json.dumps(scenario_signature)}\n"
            f"Guard mechanism: {guard_summary}\n\n"
            f"Run attempts in order (config -> metrics):\n"
            f"{_format_attempts(sim_trace)}\n\n"
            f"Diagnostics observed during the run:\n"
            f"{_format_diagnostics(diagnostics or [])}\n\n"
            f"Best NEAR-MISS config: {json.dumps(winning_config)}\n"
            f"Near-miss result: d_BL_min={_fmt(evidence.get('d_BL_min'))}m, "
            f"d_BG_min={_fmt(evidence.get('d_BG_min'))}m — NOT feasible; "
            f"missed on the {evidence.get('failure_axis')} axis "
            f"(margin {_fmt(evidence.get('margin'))}).\n\n"
            f"Distill the transferable CAUTIONARY lesson now as strict JSON."
        )
    else:
        system = _SYSTEM
        user = (
            f"Scenario signature: {json.dumps(scenario_signature)}\n"
            f"Guard mechanism: {guard_summary}\n\n"
            f"Simulation attempts in order (config -> metrics):\n"
            f"{_format_attempts(sim_trace)}\n\n"
            f"Diagnostics observed during the run:\n"
            f"{_format_diagnostics(diagnostics or [])}\n\n"
            f"Winning config: {json.dumps(winning_config)}\n"
            f"Winning result: d_BL_min={_fmt(evidence.get('d_BL_min'))}m, "
            f"d_BG_min={_fmt(evidence.get('d_BG_min'))}m, "
            f"first feasible at sim #{evidence.get('sims_to_feasible')}.\n\n"
            f"Distill the transferable reasoning now as strict JSON."
        )

    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]

    last_text = ""
    for attempt in range(2):
        # max_tokens is kept in the signature for callers; Ollama bounds
        # the reply by num_ctx. Reflection is the one place thinking helps.
        prev = os.environ.get("MOC_THINK")
        os.environ["MOC_THINK"] = "1"
        try:
            last_text = llm_backend.chat(model, messages).get("content") or ""
        finally:
            if prev is None:
                os.environ.pop("MOC_THINK", None)
            else:
                os.environ["MOC_THINK"] = prev
        obj = _extract_json(last_text)
        if obj is not None and _validate(obj):
            return {
                "failure_mode_observed": str(obj["failure_mode_observed"]),
                "binding_constraint": str(obj["binding_constraint"]),
                "winning_tactic": str(obj["winning_tactic"]),
                "key_params": dict(obj["key_params"]),
                "transfer_note": str(obj["transfer_note"]),
            }
        # Retry with a corrective nudge.
        messages.append({"role": "assistant", "content": last_text})
        messages.append({
            "role": "user",
            "content": ("That was not valid JSON with the required keys. "
                        "Reply with ONLY the strict JSON object, no prose, no "
                        "code fences."),
        })

    return {
        "failure_mode_observed": "",
        "binding_constraint": "",
        "winning_tactic": "",
        "key_params": {},
        "transfer_note": "",
        "reflection_error": f"could not parse JSON after 2 attempts; last={last_text[:300]}",
    }
