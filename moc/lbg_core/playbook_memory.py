"""
Playbook memory: persists winning configurations across agent invocations.
JSON file, append-only with simple deduplication by signature.

The on-disk path is `playbook.json` in the current working directory by
default. Override by exporting `PLAYBOOK_PATH=...` in the environment
(useful for tests).
"""
from __future__ import annotations
import json
import os
from dataclasses import dataclass, asdict
from pathlib import Path


def _playbook_path() -> Path:
    return Path(os.environ.get("PLAYBOOK_PATH", "playbook.json"))


@dataclass
class PlaybookEntry:
    """One recorded win: the goal, guard policy, winning config, and its metrics."""
    goal: str                         # original user goal
    guard_policy: str
    success_metrics: dict             # d_BL_min, d_BG_min, score, n_iterations
    winning_config: dict              # Params overrides + waypoints
    specialist_used: str              # which specialist won
    notes: str = ""                   # free-form


def load_playbook() -> list[PlaybookEntry]:
    """Load all playbook entries from disk; returns ``[]`` if missing or unreadable."""
    path = _playbook_path()
    if not path.exists():
        return []
    try:
        raw = json.loads(path.read_text())
        return [PlaybookEntry(**e) for e in raw]
    except Exception:
        return []


def save_entry(entry: PlaybookEntry) -> None:
    """Append one entry to the on-disk playbook (load, append, rewrite)."""
    entries = load_playbook()
    entries.append(entry)
    _playbook_path().write_text(json.dumps(
        [asdict(e) for e in entries], indent=2
    ))


def query_playbook(guard_policy: str, max_results: int = 3) -> list[PlaybookEntry]:
    """Return prior wins matching the guard policy, most recent first."""
    entries = load_playbook()
    matches = [e for e in entries if e.guard_policy == guard_policy]
    return list(reversed(matches))[:max_results]


def format_for_prompt(entries: list[PlaybookEntry]) -> str:
    """Render playbook entries as text the agent can read in its system prompt."""
    if not entries:
        return ""
    lines = ["Past winning configurations against this Guard class:"]
    for e in entries:
        d_bl = e.success_metrics.get("d_BL_min")
        d_bg = e.success_metrics.get("d_BG_min")
        d_bl_s = f"{d_bl:.2f}" if isinstance(d_bl, (int, float)) else str(d_bl)
        d_bg_s = f"{d_bg:.2f}" if isinstance(d_bg, (int, float)) else str(d_bg)
        lines.append(
            f"  - For goal '{e.goal[:80]}': "
            f"d_BL_min={d_bl_s}m, "
            f"d_BG_min={d_bg_s}m. "
            f"Won via {e.specialist_used} using config: "
            f"{json.dumps(e.winning_config)[:200]}"
        )
    return "\n".join(lines)


# =============================================================================
# REASONING PLAYBOOK  (the upgraded, transfer-oriented memory)
# -----------------------------------------------------------------------------
# Unlike the legacy PlaybookEntry above (which stores a winning config keyed to a
# guard policy and supports only retrieval/replay), a ReasoningEntry stores the
# DISTILLED, TRANSFERABLE causal story of a past solve so the agent can reason BY
# ANALOGY about a *new* scenario it has never solved.
#
# The four natural-language fields (failure_mode_observed / binding_constraint /
# winning_tactic / transfer_note) are reasoning the LLM reads and reasons FROM;
# winning_config is retained ONLY as an optional warm-start seed.
#
# Storage is a SEPARATE on-disk file (REASONING_PLAYBOOK_PATH, default
# `reasoning_playbook.json`) so the legacy playbook.json is never touched.
# =============================================================================

REASONING_PLAYBOOK_ENV = "REASONING_PLAYBOOK_PATH"


def _reasoning_path(path: str | Path | None = None) -> Path:
    if path is not None:
        return Path(path)
    return Path(os.environ.get(REASONING_PLAYBOOK_ENV, "reasoning_playbook.json"))


@dataclass
class ReasoningEntry:
    """One DISTILLED solve: transferable reasoning + a warm-start config.

    Fields:
      entry_id:            unique id, e.g. "lqdg_defender_easy#0".
      train_scenario:      provenance; the TRAIN scenario this was distilled from.
                           The builder wall-enforces this is in the train set.
      scenario_signature:  what KIND of problem this was (guard_type, guard_kwargs,
                           interposition, geometry, difficulty_hint) — used for
                           similarity-ranked retrieval.
      entry_type:          "success" (a feasible solve, distilled into how-to-win
                           reasoning) or "failure" (a valuable NON-feasible
                           near-miss, distilled into a cautionary lesson). For a
                           failure entry, ``winning_tactic`` holds an explicitly
                           UNTESTED corrective hypothesis and ``winning_config`` is
                           the near-miss region to adjust AWAY from — never a
                           warm-start seed.
      failure_mode_observed / binding_constraint / winning_tactic / transfer_note:
                           the transferable natural-language reasoning (LLM-authored).
      key_params:          knobs that mattered -> {direction, approx, why}.
      winning_config:      the 10 BOUNDS params (warm-start seed for success;
                           near-miss region for failure).
      evidence:            {d_BL_min, d_BG_min, sims_to_feasible, specialist,
                           failure_axis?, margin?}.
    """
    entry_id: str
    train_scenario: str
    scenario_signature: dict
    failure_mode_observed: str
    binding_constraint: str
    winning_tactic: str
    key_params: dict
    transfer_note: str
    winning_config: dict
    evidence: dict
    entry_type: str = "success"


def load_reasoning_playbook(path: str | Path | None = None) -> list[ReasoningEntry]:
    """Load all reasoning entries; returns ``[]`` if missing or unreadable."""
    p = _reasoning_path(path)
    if not p.exists():
        return []
    try:
        raw = json.loads(p.read_text())
        return [ReasoningEntry(**e) for e in raw]
    except Exception:
        return []


def save_reasoning_entry(entry: ReasoningEntry,
                         path: str | Path | None = None,
                         allowed_train: list[str] | set[str] | None = None) -> None:
    """Append one reasoning entry to disk.

    THE WALL: if ``allowed_train`` is provided, an entry whose ``train_scenario``
    is not in it is REFUSED with a ValueError. The playbook builder always passes
    the explicit train-set list, so a test (held-out) scenario can never leak
    into the frozen playbook. Passing ``allowed_train=None`` bypasses the check
    and is reserved for non-experimental callers.
    """
    if allowed_train is not None and entry.train_scenario not in set(allowed_train):
        raise ValueError(
            f"WALL VIOLATION: refusing to save reasoning entry for "
            f"{entry.train_scenario!r}, which is not in the train set "
            f"{sorted(allowed_train)}. Held-out scenarios must never enter the "
            f"frozen playbook."
        )
    entries = load_reasoning_playbook(path)
    entries.append(entry)
    _reasoning_path(path).write_text(json.dumps([asdict(e) for e in entries], indent=2))


# Broad guard families: members within a family share solution structure even
# when the exact guard_type / kwargs differ. Used by the similarity ranker so a
# held-out scenario with no exact guard match still retrieves nearby reasoning.
_GUARD_FAMILY = {
    "pd": "pd",
    "lqdg": "lqdg",
    "lqdg_defender": "lqdg",
    "lqdg_hybrid": "lqdg",
    "hj_reachability": "lqdg",
}


def signature_similarity(a: dict, b: dict) -> float:
    """Heuristic relevance of signature ``b`` to query signature ``a`` (higher =
    more relevant). Exact guard_type dominates; same family is a weaker signal;
    closeness in interposition (alpha) and matching geometry refine it."""
    score = 0.0
    ga, gb = a.get("guard_type"), b.get("guard_type")
    if ga and gb and ga == gb:
        score += 3.0
    if _GUARD_FAMILY.get(ga) and _GUARD_FAMILY.get(ga) == _GUARD_FAMILY.get(gb):
        score += 1.0
    ia, ib = a.get("interposition"), b.get("interposition")
    if isinstance(ia, (int, float)) and isinstance(ib, (int, float)):
        score -= 1.5 * abs(float(ia) - float(ib))
    if a.get("geometry") and a.get("geometry") == b.get("geometry"):
        score += 0.5
    return score


def query_reasoning(signature: dict, k: int = 3, k_failure: int = 2,
                    path: str | Path | None = None) -> list[ReasoningEntry]:
    """Return reasoning entries most relevant to ``signature``, ranked by
    :func:`signature_similarity` (descending): up to ``k`` SUCCESS entries plus
    up to ``k_failure`` FAILURE (cautionary) entries. Retrieval is by similarity,
    NOT exact match, so a novel scenario still surfaces the nearest related
    reasoning to adapt from — and the nearest cautionary lessons to avoid."""
    entries = load_reasoning_playbook(path)
    if not entries:
        return []

    def _rank(es: list[ReasoningEntry]) -> list[ReasoningEntry]:
        return sorted(
            es,
            key=lambda e: signature_similarity(signature, e.scenario_signature),
            reverse=True,
        )

    success = _rank([e for e in entries if e.entry_type != "failure"])[:k]
    failure = _rank([e for e in entries if e.entry_type == "failure"])[:k_failure]
    return success + failure


def _format_key_params(e: "ReasoningEntry") -> str | None:
    if not e.key_params:
        return None
    return "; ".join(
        f"{k}={v.get('direction', '?')} (~{v.get('approx', '?')}): {v.get('why', '')}"
        if isinstance(v, dict) else f"{k}={v}"
        for k, v in e.key_params.items()
    )


def format_reasoning_for_prompt(entries: list[ReasoningEntry]) -> str:
    """Render reasoning entries as analogical MATERIAL for the agent — explicitly
    framed as something to reason FROM and adapt, not a config to auto-apply.

    SUCCESS entries (how related problems were solved) and FAILURE entries (what
    nearly worked but failed, and why) are rendered as two separate blocks so the
    agent reads cautionary lessons as WARNINGS, not as configs to copy."""
    if not entries:
        return ""
    success = [e for e in entries if e.entry_type != "failure"]
    failure = [e for e in entries if e.entry_type == "failure"]
    lines: list[str] = []

    if success:
        lines += [
            "REASONING MATERIAL FROM RELATED PAST SOLVES (different scenarios — "
            "ADAPT, do not blindly copy):",
            "You have solved related problems before. Below is the distilled "
            "reasoning from those solves. The current scenario is NOT one of them; "
            "use these as analogies — judge which insights transfer to the geometry "
            "and guard you face now, and adapt the parameters accordingly. The "
            "configs are candidate STARTING POINTS you may adjust or reject.",
        ]
        for e in success:
            sig = e.scenario_signature
            lines.append(
                f"\n- Past SOLVE [{e.train_scenario}] "
                f"(guard={sig.get('guard_type')}, kwargs={json.dumps(sig.get('guard_kwargs', {}))}, "
                f"geometry={sig.get('geometry')}):"
            )
            lines.append(f"    failure mode observed : {e.failure_mode_observed}")
            lines.append(f"    binding constraint    : {e.binding_constraint}")
            lines.append(f"    winning tactic        : {e.winning_tactic}")
            kp = _format_key_params(e)
            if kp:
                lines.append(f"    key params            : {kp}")
            lines.append(f"    when it transfers     : {e.transfer_note}")
            ev = e.evidence or {}
            lines.append(
                f"    result                : d_BL_min={ev.get('d_BL_min')}m, "
                f"d_BG_min={ev.get('d_BG_min')}m in {ev.get('sims_to_feasible')} sims"
            )
            lines.append(
                f"    candidate warm-start  : {json.dumps(e.winning_config)[:300]}"
            )

    if failure:
        if lines:
            lines.append("")
        lines += [
            "CAUTIONARY LESSONS FROM RELATED PAST RUNS THAT FAILED (what nearly "
            "worked but did NOT reach feasibility — treat as WARNINGS, not configs "
            "to copy):",
            "Each lesson below comes from a related scenario where an approach "
            "missed the mission on ONE axis (either it closed on the Lady but cut "
            "the Guard keep-out, or it stayed safe but never closed). The "
            "corrective hypothesis is UNTESTED — use it to avoid repeating the "
            "mistake, and adjust AWAY from the near-miss config rather than seeding "
            "from it.",
        ]
        for e in failure:
            sig = e.scenario_signature
            ev = e.evidence or {}
            lines.append(
                f"\n- Past FAILURE [{e.train_scenario}] "
                f"(guard={sig.get('guard_type')}, kwargs={json.dumps(sig.get('guard_kwargs', {}))}, "
                f"geometry={sig.get('geometry')}; missed on {ev.get('failure_axis', '?')}):"
            )
            lines.append(f"    failure mode observed : {e.failure_mode_observed}")
            lines.append(f"    binding constraint    : {e.binding_constraint}")
            lines.append(f"    corrective hypothesis : {e.winning_tactic}  [UNTESTED]")
            kp = _format_key_params(e)
            if kp:
                lines.append(f"    key params            : {kp}")
            lines.append(f"    when this caution applies : {e.transfer_note}")
            lines.append(
                f"    near-miss result      : d_BL_min={ev.get('d_BL_min')}m, "
                f"d_BG_min={ev.get('d_BG_min')}m (NOT feasible)"
            )
            lines.append(
                f"    near-miss region (adjust AWAY from) : {json.dumps(e.winning_config)[:300]}"
            )

    return "\n".join(lines)
