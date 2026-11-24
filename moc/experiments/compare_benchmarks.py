"""
Load multiple benchmark JSON files (one per forced specialist) and produce
a comparison table: rows = scenarios, columns = (baseline, tactician,
tuner, geometer), cells = (succeeded, d_BL_min, d_BG_min, n_turns).

Usage:
  python compare_benchmarks.py benchmark_results.json benchmark_results_tactician.json benchmark_results_tuner.json benchmark_results_geometer.json
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path


def _extract_metrics(entry: dict) -> dict:
    """Pull the relevant fields out of a benchmark entry."""
    sim = entry.get("last_sim_result") or {}
    return {
        "succeeded": entry.get("succeeded", "?"),
        "d_BL": sim.get("d_BL_min"),
        "d_BG": sim.get("d_BG_min"),
        "score": sim.get("score"),
        "turns": entry.get("n_assistant_turns"),
        "elapsed_s": entry.get("elapsed_s"),
    }


def _label_for_file(path: Path, entries: list[dict]) -> str:
    """Pick a column label based on what the file contains."""
    forced = None
    used_pb = None
    for e in entries:
        if e.get("agent") == "mixture":
            forced = e.get("forced_specialist")
            used_pb = e.get("used_playbook")
            break
    pb_suffix = ""
    if used_pb is False:
        pb_suffix = " (no PB)"
    elif "nopb" in path.stem:
        pb_suffix = " (no PB)"
    if forced:
        return f"mixture[{forced}]{pb_suffix}"
    # Fall back to filename hint
    stem = path.stem
    for n in ("tactician", "tuner", "geometer"):
        if n in stem:
            return f"mixture[{n}]{pb_suffix}"
    return f"mixture[router]{pb_suffix}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+", help="JSON files to compare")
    args = ap.parse_args()

    all_data: dict[str, dict[str, dict]] = {}
    # all_data[scenario][column] -> metrics dict

    columns = []
    for fpath in args.files:
        path = Path(fpath)
        entries = json.loads(path.read_text())

        mix_label = _label_for_file(path, entries)

        # The first file's "baseline" entries are kept; subsequent files'
        # baselines are ignored as redundant.
        if "baseline" not in columns:
            columns.append("baseline")
        if mix_label not in columns:
            columns.append(mix_label)

        for entry in entries:
            scen = entry.get("scenario", "?")
            col = "baseline" if entry.get("agent") == "baseline" else mix_label
            all_data.setdefault(scen, {})[col] = _extract_metrics(entry)

    # Render the table
    print(f"\n{'scenario':<35s}", end="")
    for col in columns:
        print(f"{col:>26s}", end="")
    print()
    print("-" * (35 + 26 * len(columns)))

    for scen, row in all_data.items():
        print(f"{scen:<35s}", end="")
        for col in columns:
            m = row.get(col, {})
            if not m:
                print(f"{'—':>26s}", end="")
                continue
            d_bl = m.get("d_BL")
            d_bg = m.get("d_BG")
            ok = "✓" if m.get("succeeded") is True else " "
            cell = f"{ok} {d_bl:.0f}/{d_bg:.0f}" if d_bl is not None else "ERR"
            print(f"{cell:>26s}", end="")
        print()
    print()
    print("Cells: <succeeded?> <d_BL_min>m / <d_BG_min>m")


if __name__ == "__main__":
    main()
