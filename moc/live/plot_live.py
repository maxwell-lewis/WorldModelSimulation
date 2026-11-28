#!/usr/bin/env python
"""Figures for the live Opus flights (results/figures/live_*.png and .pdf).

  live_feasible   feasible fraction per arm, Wilson 95% interval
  live_pairs      closest approach to the Lady per blind start: no notes vs notes
  live_lawchange  feasible rate per notes edition on the law-change starts
  live_forced     distances over time on the starts where a known Guard law turns
                  into the unseen Lady-racer at 80 s, one line per notes edition

Reads the flight records (results/live_runs_claude_ic, live_runs_claude_blind)
and results/figures/live_forced_traces.json (1 Hz traces replayed from the
flights' state files). Run: .venv-live/bin/python live/plot_live.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from live.compare_models import KEEP_OUT_M, load, wilson  # noqa: E402

OUT = ROOT / "results" / "figures"
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"   # categorical slots 1-3, fixed order

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "font.size": 9, "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2,
    "ytick.color": INK2, "axes.edgecolor": GRID, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "legend.frameon": False, "pdf.fonttype": 42,
})


def save(fig, name: str) -> None:
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("written:", OUT / f"{name}.png")


def fig_feasible() -> None:
    groups = [
        ("Guard named, new starts", [
            ("No notes", "live_runs_claude_ic", "live_claude_ic"),
            ("Playbook (rules only)", "live_runs_claude_ic", "live_claude_ic_playbook"),
            ("Per-scenario notes", "live_runs_claude_ic", "live_claude_ic_notes")]),
        ("Guard hidden", [
            ("No notes", "live_runs_claude_blind", "live_claude_blind"),
            ("Universal notes, 1st edition", "live_runs_claude_blind", "live_claude_blind_notes"),
            ("1st edition + re-check rule", "live_runs_claude_blind", "live_claude_blind_v1w"),
            ("Universal notes, 2nd edition", "live_runs_claude_blind", "live_claude_blind_v2")]),
    ]
    rows = []
    for gname, arms in groups:
        for label, d, arm in arms:
            rs = load(d, arm)
            if rs:
                rows.append((gname, label, sum(bool(r["feasible"]) for r in rs), len(rs)))
    fig, ax = plt.subplots(figsize=(6.4, 0.42 * len(rows) + 1.3))
    y, ticks, last = 0.0, [], None
    for gname, label, k, n in rows:
        if gname != last:
            y += 0.9 if last else 0.0
            ax.text(-0.01, y - 0.62, gname, transform=ax.get_yaxis_transform(), ha="right",
                    va="center", fontsize=8.5, color=INK2, fontweight="bold")
            last = gname
        lo, hi = wilson(k, n)
        ax.barh(y, k / n, height=0.5, color=BLUE, linewidth=0)
        ax.plot([lo, hi], [y, y], color=INK, linewidth=1.0, solid_capstyle="butt")
        ax.text(1.03, y, f"{k}/{n}", va="center", ha="left", color=INK)
        ticks.append((y, label))
        y += 1.0
    ax.set_yticks([t for t, _ in ticks], [lab for _, lab in ticks])
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "25%", "50%", "75%", "100%"])
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Feasible flights (within 5 m of the Lady, Guard never inside 80 m); line = 95% interval")
    ax.set_title("Notes decide the flight, with the Guard named or hidden", loc="left", fontsize=10.5,
                 color=INK, pad=14)
    save(fig, "live_feasible")


def fig_pairs() -> None:
    no = {(r["scenario"], r["ic_seed"]): r for r in load("live_runs_claude_blind", "live_claude_blind")}
    yes = {(r["scenario"], r["ic_seed"]): r for r in load("live_runs_claude_blind", "live_claude_blind_notes")}
    keys = sorted(set(no) & set(yes), key=lambda k: yes[k]["d_BL_min"] - 1e-3 * no[k]["d_BL_min"])
    fig, ax = plt.subplots(figsize=(6.4, 0.3 * len(keys) + 1.6))
    for i, k in enumerate(keys):
        a, b = no[k], yes[k]
        ax.plot([a["d_BL_min"], b["d_BL_min"]], [i, i], color=GRID, linewidth=1.4, zorder=1)
        for r, col in ((a, ORANGE), (b, BLUE)):
            breach = r["d_BG_min"] < KEEP_OUT_M
            ax.scatter(r["d_BL_min"], i, s=46, marker="X" if breach else "o", color=col,
                       edgecolors=SURFACE, linewidths=1.0, zorder=3)
    ax.axvline(5.0, color=INK2, linewidth=0.8, linestyle=(0, (3, 3)))
    ax.text(5.6, -0.75, "5 m bar", ha="left", va="center", color=INK2, fontsize=8)
    ax.set_xscale("log")
    ax.set_xlim(0.1, 300)
    ax.set_xticks([0.1, 1, 10, 100], ["0.1", "1", "10", "100"])
    ax.set_yticks(range(len(keys)), [f"{s}  s{seed}" for s, seed in keys], fontsize=8)
    ax.set_ylim(len(keys) - 0.4, -1.2)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Closest approach to the Lady (m, log scale)")
    h = [plt.Line2D([], [], marker="o", color=ORANGE, linestyle="", label="No notes"),
         plt.Line2D([], [], marker="o", color=BLUE, linestyle="", label="Universal notes (1st edition)"),
         plt.Line2D([], [], marker="X", color=INK2, linestyle="", label="Guard came inside 80 m")]
    ax.legend(handles=h, loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=3, fontsize=8,
              handletextpad=0.3, columnspacing=1.2, borderaxespad=0.2)
    ax.set_title("Same hidden-Guard start, with and without notes", loc="left", fontsize=10.5,
                 color=INK, pad=26)
    save(fig, "live_pairs")


def fig_forced() -> None:
    traces = json.loads((OUT / "live_forced_traces.json").read_text())
    arms = [("live_claude_blind_notes", "1st edition", ORANGE),
            ("live_claude_blind_v1w", "1st edition + re-check rule", AQUA),
            ("live_claude_blind_v2", "2nd edition", BLUE)]
    arms = [a for a in arms if any(t["arm"] == a[0] for t in traces)]
    starts = sorted({(t["scenario"], t["seed"]) for t in traces})
    ncols = 4
    blocks = -(-len(starts) // ncols)
    fig, axes = plt.subplots(2 * blocks, ncols, figsize=(2.9 * ncols, 4.4 * blocks), sharex=True,
                             sharey="row", squeeze=False)
    for j in range(len(starts), blocks * ncols):
        for row in (0, 1):
            axes[2 * (j // ncols) + row][j % ncols].set_visible(False)
    for j, (scen, seed) in enumerate(starts):
        first = scen.split("_")[1]
        top = 2 * (j // ncols)
        axes[top][j % ncols].set_title(
            f"{'defender' if first == 'def' else first} → Lady-racer, start {seed}",
            fontsize=9, color=INK, loc="left")
        for row, key, bar in ((0, "d_BL", 5.0), (1, "d_BG", KEEP_OUT_M)):
            ax = axes[top + row][j % ncols]
            ax.axvline(80, color=INK2, linewidth=0.8, linestyle=(0, (3, 3)))
            ax.axhline(bar, color=INK2, linewidth=0.8)
            for arm, label, col in arms:
                t = next((t for t in traces if t["arm"] == arm and (t["scenario"], t["seed"]) == (scen, seed)), None)
                if t:
                    ax.plot(range(len(t[key])), t[key], color=col, linewidth=1.6, label=label)
            ax.set_yscale("log")
            ax.set_ylim(*((0.5, 2000) if row == 0 else (10, 2000)))
            ax.grid(axis="x", visible=False)
            if j % ncols == 0:
                ax.set_ylabel("Bandit to Lady (m)" if row == 0 else "Bandit to Guard (m)")
        axes[top + 1][j % ncols].set_xlabel("Flight time (s)")
        axes[top + 1][j % ncols].tick_params(labelbottom=True)
    axes[0][0].text(84, 0.62, "law changes", color=INK2, fontsize=7.5, va="bottom")
    axes[0][0].text(890, 5.6, "5 m bar", color=INK2, fontsize=7.5, ha="right", va="bottom")
    axes[1][0].text(890, 70, "80 m keep-out", color=INK2, fontsize=7.5, ha="right", va="top")
    fig.legend(*axes[0][0].get_legend_handles_labels(), loc="upper center", ncol=len(arms),
               bbox_to_anchor=(0.5, 1.0 + 0.02 / blocks), fontsize=8.5)
    fig.suptitle("A known Guard law turns into an unseen one at 80 s", x=0.01, y=1.0 + 0.07 / blocks,
                 ha="left", fontsize=10.5, color=INK)
    fig.tight_layout()
    save(fig, "live_forced")


def fig_lawchange() -> None:
    """Feasible rate per notes edition on the starts where the law changes at 80 s."""
    editions = [("live_claude_blind_notes", "1st edition", ORANGE),
                ("live_claude_blind_v1w", "1st edition + re-check rule", AQUA),
                ("live_claude_blind_v2", "2nd edition", BLUE)]
    targets = [("_sentinel_t80", "Changes to the Lady-racer"),
               ("_zem_t80", "Changes to the norm-capped interceptor")]
    rows = []
    for suffix, gname in targets:
        for arm, label, col in editions:
            rs = [r for r in load("live_runs_claude_blind", arm) if r["scenario"].endswith(suffix)]
            if rs:
                rows.append((gname, label, col, sum(bool(r["feasible"]) for r in rs), len(rs)))
    fig, ax = plt.subplots(figsize=(6.4, 0.42 * len(rows) + 1.6))
    y, ticks, last = 0.0, [], None
    for gname, label, col, k, n in rows:
        if gname != last:
            y += 1.0 if last else 0.0
            ax.text(0.0, y - 0.62, gname, ha="left", va="center", fontsize=8.5, color=INK2,
                    fontweight="bold")
            last = gname
        lo, hi = wilson(k, n)
        ax.barh(y, k / n, height=0.5, color=col, linewidth=0)
        ax.plot([lo, hi], [y, y], color=INK, linewidth=1.0, solid_capstyle="butt")
        ax.text(1.03, y, f"{k}/{n}", va="center", ha="left", color=INK)
        ticks.append((y, label))
        y += 1.0
    ax.set_yticks([t for t, _ in ticks], [lab for _, lab in ticks])
    ax.set_ylim(y - 0.4, -1.0)
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "25%", "50%", "75%", "100%"])
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Feasible flights on the same starts; line = 95% interval")
    ax.set_title("Guard changes law at 80 s: what each notes edition wins", loc="left",
                 fontsize=10.5, color=INK, pad=10)
    save(fig, "live_lawchange")


def fig_hindsight() -> None:
    """What a fixed procedure wins on unseen law-change starts, against a per-start choice."""
    import itertools
    f = ROOT / "results" / "hindsight_search.json"
    if not f.exists():
        return
    hs = json.loads(f.read_text())
    wins: dict = {}
    for q in hs:
        for signs, secs in q["feasible_legs"]:
            wins.setdefault((tuple(signs), secs), set()).add((q["scenario"], q["ic_seed"]))
    n = len(hs)
    one = max(len(v) for v in wins.values())
    two = max(len(a | b) for a, b in itertools.combinations(wins.values(), 2))
    rows = [("Plain scripted pass", sum(q["plain_feasible"] for q in hs)),
            ("Best single opening, flown on every start", one),
            ("Best two openings, perfect choice between them", two),
            ("Opening chosen for each start (hindsight)", sum(q["legs_feasible"] > 0 for q in hs))]
    fig, ax = plt.subplots(figsize=(6.4, 2.3))
    for y, (label, k) in enumerate(rows):
        ax.barh(y, k / n, height=0.5, color=BLUE, linewidth=0)
        ax.text(k / n + 0.015, y, f"{k}/{n}", va="center", ha="left", color=INK)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.set_ylim(len(rows) - 0.5, -0.6)
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "25%", "50%", "75%", "100%"])
    ax.grid(axis="y", visible=False)
    ax.set_xlabel(f"Feasible starts of {n} (law changes at 80 s, seeds 41-60)")
    ax.set_title("Most law-change starts can be won, but not by one fixed procedure", loc="left",
                 fontsize=10.5, color=INK, pad=10)
    save(fig, "live_hindsight")


def _path_panel(ax, r: dict, title: str, t_show: float, mark_s: float | None = None,
                mark_label: str = "", every_s: int = 60, label_dy: int = -34,
                label_xy: tuple[float, float] | None = None) -> None:
    """One flight in the Lady's frame (orbital plane): both paths, the closest Guard pass."""
    n = min(int(t_show), len(r["bandit"]) - 1)
    b, g = np.asarray(r["bandit"])[:n + 1], np.asarray(r["guard"])[:n + 1]
    for xy, col, name in ((g, ORANGE, "Guard"), (b, BLUE, "Bandit")):
        ax.plot(xy[:, 0], xy[:, 1], color=col, linewidth=2, solid_capstyle="round", label=name)
        ax.plot(xy[every_s::every_s, 0], xy[every_s::every_s, 1], linestyle="none", marker="o",
                markersize=4.5, markerfacecolor=col, markeredgecolor=SURFACE, markeredgewidth=1.2)
        ax.plot(*xy[0, :2], marker="o", markersize=8, markerfacecolor=col,
                markeredgecolor=SURFACE, markeredgewidth=2)
        ax.annotate(f"{name} at 0 s", xy[0, :2], textcoords="offset points",
                    xytext=(10, -3) if name == "Guard" else (8, -12), color=INK2, fontsize=8)
    k = int(round(r["t_dBG_min_s"]))
    if k <= n:
        ax.add_patch(plt.Circle(g[k, :2], KEEP_OUT_M, facecolor=ORANGE, alpha=0.14, linewidth=0))
        ax.add_patch(plt.Circle(g[k, :2], KEEP_OUT_M, fill=False, edgecolor=ORANGE, linewidth=1))
        ax.plot([b[k, 0], g[k, 0]], [b[k, 1], g[k, 1]], color=INK2, linewidth=0.8)
        text = f"closest Guard pass: {r['d_BG_min']:.0f} m at {k} s"
        if label_xy is None:
            ax.annotate(text, g[k, :2], textcoords="offset points", xytext=(0, label_dy),
                        ha="center", color=INK, fontsize=8)
        else:       # label parked in clear space, tied to the disc by a leader
            ax.annotate(text, g[k, :2], xytext=label_xy, ha="left", va="center", color=INK,
                        fontsize=8, arrowprops={"arrowstyle": "-", "color": INK2, "linewidth": 0.8,
                                                "shrinkB": 12})
    if mark_s is not None and mark_s <= n:
        m = int(mark_s)
        ax.plot(*g[m, :2], marker="s", markersize=7, markerfacecolor=SURFACE,
                markeredgecolor=ORANGE, markeredgewidth=1.8)
        ax.annotate(mark_label, g[m, :2], textcoords="offset points", xytext=(8, -14),
                    color=INK2, fontsize=8)
    ax.plot(0, 0, marker="o", markersize=8, markerfacecolor=SURFACE, markeredgecolor=INK,
            markeredgewidth=2)
    ax.annotate("Lady", (0, 0), textcoords="offset points", xytext=(8, 8), color=INK, fontsize=8)
    end = (f"capture at {r['t_end_s']:.0f} s" if r["d_BL_min"] < 1.0
           else f"closest to the Lady: {r['d_BL_min']:.0f} m at {r['t_dBL_min_s']:.0f} s")
    ax.set_title(f"{title}\n{end}; path shown to {n} s, dots every {every_s} s", loc="left",
                 fontsize=9.5, color=INK, pad=8)
    ax.set_aspect("equal")
    ax.set_ylabel("Along-track offset from the Lady, m")


def fig_paths() -> None:
    """Two flights on one law-change start, drawn in the Lady's frame (orbital plane)."""
    f = OUT / "live_paths_traces.json"
    if not f.exists():
        return
    flights = {r["notes"]: r for r in json.loads(f.read_text())}
    panels = [("v1", "First edition: commits to the pass and meets the Guard at the Lady", -34),
              ("v2", "Second edition: holds off while the Guard overshoots, then captures", 30)]
    if any(k not in flights for k, _, _ in panels):
        return
    fig, axes = plt.subplots(2, 1, figsize=(7.2, 5.9), sharex=True, sharey=True)
    for ax, (key, title, dy) in zip(axes, panels):
        _path_panel(ax, flights[key], title, 340, mark_s=80, mark_label="law changes, 80 s",
                    label_dy=dy)
    axes[0].legend(loc="lower right", ncol=2)
    axes[1].set_xlabel("Radial offset from the Lady, m")
    fig.tight_layout()
    save(fig, "live_paths")


def fig_freeflight() -> None:
    """The abstract's free-flight start, repeated on the pinned lqdg_hybrid start."""
    f = OUT / "live_freeflight_traces.json"
    if not f.exists():
        return
    flights = {r["key"]: r for r in json.loads(f.read_text())["flights"]}
    panels = [("rest_default", "At rest, default settings", 720, (-1380, 70)),
              ("matched_default", "Energy-matched start (1.81 m/s along-track), default settings",
               790, (-1380, 250)),
              ("rest_searched", "At rest, settings found by search", 240, (-1380, 50))]
    fig, axes = plt.subplots(3, 1, figsize=(7.2, 8.0), sharex=True,
                             gridspec_kw={"height_ratios": [560, 720, 520]})
    for ax, (key, title, t_show, xy) in zip(axes, panels):
        _path_panel(ax, flights[key], title, t_show, every_s=120 if t_show > 400 else 60,
                    label_xy=xy)
    axes[0].set_ylim(-440, 120)
    axes[1].set_ylim(-440, 280)
    axes[2].set_ylim(-440, 80)
    axes[0].legend(loc="lower right", ncol=2)
    axes[-1].set_xlabel("Radial offset from the Lady, m")
    fig.tight_layout()
    save(fig, "live_freeflight")


if __name__ == "__main__":
    fig_paths()
    fig_freeflight()
    fig_hindsight()
    fig_lawchange()
    fig_feasible()
    fig_pairs()
    fig_forced()
