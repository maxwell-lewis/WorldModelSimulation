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
from matplotlib import font_manager  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from live.compare_models import KEEP_OUT_M, load, wilson  # noqa: E402

OUT = ROOT / "results" / "figures"

# House style. Three series colours, validated all-pairs for colour-vision deficiency on a
# white surface, each with its own marker so the figures also read in greyscale. The same
# three carry the craft in the path figures: Guard vermilion, Bandit indigo, Lady gold.
SURFACE, INK, INK2, GRID, TRACK = "#ffffff", "#17171a", "#5c5c60", "#e3e3e6", "#eeeef0"
VERMILION, TEAL, INDIGO, GOLD = "#c8452d", "#12968a", "#4a55c0", "#e3a917"
W = 6.5                                     # text width of the manuscript, inches: fonts print at size
EDITIONS = [("live_claude_blind_notes", "First edition", VERMILION, "o"),
            ("live_claude_blind_v1w", "First edition + re-check rule", TEAL, "D"),
            ("live_claude_blind_v2", "Second edition", INDIGO, "s")]

_GYRE = Path("/usr/share/texmf-dist/fonts/opentype/public/tex-gyre")
for _f in sorted(_GYRE.glob("texgyreheros-*.otf")):
    font_manager.fontManager.addfont(str(_f))
plt.rcParams.update({
    "font.family": ["TeX Gyre Heros", "DejaVu Sans"], "font.size": 8,
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "text.color": INK, "axes.labelcolor": INK2, "axes.labelsize": 8, "xtick.color": INK2,
    "ytick.color": INK2, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "axes.edgecolor": INK2, "axes.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 3, "ytick.major.size": 3, "xtick.minor.size": 0, "ytick.minor.size": 0,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True,
    "legend.frameon": False, "legend.fontsize": 7.5, "lines.solid_capstyle": "round",
})


def save(fig, name: str) -> None:
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print("written:", OUT / f"{name}.png")


def _rate_axis(ax, y_bottom: float, y_top: float, xlabel: str) -> None:
    ax.set_ylim(y_bottom, y_top)
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "25%", "50%", "75%", "100%"])
    ax.set_yticks([])
    ax.grid(visible=False)
    for x in (0.25, 0.5, 0.75):
        ax.axvline(x, color=SURFACE, linewidth=1.0, zorder=2)      # notches cut into the tracks
    ax.spines["left"].set_visible(False)
    ax.set_xlabel(xlabel)


def _rate_row(ax, y: float, label: str, k: int, n: int, col: str, marker: str = "o",
              interval: bool = True) -> None:
    """One proportion: a track from 0 to 100%, the 95% interval as a tinted band, the estimate
    as a marker. Without an interval the estimate hangs on a thin stem from zero."""
    ax.plot([0, 1], [y, y], color=TRACK, linewidth=7, solid_capstyle="butt", zorder=1)
    if interval:
        lo, hi = wilson(k, n)
        ax.plot([lo, hi], [y, y], color=col, alpha=0.32, linewidth=7, solid_capstyle="butt", zorder=3)
    else:
        ax.plot([0, k / n], [y, y], color=col, linewidth=1.6, solid_capstyle="butt", zorder=3)
    ax.scatter(k / n, y, s=52, marker=marker, color=col, edgecolors=SURFACE, linewidths=1.0,
               zorder=5, clip_on=False)
    ax.annotate(label, (0, y), xytext=(-8, 0), textcoords="offset points", ha="right", va="center",
                color=INK, fontsize=8, annotation_clip=False)
    ax.annotate(f"{k}/{n}", (1, y), xytext=(11, 0), textcoords="offset points", ha="left",
                va="center", color=INK, fontsize=8, fontweight="bold", annotation_clip=False)


def _group_head(ax, y: float, text: str) -> None:
    ax.annotate(text, (0, y), xytext=(0, 0), textcoords="offset points", ha="left", va="center",
                color=INK, fontsize=8, fontweight="bold", annotation_clip=False)


def fig_feasible() -> None:
    groups = [
        ("Guard named, new starts", [
            ("No notes", "live_runs_claude_ic", "live_claude_ic", VERMILION, "o"),
            ("Playbook (rules only)", "live_runs_claude_ic", "live_claude_ic_playbook", TEAL, "D"),
            ("Per-scenario notes", "live_runs_claude_ic", "live_claude_ic_notes", INDIGO, "s")]),
        ("Guard hidden", [
            ("No notes", "live_runs_claude_blind", "live_claude_blind", VERMILION, "o"),
            ("Universal notes, first edition", "live_runs_claude_blind", "live_claude_blind_notes",
             INDIGO, "s"),
            ("First edition + re-check rule", "live_runs_claude_blind", "live_claude_blind_v1w",
             INDIGO, "s"),
            ("Universal notes, second edition", "live_runs_claude_blind", "live_claude_blind_v2",
             INDIGO, "s")]),
    ]
    rows = []
    for gname, arms in groups:
        for label, d, arm, col, mk in arms:
            rs = load(d, arm)
            if rs:
                rows.append((gname, label, col, mk, sum(bool(r["feasible"]) for r in rs), len(rs)))
    fig, ax = plt.subplots(figsize=(W - 2.1, 0.3 * len(rows) + 1.2))
    y, last = 0.0, None
    for gname, label, col, mk, k, n in rows:
        if gname != last:
            y += 0.6 if last else 0.0
            _group_head(ax, y, gname)
            y += 0.9
            last = gname
        _rate_row(ax, y, label, k, n, col, mk)
        y += 1.0
    _rate_axis(ax, y - 0.3, -0.6, "Feasible flights (band: 95% interval)")
    save(fig, "live_feasible")


def fig_pairs() -> None:
    no = {(r["scenario"], r["ic_seed"]): r for r in load("live_runs_claude_blind", "live_claude_blind")}
    yes = {(r["scenario"], r["ic_seed"]): r for r in load("live_runs_claude_blind", "live_claude_blind_notes")}
    keys = sorted(set(no) & set(yes), key=lambda k: yes[k]["d_BL_min"] - 1e-3 * no[k]["d_BL_min"])
    fig, ax = plt.subplots(figsize=(W - 1.6, 0.24 * len(keys) + 1.3))
    for i, k in enumerate(keys):
        a, b = no[k], yes[k]
        ax.plot([a["d_BL_min"], b["d_BL_min"]], [i, i], color=GRID, linewidth=2.2, zorder=1)
        for r, col, mk in ((a, VERMILION, "o"), (b, INDIGO, "s")):
            breach = r["d_BG_min"] < KEEP_OUT_M
            ax.scatter(r["d_BL_min"], i, s=34, marker=mk, facecolors=SURFACE if breach else col,
                       edgecolors=col, linewidths=1.3, zorder=3)
    ax.axvline(5.0, color=INK2, linewidth=0.7, linestyle=(0, (2, 2)))
    ax.text(5.6, -0.8, "5 m", ha="left", va="center", color=INK2, fontsize=7.5)
    ax.set_xscale("log")
    ax.set_xlim(0.1, 300)
    ax.set_xticks([0.1, 1, 10, 100], ["0.1", "1", "10", "100"])
    ax.set_yticks(range(len(keys)), [f"{s}, start {seed}" for s, seed in keys], fontsize=7)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_ylim(len(keys) - 0.4, -1.3)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Closest approach to the Lady (m, log scale)")
    h = [plt.Line2D([], [], marker="o", color=VERMILION, linestyle="", label="No notes"),
         plt.Line2D([], [], marker="s", color=INDIGO, linestyle="", label="Universal notes, first edition"),
         plt.Line2D([], [], marker="o", markerfacecolor=SURFACE, color=INK2, linestyle="",
                    label="Open marker: Guard came inside 80 m")]
    ax.legend(handles=h, loc="lower left", bbox_to_anchor=(-0.3, 1.0), ncol=3, handletextpad=0.2,
              columnspacing=1.0, borderaxespad=0.2)
    save(fig, "live_pairs")


def fig_forced() -> None:
    """Distances over time on the starts where a known law turns into the Lady-racer at 80 s."""
    traces = json.loads((OUT / "live_forced_traces.json").read_text())
    arms = [a for a in EDITIONS if any(t["arm"] == a[0] for t in traces)]
    feasible = {(a[0], r["scenario"], r["ic_seed"]): bool(r["feasible"])
                for a in arms for r in load("live_runs_claude_blind", a[0])}
    blocks: dict[str, list] = {}
    for scen, seed in sorted({(t["scenario"], t["seed"]) for t in traces}):
        blocks.setdefault(scen.split("_")[1], []).append((scen, seed))
    ncols = max(len(v) for v in blocks.values())
    fig = plt.figure(figsize=(W, 3.3 * len(blocks) + 0.4))
    outer = fig.add_gridspec(len(blocks), 1, hspace=0.36)
    names = {"def": "defender", "lqdg": "lqdg"}
    for bi, (first, items) in enumerate(blocks.items()):
        inner = outer[bi].subgridspec(2, ncols, hspace=0.12, wspace=0.09)
        lead: list = [None, None]
        for j, (scen, seed) in enumerate(items):
            for row, key, bar in ((0, "d_BL", 5.0), (1, "d_BG", KEEP_OUT_M)):
                ax = fig.add_subplot(inner[row, j], sharex=lead[0], sharey=lead[row])
                lead[row] = lead[row] or ax
                lead[0] = lead[0] or ax
                ax.axvline(80, color=INK2, linewidth=0.6, linestyle=(0, (1, 2)), zorder=1)
                if row == 1:
                    ax.axhspan(1, bar, color=INK, alpha=0.07, linewidth=0, zorder=0)
                ax.axhline(bar, color=INK, linewidth=0.7, zorder=2)
                for arm, label, col, mk in arms:
                    t = next((t for t in traces if t["arm"] == arm and (t["scenario"], t["seed"]) == (scen, seed)), None)
                    if not t:
                        continue
                    ys = np.asarray(t[key])
                    ax.plot(np.arange(len(ys)), ys, color=col, linewidth=1.25, zorder=3)
                    if row == 0:        # how the flight ended: filled marker = feasible
                        ok = feasible.get((arm, scen, seed), False)
                        ax.plot(len(ys) - 1, float(np.clip(ys[-1], 0.75, 2000)), marker=mk, markersize=4.6,
                                markerfacecolor=col if ok else SURFACE, markeredgecolor=col,
                                markeredgewidth=1.1, zorder=6, clip_on=False)
                ax.set_yscale("log")
                ax.set_ylim(*((0.6, 2500) if row == 0 else (10, 2500)))
                ax.set_yticks([1, 10, 100, 1000] if row == 0 else [10, 100, 1000],
                              ["1", "10", "100", "1000"] if row == 0 else ["10", "100", "1000"])
                ax.set_xlim(0, 930)
                ax.set_xticks([0, 300, 600, 900])
                ax.grid(axis="x", visible=False)
                ax.tick_params(labelleft=j == 0, labelbottom=row == 1)
                if j == 0:
                    ax.set_ylabel("Bandit to Lady (m)" if row == 0 else "Bandit to Guard (m)")
                if row == 0:
                    ax.set_title(f"Start {seed}", fontsize=7.5, color=INK2, loc="left", pad=3)
                else:
                    ax.set_xlabel("Flight time (s)")
        a0 = fig.axes[-2 * len(items)]
        a0.annotate(f"Guard flies {names.get(first, first)}, then the Lady-racer from 80 s", (0, 1),
                    xycoords="axes fraction", xytext=(0, 17), textcoords="offset points",
                    fontsize=8.5, fontweight="bold", color=INK)
        if bi == 0:
            a0.text(95, 1250, "law changes", color=INK2, fontsize=6.5, va="bottom")
            a0.text(915, 5.8, "5 m", color=INK, fontsize=6.5, ha="right", va="bottom")
            fig.axes[-2 * len(items) + 1].text(915, 68, "inside the 80 m keep-out", color=INK,
                                               fontsize=6.5, ha="right", va="top")
    h = [plt.Line2D([], [], color=col, linewidth=1.4, marker=mk, markersize=4.6,
                    label=label.replace("First edition +", "First +"))
         for _, label, col, mk in arms]
    h += [plt.Line2D([], [], color=INK2, linestyle="", marker="o", markersize=4.6, label="feasible end"),
          plt.Line2D([], [], color=INK2, linestyle="", marker="o", markersize=4.6,
                     markerfacecolor=SURFACE, label="infeasible end")]
    fig.legend(handles=h, loc="lower left", bbox_to_anchor=(0.115, 0.93), ncol=len(h),
               handletextpad=0.4, columnspacing=0.9, fontsize=7)
    save(fig, "live_forced")


def fig_lawchange() -> None:
    """Feasible rate per notes edition on the starts where the law changes at 80 s."""
    # Seeds 21 and above were used by no notes file; the second edition drew on seeds 9 to 20.
    targets = [("_sentinel_t80", 0, "Law changes to the Lady-racer: all 12 starts"),
               ("_sentinel_t80", 21, "Lady-racer: the 8 starts held out from every notes file"),
               ("_zem_t80", 0, "Law changes to the interceptor: 7 starts, all held out")]
    rows = []
    for suffix, seed_min, gname in targets:
        for arm, label, col, mk in EDITIONS:
            rs = [r for r in load("live_runs_claude_blind", arm)
                  if r["scenario"].endswith(suffix) and r["ic_seed"] >= seed_min]
            if rs:
                rows.append((gname, label, col, mk, sum(bool(r["feasible"]) for r in rs), len(rs)))
    fig, ax = plt.subplots(figsize=(W - 2.1, 0.3 * len(rows) + 1.5))
    y, last = 0.0, None
    for gname, label, col, mk, k, n in rows:
        if gname != last:
            y += 0.6 if last else 0.0
            _group_head(ax, y, gname)
            y += 0.9
            last = gname
        _rate_row(ax, y, label, k, n, col, mk)
        y += 1.0
    _rate_axis(ax, y - 0.3, -0.6, "Feasible flights on the same starts (band: 95% interval)")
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
    rows = [("Plain scripted pass", sum(q["plain_feasible"] for q in hs), INK2, "o"),
            ("Best single opening, flown on every start", one, INDIGO, "s"),
            ("Best two openings, perfect choice between them", two, INDIGO, "s"),
            ("Opening chosen for each start, in hindsight", sum(q["legs_feasible"] > 0 for q in hs),
             VERMILION, "D")]
    fig, ax = plt.subplots(figsize=(W - 2.7, 0.3 * len(rows) + 0.7))
    for y, (label, k, col, mk) in enumerate(rows):
        _rate_row(ax, y, label, k, n, col, mk, interval=False)
    _rate_axis(ax, len(rows) - 0.4, -0.6, f"Share of the {n} law-change starts that are feasible")
    save(fig, "live_hindsight")


def _path_panel(ax, r: dict, head: str, desc: str, t_show: float, mark_s: float | None = None,
                mark_label: str = "", every_s: int = 60, label_dy: int = -30,
                label_xy: tuple[float, float] | None = None, ties: bool = True) -> None:
    """One flight in the Lady's frame (orbital plane). Thin grey ties join where the Bandit and
    the Guard are at the same instant; the disc is the 80 m keep-out at the closest Guard pass."""
    n = min(int(t_show), len(r["bandit"]) - 1)
    b, g = np.asarray(r["bandit"])[:n + 1], np.asarray(r["guard"])[:n + 1]
    for k in range(every_s, n + 1, every_s):
        if ties:
            ax.plot([b[k, 0], g[k, 0]], [b[k, 1], g[k, 1]], color=INK2, alpha=0.45,
                    linewidth=0.5, zorder=1)
        tan = b[min(k + 1, n), :2] - b[k - 1, :2]            # label beside the path, on the
        away = np.array([-tan[1], tan[0]])                   # side facing away from the Guard
        away = away / max(float(np.linalg.norm(away)), 1e-9)
        if float(away @ (b[k, :2] - g[k, :2])) < 0:
            away = -away
        if np.linalg.norm(b[k, :2]) > 140:   # not on top of the Lady's own label
            ax.annotate(f"{k} s", b[k, :2], textcoords="offset points", xytext=tuple(10 * away),
                        ha="center", va="center", color=INK2, fontsize=6.3, zorder=7)
    for xy, col, mk, name in ((g, VERMILION, "D", "Guard"), (b, INDIGO, "o", "Bandit")):
        ax.plot(xy[:, 0], xy[:, 1], color=col, linewidth=1.7, zorder=3)
        ax.plot(xy[every_s::every_s, 0], xy[every_s::every_s, 1], linestyle="none", marker=mk,
                markersize=3.6, markerfacecolor=SURFACE, markeredgecolor=col, markeredgewidth=1.0,
                zorder=4)
        ax.plot(*xy[0, :2], marker=mk, markersize=6.5, markerfacecolor=col,
                markeredgecolor=SURFACE, markeredgewidth=1.0, zorder=5)
        ax.annotate(f"{name}, 0 s", xy[0, :2], textcoords="offset points",
                    xytext=(8, -3) if name == "Guard" else (7, -10), color=col, fontsize=7.5,
                    fontweight="bold")
        if n >= 8 and np.linalg.norm(xy[n, :2] - xy[n - 8, :2]) > 1.0:
            ax.annotate("", xy[n, :2], xytext=xy[n - 8, :2], zorder=4,
                        arrowprops={"arrowstyle": "-|>", "color": col, "linewidth": 0,
                                    "mutation_scale": 9, "shrinkA": 0, "shrinkB": 0})
    k = int(round(r["t_dBG_min_s"]))
    if k <= n:
        ax.add_patch(plt.Circle(g[k, :2], KEEP_OUT_M, facecolor=VERMILION, alpha=0.13, linewidth=0,
                                zorder=2))
        ax.add_patch(plt.Circle(g[k, :2], KEEP_OUT_M, fill=False, edgecolor=VERMILION,
                                linewidth=0.8, linestyle=(0, (3, 2)), zorder=2))
        text = f"closest Guard pass: {r['d_BG_min']:.0f} m at {k} s"
        if label_xy is None:
            ax.annotate(text, g[k, :2], textcoords="offset points", xytext=(0, label_dy),
                        ha="center", color=INK, fontsize=7.5)
        else:       # label parked in clear space, tied to the disc by a leader
            ax.annotate(text, g[k, :2], xytext=label_xy, ha="left", va="center", color=INK,
                        fontsize=7.5, arrowprops={"arrowstyle": "-", "color": INK2,
                                                  "linewidth": 0.6, "shrinkB": 10})
    if mark_s is not None and mark_s <= n:
        m = int(mark_s)
        ax.plot(*g[m, :2], marker="D", markersize=6.5, markerfacecolor=GOLD,
                markeredgecolor=INK, markeredgewidth=0.8, zorder=6)
        ax.annotate(mark_label, g[m, :2], textcoords="offset points", xytext=(8, -9),
                    color=INK, fontsize=7.5)
    ax.plot(0, 0, marker="*", markersize=12, markerfacecolor=GOLD, markeredgecolor=INK,
            markeredgewidth=0.8, zorder=8)
    ax.annotate("Lady", (0, 0), textcoords="offset points", xytext=(7, 7), color=INK,
                fontsize=7.5, fontweight="bold")
    end = (f"Capture at {r['t_end_s']:.0f} s." if r["d_BL_min"] < 1.0
           else f"Closest to the Lady: {r['d_BL_min']:.0f} m at {r['t_dBL_min_s']:.0f} s.")
    ax.annotate(head, (0, 1), xycoords="axes fraction", xytext=(0, 15), textcoords="offset points",
                fontsize=8.5, fontweight="bold", color=INK)
    ax.annotate(f"{desc} {end}".strip(), (0, 1), xycoords="axes fraction",
                xytext=(0, 4), textcoords="offset points", fontsize=7.5, color=INK2)
    ax.set_aspect("equal")
    ax.set_ylabel("Along-track offset (m)")


def fig_paths() -> None:
    """Two flights on one law-change start, drawn in the Lady's frame (orbital plane)."""
    f = OUT / "live_paths_traces.json"
    if not f.exists():
        return
    flights = {r["notes"]: r for r in json.loads(f.read_text())}
    panels = [("v1", "(a) First edition of the notes",
               "The Bandit commits to the pass and meets the Guard at the Lady.", -30),
              ("v2", "(b) Second edition of the notes",
               "The Bandit holds off while the Guard overshoots.", -30)]
    if any(k not in flights for k, *_ in panels):
        return
    fig, axes = plt.subplots(2, 1, figsize=(W, 4.9), sharex=True, sharey=True,
                             gridspec_kw={"hspace": 0.32})
    for ax, (key, head, desc, dy) in zip(axes, panels):
        _path_panel(ax, flights[key], head, desc, 340, mark_s=80, mark_label="law changes, 80 s",
                    label_dy=dy)
    axes[1].set_xlabel("Radial offset from the Lady (m)")
    axes[0].set_ylim(top=axes[0].get_ylim()[1] + 60)      # headroom: time labels clear the text above
    save(fig, "live_paths")


def fig_freeflight() -> None:
    """The abstract's free-flight start, repeated on the pinned lqdg_hybrid start."""
    f = OUT / "live_freeflight_traces.json"
    if not f.exists():
        return
    flights = {r["key"]: r for r in json.loads(f.read_text())["flights"]}
    panels = [("rest_default", "(a) At rest, default settings", "", 720, (-330, -290)),
              ("matched_default", "(b) Energy-matched start, 1.81 m/s along-track, default settings",
               "", 790, (-1380, 245)),
              ("rest_searched", "(c) At rest, settings found by search", "", 240, (-420, -260))]
    fig, axes = plt.subplots(3, 1, figsize=(W, 6.9), sharex=True,
                             gridspec_kw={"height_ratios": [560, 720, 520], "hspace": 0.3})
    for ax, (key, head, desc, t_show, xy) in zip(axes, panels):
        _path_panel(ax, flights[key], head, desc, t_show, every_s=120 if t_show > 400 else 60,
                    label_xy=xy, ties=t_show <= 400)
    axes[0].set_ylim(-440, 120)
    axes[1].set_ylim(-440, 280)
    axes[2].set_ylim(-440, 80)
    axes[-1].set_xlabel("Radial offset from the Lady (m)")
    save(fig, "live_freeflight")


if __name__ == "__main__":
    fig_paths()
    fig_freeflight()
    fig_hindsight()
    fig_lawchange()
    fig_feasible()
    fig_pairs()
    fig_forced()
