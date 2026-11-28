#!/usr/bin/env python
"""The three drawn diagrams of the paper, as vector figures in the house style of the data plots.

  figures/fig_geometry  the pinned start in the orbital plane, to scale (Figure 1)
  figures/fig_system    the three layers and what passes between them (Figure 2)
  figures/fig_notes     how the notes files descend from one another (Figure 3)

The manuscript uses the PDFs and the doc shows the PNGs, so this script is their one source.
Run: .venv-live/bin/python paper/draw_diagrams.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from live.plot_live import (GOLD, INDIGO, INK, INK2, SURFACE, TEAL, VERMILION, W,  # noqa: E402
                            plt)
from matplotlib.patches import FancyBboxPatch  # noqa: E402

OUT = Path(__file__).resolve().parent / "figures"
EDGE = "#b4b4ba"          # box outlines and plain arrows
HEAD, BODY = 8.0, 7.2     # point sizes at the 6.5 in text width
N_MEAN = 1.131e-3         # mean motion, rad/s


def save(fig, name: str) -> None:
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print("written:", OUT / f"{name}.pdf")


def canvas(width: float, height: float):
    """A blank drawing surface in pixel-like units, y pointing down, printed at the text width."""
    fig, ax = plt.subplots(figsize=(W, W * height / width))
    fig.subplots_adjust(0, 0, 1, 1)
    ax.set_xlim(0, width)
    ax.set_ylim(height, 0)
    ax.axis("off")
    return fig, ax


def box(ax, x0: float, y0: float, x1: float, y1: float, head: str, lines: list[str],
        edge: str = EDGE, fill: str | None = None, marker: str | None = None) -> None:
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=10",
                                facecolor=fill or SURFACE, edgecolor=edge,
                                linewidth=1.3 if edge != EDGE else 0.9, zorder=2))
    ax.text(x0 + 20, y0 + 40, head, fontsize=HEAD, fontweight="bold", color=INK, va="baseline", zorder=3)
    for i, line in enumerate(lines):
        ax.text(x0 + 20, y0 + 69 + 28 * i, line, fontsize=BODY, color=INK2, va="baseline", zorder=3)
    if marker:
        ax.plot(x1 - 24, y0 + 30, marker=marker, markersize=5.5, color=edge, markeredgecolor=SURFACE,
                markeredgewidth=0.8, zorder=4)


def arrow(ax, pts: list[tuple[float, float]], color: str = EDGE, dashed: bool = False,
          both: bool = False) -> None:
    """A polyline that ends in an arrowhead (and starts with one when both is set)."""
    style = (0, (3.5, 2.5)) if dashed else "solid"
    xs, ys = zip(*pts)
    ax.plot(xs[:-1] if len(pts) > 2 else [], ys[:-1] if len(pts) > 2 else [], color=color,
            linewidth=0.9, linestyle=style, solid_capstyle="butt", zorder=1)
    ax.annotate("", pts[-1], xytext=pts[-2], zorder=1,
                arrowprops={"arrowstyle": "-|>", "color": color, "linewidth": 0.9, "linestyle": style,
                            "mutation_scale": 8, "shrinkA": 0, "shrinkB": 0})
    if both:
        ax.annotate("", pts[0], xytext=pts[1], zorder=1,
                    arrowprops={"arrowstyle": "-|>", "color": color, "linewidth": 0, "mutation_scale": 8,
                                "shrinkA": 0, "shrinkB": 0})


def note(ax, x: float, y: float, lines: list[str], **kw) -> None:
    for i, line in enumerate(lines):
        ax.text(x, y + 28 * i, line, fontsize=BODY, color=INK2, va="baseline", **kw)


def fig_system() -> None:
    fig, ax = canvas(1342, 1000)
    for y in (232, 500):                                            # lane dividers
        ax.plot([42, 1302], [y, y], color="#e3e3e6", linewidth=0.6, zorder=0)
    for y, head, lines in ((118, "Preparation", ["offline"]),
                           (337, "Inference", ["one agent per", "flight, every", "20 to 30 s"]),
                           (648, "Execution", ["every 0.2 s,", "in the simulator"])):
        ax.text(42, y, head, fontsize=HEAD, fontweight="bold", color=INK, va="baseline")
        note(ax, 42, y + 29, lines)

    box(ax, 240, 76, 566, 189, "Notes file (playbook)", ["106 to 300 lines of text"])
    box(ax, 622, 76, 948, 189, "Curator agent", ["folds reports into notes"])
    box(ax, 1004, 76, 1302, 189, "Earlier flights", ["records and reports"])
    box(ax, 240, 274, 622, 458, "Supervisor agent",
        ["reads its notes once", "reads a report per check-in", "sets 10 settings + waypoints",
         "never commands thrust"], edge=INDIGO, fill="#ecedf9")
    box(ax, 693, 274, 976, 458, "World model",
        ["learned Guard models", "plus a planner;", "returns a forecast", "of the Guard's threat"])
    box(ax, 1032, 274, 1302, 458, "Orchestrator",
        ["opaque flight number", "hides the Guard law", "starts each flight,", "writes its record"])
    box(ax, 240, 585, 580, 769, "Command interface",
        ["set · continue · propagate", "guard_fit · imagine", "replay from t = 0, caps",
         "refuses pinned settings"])
    box(ax, 622, 585, 820, 769, "MPC", ["60-step QP,", "tracks Lady or", "a waypoint"])
    box(ax, 862, 585, 1060, 769, "ECBF filter", ["80 m keep-out", "projection"])
    box(ax, 1103, 585, 1302, 769, "Dynamics", ["CW, 0.2 s step,", "three craft"])
    box(ax, 948, 854, 1302, 981, "Guard law", ["hidden from the agent,", "may change during the flight"],
        edge=VERMILION, fill="#fbeeeb")

    arrow(ax, [(1004, 132), (948, 132)])
    arrow(ax, [(622, 132), (566, 132)])
    arrow(ax, [(403, 189), (403, 274)])
    arrow(ax, [(1167, 274), (1167, 189)])
    arrow(ax, [(297, 458), (297, 585)], color=INDIGO)
    arrow(ax, [(438, 585), (438, 458)])
    arrow(ax, [(551, 585), (551, 543), (834, 543), (834, 458)], both=True)
    arrow(ax, [(580, 677), (622, 677)])
    arrow(ax, [(820, 677), (862, 677)])
    arrow(ax, [(1060, 677), (1103, 677)])
    arrow(ax, [(1146, 769), (1146, 812), (410, 812), (410, 769)])
    arrow(ax, [(1238, 854), (1238, 769)], color=VERMILION)
    arrow(ax, [(990, 854), (990, 769)], color=VERMILION, dashed=True)
    arrow(ax, [(948, 917), (721, 917), (721, 769)], color=VERMILION, dashed=True)
    ax.text(308, 529, "commands", fontsize=BODY, color=INDIGO, va="baseline")
    ax.text(449, 529, "report", fontsize=BODY, color=INK2, va="baseline")
    ax.text(601, 532, "imagine", fontsize=BODY, color=INK2, va="baseline")
    ax.text(432, 801, "states of all three craft", fontsize=BODY, color=INK2, va="baseline")
    note(ax, 240, 882, ["Dashed: inside 140 m the controller's", "keep-out term uses the true Guard law.",
                        "The agent never sees that prediction."])
    save(fig, "fig_system")


def fig_notes() -> None:
    fig, ax = canvas(1342, 560)
    box(ax, 42, 36, 315, 163, "Per-law notes", ["5 files, Guard named", "written on one start"])
    box(ax, 371, 36, 643, 163, "First edition", ["207 lines", "five known laws only"],
        edge=VERMILION, marker="o")
    box(ax, 700, 36, 972, 163, "+ re-check rule", ["238 lines", "no new Guard types"],
        edge=TEAL, marker="D")
    box(ax, 700, 220, 972, 347, "Growing notes", ["207 to 372 lines", "+ 8 blind reports"])
    box(ax, 1029, 220, 1302, 347, "Second edition", ["300 lines", "adds types and tests"],
        edge=INDIGO, marker="s")
    box(ax, 371, 418, 643, 517, "Tactician", ["183 lines"])
    box(ax, 700, 418, 972, 517, "Tuner", ["106 lines, no Guards"])
    box(ax, 1029, 418, 1302, 517, "Geometer", ["190 lines"])
    arrow(ax, [(315, 100), (371, 100)])
    arrow(ax, [(643, 100), (700, 100)])
    arrow(ax, [(507, 163), (507, 283), (700, 283)])
    arrow(ax, [(972, 283), (1029, 283)])
    ax.plot([1166, 1166, 507], [347, 383, 383], color=EDGE, linewidth=0.9, zorder=1)
    for x in (507, 836, 1166):
        arrow(ax, [(x, 383), (x, 418)])
    note(ax, 42, 255, ["Blind reports came from", "seeds 9 to 20. No file", "drew on seeds 21 and up."])
    note(ax, 42, 454, ["Specialist extracts, cut", "along section headings"])
    note(ax, 42, 548, ["Colored outlines and markers identify the three editions compared in the results."])
    save(fig, "fig_notes")


def fig_geometry() -> None:
    bandit, lady, guard = np.array([0.0, 0.0]), np.array([800.0, 200.0]), np.array([-500.0, -200.0])
    nt = N_MEAN * 300.0                                  # the Lady's free drift over 300 s, from rest
    drift = np.array([3 * lady[0] * (1 - np.cos(nt)), -6 * lady[0] * (nt - np.sin(nt))])
    fig, ax = plt.subplots(figsize=(W, W * 960 / 2080))
    fig.subplots_adjust(0, 0, 1, 1)
    ax.set_xlim(-800, 1280)
    ax.set_ylim(-580, 380)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.grid(visible=False)

    ax.plot(*zip(guard, bandit), color=EDGE, linewidth=0.9, linestyle=(0, (1, 3)), zorder=1)
    ax.plot(*zip(bandit, lady), color=EDGE, linewidth=0.9, zorder=1)
    band = [bandit + f * (lady - bandit) for f in (0.35, 0.65)]
    ax.plot(*zip(*band), color=VERMILION, alpha=0.45, linewidth=4, solid_capstyle="round", zorder=2)
    for centre in (lady, guard):                         # where a seed can move the start
        ax.add_patch(plt.Rectangle(centre - 150, 300, 300, fill=False, edgecolor=EDGE, linewidth=0.8,
                                   linestyle=(0, (4, 3)), zorder=1))
    ax.add_patch(plt.Circle(guard, 80, facecolor=VERMILION, alpha=0.13, linewidth=0, zorder=2))
    ax.add_patch(plt.Circle(guard, 80, fill=False, edgecolor=VERMILION, linewidth=0.8,
                            linestyle=(0, (3, 2)), zorder=2))
    ax.annotate("", lady + drift, xytext=lady, zorder=3,
                arrowprops={"arrowstyle": "-|>", "color": INK2, "linewidth": 0.9, "mutation_scale": 8,
                            "shrinkA": 5, "shrinkB": 0})
    ax.plot(*guard, marker="D", markersize=6.5, color=VERMILION, markeredgecolor=SURFACE, zorder=4)
    ax.plot(*bandit, marker="o", markersize=7, color=INDIGO, markeredgecolor=SURFACE, zorder=4)
    ax.plot(*lady, marker="*", markersize=12, markerfacecolor=GOLD, markeredgecolor=INK,
            markeredgewidth=0.8, zorder=4)

    def label(xy, head, lines, col=INK, ha="left"):
        ax.text(*xy, head, fontsize=HEAD, fontweight="bold", color=col, ha=ha, va="baseline")
        for i, line in enumerate(lines):
            ax.text(xy[0], xy[1] - 47 * (i + 1), line, fontsize=BODY, color=INK2, ha=ha, va="baseline")

    label((630, 300), "Lady", ["no thrust; drifts 140 m in 300 s"], ha="right")
    label((40, -70), "Bandit", ["0.03 m/s² per axis"], col=INDIGO)
    label((-320, -195), "Guard", ["0.05 m/s² per axis", "80 m keep-out moves with it"], col=VERMILION)
    ax.text(385, 175, "Guard-in-front", fontsize=BODY, color=INK2, ha="right", va="baseline")
    ax.text(385, 128, "starts (Section 6.7)", fontsize=BODY, color=INK2, ha="right", va="baseline")
    ax.text(1250, -25, "feasible: Bandit within 5 m of the Lady", fontsize=BODY, color=INK2, ha="right",
            va="baseline")
    ax.text(1250, -72, "capture: within 1 m, ends the flight", fontsize=BODY, color=INK2, ha="right",
            va="baseline")
    ax.text(-320, -390, "Dashed squares: a seed moves each start by up to 150 m per axis.",
            fontsize=BODY, color=INK2, va="baseline")
    for d, text, off in (((170, 0), "x, radial", (18, -12)), ((0, 120), "y, along-track", (18, -12))):
        tip = np.array([-760.0, -560.0]) + d
        ax.annotate("", tip, xytext=(-760, -560),
                    arrowprops={"arrowstyle": "-|>", "color": INK2, "linewidth": 0.9, "mutation_scale": 8,
                                "shrinkA": 0, "shrinkB": 0})
        ax.text(*(tip + off), text, fontsize=BODY, color=INK2, va="baseline")
    ax.plot([950, 1250], [-560, -560], color=INK2, linewidth=0.9, marker="|", markersize=5)
    ax.text(1100, -535, "300 m", fontsize=BODY, color=INK2, ha="center", va="baseline")
    save(fig, "fig_geometry")


if __name__ == "__main__":
    fig_geometry()
    fig_system()
    fig_notes()
