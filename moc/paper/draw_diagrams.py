#!/usr/bin/env python
"""The three drawn diagrams of the paper, as vector figures in the house style of the data plots.

  figures/fig_geometry  both start layouts in the orbital plane, to scale, with one flown pass each (Figure 1)
  figures/fig_system    the three layers and what passes between them (Figure 2)
  figures/fig_notes     how the notes files descend from one another (Figure 3)

The manuscript uses the PDFs and the doc shows the PNGs, so this script is their one source.
Run: .venv-live/bin/python paper/draw_diagrams.py
"""
from __future__ import annotations

import json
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


GEO_TRACES = OUT / "fig_geometry_traces.json"
GEO_FLIGHTS = (("behind", "lqdg", None), ("between", "pd", 22))   # layout, Guard law, start seed


def geometry_traces() -> dict:
    """The scripted pass flown on one start of each layout; paths at 1 s, cached next to the figure."""
    if GEO_TRACES.exists():
        return json.loads(GEO_TRACES.read_text())
    from live import scripted_pass as sp
    from live.session import LiveSession
    held = {}

    class Tap(LiveSession):                              # keep the session the pass flies
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            held["s"] = self

    sp.LiveSession = Tap
    out = {}
    for layout, scenario, seed in GEO_FLIGHTS:
        r = sp.fly(scenario, seed, layout)
        logs = held["s"].logs()
        x_b, x_l, x_g = (np.asarray(logs[k])[:, :3] for k in ("X_B", "X_L", "X_G"))
        k_end = int(np.argmin(np.linalg.norm(x_l - x_b, axis=1)))    # the pass: closest to the Lady
        d_bg = np.linalg.norm(x_g - x_b, axis=1)[:k_end + 1:5]       # on the 1 s grid of the paths
        out[layout] = {"scenario": scenario, "seed": seed, "t_pass_s": round(0.2 * k_end, 1),
                       "d_BL_min": r["d_BL_min"], "d_BG_min": r["d_BG_min"], "feasible": r["feasible"],
                       "k_close": int(np.argmin(d_bg)), "d_BG_close": float(d_bg.min()),
                       **{k: np.asarray(logs[f"X_{k[0].upper()}"])[:k_end + 1:5, :2].round(1).tolist()
                          for k in ("bandit", "lady", "guard")}}
    GEO_TRACES.write_text(json.dumps(out))
    return out


def fig_geometry() -> None:
    """Both start layouts in the orbital plane, to scale, each with one flown pass."""
    tr = geometry_traces()
    xlims, ylim = ((-670, 1010), (-70, 1110)), (-430, 400)
    spans = [x1 - x0 for x0, x1 in xlims]
    gap = 0.02
    unit = (1 - gap) / sum(spans)                        # figure fraction per metre, same in both panels
    top = 0.92
    fig = plt.figure(figsize=(W, W * unit * (ylim[1] - ylim[0]) / top))
    axes, left = [], 0.0
    for span, xlim in zip(spans, xlims):
        ax = fig.add_axes((left, 0.0, unit * span, top))
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.grid(visible=False)
        axes.append(ax)
        left += unit * span + gap

    def txt(ax, xy, s, col=INK2, ha="left", bold=False, size=BODY):
        ax.text(*xy, s, fontsize=size, color=col, ha=ha, va="baseline",
                fontweight="bold" if bold else "normal", zorder=6)

    def path(ax, pts, col):
        pts = np.asarray(pts)
        ax.plot(pts[:, 0], pts[:, 1], color=col, linewidth=1.3, solid_capstyle="round", zorder=3)
        for k in range(60, len(pts) - 20, 60):           # a dot every 60 s
            ax.plot(*pts[k], marker="o", markersize=2.8, color=col, markeredgecolor=SURFACE,
                    markeredgewidth=0.5, zorder=4)
        back = pts[-1] - pts[max(len(pts) - 12, 0)]
        ax.annotate("", pts[-1], xytext=pts[-1] - 1e-3 * back, zorder=4,
                    arrowprops={"arrowstyle": "-|>", "color": col, "linewidth": 0, "mutation_scale": 9,
                                "shrinkA": 0, "shrinkB": 0})

    for ax, layout in zip(axes, ("behind", "between")):
        f = tr[layout]
        b, l, g = (np.asarray(f[k]) for k in ("bandit", "lady", "guard"))
        k = f["k_close"]                                 # the keep-out, drawn where the two were closest
        ax.add_patch(plt.Circle(g[k], 80, facecolor=VERMILION, alpha=0.12, linewidth=0, zorder=2))
        ax.add_patch(plt.Circle(g[k], 80, fill=False, edgecolor=VERMILION, linewidth=0.8,
                                linestyle=(0, (3, 2)), zorder=2))
        ax.plot(*zip(g[k], b[k]), color=INK2, linewidth=0.7, linestyle=(0, (1, 2)), zorder=4)
        path(ax, l, INK2)
        path(ax, g, VERMILION)
        path(ax, b, INDIGO)
        ax.plot(*g[0], marker="D", markersize=6.5, color=VERMILION, markeredgecolor=SURFACE, zorder=5)
        ax.plot(*b[0], marker="o", markersize=7, color=INDIGO, markeredgecolor=SURFACE, zorder=5)
        ax.plot(*l[0], marker="*", markersize=12, markerfacecolor=GOLD, markeredgecolor=INK,
                markeredgewidth=0.8, zorder=5)

    a, bb = axes
    fa, fb = tr["behind"], tr["between"]
    lady0, guard0 = np.array(fa["lady"][0]), np.array(fa["guard"][0])
    for centre in (lady0, guard0):                       # where a seed can put the start
        a.add_patch(plt.Rectangle(centre - 150, 300, 300, fill=False, edgecolor=EDGE, linewidth=0.8,
                                  linestyle=(0, (4, 3)), zorder=1))
    txt(a, (guard0[0] - 150, guard0[1] - 195), "Guard starts in this square")
    txt(a, (lady0[0] + 150, lady0[1] + 168), "Lady starts in this square", ha="right")
    txt(a, (guard0[0] + 25, guard0[1] - 75), "Guard", VERMILION, bold=True, size=HEAD)
    txt(a, (30, -80), "Bandit", INDIGO, bold=True, size=HEAD)
    txt(a, (lady0[0] - 30, lady0[1] + 45), "Lady", INK, ha="right", bold=True, size=HEAD)
    end = np.array(fa["bandit"][-1])
    txt(a, (end[0] + 5, end[1] + 40), f"{fa['t_pass_s']:.0f} s", ha="center")
    gk, bk = (np.array(fa[c][fa["k_close"]]) for c in ("guard", "bandit"))
    txt(a, (gk[0], gk[1] - 125), "80 m keep-out", ha="center")
    txt(a, (0.5 * (gk[0] + bk[0]) + 45, gk[1] - 45), f"{fa['d_BG_close']:.0f} m", ha="center")

    lb, bl = np.array(fb["lady"][0]), np.array(fb["bandit"][0])
    band = [bl + f * (lb - bl) for f in (0.35, 0.65)]
    bb.plot(*zip(bl, lb), color=EDGE, linewidth=0.7, linestyle=(0, (1, 3)), zorder=1)
    bb.plot(*zip(*band), color=VERMILION, alpha=0.28, linewidth=5, solid_capstyle="round", zorder=1)
    g0 = np.array(fb["guard"][0])
    mid = 0.5 * (band[0] + band[1])
    bb.plot([mid[0] - 50, mid[0] - 50], [mid[1] - 150, mid[1] - 32], color=EDGE, linewidth=0.7, zorder=1)
    txt(bb, (mid[0] - 150, mid[1] - 195), "Guard starts near this band")
    txt(bb, (g0[0] + 35, g0[1] - 25), "Guard", VERMILION, bold=True, size=HEAD)
    txt(bb, (30, -80), "Bandit", INDIGO, bold=True, size=HEAD)
    txt(bb, (lb[0] - 10, lb[1] + 55), "Lady", INK, ha="center", bold=True, size=HEAD)
    end = np.array(fb["bandit"][-1])
    txt(bb, (end[0] + 15, end[1] - 60), f"{fb['t_pass_s']:.0f} s, misses by {fb['d_BL_min']:.0f} m", ha="center")
    gk, bk = (np.array(fb[c][fb["k_close"]]) for c in ("guard", "bandit"))
    txt(bb, (gk[0] - 10, gk[1] + 100), f"closest: {fb['d_BG_close']:.0f} m", ha="center")

    for ax, head in ((a, "(a) Guard behind the Bandit"), (bb, "(b) Guard in front")):
        ax.annotate(head, (0, 1), xycoords="axes fraction", xytext=(0, 3), textcoords="offset points",
                    fontsize=8.5, fontweight="bold", color=INK)
    o = np.array([0.0, -415.0])
    for d, text, off in (((150, 0), "x, radial", (15, -12)), ((0, 130), "y, along-track", (15, -30))):
        a.annotate("", o + d, xytext=o,
                   arrowprops={"arrowstyle": "-|>", "color": INK2, "linewidth": 0.9, "mutation_scale": 8,
                               "shrinkA": 0, "shrinkB": 0})
        txt(a, o + d + off, text)
    bb.plot([790, 1090], [-415, -415], color=INK2, linewidth=0.9, marker="|", markersize=5)
    txt(bb, (940, -390), "300 m", ha="center")
    save(fig, "fig_geometry")


if __name__ == "__main__":
    fig_geometry()
    if "--geometry" not in sys.argv:
        fig_system()
        fig_notes()
