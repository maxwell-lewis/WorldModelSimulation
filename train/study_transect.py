"""Measure how discontinuous each guard's control law is, without any model.

This is the independent variable of the discontinuity study. Everything else
asks how well a network fits a guard; this asks what there is to fit.

Method: slide the Bandit along a straight line in fine steps, recording the
Guard's commanded acceleration at each position, then sweep the same line in
reverse. Two numbers come out.

*Jump* — the largest change in command between adjacent samples, against the
typical change. A continuous law traces a smooth curve, so the largest step is
a small multiple of the typical one. A branch shows up as a single step orders
of magnitude larger, located at the branch's threshold.

*Retrace gap* — the largest disagreement between the up-sweep and the
down-sweep at the same position. A memoryless law retraces its own path
exactly and scores zero. Anything above numerical noise means the command
depends on history, not just on the state, and no memoryless model can fit it
at any capacity.

A single line is a poor estimator of jump *size*, though: it crosses the switch
surface at one geometry, which may be one where the two branches happen to
agree. Measured on sentinel, the line read 0.005 while the true median across
the surface is 1.695 — a factor of 350. So ``--surface`` samples real states
near a branch, rebuilds each just inside and just outside it, and reports the
distribution of the jump. Use the sweep to detect memory, and the surface probe
to size the discontinuity.

    python study_transect.py
    python study_transect.py --step 0.1 --to 800

Requires the `lbg` extension (``maturin develop --release`` in crates/lbg-py).
"""
from __future__ import annotations

import argparse

import json
from pathlib import Path

import numpy as np

import lbg
from dataset import GUARD_POLICIES, U_SCALE

# Where each guard's documented branch sits, and on which range it triggers.
# Used only to report whether the measured jump lands where the source says it
# should — never fed to a model.
# `which` is "bl" (bandit-lady range) or "gb" (guard-bandit range) — the code
# compares against these exact strings, so they are not free-text labels.
KNOWN_SWITCHES = {
    "sentinel": ("bl", [50.0]),
    "lqdg_hybrid": ("gb", [250.0, 350.0]),
}
WHICH_LABEL = {"bl": "bandit-lady", "gb": "guard-bandit"}


def sweep(policy: str, positions: np.ndarray, guard_offset=(0.0, -30.0, 0.0)):
    """Command at each Bandit position along +x, in order."""
    env = lbg.Env(guard_policy=policy, r_capture=1.0, dock_time=5.0)
    env.reset(3)
    out = []
    for d in positions:
        env.set_state(
            [float(d), 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [*guard_offset, 0.0, 0.0, 0.0],
        )
        out.append(np.asarray(env.step([0.0, 0.0, 0.0])["u_g"]))
    return np.asarray(out)


def transect(policy: str, d_from: float, d_to: float, step: float):
    positions = np.arange(d_from, d_to, step)
    up = sweep(policy, positions)
    down = sweep(policy, positions[::-1])[::-1]

    steps = np.linalg.norm(np.diff(up, axis=0), axis=1)
    retrace = np.linalg.norm(up - down, axis=1)
    typical = float(np.median(steps))
    return {
        "positions": positions,
        "max_step": float(steps.max()),
        "typical_step": typical,
        "ratio": float(steps.max() / typical) if typical > 0 else float("inf"),
        "at": float(positions[int(np.argmax(steps))]),
        "retrace": float(retrace.max()),
        "mean_command": float(np.linalg.norm(up, axis=1).mean()),
    }


def surface_jump(policy: str, threshold: float, which: str, data_dir: str,
                 n: int = 400, eps: float = 0.25, seed: int = 0):
    """Distribution of the command jump across a branch, at real geometries.

    For each sampled state the moving craft is placed exactly `eps` inside and
    `eps` outside the threshold along its own bearing, holding directions and
    velocities fixed, so the only thing that changes is which side of the branch
    the state falls on.
    """
    rng = np.random.default_rng(seed)
    env = lbg.Env(guard_policy=policy, r_capture=1.0, dock_time=5.0)
    env.reset(1)

    # Only geometries that are already in the branch's neighbourhood. Teleporting
    # a craft from 1500 m onto the threshold and keeping the rest of the geometry
    # produces a state the guard never sees, and in those the two branches
    # usually saturate the same way — which reads as "no jump" and is an
    # artefact of the sampling, not a property of the law.
    window = 4.0 * threshold
    states = []
    for path in sorted(Path(data_dir).glob(f"episodes_{policy}_*.jsonl")):
        with open(path) as fh:
            for line in fh:
                ep = json.loads(line)
                for s in ep["steps"][::7]:
                    xb = np.asarray(s["x_b"])
                    xl = np.asarray(s["x_l"])
                    xg = np.asarray(s["x_g"])
                    d = np.linalg.norm(
                        xb[:3] - xl[:3] if which == "bl" else xg[:3] - xb[:3]
                    )
                    if abs(d - threshold) < window:
                        states.append((xb, xl, xg))
                if len(states) > 6000:
                    break
        if len(states) > 6000:
            break
    if not states:
        return None

    pick = rng.choice(len(states), min(n, len(states)), replace=False)
    jumps = []
    for i in pick:
        xb, xl, xg = states[i]
        if which == "bl":
            base, vec = xl[:3], xb[:3] - xl[:3]
        else:
            base, vec = xb[:3], xg[:3] - xb[:3]
        u = vec / max(np.linalg.norm(vec), 1e-9)
        cmds = []
        for d in (threshold - eps, threshold + eps):
            p = base + u * d
            if which == "bl":
                env.set_state(list(np.concatenate([p, xb[3:]])), list(xl), list(xg))
            else:
                env.set_state(list(xb), list(xl), list(np.concatenate([p, xg[3:]])))
            cmds.append(np.asarray(env.step([0.0, 0.0, 0.0])["u_g"]))
        jumps.append(np.linalg.norm(cmds[1] - cmds[0]) / U_SCALE)
    return np.asarray(jumps)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="d_from", type=float, default=5.0)
    ap.add_argument("--to", dest="d_to", type=float, default=500.0)
    ap.add_argument("--step", type=float, default=0.5)
    ap.add_argument("--guards", nargs="+", default=GUARD_POLICIES)
    ap.add_argument("--surface", action="store_true",
                    help="also size each branch across its whole surface")
    ap.add_argument("--data", default="../data")
    args = ap.parse_args()

    print(
        f"transect: bandit slid from {args.d_from:.0f} to {args.d_to:.0f} m "
        f"in {args.step} m steps, guard held at (0, -30, 0)\n"
    )
    print(
        f"{'guard':<15} {'max step':>10} {'typical':>10} {'ratio':>9} "
        f"{'at (m)':>8} {'retrace gap':>12}  verdict"
    )
    for policy in args.guards:
        r = transect(policy, args.d_from, args.d_to, args.step)
        ratio = "inf" if np.isinf(r["ratio"]) else f"{r['ratio']:.0f}x"

        # A jump two orders above the typical step is a branch, not curvature.
        discontinuous = r["ratio"] > 100 or (r["typical_step"] == 0 and r["max_step"] > 1e-4)
        # Anything above float noise on the retrace means hidden state.
        has_memory = r["retrace"] > 1e-9
        verdict = "continuous"
        if discontinuous:
            verdict = "discontinuous"
        if has_memory:
            verdict += " + memory"

        note = ""
        if policy in KNOWN_SWITCHES and discontinuous:
            var, thresholds = KNOWN_SWITCHES[policy]
            note = f"  (source: branch on {WHICH_LABEL[var]} at {thresholds})"

        print(
            f"{policy:<15} {r['max_step']:10.4f} {r['typical_step']:10.2e} "
            f"{ratio:>9} {r['at']:8.1f} {r['retrace']:12.4f}  {verdict}{note}"
        )

    print(
        "\nRetrace gap is the one to read first: it is zero for every law that is a\n"
        "function of the current state, and nonzero only where the guard carries\n"
        "state of its own across steps."
    )

    if args.surface:
        print("\njump across each branch surface, at real geometries "
              "(units of u_clip; 1.73 = full clip diagonal)")
        print(f"{'guard':<14} {'branch':<24} {'median':>8} {'mean':>8} {'p90':>8}")
        for policy, (which, thresholds) in KNOWN_SWITCHES.items():
            for t in thresholds:
                j = surface_jump(policy, t, which, args.data)
                if j is None:
                    continue
                label = f"{WHICH_LABEL[which]} at {t:.0f} m"
                print(f"{policy:<14} {label:<24} {np.median(j):8.3f} {j.mean():8.3f} "
                      f"{np.percentile(j, 90):8.3f}")
        print(
            "\nA hysteretic branch reads near zero here by construction: nudging across\n"
            "a threshold twice does not flip a mode that is already latched. Size those\n"
            "with the sweep instead."
        )


if __name__ == "__main__":
    main()
