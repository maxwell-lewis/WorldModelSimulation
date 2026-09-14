"""Plausible-set coverage: does the belief state the planner actually
consumes contain the truth, some `--hold` steps after a real guard switch?

`RobustRollout` (train/robust.py) scores each CEM candidate by its worst
guard in `router.plausible()`, not by the MAP. `eval_router.py` measures MAP
recovery latency, which is a different question with a different failure
mode: the MAP can be wrong while the truth still sits in `plausible()`, or
the MAP can be right while `plausible()` has already narrowed to exclude the
truth. This script measures the set the planner actually sees, and sweeps
the three knobs that can move it:

  --sigma-scale   multiplies every calibrated sigma by a constant. This is a
                  pure temperature change on the per-expert likelihood: it
                  divides every log-likelihood by scale**2, which can only
                  shift *where* the threshold crossing falls, never *reorder*
                  the hypotheses. It cannot, by itself, admit a hypothesis
                  that out-of-the-box scoring rejected outright.
  --switch-rate   the router's own epsilon (transition-prior leak), i.e. its
                  prior belief in how often the guard changes law. Raising it
                  keeps rejected hypotheses alive longer.
  --threshold     the absolute cutoff in `plausible()`. Lowering it directly
                  admits more hypotheses.

Sigma scale alone was previously (mis)read as evidence that "the bottleneck
is expert discriminability, not the filter" -- but a sweep that never touches
epsilon or threshold cannot support that conclusion, because those are the
only two knobs that can actually admit a rejected hypothesis. This script
makes the full three-knob sweep checkable by anyone.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from pathlib import Path as _Path

import numpy as np

from dataset import GUARD_POLICIES
from router import ExpertBank, GuardRouter, load_sigmas, recover_u_g


def real_switches(episode):
    """`[(t_switch, source, target), ...]`, self-switches excluded.

    A self-switch is a pool draw that lands on the policy already active --
    the control law does not change, so there is nothing for the router (or
    this script) to detect.
    """
    active = episode["guard_policy"]
    out = []
    for sw in episode.get("guard_switches", []):
        if sw["policy"] != active:
            out.append((sw["t"], active, sw["policy"]))
        active = sw["policy"]
    return out


def episode_samples(episode, bank, router, a_d, b_d, hold):
    """Run the filter once over `episode`, snapshot belief `hold` steps after
    each real switch.

    Returns `[(target_idx, belief_snapshot), ...]`, one entry per real switch
    that had `hold` steps of trailing data (a switch too close to the end of
    the episode is dropped, not padded).

    Arms on `s["t"]`, the pre-step time, matching the Rust env's own
    `self.t >= t_switch` check (checked *before* the step advances) -- see
    `eval_router.detection_latency` for why arming on the post-step time
    (`nxt["t"]`) is a full step early. Getting this wrong here would bias
    every coverage number in this sweep by shifting what "25 steps after the
    switch" actually means.
    """
    router.reset()
    steps = episode["steps"]
    pending = list(real_switches(episode))
    due: list[tuple[int, int]] = []  # (check_at_iter, target_idx)
    out: list[tuple[int, np.ndarray]] = []

    for i in range(len(steps) - 1):
        s, nxt = steps[i], steps[i + 1]
        state = np.concatenate([s["x_b"], s["x_l"], s["x_g"]])
        router.update(recover_u_g(s["x_g"], nxt["x_g"], a_d, b_d), bank.predict(state))

        while pending and s["t"] + 1e-9 >= pending[0][0]:
            _, _source, target = pending.pop(0)
            due.append((i + hold, GUARD_POLICIES.index(target)))

        still_due = []
        for check_at, idx in due:
            if i == check_at:
                out.append((idx, router.belief.copy()))
            elif i < check_at:
                still_due.append((check_at, idx))
            # i > check_at only if the episode ended exactly on check_at's
            # iteration without one more step existing to run it -- dropped.
        due = still_due

    return out


def _plausible_from_belief(belief, threshold: float) -> set[int]:
    """`GuardRouter.plausible`, evaluated against a stored belief snapshot
    instead of a live filter's current state -- lets one filtering pass over
    the data serve every `--threshold` in the sweep."""
    idx = {i for i, b in enumerate(belief) if b > threshold}
    idx.add(int(np.argmax(belief)))
    return idx


def _floats(s: str) -> list[float]:
    return [float(x) for x in s.split(",")]


def main() -> None:
    here = _Path(__file__).parent
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(here.parent / "data_router_switch"))
    ap.add_argument("--ckpt", default=str(here / "checkpoints" / "v2_guard6.pt"))
    ap.add_argument("--sigma", default=str(here / "checkpoints" / "router_sigma6.json"))
    ap.add_argument("--hold", type=int, default=25,
                     help="steps after a real switch to wait before checking "
                          "plausible() (default 25 = 5 s at dt=0.2)")
    ap.add_argument("--sigma-scale", default="1", help="comma-separated list")
    ap.add_argument("--switch-rate", default="0.025", help="comma-separated list")
    ap.add_argument("--threshold", default="0.05", help="comma-separated list")
    ap.add_argument("--max-episodes", type=int, default=50,
                     help="per policy/bandit-kind episode file")
    args = ap.parse_args()

    import lbg

    env = lbg.Env()
    a_d, b_d = np.asarray(env.a_d), np.asarray(env.b_d)
    bank = ExpertBank(args.ckpt)
    base_sigmas = load_sigmas(args.sigma, GUARD_POLICIES)

    episodes = []
    data_dir = Path(args.data)
    for fpath in sorted(data_dir.glob("episodes_*.jsonl")):
        with open(fpath) as fh:
            for k, line in enumerate(fh):
                if k >= args.max_episodes:
                    break
                episodes.append(json.loads(line))
    if not episodes:
        raise SystemExit(f"no episodes found under {data_dir}; is --data a switching run?")

    sigma_scales = _floats(args.sigma_scale)
    switch_rates = _floats(args.switch_rate)
    thresholds = _floats(args.threshold)

    print(f"{len(episodes)} episodes from {data_dir}, "
          f"hold={args.hold} steps ({args.hold * 0.2:.1f} s)\n")
    header = (f"{'sigma_scale':>11} {'switch_rate':>11} {'threshold':>10} "
              f"{'coverage%':>10} {'mean|P|':>8} {'median|P|':>10} {'n':>6}")
    print(header)
    print("-" * len(header))

    for scale in sigma_scales:
        sigmas = base_sigmas * scale
        for rate in switch_rates:
            router = GuardRouter(len(GUARD_POLICIES), sigmas, switch_rate=rate)
            samples = []
            for ep in episodes:
                samples += episode_samples(ep, bank, router, a_d, b_d, args.hold)

            for thresh in thresholds:
                if not samples:
                    print(f"{scale:>11g} {rate:>11g} {thresh:>10g} "
                          f"{'--':>10} {'--':>8} {'--':>10} {0:>6}")
                    continue
                covered = []
                sizes = []
                for idx, belief in samples:
                    plaus = _plausible_from_belief(belief, thresh)
                    covered.append(idx in plaus)
                    sizes.append(len(plaus))
                covered = np.asarray(covered, dtype=float)
                sizes = np.asarray(sizes, dtype=float)
                print(f"{scale:>11g} {rate:>11g} {thresh:>10g} "
                      f"{100.0 * covered.mean():>9.1f}% {sizes.mean():>8.2f} "
                      f"{np.median(sizes):>10.1f} {len(covered):>6d}")


if __name__ == "__main__":
    main()
