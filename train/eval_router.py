"""Switch-detection latency for the guard-identity router.

Latency is reported as a distribution, not a mean. The tail is what kills
episodes: one slow re-acquisition after a switch is an interception, and a
good average hides it.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from dataset import GUARD_POLICIES
from router import ExpertBank, GuardRouter, load_sigmas, recover_u_g


def detection_latency(episode, bank, router, a_d, b_d):
    """Steps from each switch until the MAP is correct and confident.

    Returns `(detections, n_detectable)`, where each detection is
    `(steps, from_guard, to_guard)`.

    **Self-switches are excluded from the denominator.** `SwitchConfig` draws
    uniformly from the whole policy pool and deliberately keeps a draw equal to
    the current policy -- "the guard reconsidered and carried on" is a real
    case, and dropping it would bias the interval distribution. With a 5-policy
    pool that is 1 switch in 5, and there is nothing there to detect: the
    control law does not change, so no observation could reveal it. Counting
    those against the router understates it by exactly that 20%.
    """
    router.reset()
    steps = episode["steps"]
    active = episode["guard_policy"]
    pending = []
    for sw in episode.get("guard_switches", []):
        pending.append((sw["t"], active, sw["policy"]))
        active = sw["policy"]
    # Only transitions that actually change the control law are detectable.
    pending = [p for p in pending if p[1] != p[2]]
    n_detectable = len(pending)

    out = []
    armed_at = None
    earliest_check = None
    target = None
    source = None

    for i in range(len(steps) - 1):
        s, nxt = steps[i], steps[i + 1]
        state = np.concatenate([s["x_b"], s["x_l"], s["x_g"]])
        router.update(recover_u_g(s["x_g"], nxt["x_g"], a_d, b_d), bank.predict(state))

        # Arm on `s["t"]`, not `nxt["t"]`. The Rust env's `step()` swaps the
        # guard when `self.t >= t_switch`, checked with `self.t` *before* the
        # step -- and `s["t"]` is exactly that pre-step value (steps[i]["t"]
        # was recorded as the post-step time of step i, i.e. the pre-step time
        # of step i+1). Arming on `nxt["t"]` instead fires a full step early,
        # since `nxt["t"] = s["t"] + dt` crosses `t_switch` one iteration
        # before the env's own condition does -- putting a floor of 1 on
        # every genuine latency.
        while pending and s["t"] + 1e-9 >= pending[0][0]:
            _, source, target = pending.pop(0)
            armed_at = i
            # The observation folded into `router.update` above, for this same
            # iteration `i`, already reflects the new law (that's *why* arming
            # condition just matched). But allowing a detection to register in
            # this same iteration conflates "the belief already happened to
            # sit near the answer" with "the router reacted to evidence" --
            # exactly the failure mode that produced the old median-0 mass.
            # Require at least one iteration strictly after arming.
            earliest_check = i + 1

        if target is not None and i >= earliest_check:
            idx = GUARD_POLICIES.index(target)
            if router.map_index == idx and router.belief[idx] > 0.9:
                out.append((i - armed_at, source, target))
                target = None
    return out, n_detectable


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="../data_router_switch")
    ap.add_argument("--ckpt", default="checkpoints/v2_guard6.pt")
    ap.add_argument("--sigma", default="checkpoints/router_sigma6.json")
    ap.add_argument("--switch-rate", type=float, default=1.0 / 40.0)
    ap.add_argument("--max-episodes", type=int, default=50)
    args = ap.parse_args()

    import lbg

    env = lbg.Env()
    a_d, b_d = np.asarray(env.a_d), np.asarray(env.b_d)
    bank = ExpertBank(args.ckpt)
    router = GuardRouter(
        len(GUARD_POLICIES),
        load_sigmas(args.sigma, GUARD_POLICIES),
        switch_rate=args.switch_rate,
    )

    dets: list[tuple[int, str, str]] = []
    n_scheduled = 0
    n_detectable = 0
    for fpath in sorted(Path(args.data).glob("episodes_*.jsonl")):
        with open(fpath) as fh:
            for k, line in enumerate(fh):
                if k >= args.max_episodes:
                    break
                ep = json.loads(line)
                n_scheduled += len(ep.get("guard_switches", []))
                d, n = detection_latency(ep, bank, router, a_d, b_d)
                dets += d
                n_detectable += n

    if not dets:
        raise SystemExit("no switches detected; is --data a switching run?")
    a = np.array([d[0] for d in dets])
    self_sw = n_scheduled - n_detectable
    print(f"scheduled switches: {n_scheduled}")
    print(f"  self-switches (new law == old, nothing to detect): {self_sw} "
          f"({100.0 * self_sw / max(n_scheduled, 1):.1f}%)")
    print(f"  detectable: {n_detectable}")
    print(f"detected: {len(a)} / {n_detectable} "
          f"({100.0 * len(a) / max(n_detectable, 1):.1f}% of detectable)")
    print(f"latency steps    median {np.median(a):.0f}  "
          f"p90 {np.percentile(a, 90):.0f}  max {a.max():.0f}")
    print(f"latency seconds  median {np.median(a) * 0.2:.2f}  "
          f"p90 {np.percentile(a, 90) * 0.2:.2f}")

    # Per-guard breakdown. Sentinel's sigma is 3-6x the others, so its
    # likelihood is flat and it should be only weakly rejected -- predicting
    # that switches AWAY from sentinel are slow while switches INTO it are
    # fast. This is where that gets tested rather than assumed.
    print("\nby destination guard (switch INTO):")
    for g in GUARD_POLICIES:
        v = np.array([d[0] for d in dets if d[2] == g])
        if len(v):
            print(f"  {g:16s} n={len(v):4d}  median {np.median(v):5.0f}  "
                  f"p90 {np.percentile(v, 90):6.0f}  max {v.max():5.0f}")
    print("by source guard (switch AWAY FROM):")
    for g in GUARD_POLICIES:
        v = np.array([d[0] for d in dets if d[1] == g])
        if len(v):
            print(f"  {g:16s} n={len(v):4d}  median {np.median(v):5.0f}  "
                  f"p90 {np.percentile(v, 90):6.0f}  max {v.max():5.0f}")


if __name__ == "__main__":
    main()
