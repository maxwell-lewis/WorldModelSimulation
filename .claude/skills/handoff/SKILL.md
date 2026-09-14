---
name: handoff
description: >
  Hand control to terminal guidance and run to a terminal outcome. Call this
  once the Bandit is close enough for Hill-frame control — the default trigger
  is a Bandit-Lady range under 25 km. This ends the episode, so assess the
  geometry before calling it.
---

# handoff

```bash
cd /home/maxwell/RustroverProjects/WorldModelSimulation
./target/release/lbg-tool handoff --json '{"run_id": "run1"}'
```

With tuned parameters:

```bash
./target/release/lbg-tool handoff --json '{"run_id": "run1", "params": {"a_brake": 0.03, "keepout_m": 150.0, "k_v": 0.05, "k_repel": 0.04}}'
```

## When

`range_bl_m < 25000` is the **typical** trigger, not a floor to manoeuvre toward.
It is inside HCW validity and inside the Guard's `engage_off` of 80 km, so the
Guard is already in Engage on `sentinel` when this runs — which is intended: the
endgame fights the validated Hill-frame policy in the regime where that policy is
correct.

**Measured envelope** (seed 7, Guard 10-20 km off Lady):

| Start range | Result | Clock | Bandit dv |
|---|---|---|---|
| 23.7 km | capture 17.1 m | 2 034 s | 77 m/s |
| 47.3 km | capture 17.1 m | 3 822 s | 138 m/s |
| 71.0 km | capture 17.1 m | 5 610 s | 204 m/s |
| 100.6 km | capture 17.1 m | 7 848 s | 295 m/s |
| 201.1 km | capture 16.8 m | 15 476 s | 702 m/s |
| 402.2 km | timeout, stalls 279 km out | — | 2 767 m/s |

So calling it from 35 km is fine and calling it from 100 km is fine. What is
**not** fine is trying to close the last tens of kilometres by hand with `coast`
and re-targeted `phase_to` burns: relative motion at that range is not a simple
periodic drift, and a smoke-test run lost about 9 000 s of clock that way,
oscillating between 30 km and 120 km, before `undo` recovered it. Hand the gap
to `handoff` and let the glide slope fly it.

Past ~300 km, do not use `handoff` — go back to `plan_phasing`.

`sentinel` blocks rather than chases. It holds a point 2 km up the Lady-Bandit
line, velocity-matched to Lady, and switches to lead pursuit inside 8 km — so
arriving straight down the corridor is arriving into the block point.

Before calling, check with `assess_guard` that the Guard is not sitting directly
between the Bandit and Lady. Terminal guidance has a keep-out term but it is not
a substitute for arriving from a good bearing.

## Two controllers

The default is the analytic glide slope. The other plans:

```bash
./target/release/lbg-tool handoff --json '{"run_id": "run1", "policy": "model",
  "model": "train/checkpoints/endgame_guard.json"}'
```

`policy: "model"` runs CEM/MPC over a **learned model of the Guard** — a network
trained to predict the Guard's acceleration from the relative state, with the
Bandit's and Lady's own motion propagated exactly through HCW rather than
learned. It is told nothing about the Guard's control law.

Which to use, honestly:

- The analytic law has a measured envelope (the table above) and is
  deterministic. It also knows the answer by construction.
- The model planner docks too, but its opponent model is ~86% RMS of `u_max`
  wrong along the trajectory it actually flies, against 3-7% on held-out data.
  It captures anyway because the current Guard rarely gets in the way — which
  means a dock against this Guard does not demonstrate that the model is good.

Use the model planner when the point is model-based control; use the analytic
one when the point is reliably closing the last kilometres.

## What it does

Glide-slope guidance in the LVLH frame carried by Lady: approach speed
`v = min(sqrt(2 · a_brake · (d − 25)), a_brake / 2n)`, plus a repulsive term on
the Guard inside `keepout_m`. Capture needs **5 s of continuous dwell inside
25 m**, so the controller arrives slow rather than flying through.

The second term in that `min` is a Coriolis cap and it is what makes the
envelope above possible. Holding a line of sight while closing at `v` costs
`2nv` of transverse acceleration; ask for more than the thrust can hold and the
craft banks tangential velocity it cannot shed. Uncapped, this controller
captured from 35 km and stalled ~22 km short from 47 km upward, burning
3 300 m/s to do it.

## What comes back

The full report: timeline, closest approach, and `outcome` — `capture`,
`intercept`, `bandit_deorbit`, `bandit_escape`, or `timeout`. This is terminal;
the episode cannot be advanced afterwards.
