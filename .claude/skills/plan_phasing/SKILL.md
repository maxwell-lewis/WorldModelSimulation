---
name: plan_phasing
description: >
  Solve the orbital phasing campaign — which drift orbit to fly, when to
  return, whether it fits the clock. Does all the orbital mechanics: drift
  rates, transfer times, burn durations, altitude-floor feasibility. Returns
  ranked plans whose directives can be submitted straight to sim_advance. Use
  before committing to any campaign, and again after anything changes the
  Bandit's orbit.
---

# plan_phasing

```bash
cd /home/maxwell/RustroverProjects/WorldModelSimulation
./target/release/lbg-tool plan_phasing --json '{"run_id": "run1", "n_candidates": 4, "arrival_margin_s": 3000}'
```

## How it works

Analytic seed, then secant iteration against the **real simulator with the
Guard live**. Burns take thousands of seconds at `u_max = 0.05 m/s²`, J2 is on,
and the altitude filter can rewrite thrust — so a closed-form plan would not be
the plan that executes. Every returned plan has already been flown.

## What comes back

`plans`, ranked feasible-first then by arrival time then by burn seconds. Each:

- `branch` — `climb` or `descend`.
- `drift_alt_km` — the phasing orbit.
- `t_arrive_s` — absolute episode time the return transfer completes.
- `burn_seconds` — total thrusting time. This, not delta-v, is the real cost.
- `arrival_phase_gap_deg` — how close the plan actually lands.
- `min_perigee_km` — must stay at or above 250.
- `feasible` / `reason`.
- `directives` — submit these to `sim_advance` in order.

## The thing to know

**Climbing is usually right.** The usable band is 1950 km up against 150 km
down. At the 250 km usable floor the drift is only 3.75e-5 rad/s — 83 680 s to
work off 180°, past the 66 643 s clock. Descending cannot close a wide gap.
Raising to 1000 km gives 1.50e-4 rad/s and works off 150° in 17 400 s.

## Re-solve after anything that changes the orbit

A plan is a **bundle**: the drift orbit, the drift-end `t_absolute`, and the
return altitude are solved together against the orbit as it was. Fly something
the solve did not contain — a `plane_correct`, a `decoy`, an aborted burn — and
the rest of that bundle is stale. Measured: inserting a plane correction and
then reusing the original drift-end time put the arrival at 839 960 m instead of
the planned 6 749 m. Re-solving after the correction predicted 35 698 m and
delivered 35 698 m.

Cheap to re-run — every candidate is flown in a scratch replay, and a replay is
milliseconds. Re-solve rather than trust an old schedule.

If every plan comes back infeasible, read `reason`. A clock complaint means the
gap is too wide for the time left; consider whether an earlier directive wasted
clock and whether `undo` is warranted.
