---
name: assess_guard
description: >
  Report what the Guard is doing and what it will do about a candidate plan —
  current mode, the range to each mode threshold, its arrival-time estimate and
  the slack before it starts repositioning, the threat prediction it is acting
  on, and the times at which a proposed timeline would trip each boundary. Use
  before committing to an approach and after every Guard mode change.
---

# assess_guard

```bash
cd /home/maxwell/RustroverProjects/WorldModelSimulation
./target/release/lbg-tool assess_guard --json '{"run_id": "run1"}'
```

With a candidate plan, to learn when it trips each boundary:

```bash
./target/release/lbg-tool assess_guard --json '{"run_id": "run1", "timeline": [{"directive": {"kind": "phase_to", "alt_km": 400.0}, "until": [{"kind": "burn_complete"}]}]}'
```

## The Guard

A four-mode machine. Station, Screen and Engage switch on the **Bandit-to-Lady**
range with hysteresis; Anticipate switches on `rendezvous_eta`, the Guard's
estimate of the Bandit's fastest possible phasing campaign.

| Mode | Enters | Leaves | Behavior |
|---|---|---|---|
| `station` | above 500 km, estimate long | — | Holds `(0, -2000, 0)` LVLH, trailing Lady |
| `anticipate` | estimate below `anticipate_on` (3 of Lady's periods, 16 661 s) | estimate above `anticipate_off` (4.5 periods) | Sits 10 km from Lady on the predicted arrival bearing, hours early |
| `screen` | below 300 km | above 500 km | Sits 5 km from Lady on the predicted approach bearing |
| `engage` | below 50 km | above 80 km | Hands to `sentinel` in the Hill frame |

## What comes back

- `mode`, `range_bl_m`, `range_to_screen_on_m`, `range_to_engage_on_m`.
- `eta_s` — the Guard's arrival estimate for you, seconds.
- `time_to_anticipate_on_s` — slack before it starts repositioning. Negative
  means it already has, whatever the range says.
- `eta_drift_alt_km`, `eta_legs_s` — the campaign it assumes you are flying.
- `predicted_miss_m`, `predicted_t_go_s`, `powered_predict`.
- With a candidate: `candidate_boundaries` (first crossing time of
  `anticipate_on`, `screen_on`, `engage_on`) and `candidate_mode_crossings`.

## The weakness

`predicted_miss_m` and `predicted_t_go_s` are what the Guard believes. Since
2026-08-30 it computes them by propagating the Bandit under the *minimum-time
campaign* its `rendezvous_eta` estimate prescribes, not by drifting it — so a
plan that matches that campaign is a plan the Guard already sees.

What is left is the gap between the assumed campaign and the flown one. The
estimate samples 24 drift rings and takes the best, assumes the Bandit thrusts
at the Guard's own `u_clip`, and ignores plane error. It also refreshes only
every 60 s and is acted on through a PD law with `kp = 1e-4`, so repositioning
the lead point takes minutes in `Screen` — though `Anticipate` gives that same
law hours.

Two measured facts worth carrying:

- The estimate is **not monotone**. Diving to the usable floor and holding it
  for 45 000 s on seed 0 moved it *up*, 26 319 s to 29 717 s, and tripped no
  boundary at all. A drift ring turns the phase gap one way only.
- The estimate is largest at close range, not smallest: 36 116 s at 24 km
  against 26 319 s antipodally, because nulling a small gap needs a ring so near
  Lady's that the transfer legs dominate. Range still owns the close-in
  boundaries for exactly that reason.

Compare `predicted_miss_m` and `eta_s` against your actual plan: a large
predicted miss while you are on a closing trajectory means the Guard is
screening a bearing you do not intend to use, and an `eta_s` above
`thresholds.anticipate_on_s` means it is not repositioning at all yet.
