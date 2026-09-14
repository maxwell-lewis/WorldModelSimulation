---
name: orbital_status
description: >
  Start a global LBG episode, or read the current state of one. Returns
  geometry (Bandit-Lady and Guard-Bandit ranges, closing speed), orbital
  elements for all three craft, altitude margins, the Guard's published mode,
  delta-v spent, and the remaining clock. Use this first in any episode, and
  again whenever you need ground truth.
---

# orbital_status

## Start a new episode

```bash
cd /home/maxwell/RustroverProjects/WorldModelSimulation
./target/release/lbg-tool new --json '{"seed": 0, "run_id": "run1"}'
```

`seed` is required. `run_id` defaults to `seed<N>`. Optional `cfg` accepts any
`GlobalEnvConfig` field.

## Read the current state

```bash
./target/release/lbg-tool status --json '{"run_id": "run1"}'
```

## What comes back

One JSON object. The fields that drive decisions:

- `t`, `t_max`, `t_remaining` — the clock, in seconds. The default episode is
  twelve of Lady's orbits, about 66 643 s.
- `geometry.range_bl_m` — Bandit to Lady. This is the number three of the
  Guard's four modes key on.
- `geometry.range_gb_m` — Guard to Bandit. Intercept is 1 m.
- `geometry.closing_speed_bl_ms` — negative means closing.
- `elements.{bandit,lady,guard}` — semi-major axis, eccentricity, inclination,
  RAAN, argument of perigee, true anomaly, period, altitude, perigee altitude.
- `altitude.usable_floor_km` / `usable_ceiling_km` — **250 and 1950**, not 200
  and 2000. The altitude filter rewrites thrust inside the 50 km margin, so
  these are the real bounds for planning.
- `guard.mode` — `station`, `anticipate`, `screen`, or `engage`. `anticipate`
  fires on the Guard's arrival-time estimate, not on range, so it can appear
  while the Bandit is still thousands of kilometres out.
- `dv.bandit_ms` — delta-v spent. Tracked, not budgeted.
- `dock_progress` — fraction of the 5 s dwell needed for capture.
- `outcome` — `null` while running, else `capture`, `intercept`,
  `bandit_deorbit`, `bandit_escape`, or `timeout`.

If the binary is missing, build it:
`cargo build --release -p lbg-agent`
