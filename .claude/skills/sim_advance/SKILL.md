---
name: sim_advance
description: >
  Execute one maneuver directive until a checkpoint trips, then hand control
  back. This is the workhorse — it is how the Bandit actually flies. Use it for
  every maneuver, with an explicit checkpoint list so control returns when
  something worth deciding about happens.
---

# sim_advance

```bash
cd /home/maxwell/RustroverProjects/WorldModelSimulation
./target/release/lbg-tool advance --json '{
  "run_id": "run1",
  "directive": {"kind": "phase_to", "alt_km": 900.0},
  "until": [{"kind": "burn_complete"}, {"kind": "guard_mode_change"}]
}'
```

## Directives

| Directive | JSON |
|---|---|
| Zero thrust | `{"kind": "coast"}` |
| Bank phase, no thrust | `{"kind": "drift"}` |
| Go to a circular orbit | `{"kind": "phase_to", "alt_km": 900.0}` |
| Null the plane error | `{"kind": "plane_correct", "max_dv": null}` |
| Bias the Guard | `{"kind": "decoy", "dir_lvlh": [0,0,1], "duration_s": 600.0}` |

`endgame` is not accepted here — use the `handoff` skill.

## Say why

Add a `note` and it is stored on the timeline entry:

```bash
./target/release/lbg-tool advance --json '{
  "run_id": "run1",
  "directive": {"kind": "phase_to", "alt_km": 750.0},
  "until": [{"kind": "burn_complete"}],
  "note": "750 km ring - propose_tactic ranked it 0.95, keeps eta_s above anticipate_on longest"
}'
```

Free text, never read by the simulation. It is what the 3D view's log panel
shows beside the directive, and what `run_report` reads back — a timeline of
`phase_to` calls records what happened and none of the reasoning. Write the
*why*, not the what: the directive already says the what. `handoff` takes one
too.

## Checkpoints

Evaluated after every tick; the first to fire stops the run.

| Checkpoint | JSON |
|---|---|
| Range to Lady | `{"kind": "range_bl_below", "m": 25000}` |
| Range to Guard | `{"kind": "range_gb_below", "m": 5000}` |
| Phase gap | `{"kind": "phase_gap_below_deg", "deg": 1.0}` |
| Maneuver finished | `{"kind": "burn_complete"}` |
| Guard changed mode | `{"kind": "guard_mode_change"}` |
| Elapsed time | `{"kind": "t_elapsed", "s": 3600}` |
| Absolute time | `{"kind": "t_absolute", "s": 40000}` |
| Perigee warning | `{"kind": "perigee_below_km", "km": 260}` |
| Episode over | `{"kind": "episode_done"}` |

`episode_done` is always active whether or not you list it.

## Rewinding

A bad advance is undoable — replay makes it free:

```bash
./target/release/lbg-tool undo --json '{"run_id": "run1", "to_index": 2}'
```

Keeps the first two timeline entries and discards the rest. Prefer this to
pushing a failing plan into the clock limit.

## What comes back

The same status block as `orbital_status`, plus `tripped` — the name of the
checkpoint that fired.
