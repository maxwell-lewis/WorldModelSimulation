---
name: run_report
description: >
  Full episode narrative — every directive flown, how long each took, which
  checkpoint ended it, the closest approach achieved, and the outcome. Use to
  produce the final answer, or to review what happened before replanning.
---

# run_report

```bash
cd /home/maxwell/RustroverProjects/WorldModelSimulation
./target/release/lbg-tool report --json '{"run_id": "run1"}'
```

## What comes back

The status block, plus:

- `timeline` — one row per directive: `index`, `t_start`, `t_end`,
  `duration_s`, the `directive` itself, and `tripped`.
- `closest_approach_m` — the minimum Bandit-Lady range over the whole episode.
  The passive baseline for seed 0 is 12 304 km, so anything far below that is
  the strategic layer working.
- `trail` — 100 downsampled rows of `[t, range_bl, range_gb, alt_bandit]`.

`index` is what `undo`'s `to_index` counts.
