---
name: propose_tactic_global
description: >
  Ranked tactical options for the current geometry and Guard mode, each
  returned as concrete directives ready to submit to sim_advance. Covers
  eta-masked approach, plane correction during drift, decoy-then-reverse,
  plane-split approach, the patient high ring, and the late-commit dive. Use
  when choosing how to approach, or when the current approach is not working.
---

# propose_tactic_global

```bash
cd /home/maxwell/RustroverProjects/WorldModelSimulation
./target/release/lbg-tool propose_tactic --json '{"run_id": "run1", "n": 3}'
```

## What comes back

`tactics`, ranked by `suitability` (0 to 1). Each has `name`, `rationale`,
`burn_seconds_est`, and `directives` — submit those to `sim_advance` in order.

## The playbook

- **`eta_masked_approach`** — of the candidate phasing rings, fly the one that
  keeps the Guard's minimum-time estimate above `anticipate_on` longest. The
  ranking is measured, not argued: each candidate is walked through
  `assess_guard` first. Range alone no longer keeps the Guard asleep.
- **`plane_correction_during_drift`** — plane error is the most expensive item
  in the game. Correcting 1.5° measured 208 m/s and **14 276 s of wall clock**,
  because the node gate fires over only ~29% of each orbit. Sequencing it before
  the phasing campaign does not fit the clock; issue it during the drift leg,
  where it overlaps idle coasting and barely perturbs the drift rate. **Then
  re-run `plan_phasing`.** The drift-end `t_absolute` and the return altitude
  from the earlier solve are one bundle, computed against the uncorrected orbit;
  reusing them after a plane change put a measured arrival at 839 960 m instead
  of the planned 6 749 m. Re-solving after the correction landed 35 698 m
  predicted against 35 698 m actual.
- **`patient_high_ring`** — sit high, let Lady come round, pay the return
  transfer late. Slow, but it reads patient to the Guard the whole way.
- **`decoy_then_reverse`** — bias the prediction one way, let the Guard commit
  its lead point, reverse, approach from the other side.
- **`plane_split_approach`** — arrive out of Lady's plane. The Guard's lead
  point is one point on one bearing; `sentinel` anchors its block point on the
  Lady-Bandit line.
- **`late_commit_dive`** — cross every threshold fast, so the Guard's PD law is
  still settling when the terminal run starts, and let terminal guidance brake
  the hot arrival.

Two tactics were retired on 2026-08-30 and will never be proposed:
`below_threshold_phasing` assumed the Guard sleeps until 300 km, and
`ballistic_miss_approach` assumed it cannot see thrust.

Ranking accounts for the current range and Guard mode, so re-run it after a
mode change rather than reusing an earlier ranking.
