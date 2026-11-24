---
name: compare_runs
description: |
  Compare two or more LBG simulation runs side-by-side and return a structured
  delta: which run had a better score, how the trajectories differed, what
  parameters or initial conditions changed, and what the comparison suggests
  about which direction to push next. Use this AFTER running multiple
  lbg_simulate variants to evaluate A/B (or A/B/C) experiments without
  manually staring at numbers. Pairs especially well with diagnose_run for
  understanding WHY one variant won.
parameters:
  type: object
  properties:
    run_ids:
      type: array
      items: {type: string}
      description: |
        List of 2 or more run_ids (from prior lbg_simulate calls) to compare.
        The comparisons are pairwise against the first run_id (the
        "baseline"); first run is the reference.
    baseline_label:
      type: string
      description: Optional human-readable label for the baseline run. Default "baseline".
  required: [run_ids]
metadata:
  domain: spacecraft-rendezvous
  cost: cheap
---

# compare_runs

Side-by-side comparison of multiple LBG simulation runs.

## What it analyzes

For each non-baseline run, it computes:
- **Score delta** vs baseline (positive = worse, negative = better since lower
  is better)
- **d_BL_min delta** — how much closer (or farther) to Lady
- **d_BG_min delta** — keep-out margin change
- **Trajectory divergence** — RMS difference between Bandit's positions
  over time (after time-aligning the runs)
- **Parameter diff** — which `Params` fields differ between runs
- **Failure mode change** — did the primary failure mode change?

## Returns

```
{
  "ok": true,
  "baseline": {"run_id": ..., "label": ..., "score": ..., "d_BL_min": ..., "d_BG_min": ...},
  "variants": [
    {
      "run_id": ...,
      "score": ..., "score_delta": <num>,
      "d_BL_min": ..., "d_BL_min_delta": <num>,
      "d_BG_min": ..., "d_BG_min_delta": <num>,
      "trajectory_rms_divergence_m": <num>,
      "parameter_diff": {key: {baseline: ..., variant: ...}},
      "verdict": "<better|worse|similar> by <score_delta>"
    },
    ...
  ],
  "best_run_id": "<run_id with lowest score>",
  "summary": "<one-line ranking>",
  "recommendations": [...]
}
```

## When to use

- You ran a baseline and a variant and want to know if the variant helped.
- You did a small parameter sweep manually and want to see which value won.
- You tried a tactic from `propose_tactic` and want to confirm it beat the
  baseline.
