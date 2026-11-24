---
name: sweep_parameters
description: |
  Run the LBG simulator multiple times sweeping a single parameter across
  a list of values, returning the score at each value plus a recommendation
  for how to continue the search. Routes execution through the same
  oracle.evaluate machinery as the BO baseline and the oracle, so scores
  are directly comparable. Each value is evaluated as a separate cached
  run; diagnose_run / compare_runs can pick them up by run_id.
parameters:
  type: object
  properties:
    parameter_name:
      type: string
      description: |
        Which Params field to sweep. Common ones: 'wL_pos', 'wL_vel',
        'wU', 'wKOZ', 'gammaK', 'cbf_k0', 'cbf_k1'.
    values:
      type: array
      items: {type: number}
      description: |
        Values to sweep. Interpretation depends on `scale`:
          - scale='linear' (default in refine mode): physical values directly.
          - scale='log': log10-multipliers around a reference (Params default,
            or base_kwargs[parameter_name] if set). values=[-2,-1,0,1,2] →
            [0.01x, 0.1x, 1x, 10x, 100x] of reference.
        Optional in 'explore' mode (then defaults to log-spaced [-2,-1,0,1,2]).
        Required in 'refine' mode.
    scale:
      type: string
      enum: [linear, log]
      description: |
        'linear' (default): values are physical values.
        'log': values are log10-multipliers around the parameter's default.
    mode:
      type: string
      enum: [explore, refine]
      description: |
        'explore' (default): bracketing sweep. If values is omitted, defaults
          to log-spaced [-2,-1,0,1,2] around the parameter's default — four
          orders of magnitude. Best for first-pass diagnosis.
        'refine': narrow sweep, requires explicit values. Used after explore
          to drill into the best region.
    base_kwargs:
      type: object
      description: |
        All other simulator parameters held constant across the sweep.
        - Scenario fields ('guard_policy', 'guard_policy_kwargs', 'd_min') or
          a 'scenario' name (key into oracle.SCENARIOS) configure the world.
        - BOUNDS fields (wL_pos, wKOZ, etc.) override defaults.
        - IC aliases ('bandit_init', 'lady_init', 'guard_init') set ICs.
        - Other Params fields (T_sim, use_CBF, etc.) are also accepted.
        lady_static=True and lady_impulse_prob=0 are always applied for
        determinism (matching oracle/BO behavior).
    sweep_label:
      type: string
      description: A short label used to tag the run_ids (default 'sweep').
  required: [parameter_name]
metadata:
  domain: spacecraft-rendezvous
  cost: expensive   # one full simulate() per value
---

# sweep_parameters

Sweep a single Params field across a list of values; return per-value
metrics and a `recommendation` string telling you what to try next.

## When to use

- You've identified the right tactic but want to fine-tune the controller
  weights (e.g., "is wKOZ=1e7 or 1e9 better?").
- diagnose_run told you to change a knob but you don't know how far —
  use mode='explore' on that knob to bracket the range.
- You're confused why a tactic isn't working and want to see the score
  surface across a parameter.

## When NOT to use

- For parameters that need a strategic/geometric decision (use
  `propose_tactic` instead).
- For more than ~10 values (cost grows linearly in #values × T_sim).

## Returns

```
{
  "ok": true,
  "parameter_name": "wL_vel",
  "values": [...],         # physical values in physical units
  "scale": "log" | "linear",
  "mode": "explore" | "refine",
  "reference_value": <num>,
  "scores": [...],         # None if eval errored
  "d_BL_min": [...],       # None if eval errored
  "d_BG_min": [...],       # None if eval errored
  "feasible": [bool|None, ...],
  "run_ids": [...],
  "best_value": <num>,
  "best_score": <num>,
  "best_run_id": <str>,
  "monotone": "increasing" | "decreasing" | "non-monotone" | "flat",
  "saturation": <bool>,    # true if best is at endpoint of sweep
  "recommendation": <string>,
  "error_count": <int>,
  "errors": [<str|null>, ...],
  "summary": "..."
}
```

`recommendation` is the key field — it tells you what to do next without
having to read the curve. Example values:
  "best at upper endpoint (value=500) — extend sweep upward..."
  "best at value=50 (interior minimum)"
  "no feasible value found in range — widen sweep or relax constraint..."
