---
name: lbg_simulate
description: |
  Run the Lady-Bandit-Guard close-proximity-operations simulation with given
  initial conditions and controller parameters. Returns the trajectory metrics
  (min distance to Lady, min distance to Guard, score) and key events.
  Use this whenever you want to evaluate a candidate strategy, sweep parameters,
  or check what would happen under specific initial conditions.
metadata:
  domain: spacecraft-rendezvous
  cost: medium  # ~10 seconds wall-clock for a full sim
  schema_source: skill.py:PARAMETERS  # derived from oracle.evaluate.BOUNDS — do not duplicate here
---

# lbg_simulate

This skill runs the full LBG MPC + CBF simulation. It reuses the Python
re-implementation built in the lesson rebuild (HCW dynamics, lifted-prediction
QP-based MPC with soft keep-out, hard ECBF projection).

## Parameter schema

The JSON schema is built at import time by `skill.py` and is the
single source of truth — there's no parallel YAML copy in this file.
The 10 controller-config parameters (`wL_pos`, `wL_vel`, `wU`, `wKOZ`,
`terminal_factor`, `gammaK`, `Kkoz`, `buffer_extra`, `cbf_k0`, `cbf_k1`)
are derived from `oracle.evaluate.BOUNDS` so the agent, the CMA-ES oracle,
and the BO baseline always agree on which knobs exist and what their legal
ranges are. The remaining parameters (initial conditions, `T_sim`,
`lady_static`, `guard_policy`, etc.) are hand-defined in `skill.py`.

## When to use it

- You have a hypothesis about a parameter set or initial condition and want
  to know the outcome.
- You want to compare two candidate strategies head-to-head.
- You want to sweep one parameter while holding others fixed.

## What it returns

A JSON object with:
- `score` -- the official LBG score (lower is better, dominated by Guard term)
- `d_BL_min` -- minimum Bandit-Lady distance achieved (m)
- `d_BG_min` -- minimum Bandit-Guard distance achieved (m)
- `cbf_activations` -- how many steps the hard CBF intervened
- `final_d_BL` -- Bandit-Lady distance at sim end
- `n_steps` -- number of simulation steps actually executed (may be less than
  T_sim/dt if Bandit reached Lady early)
- `summary` -- a one-line natural-language description
- `run_id` -- opaque handle for the full simulation logs, cached in-process. Pass this to `diagnose_run`, `compare_runs`, or `sweep_parameters` to inspect or reuse the trajectory without re-running the simulation.

## Score interpretation

`score = d_BL_min^2 + 1e6 / (d_BG_min + 0.1)`

The score is dominated by the Guard term unless Lady is reached very closely.
A typical "good" score is in the range 5,000-15,000.
