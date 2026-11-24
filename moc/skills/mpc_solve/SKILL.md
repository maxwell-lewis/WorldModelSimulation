---
name: mpc_solve
description: |
  Solve one step of the LBG MPC quadratic program for the Bandit, given
  current Bandit/Lady/Guard states and controller weights. Returns the
  first acceleration command in the optimal sequence — what the MPC
  controller would apply right now. Useful when you want the "best plan"
  acceleration without running a full simulation, or when comparing tuning
  choices analytically.
parameters:
  type: object
  properties:
    bandit_state:
      type: array
      items: {type: number}
      description: 6-vector LVLH state of Bandit.
    lady_state:
      type: array
      items: {type: number}
      description: 6-vector LVLH state of Lady (the rendezvous target).
    guard_state:
      type: array
      items: {type: number}
      description: 6-vector LVLH state of Guard. Default [-500, -200, 100, 0, 0, 0] (far away).
    u_prev:
      type: array
      items: {type: number}
      description: Previously applied 3-vector acceleration (for rate constraint). Default zero.
    Hp:
      type: integer
      description: Prediction horizon in steps. Default 60.
    Hu:
      type: integer
      description: Control horizon in steps. Default 12.
    wL_pos:
      type: number
      description: Tracking weight on position-to-Lady. Default 30.
    wL_vel:
      type: number
      description: Tracking weight on velocity-to-Lady. Default 5.
    wU:
      type: number
      description: Effort weight. Default 5e-5.
    wKOZ:
      type: number
      description: Slack penalty for Guard keep-out. Default 1e8.
    u_max:
      type: number
      description: Per-axis acceleration cap. Default 0.03.
    du_max:
      type: number
      description: Per-axis acceleration rate cap. Default 0.02.
    d_min:
      type: number
      description: Keep-out radius. Default 80.
    enable_KOZ:
      type: boolean
      description: Whether to add predictive keep-out constraints. Default true (only added if Guard is near).
  required: [bandit_state, lady_state]
metadata:
  domain: spacecraft-rendezvous
  cost: cheap   # ~30 ms per solve
---

# mpc_solve

Single-step solve of the LBG MPC quadratic program.

## What this gives you

The first 3 entries of the QP's optimal block-control sequence — i.e., the
acceleration the controller would apply *right now* given the current state
and configured weights. This is much faster than `lbg_simulate` (one QP solve
vs thousands) and lets you ask questions like "what does the controller want
to do at this state?" without committing to a full closed-loop run.

## Caveats

- This is *one* QP solve at the current step. It does not propagate forward.
- Lady and Guard are predicted internally over the horizon (Lady drifts
  freely; Guard runs its PD-toward-midpoint policy with frozen Bandit).
- The result includes the QP solver's exit status; if `success = false`,
  trust nothing else in the response.

## Returns

- `u_cmd` — the first 3-vector of optimal acceleration
- `success` — whether the solver converged
- `slack_max` — largest active KOZ slack (large means KOZ couldn't be satisfied
  cleanly and the controller is paying penalty for violation)
- `predicted_d_BL_horizon_end` — predicted Bandit-Lady distance at end of horizon
  if u_cmd is applied
- `kkoz_active` — number of predictive KOZ constraints actually added
