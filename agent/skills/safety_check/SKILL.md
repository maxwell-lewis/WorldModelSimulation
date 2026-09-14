---
name: safety_check
description: |
  Check whether a candidate Bandit acceleration is safe under the
  relative-degree-2 ECBF (Exponential Control Barrier Function) for the
  Bandit-Guard keep-out zone, given current Bandit and Guard states. If
  the candidate is unsafe, returns the closest safe acceleration found
  by projecting onto the CBF half-space subject to box bounds.
  Use this whenever you propose a thrust command and want to know whether
  it would violate the keep-out zone.
parameters:
  type: object
  properties:
    bandit_state:
      type: array
      items: {type: number}
      description: 6-vector LVLH state of Bandit [rx, ry, rz, vx, vy, vz].
    guard_state:
      type: array
      items: {type: number}
      description: 6-vector LVLH state of Guard.
    u_cmd:
      type: array
      items: {type: number}
      description: 3-vector candidate acceleration command [ax, ay, az] in m/s^2.
    guard_accel:
      type: array
      items: {type: number}
      description: Optional 3-vector estimate of Guard's instantaneous acceleration. Default zero.
    d_min:
      type: number
      description: Keep-out radius in meters. Default 80.
    u_max:
      type: number
      description: Per-axis acceleration limit in m/s^2. Default 0.03.
    cbf_k0:
      type: number
      description: ECBF position gain k0. Larger = more conservative. Default 2.0.
    cbf_k1:
      type: number
      description: ECBF velocity gain k1. Larger = more conservative. Default 3.0.
  required: [bandit_state, guard_state, u_cmd]
metadata:
  domain: spacecraft-rendezvous
  cost: cheap   # ~1 ms
---

# safety_check

Hard ECBF safety filter for the Bandit-Guard keep-out zone.

## Background

The safety function is `h(r_B, r_G) = ||r_B - r_G|| - d_min`. The set
`{h >= 0}` is the safe set (Bandit at least `d_min` away from Guard).
For relative degree 2 dynamics, the ECBF condition is

    h_ddot + k1 h_dot + k0 h >= 0

which, when k0, k1 > 0 are chosen so the polynomial has two negative
real roots, guarantees forward-invariance of `{h >= 0}` if it holds
initially.

This skill checks the condition for the proposed `u_cmd`. If it fails,
the skill solves a small QP that finds the closest u to u_cmd satisfying
both the CBF inequality and the box bounds `|u_i| <= u_max`.

## When to use

- You propose a control command and want to verify it's safe before
  applying it.
- You want to know how aggressive your safety margin is at this state
  (the `h_value` and `h_dot` returned tell you).
- You want a "safe-by-default" version of a candidate command.

## Returns

- `is_safe` — boolean, whether u_cmd already satisfies the ECBF condition
- `u_safe` — the projected safe command (equals u_cmd if `is_safe`)
- `h_value` — current safety margin in meters
- `h_dot` — rate of change of margin, m/s
- `rhs` — the ECBF threshold the projection satisfies
- `correction_norm` — `||u_safe - u_cmd||`, how much the command was modified
