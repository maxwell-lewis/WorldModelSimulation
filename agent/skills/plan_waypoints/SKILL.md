---
name: plan_waypoints
description: |
  Run an LBG simulation where Bandit follows an explicit list of 3D waypoints
  before its final approach to Lady. Each waypoint is a RELATIVE OFFSET from
  Lady's drifting position, NOT absolute coordinates. For example, a waypoint
  of [0, 0, 400] means "go to a point 400m above Lady wherever she is."
  After visiting all waypoints in order (within wp_radius), Bandit reverts
  to a direct rendezvous with Lady. Use this for cross-track flank, anti-orbit
  dive, or any tactic that needs a non-direct geometric path. Returns a
  run_id you can pass to diagnose_run for failure analysis.
parameters:
  type: object
  properties:
    waypoints:
      type: array
      items:
        type: array
        items: {type: number}
      description: |
        Ordered list of 3D RELATIVE offsets [dx, dy, dz] from Lady's
        position. Bandit will visit them in sequence, then aim at Lady.
        Example: [[100, -400, 0], [0, 0, 0]] for an anti-orbit dive.
    bandit_init:
      type: array
      items: {type: number}
      description: 6-vector LVLH state [rx, ry, rz, vx, vy, vz] for Bandit. Default [0,0,0,0,0,0].
    lady_init:
      type: array
      items: {type: number}
      description: 6-vector LVLH state for Lady. Default [800, 200, -50, 0, 0, 0].
    guard_init:
      type: array
      items: {type: number}
      description: 6-vector LVLH state for Guard. Default [-500, -200, 100, 0, 0, 0].
    T_sim:
      type: number
      description: Total simulation time in seconds. Default 1800.
    wL_pos:
      type: number
      description: MPC weight on Bandit-Lady (or waypoint) position tracking. Default 30.
    wL_vel:
      type: number
      description: MPC weight on velocity tracking. Default 5.
    wU:
      type: number
      description: MPC weight on control effort. Default 5e-5.
    wKOZ:
      type: number
      description: Keep-out-zone slack penalty. Raise (e.g. 1e10) to enforce d_BG >= 80m more strictly. Default 1e8.
    wp_radius:
      type: number
      description: How close to a waypoint counts as "reached", in meters. Default 10.
    guard_policy:
      type: string
      enum: [pd, lqdg, lqdg_defender, lqdg_hybrid, hj_reachability]
      description: Which Guard adversary to use. Default "pd".
    guard_policy_kwargs:
      type: object
      description: Optional dict of overrides for the Guard policy constructor.
    cbf_k0:
      type: number
      description: ECBF position gain. Raise (e.g. 4 or 8) to keep Bandit further from Guard's keep-out boundary. Default 2.
    cbf_k1:
      type: number
      description: ECBF velocity gain. Raise (e.g. 6 or 10) for earlier reaction to Guard's approach velocity. Default 3.
    gammaK:
      type: number
      description: Soft-KOZ linearization slope used in the MPC. Default 2. Lower = stricter, higher = looser.
    Kkoz:
      type: integer
      description: Number of predictive keep-out constraints added in the MPC horizon. Default 8.
    buffer_extra:
      type: number
      description: Distance beyond d_min where KOZ predictive constraints start activating. Default 60m.
  required: [waypoints]
metadata:
  domain: spacecraft-rendezvous
  cost: medium
---

# plan_waypoints

Use this when you want Bandit to follow a specific geometric path before
attempting rendezvous with Lady — flanking, anti-orbit ambushes, or
cross-track approaches. Returns a run_id you can pass to diagnose_run.

## Returns

- `ok` — true on completion
- `run_id` — pass to diagnose_run / compare_runs for full-log analysis
- `score`, `d_BL_min`, `d_BG_min`, `cbf_activations`, `final_d_BL`,
  `n_steps`, `waypoints_visited`, `guard_policy`, `summary`

## Tactical guidance

1. **Cross-Track Flank**: Routing Bandit through +z or -z bypasses the
   Guard's in-plane interposition. Effective vs both PD and LQDG.
2. **Waypoint Clearance**: Bandit considers a waypoint reached within
   `wp_radius` meters (default 10). For aggressive tactics, raise
   wp_radius to 25-50 so Bandit doesn't get stuck circling a moving target.
3. **Final Approach**: After the last waypoint, Bandit's MPC reverts to
   tracking Lady directly. Place [0, 0, 0] as the final waypoint to make
   this transition explicit.
4. **CBF Interaction**: The hard CBF stays active during waypoint
   following. Don't place waypoints inside Guard's predicted KOZ.
5. **wKOZ tuning**: If a waypoint plan violates the Guard KOZ
   (d_BG_min < 80), retry with wKOZ=1e10 to enforce more strictly,
   or pick a waypoint farther from Guard's path.
