---
name: hcw_propagate
description: |
  Propagate a spacecraft's relative state forward in time using the
  Hill-Clohessy-Wiltshire linearized dynamics around a circular reference orbit
  (default: 400 km LEO). Optionally apply a constant control acceleration over
  the propagation interval. Use this to predict where Lady or Guard will be
  in N seconds without running a full LBG simulation.
parameters:
  type: object
  properties:
    state:
      type: array
      items: {type: number}
      description: 6-vector LVLH state [rx, ry, rz, vx, vy, vz] in meters and m/s.
    duration:
      type: number
      description: Propagation duration in seconds.
    acceleration:
      type: array
      items: {type: number}
      description: Optional constant 3-vector control acceleration [ax, ay, az] in m/s^2. Default zero (free drift).
    dt:
      type: number
      description: Integration timestep in seconds. Default 0.2.
    altitude_km:
      type: number
      description: Reference orbit altitude in km. Default 400.
  required: [state, duration]
metadata:
  domain: spacecraft-rendezvous
  cost: cheap
---

# hcw_propagate

Linear-time propagation under the HCW (Clohessy-Wiltshire) equations.

## When to use

- "Where will Lady be in 30 seconds if she keeps drifting?"
- "If I apply 0.02 m/s^2 in the +y direction for 10 seconds, where do I end up?"
- Quick state predictions without invoking the full MPC+CBF loop.

## What it returns

- `final_state` -- the 6-vector LVLH state at t = duration
- `final_position` -- just the 3-vector position
- `delta_position` -- displacement from the initial position

## Notes

The HCW linearization is accurate within a few hundred meters of the reference
orbit. Outside that, errors grow nonlinearly. For the LBG scenario (typical
separations under 2 km), HCW is an excellent approximation.
