---
name: analyze_geometry
description: |
  Analyze the geometric configuration of Bandit, Lady, and Guard at a single
  instant — without simulating. Returns separations, dominant axes, the
  bearing of Lady relative to Bandit, the interposition score (how much
  Guard sits between Bandit and Lady), the closing-rate vectors, and the
  HCW free-flight regime the relative motion would settle into. Use this
  to understand a starting configuration before deciding which tactic to
  use, or to confirm that a candidate maneuver makes geometric sense.
parameters:
  type: object
  properties:
    bandit_state:
      type: array
      items: {type: number}
      description: 6-vector LVLH state [rx, ry, rz, vx, vy, vz] of Bandit.
    lady_state:
      type: array
      items: {type: number}
      description: 6-vector LVLH state of Lady.
    guard_state:
      type: array
      items: {type: number}
      description: 6-vector LVLH state of Guard.
    d_min:
      type: number
      description: Keep-out radius in meters. Default 80.
  required: [bandit_state, lady_state, guard_state]
metadata:
  domain: spacecraft-rendezvous
  cost: cheap
---

# analyze_geometry

Pure geometric analysis of a Bandit/Lady/Guard state — no simulation.

## What it computes

### Separations
- `d_BL`, `d_BG`, `d_LG` (pairwise Euclidean distances)
- `d_BL_radial`, `d_BL_along`, `d_BL_cross` (component-wise to Lady)
- `safety_margin = d_BG - d_min`

### Closing rates
- `bandit_closing_lady_mps` — positive if Bandit is approaching Lady
- `guard_closing_bandit_mps` — positive if Guard is approaching Bandit
- `time_to_intercept_estimate_s` — naive `d_BG / closing_rate` if Guard is
  closing; `inf` otherwise

### Interposition geometry
- `interposition_score` ∈ [0, 1]: 1 = Guard is right between B and L on
  the line, 0 = Guard is well off the line
- `guard_offset_perpendicular_m` — distance from Guard to the B→L line
- `guard_along_BL_fraction` — where on the B→L segment Guard projects
  (0 = at Bandit, 1 = at Lady, outside [0,1] = beyond endpoints)

### HCW mode prediction (if all controls were zero)
- Whether Bandit's relative state vs Lady would drift, oscillate, or both
- The energy-matching check: would Bandit be on the same orbit period as
  Lady if both went silent?

### Approach corridors
- `lady_bearing_from_bandit` — unit vector from Bandit to Lady (which axis
  dominates)
- `clear_corridors_score`: for each major axis, an estimate of how clear
  that axis is from Guard (high = good for an approach in that direction)

## Returns
A nested dict with all of the above, plus a `summary` natural-language
sentence.
