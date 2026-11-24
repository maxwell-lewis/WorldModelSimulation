---
name: propose_tactic
description: |
  Propose one or more tactical maneuver plans for Bandit given the current
  state and the Guard policy class.  Each tactic encodes a piece of orbital
  mechanics or game theory that an LLM cannot derive on its own — drawing
  on a curated playbook ('cross-track flank', 'anti-orbit dive',
  'energy-match drift', etc.) — and returns concrete `waypoints` and
  parameter overrides ready to pass into lbg_simulate. Use this whenever
  diagnose_run says the current strategy is failing, or before a first
  attempt against an unfamiliar Guard.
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
      description: 6-vector LVLH state of Lady.
    guard_state:
      type: array
      items: {type: number}
      description: 6-vector LVLH state of Guard.
    guard_policy:
      type: string
      enum: [pd, lqdg, lqdg_defender, lqdg_hybrid, hj_reachability, unknown]
      description: |
        Which Guard policy class is active.  "pd" is the reactive
        midpoint-tracker; "lqdg" is the strategic differential-game
        policy; "lqdg_defender" is the Lady-aware LQDG variant that
        anchors to a point on the Bandit-Lady line; "lqdg_hybrid" is
        the defender-by-default with opportunistic LQDG interception;
        "unknown" returns a generic tactic ranking.
    n_tactics:
      type: integer
      description: How many tactics to return (default 3, max 5).
    d_min:
      type: number
      description: Keep-out radius in meters. Default 80.
  required: [bandit_state, lady_state, guard_state, guard_policy]
metadata:
  domain: spacecraft-rendezvous
  cost: cheap
---

# propose_tactic

Curated playbook of tactical maneuvers for the LBG game. Each tactic is
backed by a piece of domain knowledge — orbital mechanics, control
theory, or game-theoretic reasoning — and produces concrete `waypoints`
and parameter overrides you can plug directly into `lbg_simulate`.

## Available tactics

### 1. `direct_approach`
Straight at Lady, no waypoints. The honest baseline. Works against weak
adversaries (PD), fails when Guard can interpose strategically.

### 2. `cross_track_flank`
Inserts a single waypoint at `Lady + (0, 0, ±Δz)` — typically Δz ≈ 100–300 m.
Bandit climbs out of plane to break Guard's in-plane interposition, then
descends back to Lady from above/below.
**Why it works**: PD Guard tracks the Bandit-Lady midpoint; lifting Bandit
out-of-plane drags the midpoint along with him, but Guard's response is
in-plane-biased (his initial velocity tends to be in-plane). LQDG
Guard does follow into z, but the climb adds delay.

### 3. `anti_orbit_dive`
Waypoint at `Lady + (Δr, Δy, 0)` chosen so HCW relative motion carries
Bandit *past* Lady on a natural orbit. Specifically:
  - Δr = +50 to +200 m (above the chief)
  - Δy = -300 to -500 m (behind in along-track)
This sets up a free-flight ellipse that loops Bandit toward Lady without
requiring sustained thrust — Bandit "ambushes" rather than chases.
**Why it works**: HCW free flight is closed elliptical motion. By picking
the right offset, Bandit's natural drift carries him to Lady. Guard
(LQDG or PD) doesn't anticipate the orbit-mechanics-based approach because
the policies model interposition, not Kepler.

### 4. `energy_match_drift`
Pick a Bandit waypoint with `dot_y_offset = -2 n * x_offset` so the offset
itself satisfies the HCW energy-matching condition (Module 1.10): no
secular along-track drift. This makes the maneuver minimum-thrust.
**Why it works**: an energy-matched offset is "free" in the sense that
Bandit doesn't need sustained control to maintain it. Guard sees less
thrust signature, which against LQDG is meaningful because LQDG's gain
schedule keys off relative-velocity terms.

### 5. `burn_and_coast`
Pick a waypoint *well past* Lady (e.g., 2× the actual offset), let
Bandit's MPC track that aggressive target for a while (full saturation),
then on the next call set the waypoint back to Lady's position. The high
initial thrust pushes Bandit hard before LQDG can settle into its
optimal feedback regime.
**Why it works**: LQDG assumes both players play Nash from the start.
A sudden large excursion in Bandit's plan is outside the linearization
neighborhood used by the saddle-point Riccati. Guard's tracking lags.

## Guard-class adjustments

Each tactic gets a *suitability score* per Guard class. The skill
returns the top-N tactics ranked by suitability for the requested class:

| Tactic               | vs PD  | vs LQDG | vs LQDG-Defender | vs LQDG-Hybrid |
|----------------------|--------|---------|------------------|----------------|
| direct_approach      | high   | low     | very low         | very low       |
| cross_track_flank    | high   | medium  | medium           | medium         |
| anti_orbit_dive      | medium | high    | medium-low       | low            |
| energy_match_drift   | low    | medium  | low              | low            |
| burn_and_coast       | medium | medium  | medium           | high           |

The Lady-aware policies (`lqdg_defender`, `lqdg_hybrid`) anchor on Lady,
so tactics that exploit the bandit-vs-guard 1-vs-1 game structure (like
`anti_orbit_dive`) lose effectiveness. Conversely `burn_and_coast`
shines vs the hybrid because its sudden mode-switch from DEFEND to
INTERCEPT lags behind a high-thrust excursion.

The scoring also factors in the current geometry:
- If Guard isn't interposing, `direct_approach` jumps to top.
- If Guard is in-plane only, `cross_track_flank` rises.
- If d_BL is very large, `anti_orbit_dive` benefits from the long ellipse.

## Returns

```
{
  "ok": true,
  "tactics": [
    {
      "name": "<tactic_name>",
      "rationale": "<why this tactic is suggested for this geometry>",
      "waypoints": [[x, y, z], ...],     # offsets relative to Lady
      "wp_radius": <meters>,
      "param_overrides": {wL_pos: ..., ...},
      "suitability_score": 0..1
    },
    ...
  ],
  "summary": "<one-line ranking>"
}
```

Pass any of the returned tactics into `lbg_simulate` directly: copy
`waypoints` and `wp_radius` into the params, and merge `param_overrides`
into the call.
