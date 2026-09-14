---
name: diagnose_run
description: |
  Analyze a completed LBG simulation in detail and return structured diagnostic
  observations: closest-approach geometry, Guard's closing pattern, CBF
  activation context, control saturation, dominant HCW relative-motion mode,
  and characteristic failure modes ("Guard latched onto Bandit", "Bandit
  overshot Lady", "CBF deflected away from Lady", etc.). Use this AFTER
  running lbg_simulate to understand WHY the score came out the way it did,
  so you can hypothesize a better tactic. Requires a run_id from a prior
  lbg_simulate call (lbg_simulate writes its full logs to a run cache and
  returns a run_id; pass that here).
parameters:
  type: object
  properties:
    run_id:
      type: string
      description: |
        The run_id returned by a prior lbg_simulate call. The full logs
        (positions, velocities, controls, distances over time) are
        retrieved from the run cache.
  required: [run_id]
metadata:
  domain: spacecraft-rendezvous
  cost: cheap
---

# diagnose_run

Convert a raw LBG simulation log into structured diagnostic observations.

## What gets analyzed

The diagnostics are organized into themes:

### Closest-approach geometry
- When did Bandit get closest to Lady? Coming in or going out?
- When did Guard get closest to Bandit? From which direction (radial,
  along-track, cross-track)?
- Were the two minima simultaneous or separated in time?

### Guard interception pattern
- Did Guard stick to Bandit (continuous low d_BG)?
- Did Guard intercept once and miss?
- Did Guard cycle around Bandit (HCW relative-orbit pattern)?

### CBF activation analysis
- How many times did the hard CBF fire?
- Was the CBF active near the closest-approach to Lady (lost a chance)?

### Control authority
- Fraction of steps with control saturated at u_max
- Fraction of steps with control rate-limited at du_max
- Total integrated thrust (a proxy for fuel consumed)

### Dominant HCW mode in relative trajectory
- Drift mode (linear-in-time along-track) — bad, suggests energy mismatch
- Oscillation mode (closed ellipse) — neutral, bounded relative motion
- Forced mode (driven by control) — controller doing useful work

### Failure-mode classification
The diagnoser tries to fit one of several known patterns:
- `latched_guard` — Guard sits within d_min + 30 m for >50% of the run
- `overshoot` — Bandit's closest-approach to Lady was a flyby
- `cbf_deflection` — CBF activated near the rendezvous attempt
- `saturation_limit` — controller spent >40% of run at u_max
- `successful_rendezvous` — d_BL_min < 30 m without keep-out violation
- `clean_avoidance` — Bandit played safe, didn't try
- `mixed` — none of the above clearly dominant

### Recommendations (structured)
`recommendations` is a list of per-knob suggestions grounded in this run's
metrics and the actual values used (not defaults). Each entry:
```
{
  "knob": "wL_vel",
  "direction": "increase",
  "current_default_or_used": <float>,
  "suggested_value": <float>,
  "magnitude": "small" | "moderate" | "large" | "extreme",
  "reasoning": "<one-line natural-language justification>"
}
```
Rules:
- Overshoot (rel_speed_at_BL_min > 1 m/s, d_BL_min in [5, 500] m):
  raise wL_vel by (closing_speed)² (clamped to ≥ 2x). Alternative:
  increase terminal_factor 3x.
- KOZ violation AND reached Lady (d_BG_min < d_min, d_BL_min < 5 m):
  raise buffer_extra (+60 m). Alternative: raise wKOZ 10x.
- KOZ violation, missed Lady (d_BG_min < d_min, d_BL_min ≥ 5 m):
  if CBF active > 10% of steps, raise cbf_k0 and cbf_k1 by 5x; otherwise
  raise wKOZ 50x (the predictive keep-out isn't binding).
- Failed to reach Lady, no overshoot, no KOZ issue: raise wL_pos 8x.
  Alternative: double T_sim if it was under 1500s.
- Saturation-heavy + d_BL_min > 100 m: drop wL_pos to 0.3x.
- Successful rendezvous: empty list.

`notes` is a separate list of narrative blurbs that don't fit the
structured form (e.g., "Guard latched — try cross-track tactic").
