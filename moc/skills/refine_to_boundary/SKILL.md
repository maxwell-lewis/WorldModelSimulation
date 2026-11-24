---
name: refine_to_boundary
description: |
  Line-search between TWO configurations you have already reasoned about: a
  keep-out-SAFE one (d_BG_min >= 80) and a more aggressive one that gets
  closer to the Lady but violates (or risks) the Guard keep-out. The skill
  interpolates between them, binary-searches the feasibility boundary in a
  few counted simulations, and returns the best keep-out-safe configuration
  found plus its run_id. Use this INSTEAD of manually oscillating
  ("tighten -> violate -> back off") — it does that search optimally in
  3-5 sims. Both endpoints are simulated too (cached ones are free).
parameters:
  type: object
  properties:
    config_safe:
      type: object
      description: |
        Full 10-parameter controller config known (or believed) to be
        keep-out-safe. Same keys as lbg_simulate.
    config_violating:
      type: object
      description: |
        Full 10-parameter config that closes more on the Lady but violates
        the keep-out (or that you want to push toward). Same keys.
    n_steps:
      type: integer
      description: Number of interpolation probes (default 4; each is one sim).
  required: [config_safe, config_violating]
---

# refine_to_boundary

Bisection on the straight line between two configs in parameter space.
Probe t in (0,1): config(t) = (1-t)*safe + t*violating (integers rounded).
If a probe is keep-out-safe the search moves toward the violating end
(closer approach), otherwise back toward the safe end. Returns the best
safe probe seen (lowest d_BL_min with d_BG_min >= 80), its run_id (cached
full trajectory — pass to diagnose_run), and the probe history.

Gotchas:
- Linear interpolation in raw parameter values; for log-scaled weights the
  midpoint is arithmetic, not geometric. Good enough for boundary finding.
- If BOTH endpoints are safe, it still returns the best of what it probed
  (the violating end may simply be a deeper-approach config).
- If NOTHING probed is safe, ok=false with the probe history so you can
  pick a new safe anchor.
