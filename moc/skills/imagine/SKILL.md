---
name: imagine
description: |
  Predict, in imagination, how a fast approach to the Lady plays out against
  a learned model of the Guard that you choose. Exact orbital physics for
  Bandit and Lady; a world-model planner (sampling-based search with a
  race-or-fight arbiter) tries to reach the Lady while staying 80 m clear of
  the imagined Guard. Returns the predicted outcome (capture / intercept =
  keep-out breach / timeout / truncated) and a Guard threat timeline: when the
  Guard comes closest, how fast it closes, and when it first gets inside
  300 / 150 / 80 m. Uses NO simulations from your budget, but has its own cap
  of 5 calls per run and takes up to ~2 minutes. The Guard model is a learned
  approximation; pick the model that matches the scenario's Guard
  description, and if none fits, the closest one - treat the prediction as a
  hint and verify with a real simulation.
parameters:
  type: object
  properties:
    guard_model:
      type: string
      enum: [pd, lqdg, lqdg_defender, sentinel, lqdg_hybrid, zem_dg]
      description: Which learned Guard model to imagine against.
    effort:
      type: string
      enum: [quick, normal]
      description: Planner search effort. quick (default) is faster; normal is the full published planner and may be truncated by the time limit.
  required: [guard_model]
metadata:
  optional: true
  domain: spacecraft-rendezvous
  cost: expensive
---

# imagine

Budget: 5 calls per run. Failed calls and timeouts also use one. Repeating an
identical call returns the cached result for free; a `truncated` result is
not cached, so repeating it runs again and counts.

Imagination, not simulation: the result is what the world-model planner
expects against the chosen Guard model. It does not give you a path; you turn
it into tactic and MPC / ECBF settings yourself and check with a real run.

## Fields

- `outcome`, `t_end_s`: predicted end (`capture`, `intercept` = Guard got
  inside the 80 m keep-out, `timeout`, or `truncated` = the time limit hit
  first, so the outcome is unknown beyond `t_end_s`).
- `min_d_GB_m`, `t_min_d_GB_s`: closest Guard-Bandit distance and when.
- `d_BL_at_min_d_GB_m`: Bandit-Lady distance at that moment (how far from the
  goal the Guard's best pass happens).
- `max_closing_speed_GB_mps`: fastest Guard closing speed on the Bandit.
- `t_first_inside_m`: first time the Guard is within 300 / 150 / 80 m of the
  Bandit (`null` = never).
- `t_inside_80m_s`, `min_d_BL_m`, `fight_s`, `engagements`: time in the
  keep-out, closest Lady approach, planner fight time and count.
- `imagine_calls_used`, `imagine_cap`, `cached`: budget bookkeeping.

## Using it

- Does the chosen Guard model threaten a direct race at all? `capture` with a
  large `min_d_GB_m` (several hundred metres) says a fast approach is safe;
  `intercept`, or a small `min_d_GB_m`, says it is not.
- Timing: `t_first_inside_m` and `t_min_d_GB_s` say when and how early the
  Guard becomes dangerous, so when the Bandit should be committed or past.
  A high `max_closing_speed_GB_mps` means little time to react.
- Margins: `min_d_GB_m` relative to 80 m tells you how much keep-out margin or
  ECBF conservatism to keep; `d_BL_at_min_d_GB_m` says whether the squeeze
  happens early or close to the goal.
- Compare two guard models (the scenario's description may fit more than one)
  to see how robust the conclusion is.
