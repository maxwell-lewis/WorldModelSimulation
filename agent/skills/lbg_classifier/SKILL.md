---
name: scenario_classify
description: |
  Classify the current LBG scenario into a tactical regime and recommend a
  controller strategy. Considers Bandit-Lady distance, Bandit-Guard distance,
  closing rates, and whether Guard is positioned to interpose. Returns one of
  several discrete regime labels plus suggested parameter overrides for the
  MPC controller (e.g., increase wKOZ when guard-interposing, reduce wL_pos
  during evasive maneuvers).
  Use this at the start of a planning step when you want a quick situational
  assessment before deciding what to optimize.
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
    d_min:
      type: number
      description: Keep-out radius. Default 80.
  required: [bandit_state, lady_state, guard_state]
metadata:
  domain: spacecraft-rendezvous
  cost: cheap
---

# scenario_classify

Heuristic classifier for the LBG state. Encodes domain expertise about which
regime calls for which controller strategy. This is the "preparation" half of
the architecture: knowledge about the game distilled into a fast lookup that
saves the agent from rediscovering the regimes from scratch.

## Regimes

The classifier returns one of:

- **`stable_pursuit`** — Bandit closing on Lady, Guard far enough away to ignore.
  Default config is fine.
- **`guard_interposing`** — Guard is between Bandit and Lady (or moving to be).
  Action: increase `wKOZ`, consider lateral approach.
- **`rendezvous_window`** — Bandit very close to Lady, low closing rate.
  Action: terminate / final approach mode.
- **`lady_evading`** — Lady is moving fast in a direction inconsistent with
  passive drift (probably impulse-firing). Action: lead the target.
- **`bandit_at_risk`** — Bandit close to Guard, Guard closing fast.
  Action: emergency clearance, suspend rendezvous.
- **`stalemate`** — long Bandit-Lady distance with Guard interposed and slow
  geometry. Action: reposition for orbit-mechanics-based ambush.

## Returns

- `regime` — one of the labels above
- `confidence` — 0..1 score
- `reasoning` — human-readable explanation
- `suggested_overrides` — dict of recommended parameter overrides for the
  MPC controller (use these when calling `mpc_solve` or `lbg_simulate`)

## Encoded geometry signals

The classifier looks at:
- `d_BL`, `d_BG`, `d_LG`
- Closing rate `n_hat^T (v_B - v_L)` toward Lady
- Whether Guard's position projects onto the Bandit→Lady segment (interposition)
- Lady's speed relative to free-drift expectation

Note: this is a heuristic. It encodes *prior* knowledge about typical regimes,
not a formal classifier trained on data. Useful as an opening move; always
verify with `lbg_simulate` before committing to a plan.
