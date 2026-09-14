---
name: suggest_next_config
description: >-
  GP-EI surrogate step: fits a Gaussian-process (Matern, Expected Improvement
  — the same surrogate the BO baseline uses) on THIS run's simulation history
  and proposes the n most promising next configs inside the search box. With
  evaluate=true (default) it also runs them immediately — n counted
  simulations in a single tool call, results returned with run_ids for
  diagnose_run. Use for numeric refinement once you have a promising region;
  use fixed_params to pin the knobs you have reasoned about and let the GP
  search the rest.
parameters:
  type: object
  properties:
    n_suggestions:
      type: integer
      minimum: 1
      maximum: 10
      description: How many configs to propose (and evaluate). Default 3.
    evaluate:
      type: boolean
      description: >-
        Run the proposals as counted simulations (default true). Set false to
        only get proposals (0 sims).
    fixed_params:
      type: object
      description: >-
        Optional map of parameter name -> value to hold fixed in every
        proposal (names must be search-box parameters); the GP searches the
        remaining dimensions.
    xi:
      type: number
      description: >-
        EI exploration parameter. Default 0.01 (exploit); raise (e.g. 0.1)
        to explore.
    seed:
      type: integer
      description: Random seed for reproducible proposals. Default 0.
    center_config:
      type: object
      description: >-
        Optional config to center a LOCAL search box on (seed-anchored
        refinement). The box is shrunk to `shrink` × the full range per
        dimension around this config (clipped into the full search box;
        log-scaled params shrink in log space).
    shrink:
      type: number
      description: >-
        Local box width as a fraction of the full range per dimension
        (only with center_config). Default 0.3; raise toward 1.0 to widen,
        lower to ~0.1 for tight refinement.
    adaptive:
      type: boolean
      description: >-
        Let the skill manage center_config+shrink mechanically
        (widen-on-plateau): tight box (0.3) around the best keep-out-safe
        config while improving; on plateau the box doubles (0.6, then
        global). Overrides center_config/shrink. Recommended default mode
        for refinement bursts.
    boundary:
      type: boolean
      description: >-
        With adaptive: boundary-aware mode. The GP fits a smooth hinge merit
        (d_BL + penalty per metre of keep-out violation — no cliff at 80 m),
        and a near-miss config (d_BG in [75, 80)) anchors a very tight
        (0.15) boundary-crossing box instead of triggering a global search.
        Use when the best known config sits just inside the keep-out.
    merit_anchor:
      type: boolean
      description: >-
        With boundary: anchor on the minimum-hinge-merit config of the whole
        near-safe pool (d_BG >= 75) instead of preferring any safe config —
        a violating config at d_BL 18 outranks a safe one at d_BL 52, so
        the search keeps working the better basin.
    gradient_boundary:
      type: boolean
      description: >-
        With boundary+merit_anchor: when the anchor still violates the
        keep-out and enough local samples exist, fit a linear d_BG model on
        the perturbation cloud and lead each burst with deliberate
        +grad(d_BG) ladder steps (predicted +0.6/+1.2/+2.5 m) to cross the
        80 m boundary, plus a fine/coarse sigma mix in the remaining draws.
    deficit_ladder:
      type: boolean
      description: >-
        Supersedes gradient_boundary: ladder targets scale to the ACTUAL
        boundary deficit (need x 1.5/3, plus a d_BL-aware rung along
        grad d_BG orthogonalized against grad d_BL) instead of fixed
        0.6-2.5 m steps, and the fine/coarse sigma mix applies only while
        the anchor still violates the keep-out.
    dual_basin:
      type: boolean
      description: >-
        With a SAFE out-of-box anchor: spend half the draws on a clipped
        shrunk-box GP around the anchor (the in-box basin) and half on
        unclipped jitter (the anchor's own basin). Violating anchors are
        unaffected (deficit_ladder path applies there).
    refine_gate:
      type: boolean
      description: >-
        With dual_basin: when the history holds >=10 near-miss violating
        observations (d_BG in [75,80)), the safe anchor was reached by
        CROSSING the keep-out — suppress the dual mix and spend every draw
        refining that basin. Seed-safe histories keep the mix.
  required: []
metadata:
  domain: optimization
  cost: n_suggestions counted simulations when evaluate=true, else free
  engine: skopt GP-Matern + EI (parity with the BO baseline)
---
Propose the next configs to try by Bayesian optimization over the current
run's history, and (by default) evaluate them in the same call.

Notes:
- History is collected automatically from every simulation this run has
  already executed (any skill). Out-of-search-box observations (e.g. banked
  seed configs) inform you but are excluded from the GP fit.
- With fewer than 4 in-box observations the skill falls back to seeded
  space-filling samples and says so in `note`.
- Each evaluated candidate consumes one simulation from your budget and
  returns `config`, `d_BL_min`, `d_BG_min`, `score`, `feasible`, `run_id`.
- Turn economy: one call = up to 10 simulations. Prefer this over many
  single lbg_simulate calls when refining numerically.
