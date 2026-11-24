# Architecture: how a configuration becomes a score

> **2026-11-22:** the simulator described here is now the Rust crate
> `crates/lbg-moc` behind the same `lbg_core.simulate` API; the Lady is
> passive (HCW drift, no thrust) and the LLM is a local Ollama model. The
> data flow below is otherwise unchanged. See `moc/CLAUDE.md`.


Every optimizer in this repo — the CMA-ES oracle, the BO baseline, and the agent
(via the `lbg_simulate` skill) — searches the **same** controller-configuration
space and is scored by the **same** `evaluate()` function. That single shared
path is what makes the three approaches comparable, and it is the invariant the
regression test (`tests/test_oracle_agent_roundtrip.py`) protects.

## Data flow

```
              ┌─────────────────────────────────────────────────────────────┐
              │  SEARCH DRIVERS (propose a configuration to try)             │
              │                                                              │
   CMA-ES     │   oracle/run_oracle.py        bo/run_bo.py        agent      │
   latent u   │   sample u ∈ [0,1]^d          ask() → u          lbg_simulate│
   vector     │        │                         │              skill kwargs │
              └────────┼─────────────────────────┼───────────────────┼───────┘
                       │  config_from_vector(u)  │                   │ (kwargs already
                       ▼                         ▼                   ▼  in config form)
              ┌─────────────────────────────────────────────────────────────┐
              │  oracle/evaluate.py   — THE SHARED EVALUATION PATH           │
              │                                                              │
              │   config (dict of named params, bounded by BOUNDS)           │
              │        │  _params_from_config(config, scenario, seed)        │
              │        ▼                                                     │
              │   lbg_core.Params  (frozen defaults + this config's overrides)│
              │        │  simulate(params)                                   │
              │        ▼                                                     │
              │   lbg_core.Logs  (X_B, X_L, X_G, d_BL[t], d_BG[t], cbf…)     │
              │        │  d_BL_min = min d_BL,  d_BG_min = min d_BG           │
              │        ▼                                                     │
              │   composite_score(d_BL_min, d_BG_min)                        │
              │        = d_BL_min**2 + 1e6 / (d_BG_min + 0.1)                 │
              │        │  _objective(…, objective)  (constrained | soft)     │
              │        ▼                                                     │
              │   metrics: {score, d_BL_min, d_BG_min, raw_score, feasible}  │
              └─────────────────────────────────────────────────────────────┘
                       │                         │                   │
                       ▼                         ▼                   ▼
                oracle_results/           bo_results/          agent trace +
                <scenario>.json           <scenario>__seed.json playbook.json
                summary.json  ───────────► (targets read from here)
```

## Prose

A configuration begins life as a search proposal. The oracle and BO both work in
a normalized latent box `u ∈ [0,1]^d`; `config_from_vector(u)` (in
`oracle/evaluate.py`) maps that box — via the per-parameter ranges in `BOUNDS` —
onto a named-parameter `config` dict, with `vector_from_config` as its inverse
for warm starts. The agent reaches the same `config` form directly: the
`lbg_simulate` skill's keyword arguments are *derived from* `BOUNDS`, so a tool
call is already a `config` in all but name. From there every path converges on
`evaluate(config, scenario)`, which calls `_params_from_config` to layer the
config's overrides on top of the frozen `Params` defaults, runs the
deterministic `simulate()` to produce per-timestep `Logs`, reduces those to the
closest Bandit-Lady approach `d_BL_min` and the closest Bandit-Guard approach
`d_BG_min`, and folds them into the composite `score` (low `d_BL` good, violating
the Guard keep-out via small `d_BG` heavily penalized). Because `simulate()` is
seeded and deterministic, the same config always yields the same score — which is
why the oracle's `evaluate()` and the agent's `lbg_simulate` skill must agree to
the last bit, and why `summary.json` from an oracle run can serve as the
authoritative target the BO baseline measures its sample efficiency against.
