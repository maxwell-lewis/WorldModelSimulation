# MoC: Mixture-of-Claws for Close-Proximity Operations

> **Moved into the WorldModelSimulation workspace (2026-11-22).** The
> simulator now runs in Rust (`crates/lbg-moc`, via the `lbg` module), the
> Lady is **passive** (HCW drift, no thrust; the original study froze her),
> and the agent runs on a **local Ollama model** (`agent/llm_backend.py`)
> instead of the Claude Agent SDK / DeepSeek. `CLAUDE.md` in this directory
> has the current commands; sections below that mention OSQP, quadprog,
> `lady_static` or `DEEPSEEK_API_KEY` describe the original study.

This project studies whether an LLM **meta-agent**, equipped with offline-derived
domain **skills**, can solve the Lady-Bandit-Guard (LBG) close-proximity
spacecraft pursuit-evasion problem as efficiently as classical black-box
optimizers. A shared, deterministic simulator scores any controller
configuration; a **CMA-ES oracle** establishes the best achievable score per
scenario, a **Bayesian-optimization baseline** measures how many simulations an
uninformed optimizer needs to reach it, and the **agent** (a router over
tactician / tuner / geometer specialists, backed by a persistent playbook)
attempts the same goals through tool-use reasoning. The headline result is the
*sample efficiency* of each approach against the identical `evaluate()` path.

The skill folders are AgentSkills.io-compatible, so the same `SKILL.md` +
`skill.py` pairs can be lifted into other compatible agent runtimes unchanged.

## Repository layout

```
MetaAgentTest/
├── README.md                 <- this file
├── requirements.txt          <- pinned dependencies
├── lbg_core/                 <- the LBG simulator (HCW dynamics + MPC + CBF + guards)
│   ├── dynamics.py           <- HCW matrices, ZOH discretization
│   ├── prediction.py         <- lifted prediction (Phi, Gamma) + move blocking
│   ├── mpc_qp.py             <- MPC QP construction
│   ├── cbf.py                <- control-barrier-function projection
│   ├── simulate.py           <- main simulation loop + Params/Logs (load-bearing)
│   ├── guard_policy.py       <- guard policy interface + registry
│   ├── guard_pd.py / guard_lqdg*.py / guard_hj_reachability.py  <- guard models
│   ├── run_cache.py          <- run_id-keyed trajectory cache (diagnose/compare)
│   └── playbook_memory.py    <- persistent winning-config store
├── oracle/                   <- CMA-ES oracle + the SHARED evaluate()
│   ├── evaluate.py           <- evaluate(), BOUNDS, SCENARIOS, config<->vector (load-bearing)
│   ├── run_oracle.py         <- CMA-ES driver (IPOP restarts, warm starts, traces)
│   └── recompute_stats.py    <- rebuild summary.json from saved traces
├── bo/
│   └── run_bo.py             <- Bayesian-optimization baseline (targets from oracle)
├── agent/                    <- the meta-agent (test-time computation)
│   ├── loop.py               <- single-agent LLM loop (run_agent, AgentConfig)
│   ├── registry.py           <- skill discovery + invocation (SkillRegistry)
│   ├── router.py             <- single-call specialist router
│   ├── specialists.py        <- tactician / tuner / geometer profiles
│   └── mixture.py            <- Mixture-of-Claudes orchestrator (run_mixture)
├── skills/                   <- one folder per skill (SKILL.md + skill.py)
├── experiments/              <- runnable entry points
│   ├── run_oracle.py         <- wrapper -> oracle.run_oracle
│   ├── run_bo.py             <- wrapper -> bo.run_bo
│   ├── run_agent.py          <- wrapper -> agent.mixture (needs DEEPSEEK_API_KEY)
│   ├── run_benchmark.py      <- mixture vs. single-agent battery
│   └── compare_benchmarks.py <- aggregate/diff benchmark JSONs
├── tests/                    <- regression gate
│   ├── test_oracle_agent_roundtrip.py  <- byte-identical oracle<->skill check
│   ├── test_sweep_parameters.py
│   └── test_agent_offline.py <- scripted-LLM agent-loop test (no API key)
├── docs/
│   └── ARCHITECTURE.md       <- data-flow walkthrough (read this first)
├── archive/                  <- preserved outputs from earlier runs (not imported)
├── oracle_results/           <- oracle outputs (kept; BO reads summary.json here)
├── bo_results/               <- BO outputs
└── playbook.json             <- live agent memory (auto-managed; gitignored)
```

> **Note on `oracle_results/` and `bo_results/`:** these stay at the repo root
> (not under a `results/` dir) because `oracle/run_oracle.py` and `bo/run_bo.py`
> hard-code them as `HERE.parent/"..."` siblings, and the BO baseline reads
> `oracle_results/summary.json` to define its targets. Moving them would change
> the protected scripts' path contract.

## Install

Requires **Python 3.12+** (developed on 3.14).

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Quick start / reproducing the key results

The pipeline is **oracle → BO → agent**, all scored by the same `evaluate()`.

```bash
# 0. Sanity: the oracle path and the skill path must agree byte-for-byte.
python tests/test_oracle_agent_roundtrip.py        # expect PASS, |Δ|=0 on every scenario

# 1. Oracle — best achievable score per scenario (CMA-ES). Full run:
python experiments/run_oracle.py --scenario all --budget 2000
#    Quick smoke (single scenario, small budget):
python experiments/run_oracle.py --scenario pd --budget 100
#    Writes oracle_results/<scenario>.json + oracle_results/summary.json

# 2. BO baseline — simulations-to-target vs. the oracle. Full run:
python experiments/run_bo.py --scenario all --opt_seeds 5 --budget 300
#    Quick smoke:
python experiments/run_bo.py --scenario pd --opt_seeds 1 --budget 50
#    Reads oracle_results/summary.json for targets; writes bo_results/

# 3. Agent — solve the same goals via tool-use reasoning (needs an API key):
export DEEPSEEK_API_KEY=sk-...
python experiments/run_agent.py \
    "The guard is a pd guard. Intercept Lady within 5 meters while keeping d_BG above 80m." \
    --no-playbook
#    Force a specialist instead of the router:  --specialist geometer
```

No API key? The agent loop's plumbing is verified offline with a scripted LLM:

```bash
python tests/test_agent_offline.py                 # runs two full agent flows, no network
```

Benchmark battery (mixture vs. single-agent baseline) and aggregation:

```bash
python experiments/run_benchmark.py
python experiments/compare_benchmarks.py benchmark_results*.json
```

## How it works

See **`docs/ARCHITECTURE.md`** for the full data flow. In brief:

- **Shared evaluation.** `oracle/evaluate.py` defines `BOUNDS` (the searchable
  parameter box), `SCENARIOS`, and `evaluate(config, scenario)`, which maps a
  config to `lbg_core.Params`, runs `simulate()`, and returns the composite
  score. The oracle, the BO baseline, and the `lbg_simulate` skill **all** go
  through this same path — `tests/test_oracle_agent_roundtrip.py` guards the
  equivalence.
- **Skill loop (`agent/loop.py`).** `SkillRegistry` walks `skills/`, parses each
  `SKILL.md` frontmatter, imports the adjacent `skill.py`, and exposes the
  function-calling schema. The agent receives a goal, calls skills, observes
  results, and iterates until it answers or hits `max_iterations`.
- **Mixture orchestrator (`agent/mixture.py`).** `router.py` classifies the goal
  to one specialist; the specialist runs with a restricted skill subset and a
  biased prompt; winning configs are written to `playbook.json` and consulted on
  future goals for the same guard policy.
- **Run cache.** Simulation skills write full trajectory logs to a process-local
  cache keyed by `run_id` and return only summary metrics; inspection skills
  (`diagnose_run`, `compare_runs`) fetch the full log by `run_id`.

## Specialists

- **`tactician`** — fast tactical iteration (`propose_tactic` / `plan_waypoints`
  / `lbg_simulate` / `diagnose_run`): pick a tactic, run, diagnose, pivot.
- **`tuner`** — methodical single-parameter search (`sweep_parameters` /
  `compare_runs`): establish a baseline, tune one weight at a time.
- **`geometer`** — physics-first reasoning (`hcw_propagate` / `mpc_solve` /
  `safety_check`): predict free-flight trajectories before a full simulation.

## Guard policies

The Guard is the adversary; interchangeable models live in `lbg_core/` and are
selected by name via `Params.guard_policy`:

- **`pd`** — proportional-derivative tracking guard.
- **`lqdg`** — linear-quadratic differential-game guard.
- **`lqdg_defender`** — defender-biased LQDG variant.
- **`lqdg_hybrid`** — hybrid LQDG / interception guard.
- **`hj_reachability`** — HJ-reachability guard (experimental).

The goal text typically names the guard; `mixture._detect_guard_policy` extracts
it and keys the playbook lookup on it.

## Extending: adding a new skill

```bash
mkdir skills/my_new_skill
```

`skills/my_new_skill/SKILL.md`:

```yaml
---
name: my_new_skill
description: One sentence on when to use this. Be specific about triggers.
parameters:
  type: object
  properties:
    foo: {type: number, description: ...}
  required: [foo]
---

# my_new_skill
Detailed instructions, examples, gotchas (informational; shown in the prompt).
```

`skills/my_new_skill/skill.py`:

```python
def run(foo: float, **_ignored) -> dict:
    """One-line summary."""
    return {"result": foo * 2}
```

The skill is auto-discovered on the next run. To expose it to a specialist, add
its name to that specialist's `skill_subset` in `agent/specialists.py`.

## Reproducibility contract

These pieces are load-bearing and must not change in behavior:
`oracle/evaluate.py` (`evaluate`, `BOUNDS`, `SCENARIOS`, `config_from_vector`,
`vector_from_config`), `oracle/run_oracle.py`, `bo/run_bo.py`,
`skills/lbg_simulate/` (schema-derived-from-`BOUNDS`), `lbg_core/simulate.py` and
the dynamics. `tests/test_oracle_agent_roundtrip.py` is the regression gate and
must show `|ΔdBL| = |ΔdBG| = 0` on every scenario.
