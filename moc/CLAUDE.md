# CLAUDE.md — moc/ (Mixture-of-Claws agent stack)

Guidance for Claude Code when working in `moc/`. The workspace-level
`../CLAUDE.md` still governs the Rust crates.

## What this is

The Mixture-of-Claws study, moved here from `~/Downloads/MetaAgentTest`: can
an LLM meta-agent with domain skills (a router over tactician / tuner /
geometer specialists, plus a persistent playbook) tune the Bandit's MPC + ECBF
controller as sample-efficiently as CMA-ES and BO? All three go through the
same `oracle/evaluate.py::evaluate()` path. Headline metric:
simulations-to-feasible.

Three things changed in the move:

1. **The simulator is Rust.** `lbg_core/simulate.py`, `dynamics.py` and
   `cbf.py` are thin front ends over `crates/lbg-moc` (MPC, ECBF, closed loop)
   and `crates/lbg-policies` (the guards), imported as the `lbg` module. The
   Python API (`Params`, `Logs`, `simulate`) is unchanged.
2. **The Lady is passive**: no thrust, she drifts under HCW. The original
   study froze her (`lady_static=True`); that and `lady_impulse_prob > 0`
   now raise. With L0 = (800, 200, -50) at rest she drifts ~1.4 m/s
   along-track, so the scenarios are harder than the archived ones.
3. **The LLM is a local Ollama model** (`agent/llm_backend.py`), default
   `RefinedNeuro/qwen3.8-27b-noslop:q2_k_m`. No API key.

## Environment & commands

`moc/.venv` (separate from the repo-root world-model venv, which pins torch):

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
# the simulator module, from the repo root:
(cd ../crates/lbg-py && maturin build --release -o /tmp/w) && .venv/bin/pip install --force-reinstall /tmp/w/lbg-*.whl
```

Rebuild and reinstall the wheel after any change under `crates/lbg-moc` or
`crates/lbg-policies`. Ollama must be running (`ollama serve`) for live
agent runs; the offline tests do not need it.

Backend knobs (env): `MOC_MODEL`, `OLLAMA_HOST` (default
`http://localhost:11434`), `MOC_NUM_CTX` (32768), `MOC_THINK` (`1` enables
thinking; off by default, on for `agent/reflection.py`), `MOC_TEMPERATURE`
(0.2), `MOC_LLM_TIMEOUT` (600 s).

Tests are plain scripts (no pytest):

```bash
.venv/bin/python tests/test_oracle_agent_roundtrip.py   # gate: oracle <-> skill |Δ|=0 (needs oracle_results/summary.json)
.venv/bin/python tests/test_agent_offline.py            # agent loop + real backend loop, scripted model, no network
.venv/bin/python tests/test_router_offline.py
.venv/bin/python tests/test_scenario_pinning.py         # agent can only tune the Bandit MPC
.venv/bin/python tests/test_sweep_parameters.py
for t in tests/test_*.py; do .venv/bin/python $t; done  # everything
```

Rust side (from the repo root, release only — the parity test runs twelve
900 s sims): `cargo test --release -p lbg-moc -p lbg-policies`.

Pipeline (oracle -> BO -> agent):

```bash
.venv/bin/python experiments/run_oracle.py --scenario all --budget 2000
.venv/bin/python experiments/run_bo.py --scenario all --opt_seeds 5 --budget 300
.venv/bin/python experiments/run_agent.py "The guard is a pd guard. Intercept Lady within 5 meters while keeping d_BG above 80m." --no-playbook
.venv/bin/python experiments/launch_study.py --mode pilot --max-parallel 8
```

One `simulate()` is ~1.5-5 s in Rust (was ~9 s in Python).

## Architecture

- `oracle/evaluate.py` — `BOUNDS`, `SCENARIOS`, `evaluate()`, score
  `d_BL_min**2 + 1e6/(d_BG_min + 0.1)`. The `lbg_simulate` skill schema is
  derived from `BOUNDS`.
- `lbg_core/` — Rust front end + `run_cache.py`, `playbook_memory.py`,
  `obs_log.py` (still Python).
- `agent/` — `llm_backend.py` (Ollama, with the Claude Agent SDK's names and
  message shapes, so tests patch `agent.loop.query` / `agent.llm_backend.chat`),
  `loop.py`, `router.py`, `specialists.py`, `mixture.py`, `reflection.py`.
- `skills/` — `SKILL.md` + `skill.py` per skill; `mpc_solve` calls
  `lbg.moc_mpc_step`.

## Numerics you should know before touching the simulator

- The MPC QP is strictly convex but nearly flat along some control
  directions (tiny `wU` against a large tracking cost; cond(H) up to ~1e11 at
  `wKOZ = 1e10`). The original OSQP at 1e-3 moved a 900 s trajectory by up
  to ~86 m. OSQP at 1e-9 still fails some steps, and so does quadprog. The
  Rust solve is Clarabel followed by a primal active-set refinement to the
  exact optimum (`crates/lbg-moc/src/mpc.rs`); it succeeded on every step
  tested, and matches quadprog to ~5e-10 (median) wherever quadprog succeeds.
- Parity vs the Python original (passive Lady, quadprog MPC):
  `crates/lbg-moc/tests/python_parity.rs` + `tests/fixtures/moc_reference.json`
  (regenerate with `tests/fixtures/gen_moc_fixtures.py`). Bandit tracks agree
  within 1 cm over 900 s on all 12 runs.
- `lqdg_hybrid` here is the MoC law: the Rust guard with
  `closing_threshold = 0.5`, engage 200 / 300 m and a frozen prediction mode,
  set by `crates/lbg-moc/src/guards.rs`. The world-model guard bank keeps the
  Rust defaults (no gate, 250 / 350 m).
- `hj_reachability` is the mock-value-function guard only.

## Efficiency targets (shared by oracle, BO and the agent study)

`simulate()` stops a run on the first step with d_BL < 1 m, so a d_BL_min
below 1 m is only where the last 0.2 s step landed. Never rank configs by it.
The original targets did (BO: oracle best d_BL × 1.05; study: d_BL ≤ 0.5 m)
and were unreachable noise with the passive Lady.

- **capture** = `oracle.evaluate.is_capture`: d_BL_min < 1 m AND d_BG_min ≥ 80 m.
  Study `sims_to_target`, BO `sims_to_capture`, oracle `sims_to_first_capture`.
- **d_BG target** = capture AND d_BG_min ≥ 0.95 × the oracle's best capture
  clearance (`best_capture_d_BG_min` in `oracle_results/summary.json`).
  Study `sims_to_dBG_target`, BO `sims_to_dBG_target`.
- All `sims_to_*` are 1-based simulation counts.
- Re-score saved runs without simulating: `python -m oracle.recompute_stats`,
  then `python experiments/run_bo.py --rescore`. Test:
  `tests/test_capture_targets.py`.
- The constrained objective ranks captures by clearance (0.5·80/d_BG < 1),
  then non-captures by d_BL (≥ 1). Before 2026-11-22 it minimised d_BL
  everywhere, so after capture CMA-ES/BO chased landing noise; results
  from that objective are not comparable.

## Hard constraints

- `evaluate()`, `BOUNDS`, `SCENARIOS`, the `lbg_simulate` schema and the
  `Params` defaults are the shared contract; the roundtrip test must show
  |Δ| = 0.
- `oracle_results/` and `bo_results/` stay at `moc/` root (hard-coded paths;
  BO reads `oracle_results/summary.json`).
- `playbook.json` is live agent memory (gitignored) — don't hand-edit it.
- `results/transfer/` holds legacy fixtures from the old simulator; see its
  `LEGACY.md` before quoting numbers.
