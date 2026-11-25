# LBG Sample-Efficiency Study — Agent vs. Bayesian Optimization vs. Oracle

_Generated 2026-11-24 by `experiments/analyze_study.py` from `results/agent_runs/` (194 valid agent runs over 25 scenario×condition cells), `bo_results/` and `oracle_results/summary.json`. All prose below is computed from the tables._

## TL;DR

- **Headline metric: sims-to-feasible** — first `lbg_simulate` call that satisfies the mission objective (Bandit within 5 m of the Lady while keeping Bandit–Guard ≥ 80 m). Currency = **simulator calls**.
- **BO** reaches feasibility in a majority of seeds on 5/5 scenarios. The best agent condition is faster than BO on 3/5 scenarios (`pd`: Agent: router+playbook 1 vs BO 16, `lqdg_hybrid`: Agent: router+playbook 4 vs BO 18, `lqdg_defender_hard`: Agent: router+playbook 1 vs BO 11); BO is faster or the agent never reaches it on 2.
- **Without memory the agent rarely solves a scenario cold**: pooled over the four no-playbook conditions, 25/144 runs reach feasibility (17%, 95% CI 12%–24%).
- **The persistent playbook carries the agent result**: `router_with_playbook` reaches feasibility in a majority of its chained reps on 3/5 scenarios (`pd`, `lqdg_hybrid`, `lqdg_defender_hard`). Once one rep finds a feasible config it is banked and later reps replay it: cross-run memory, not per-run reasoning. Where no early rep succeeds, there is nothing to bank and the condition fails like the others.

## Method

- **Scenarios (5):** pd, lqdg, lqdg_defender_easy, lqdg_hybrid, lqdg_defender_hard — identical controller search space (the 10 BOUNDS params); the agent controls only those; initial conditions, guard policy and T_sim are hard-pinned.
- **Model:** local Ollama qwen 3.8 27B Q2_K (default MOC_MODEL).
- **Agent conditions:** `baseline_no_playbook` (generalist, all 11 skills), `tactician`, `tuner`, `geometer` (specialists, no playbook), and `router_with_playbook` (router picks a specialist, persistent per-scenario playbook, reps run as one sequential chain).
- **Reps per cell:** 6, 10 (see Provenance). No-playbook reps are independent; playbook reps are chained.
- **Fairness (enforced in `experiments/study_lib.py`):** one programmatic, hint-free prompt per scenario (identical across conditions); every `simulate()` is forced onto the canonical scenario, counted and logged (including each evaluation inside `sweep_parameters`); **T_sim = 900 s** for agent, BO and oracle; each run capped at **50 sims / 30 LLM turns**.
- **Baselines:** BO = scikit-optimize GP/EI, budget 300, 5 optimizer seeds. Oracle = CMA-ES (warm-started target-setter), budget 2000.
- **Bars:** *feasible* = d_BG ≥ 80 m AND d_BL ≤ 5 m (headline). *capture* = d_BG ≥ 80 m AND d_BL < 1 m (stretch).
- **Intervals:** rates carry 95% Wilson intervals. With 6–10 reps per cell these are wide; read differences between cells as effect sizes, not tests.

## Provenance / data integrity

- 194 valid runs; 0 dropped as infrastructure failures.
- No-playbook cells were trimmed to 6 reps mid-study to fit the machine budget; cells that had already run more keep all their valid reps (`pd/baseline_no_playbook`, `pd/tactician_no_playbook`, `pd/tuner_no_playbook`, `pd/geometer_no_playbook`, `lqdg/baseline_no_playbook`, `lqdg/tactician_no_playbook`). Playbook chains run 10.
- `lqdg_defender_hard` oracle: budget 2000, restarts 3 (others restarts 1); affects only the target-setter.

## Headline results

Currency = `lbg_simulate` calls. Bold = method reached the bar in a majority of reps/seeds.

**Median simulations to FEASIBLE (d_BL ≤ 5 m)  ← headline** ("N/A" = not reached by a majority of reps/seeds):

| Scenario | BO | Agent: baseline | Agent: tactician | Agent: tuner | Agent: geometer | Agent: router+playbook |
|---|---|---|---|---|---|---|
| pd | 16 | N/A (1/10) | N/A (4/10) | N/A (4/10) | N/A (2/10) | **1** |
| lqdg | 20 | N/A (1/10) | N/A (0/10) | N/A (1/6) | N/A (0/6) | N/A (0/10) |
| lqdg_defender_easy | 18 | N/A (1/6) | N/A (0/6) | N/A (0/6) | N/A (0/6) | N/A (0/10) |
| lqdg_hybrid | 18 | N/A (2/6) | N/A (0/6) | N/A (1/6) | N/A (0/6) | **4** |
| lqdg_defender_hard | 11 | **42** | N/A (0/6) | N/A (2/6) | N/A (0/6) | **1** |

---

**Median simulations to capture (d_BL < 1 m)** ("N/A" = not reached by a majority of reps/seeds):

| Scenario | BO | Agent: baseline | Agent: tactician | Agent: tuner | Agent: geometer | Agent: router+playbook |
|---|---|---|---|---|---|---|
| pd | 174 | N/A (0/10) | N/A (0/10) | N/A (1/10) | N/A (0/10) | N/A (0/10) |
| lqdg | 24 | N/A (1/10) | N/A (0/10) | N/A (1/6) | N/A (0/6) | N/A (0/10) |
| lqdg_defender_easy | 155 | N/A (0/6) | N/A (0/6) | N/A (0/6) | N/A (0/6) | N/A (0/10) |
| lqdg_hybrid | 99 | N/A (2/6) | N/A (0/6) | N/A (0/6) | N/A (0/6) | N/A (5/10) |
| lqdg_defender_hard | 36 | N/A (1/6) | N/A (0/6) | N/A (0/6) | N/A (0/6) | **1** |

**Feasible rate pooled over scenarios** (k/n [95% Wilson]):

| Condition | feasible | capture |
|---|---|---|
| Agent: baseline | 11/38 [0.17–0.45] | 4/38 [0.04–0.24] |
| Agent: tactician | 4/38 [0.04–0.24] | 0/38 [0.00–0.09] |
| Agent: tuner | 8/34 [0.12–0.40] | 2/34 [0.02–0.19] |
| Agent: geometer | 2/34 [0.02–0.19] | 0/34 [0.00–0.10] |
| Agent: router+playbook | 25/50 [0.37–0.63] | 14/50 [0.17–0.42] |

## Per-scenario detail

Closest approach = median over the cell's reps of each run's best d_BL. Rates carry 95% Wilson intervals.

### pd

- Oracle best intercept: **0.272 m** (efficiency ceiling).
- BO (n=5): feasible 5/5 seeds (median 16 sims), capture 4/5 (median 174), closest d_BL ≈ 0.47 m.

| Scenario | Method | feasible rate | median sims→feasible | capture rate | median sims→capture | median closest d_BL (m) |
|---|---|---|---|---|---|---|
| pd | Oracle | — | — | — | — | 0.272 |
| pd | BO (5 seeds) | 5/5 | 16 | 4/5 | 174 | 0.47 |
| pd | Agent: baseline | 1/10 [0.02–0.40] | N/A | 0/10 [0.00–0.28] | N/A | 8.42 |
| pd | Agent: tactician | 4/10 [0.17–0.69] | N/A | 0/10 [0.00–0.28] | N/A | 8.63 |
| pd | Agent: tuner | 4/10 [0.17–0.69] | N/A | 1/10 [0.02–0.40] | N/A | 7.49 |
| pd | Agent: geometer | 2/10 [0.06–0.51] | N/A | 0/10 [0.00–0.28] | N/A | 13.7 |
| pd | Agent: router+playbook | 10/10 [0.72–1.00] | 1 | 0/10 [0.00–0.28] | N/A | 1.18 |

**Best agent: Agent: router+playbook** — median 1 sims to feasible, **16.0× fewer sims than BO**.

### lqdg

- Oracle best intercept: **0.137 m** (efficiency ceiling).
- BO (n=5): feasible 5/5 seeds (median 20 sims), capture 5/5 (median 24), closest d_BL ≈ 0.119 m.

| Scenario | Method | feasible rate | median sims→feasible | capture rate | median sims→capture | median closest d_BL (m) |
|---|---|---|---|---|---|---|
| lqdg | Oracle | — | — | — | — | 0.137 |
| lqdg | BO (5 seeds) | 5/5 | 20 | 5/5 | 24 | 0.119 |
| lqdg | Agent: baseline | 1/10 [0.02–0.40] | N/A | 1/10 [0.02–0.40] | N/A | 347 |
| lqdg | Agent: tactician | 0/10 [0.00–0.28] | N/A | 0/10 [0.00–0.28] | N/A | 347 |
| lqdg | Agent: tuner | 1/6 [0.03–0.56] | N/A | 1/6 [0.03–0.56] | N/A | 27.5 |
| lqdg | Agent: geometer | 0/6 [0.00–0.39] | N/A | 0/6 [0.00–0.39] | N/A | 46.8 |
| lqdg | Agent: router+playbook | 0/10 [0.00–0.28] | N/A | 0/10 [0.00–0.28] | N/A | 46.8 |

No agent condition reached feasibility in a majority of reps; BO did (median 20 sims).

### lqdg_defender_easy

- Oracle best intercept: **0.118 m** (efficiency ceiling).
- BO (n=5): feasible 5/5 seeds (median 18 sims), capture 3/5 (median 155), closest d_BL ≈ 0.525 m.

| Scenario | Method | feasible rate | median sims→feasible | capture rate | median sims→capture | median closest d_BL (m) |
|---|---|---|---|---|---|---|
| lqdg_defender_easy | Oracle | — | — | — | — | 0.118 |
| lqdg_defender_easy | BO (5 seeds) | 5/5 | 18 | 3/5 | 155 | 0.525 |
| lqdg_defender_easy | Agent: baseline | 1/6 [0.03–0.56] | N/A | 0/6 [0.00–0.39] | N/A | 51.1 |
| lqdg_defender_easy | Agent: tactician | 0/6 [0.00–0.39] | N/A | 0/6 [0.00–0.39] | N/A | 133 |
| lqdg_defender_easy | Agent: tuner | 0/6 [0.00–0.39] | N/A | 0/6 [0.00–0.39] | N/A | 51.8 |
| lqdg_defender_easy | Agent: geometer | 0/6 [0.00–0.39] | N/A | 0/6 [0.00–0.39] | N/A | 49 |
| lqdg_defender_easy | Agent: router+playbook | 0/10 [0.00–0.28] | N/A | 0/10 [0.00–0.28] | N/A | 51.1 |

No agent condition reached feasibility in a majority of reps; BO did (median 18 sims).

### lqdg_hybrid

- Oracle best intercept: **0.118 m** (efficiency ceiling).
- BO (n=5): feasible 5/5 seeds (median 18 sims), capture 5/5 (median 99), closest d_BL ≈ 0.114 m.

| Scenario | Method | feasible rate | median sims→feasible | capture rate | median sims→capture | median closest d_BL (m) |
|---|---|---|---|---|---|---|
| lqdg_hybrid | Oracle | — | — | — | — | 0.118 |
| lqdg_hybrid | BO (5 seeds) | 5/5 | 18 | 5/5 | 99 | 0.114 |
| lqdg_hybrid | Agent: baseline | 2/6 [0.10–0.70] | N/A | 2/6 [0.10–0.70] | N/A | 137 |
| lqdg_hybrid | Agent: tactician | 0/6 [0.00–0.39] | N/A | 0/6 [0.00–0.39] | N/A | 233 |
| lqdg_hybrid | Agent: tuner | 1/6 [0.03–0.56] | N/A | 0/6 [0.00–0.39] | N/A | 44.6 |
| lqdg_hybrid | Agent: geometer | 0/6 [0.00–0.39] | N/A | 0/6 [0.00–0.39] | N/A | 45.3 |
| lqdg_hybrid | Agent: router+playbook | 6/10 [0.31–0.83] | 4 | 5/10 [0.24–0.76] | N/A | 1.22 |

**Best agent: Agent: router+playbook** — median 4 sims to feasible, **4.0× fewer sims than BO**.

### lqdg_defender_hard

- Oracle best intercept: **0.375 m** (efficiency ceiling).
- BO (n=5): feasible 5/5 seeds (median 11 sims), capture 4/5 (median 36), closest d_BL ≈ 0.139 m.

| Scenario | Method | feasible rate | median sims→feasible | capture rate | median sims→capture | median closest d_BL (m) |
|---|---|---|---|---|---|---|
| lqdg_defender_hard | Oracle | — | — | — | — | 0.375 |
| lqdg_defender_hard | BO (5 seeds) | 5/5 | 11 | 4/5 | 36 | 0.139 |
| lqdg_defender_hard | Agent: baseline | 6/6 [0.61–1.00] | 42 | 1/6 [0.03–0.56] | N/A | 1.15 |
| lqdg_defender_hard | Agent: tactician | 0/6 [0.00–0.39] | N/A | 0/6 [0.00–0.39] | N/A | 120 |
| lqdg_defender_hard | Agent: tuner | 2/6 [0.10–0.70] | N/A | 0/6 [0.00–0.39] | N/A | 12 |
| lqdg_defender_hard | Agent: geometer | 0/6 [0.00–0.39] | N/A | 0/6 [0.00–0.39] | N/A | 21.4 |
| lqdg_defender_hard | Agent: router+playbook | 9/10 [0.60–0.98] | 1 | 9/10 [0.60–0.98] | 1 | 0.54 |

**Best agent: Agent: router+playbook** — median 1 sims to feasible, **11.0× fewer sims than BO**.

## Figures

Per-scenario sample-efficiency curves (best-so-far score vs. simulations, shared log–log axes): oracle line, feasible (5 m) and capture (1 m) lines, BO mean + min/max band, and each agent condition's mean + 25–75th-percentile band over its reps.

- `results/figures/pd_efficiency.png` / `.pdf`
- `results/figures/lqdg_efficiency.png` / `.pdf`
- `results/figures/lqdg_defender_easy_efficiency.png` / `.pdf`
- `results/figures/lqdg_hybrid_efficiency.png` / `.pdf`
- `results/figures/lqdg_defender_hard_efficiency.png` / `.pdf`

## Caveats

- The playbook condition's low sims-to-feasible reflects **memory reuse across its chained reps**: the first successful rep solves cold, later reps replay the banked config. Describe it as test-time memory.
- No-playbook reps are independent — the honest ablation for "can the agent solve it cold each time".
- Oracle is warm-started and is a target-setter, not an uninformed baseline; only BO is a like-for-like uninformed comparison.
- n = 6–10 reps per cell; intervals are wide.

## Artifacts

- `results/agent_summary.json` — per-cell median/mean/std/min/max of sims-to-feasible and sims-to-target + reached counts.
- `results/agent_summary.md` — the two summary tables.
- `results/figures/*_efficiency.{png,pdf}` — one per scenario.
- `results/agent_runs/*.json` — 194 per-run traces.
- `oracle_results/summary.json`, `bo_results/summary.json` — baselines.
