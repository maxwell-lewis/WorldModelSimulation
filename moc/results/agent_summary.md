# Agent vs BO vs Oracle — sample-efficiency summary

**Headline metric = sims-to-feasible**: first simulation that is feasible (Bandit–Guard distance ≥ 80 m) AND within 5 m of the Lady (the stated mission objective). The stricter 1 m capture is reported below as a secondary view. Bold = method reached the bar in a majority of reps/seeds.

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

Oracle (CMA-ES target-setter, warm-started) intercepts at sub-cm d_BL on every scenario; it is the efficiency ceiling, not an uninformed baseline. BO = budget-300 uninformed baseline (5 seeds).
