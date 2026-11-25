# Supervisory live arm vs config-only

| Scenario | Arm | Flights | Captured | Feasible | Median checkpoints | Median reconfigs | Imagine calls | Unknown tool calls | Median wall (min) | Median d_BG_min of captures (m) | Median checkpoint spacing (s) | Supervision ended early | Trigger mix |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| pd | live | 6 | 0 | 0 | 15 | 0 | 0 | 0 | 4.3 | - | 60 | 0 | time 85, horizon 6 |
| pd | live_imagine | 6 | 0 | 0 | 15 | 0 | 22 | 0 | 4.1 | - | 60 | 0 | time 77, horizon 6 |
| lqdg | live | 6 | 0 | 0 | 15 | 0 | 0 | 0 | 5.3 | - | 60 | 0 | time 78, horizon 6 |
| lqdg | live_imagine | 6 | 0 | 0 | 15 | 0 | 11 | 0 | 4.6 | - | 60 | 0 | time 84, horizon 6 |
| lqdg_defender_easy | live | 6 | 0 | 0 | 15 | 0 | 0 | 0 | 3.5 | - | 60 | 0 | time 84, horizon 6 |
| lqdg_defender_easy | live_imagine | 6 | 0 | 0 | 15 | 0 | 6 | 0 | 1.5 | - | 60 | 0 | time 84, horizon 6 |
| lqdg_hybrid | live | 6 | 0 | 0 | 15 | 0 | 0 | 0 | 2.8 | - | 60 | 0 | time 77, horizon 6 |
| lqdg_hybrid | live_imagine | 6 | 0 | 0 | 15 | 0 | 8 | 0 | 1.7 | - | 60 | 1 | time 84, horizon 5, cbf_engaged 2 |
| lqdg_defender_hard | live | 6 | 0 | 0 | 15 | 0 | 0 | 0 | 2.5 | - | 60 | 0 | time 84, horizon 6 |
| lqdg_defender_hard | live_imagine | 6 | 0 | 0 | 15 | 0 | 6 | 0 | 2.4 | - | 60 | 0 | time 84, horizon 6 |

Error records skipped: live 0, config-only study 0
Config-only records without a trace (dropped from first-sim counts): 0

## Specialist picks

| Scenario | Arm | Picks |
| --- | --- | --- |
| pd | live | tuner 6 |
| pd | live_imagine | tuner 6 |
| lqdg | live | tuner 6 |
| lqdg | live_imagine | tuner 6 |
| lqdg_defender_easy | live | tuner 6 |
| lqdg_defender_easy | live_imagine | tuner 6 |
| lqdg_hybrid | live | tuner 6 |
| lqdg_hybrid | live_imagine | tuner 6 |
| lqdg_defender_hard | live | tuner 6 |
| lqdg_defender_hard | live_imagine | tuner 6 |

## Config-only reference

| Scenario | A-D first-sim captures | Capture within 50 sims (per condition) | Default flight |
| --- | --- | --- | --- |
| pd | 0/24 | baseline 0/6; tactician 0/6; tuner 0/6; geometer 0/6; router 0/10 | miss (d_BL_min 21.4 m, d_BG_min 121.3 m) |
| lqdg | 0/24 | baseline 1/6; tactician 0/6; tuner 1/6; geometer 0/6; router 0/10 | miss (d_BL_min 56.2 m, d_BG_min 46.3 m) |
| lqdg_defender_easy | 0/24 | baseline 0/6; tactician 0/6; tuner 0/6; geometer 0/6; router 0/10 | miss (d_BL_min 48.0 m, d_BG_min 11.8 m) |
| lqdg_hybrid | 0/24 | baseline 2/6; tactician 0/6; tuner 0/6; geometer 0/6; router 5/10 | miss (d_BL_min 32.9 m, d_BG_min 39.3 m) |
| lqdg_defender_hard | 0/24 | baseline 1/6; tactician 0/6; tuner 0/6; geometer 0/6; router 9/10 | miss (d_BL_min 21.4 m, d_BG_min 80.6 m) |
