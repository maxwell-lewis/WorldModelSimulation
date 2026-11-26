# Live supervision: supervisor model comparison

Feasible = d_BL_min <= 5 m and d_BG_min >= 80 m (the study's headline bar); capture = d_BL_min < 1 m. Breach = d_BG_min < 80 m. Each Opus flight is a fresh Claude Code subagent (no memory across flights) flying through `live/fly_fast.sh`; it sees the same briefing as the local model, without the imagine tool and with a thrust-free `propagate` look-ahead instead. First change = flight time of the first `set_controller` that changed a setting, median over flights that made one; the qwen imagine arm (`results/live_runs_imagine`) is in LIVE_REPORT.md.

## Arms

| Arm | Records | Checkpoint spacing |
| --- | --- | --- |
| qwen, 20-120 s | `results/live_runs` (30) | agent-set, 60 s default |
| qwen, 20-30 s | `results/live_runs_fast` (4) | 20-30 s |
| Opus 5.5, 20-30 s | `results/live_runs_claude` (30) | 20-30 s |
| Opus 5.5 + notes, 20-30 s | `results/live_runs_claude_mem` (20) | 20-30 s; reads earlier pilots' notes |
| Opus 5.5, new starts | `results/live_runs_claude_ic` (5) | 20-30 s; jittered Lady/Guard start (ic_seed), no notes |
| Opus 5.5 + frozen notes, new starts | `results/live_runs_claude_ic` (5) | 20-30 s; jittered start, reads the frozen chain notes |

## Pooled over scenarios

| Arm | Flights | Feasible | Captured | Breaches | Median d_BL_min (m) | Median reconfigs | Median first change (s) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| qwen, 20-120 s | 30 | 0/30 [0-11%] | 0 | 18 | 32.9 | 0 | 660 |
| qwen, 20-30 s | 4 | 0/4 [0-49%] | 0 | 3 | 40.5 | 0 | 360 |
| Opus 5.5, 20-30 s | 30 | 1/30 [1-17%] | 0 | 13 | 56.0 | 10 | 30 |
| Opus 5.5 + notes, 20-30 s | 20 | 12/20 [39-78%] | 8 | 5 | 1.6 | 13 | 0 |
| Opus 5.5, new starts | 5 | 0/5 [0-43%] | 0 | 1 | 115.6 | 11 | 30 |
| Opus 5.5 + frozen notes, new starts | 5 | 4/5 [38-96%] | 4 | 0 | 0.3 | 9 | 0 |

## Per scenario

| Scenario | Arm | Flights | Feasible | Breaches | Median d_BL_min (m) | Best d_BL_min (m) | Median d_BG_min (m) | Median reconfigs | Median first change (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| pd | default settings | 1 | 0/1 | 0 | 21.4 | 21.4 | 121.3 | 0 | - |
| pd | qwen, 20-120 s | 6 | 0/6 | 0 | 21.4 | 21.4 | 121.3 | 0 | 240 |
| pd | qwen, 20-30 s | 1 | 0/1 | 0 | 21.4 | 21.4 | 121.3 | 0 | - |
| pd | Opus 5.5, 20-30 s | 6 | 1/6 | 0 | 54.8 | 3.1 | 163.5 | 8 | 38 |
| pd | Opus 5.5 + notes, 20-30 s | 4 | 3/4 | 1 | 0.9 | 0.9 | 155.1 | 14 | 0 |
| pd | Opus 5.5, new starts | 1 | 0/1 | 0 | 144.9 | 144.9 | 87.3 | 16 | 0 |
| pd | Opus 5.5 + frozen notes, new starts | 1 | 1/1 | 0 | 1.0 | 1.0 | 176.4 | 14 | 0 |
| lqdg | default settings | 1 | 0/1 | 1 | 56.2 | 56.2 | 46.3 | 0 | - |
| lqdg | qwen, 20-120 s | 6 | 0/6 | 6 | 56.2 | 56.2 | 46.3 | 0 | 360 |
| lqdg | qwen, 20-30 s | 1 | 0/1 | 1 | 56.2 | 56.2 | 46.3 | 1 | 360 |
| lqdg | Opus 5.5, 20-30 s | 6 | 0/6 | 5 | 55.2 | 51.9 | 70.8 | 11 | 28 |
| lqdg | Opus 5.5 + notes, 20-30 s | 4 | 1/4 | 3 | 29.7 | 1.9 | 78.3 | 15 | 0 |
| lqdg | Opus 5.5, new starts | 1 | 0/1 | 0 | 5.6 | 5.6 | 91.5 | 11 | 25 |
| lqdg | Opus 5.5 + frozen notes, new starts | 1 | 0/1 | 0 | 8.1 | 8.1 | 86.7 | 20 | 0 |
| lqdg_defender_easy | default settings | 1 | 0/1 | 1 | 48.0 | 48.0 | 11.8 | 0 | - |
| lqdg_defender_easy | qwen, 20-120 s | 6 | 0/6 | 6 | 48.0 | 48.0 | 11.8 | 0 | 660 |
| lqdg_defender_easy | qwen, 20-30 s | 1 | 0/1 | 1 | 48.0 | 48.0 | 11.8 | 0 | - |
| lqdg_defender_easy | Opus 5.5, 20-30 s | 6 | 0/6 | 2 | 55.5 | 48.1 | 107.2 | 8 | 120 |
| lqdg_defender_easy | Opus 5.5 + notes, 20-30 s | 4 | 3/4 | 0 | 1.1 | 0.9 | 328.9 | 10 | 0 |
| lqdg_defender_easy | Opus 5.5, new starts | 1 | 0/1 | 1 | 37.6 | 37.6 | 48.2 | 6 | 145 |
| lqdg_defender_easy | Opus 5.5 + frozen notes, new starts | 1 | 1/1 | 0 | 0.3 | 0.3 | 364.4 | 9 | 0 |
| lqdg_hybrid | default settings | 1 | 0/1 | 1 | 32.9 | 32.9 | 39.3 | 0 | - |
| lqdg_hybrid | qwen, 20-120 s | 6 | 0/6 | 6 | 32.9 | 32.9 | 39.3 | 0 | 660 |
| lqdg_hybrid | qwen, 20-30 s | 1 | 0/1 | 1 | 32.9 | 32.9 | 39.3 | 0 | - |
| lqdg_hybrid | Opus 5.5, 20-30 s | 6 | 0/6 | 6 | 55.4 | 49.1 | 67.6 | 10 | 28 |
| lqdg_hybrid | Opus 5.5 + notes, 20-30 s | 4 | 2/4 | 1 | 18.9 | 0.9 | 227.5 | 11 | 0 |
| lqdg_hybrid | Opus 5.5, new starts | 1 | 0/1 | 0 | 115.6 | 115.6 | 260.9 | 11 | 30 |
| lqdg_hybrid | Opus 5.5 + frozen notes, new starts | 1 | 1/1 | 0 | 0.2 | 0.2 | 360.9 | 7 | 0 |
| lqdg_defender_hard | default settings | 1 | 0/1 | 0 | 21.4 | 21.4 | 80.6 | 0 | - |
| lqdg_defender_hard | qwen, 20-120 s | 6 | 0/6 | 0 | 21.4 | 21.4 | 80.6 | 0 | - |
| lqdg_defender_hard | Opus 5.5, 20-30 s | 6 | 0/6 | 0 | 56.3 | 17.5 | 113.4 | 9 | 25 |
| lqdg_defender_hard | Opus 5.5 + notes, 20-30 s | 4 | 3/4 | 0 | 2.4 | 0.4 | 259.6 | 13 | 0 |
| lqdg_defender_hard | Opus 5.5, new starts | 1 | 0/1 | 0 | 132.6 | 132.6 | 94.4 | 14 | 30 |
| lqdg_defender_hard | Opus 5.5 + frozen notes, new starts | 1 | 1/1 | 0 | 0.2 | 0.2 | 374.9 | 6 | 0 |

## Opus flights

| Scenario | Rep | d_BL_min (m) | d_BG_min (m) | Feasible | Reconfigs | First change (s) |
| --- | --- | --- | --- | --- | --- | --- |
| pd | 0 | 3.1 | 166.9 | yes | 8 | 0 |
| pd | 1 | 342.8 | 137.9 | no | 10 | 55 |
| pd | 2 | 50.3 | 147.3 | no | 10 | 20 |
| pd | 3 | 56.4 | 163.5 | no | 5 | 100 |
| pd | 4 | 53.3 | 163.5 | no | 6 | 100 |
| pd | 5 | 140.4 | 164.8 | no | 7 | 0 |
| lqdg | 0 | 55.3 | 54.4 | no | 13 | 55 |
| lqdg | 1 | 55.2 | 70.3 | no | 12 | 30 |
| lqdg | 2 | 56.3 | 75.6 | no | 11 | 25 |
| lqdg | 3 | 56.3 | 46.2 | no | 11 | 55 |
| lqdg | 4 | 53.3 | 71.3 | no | 7 | 25 |
| lqdg | 5 | 51.9 | 80.1 | no | 8 | 0 |
| lqdg_defender_easy | 0 | 55.1 | 112.2 | no | 6 | 190 |
| lqdg_defender_easy | 1 | 56.4 | 66.5 | no | 11 | 85 |
| lqdg_defender_easy | 2 | 53.3 | 330.8 | no | 8 | 90 |
| lqdg_defender_easy | 3 | 55.9 | 102.3 | no | 4 | 190 |
| lqdg_defender_easy | 4 | 48.1 | 11.8 | no | 8 | 150 |
| lqdg_defender_easy | 5 | 56.4 | 356.0 | no | 10 | 20 |
| lqdg_hybrid | 0 | 54.6 | 62.8 | no | 9 | 0 |
| lqdg_hybrid | 1 | 49.1 | 69.8 | no | 10 | 30 |
| lqdg_hybrid | 2 | 54.4 | 58.9 | no | 10 | 25 |
| lqdg_hybrid | 3 | 56.3 | 71.7 | no | 12 | 20 |
| lqdg_hybrid | 4 | 56.2 | 74.1 | no | 10 | 85 |
| lqdg_hybrid | 5 | 56.3 | 65.3 | no | 12 | 60 |
| lqdg_defender_hard | 0 | 56.2 | 101.2 | no | 8 | 140 |
| lqdg_defender_hard | 1 | 56.2 | 157.6 | no | 13 | 20 |
| lqdg_defender_hard | 2 | 17.5 | 98.8 | no | 4 | 20 |
| lqdg_defender_hard | 3 | 213.1 | 102.3 | no | 10 | 55 |
| lqdg_defender_hard | 4 | 95.5 | 124.5 | no | 14 | 25 |
| lqdg_defender_hard | 5 | 56.3 | 199.2 | no | 6 | 25 |

## Notes chains (Opus + notes)

Each scenario is one chain. Flight 1 is the no-notes rep-5 flight, whose own final report seeds `results/live_runs_claude_mem/notes/{scenario}.md`; each later pilot reads the file and appends its notes for the next. Cells: d_BL_min / d_BG_min (m); F = feasible, C = captured, B = keep-out breach.

| Scenario | Flight 1 (no notes) | Flight 2 | Flight 3 | Flight 4 | Flight 5 |
| --- | --- | --- | --- | --- | --- |
| pd | 140.4 / 165 | 0.9 / 147 CF | 1.0 / 79 B | 0.9 / 164 CF | 1.0 / 164 CF |
| lqdg | 51.9 / 80 | 50.7 / 78 B | 1.9 / 104 F | 10.8 / 71 B | 48.7 / 79 B |
| lqdg_defender_easy | 56.4 / 356 | 55.9 / 144 | 1.2 / 329 F | 0.9 / 329 CF | 0.9 / 329 CF |
| lqdg_hybrid | 56.3 / 65 B | 53.4 / 70 B | 35.7 / 128 | 2.0 / 327 F | 0.9 / 327 CF |
| lqdg_defender_hard | 56.3 / 199 | 178.3 / 95 | 4.2 / 197 F | 0.4 / 334 CF | 0.6 / 323 CF |

## New starts: frozen notes vs no notes

Each row is one held-out start (`LiveSession(scenario, ic_seed)`: Lady and Guard positions shifted up to 150 m per axis) that no flight in the notes used, so a copied command timeline cannot work. Both arms fly the same start; the notes arm reads a frozen copy of the chain notes (`results/live_runs_claude_ic/notes_frozen`) and does not add to it. Cells as in the chain table.

| Scenario | Seed | Default settings | No notes | Frozen notes |
| --- | --- | --- | --- | --- |
| pd | 1 | 161.3 / 147 | 144.9 / 87 | 1.0 / 176 CF |
| lqdg | 2 | 0.5 / 72 CB | 5.6 / 92 | 8.1 / 87 |
| lqdg_defender_easy | 4 | 39.2 / 48 B | 37.6 / 48 B | 0.3 / 364 CF |
| lqdg_hybrid | 5 | 120.9 / 75 B | 115.6 / 261 | 0.2 / 361 CF |
| lqdg_defender_hard | 7 | 60.3 / 77 B | 132.6 / 94 | 0.2 / 375 CF |
