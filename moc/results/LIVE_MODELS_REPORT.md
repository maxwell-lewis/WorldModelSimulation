# Live supervision: supervisor model comparison

Feasible = d_BL_min <= 5 m and d_BG_min >= 80 m (the study's headline bar); capture = d_BL_min < 1 m. Breach = d_BG_min < 80 m. Each Opus flight is a fresh Claude Code subagent (no memory across flights) flying through `live/fly_fast.sh`; it sees the same briefing as the local model, without the imagine tool and with a thrust-free `propagate` look-ahead instead. First change = flight time of the first `set_controller` that changed a setting, median over flights that made one; the qwen imagine arm (`results/live_runs_imagine`) is in LIVE_REPORT.md.

## Arms

| Arm | Records | Checkpoint spacing |
| --- | --- | --- |
| qwen, 20-120 s | `results/live_runs` (30) | agent-set, 60 s default |
| qwen, 20-30 s | `results/live_runs_fast` (4) | 20-30 s |
| Opus 5.5, 20-30 s | `results/live_runs_claude` (30) | 20-30 s |
| Opus 5.5 + notes, 20-30 s | `results/live_runs_claude_mem` (20) | 20-30 s; reads earlier pilots' notes |
| Opus 5.5, new starts | `results/live_runs_claude_ic` (15) | 20-30 s; jittered Lady/Guard start (ic_seed), no notes |
| Opus 5.5 + frozen notes, new starts | `results/live_runs_claude_ic` (15) | 20-30 s; jittered start, reads the frozen chain notes |
| Opus 5.5 + playbook, new starts | `results/live_runs_claude_ic` (10) | 20-30 s; jittered start, reads a <=25-line playbook distilled from the notes |
| Opus 5.5, blind | `results/live_runs_claude_blind` (21) | 20-30 s; jittered start, Guard law not named, imagine + guard_fit, no notes |
| Opus 5.5 + universal notes, blind | `results/live_runs_claude_blind` (40) | 20-30 s; as blind, reads one notes file covering all known Guards |
| Opus 5.5 + growing notes, blind (sentinel) | `results/live_runs_claude_blind` (4) | 20-30 s; as blind, universal notes plus blind pilots' own reports, appended flight by flight |
| Opus 5.5 + universal notes v2, blind | `results/live_runs_claude_blind` (23) | 20-30 s; as blind, second edition of the notes (grown notes curated, Guard re-check rule) |
| Opus 5.5 + universal notes + re-check rule, blind | `results/live_runs_claude_blind` (19) | 20-30 s; as blind, first edition plus only the re-check rule (no notes on unseen Guards) |
| Opus 5.5, blind, Guard in front | `results/live_runs_claude_blind` (3) | 20-30 s; as blind with no notes, the Guard starts between the Bandit and the Lady |
| Opus 5.5 + universal notes v2, blind, Guard in front | `results/live_runs_claude_blind` (3) | 20-30 s; as blind with the second edition, the Guard starts between the Bandit and the Lady |

## Pooled over scenarios

| Arm | Flights | Feasible | Captured | Breaches | Median d_BL_min (m) | Median reconfigs | Median first change (s) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| qwen, 20-120 s | 30 | 0/30 [0-11%] | 0 | 18 | 32.9 | 0 | 660 |
| qwen, 20-30 s | 4 | 0/4 [0-49%] | 0 | 3 | 40.5 | 0 | 360 |
| Opus 5.5, 20-30 s | 30 | 1/30 [1-17%] | 0 | 13 | 56.0 | 10 | 30 |
| Opus 5.5 + notes, 20-30 s | 20 | 12/20 [39-78%] | 8 | 5 | 1.6 | 13 | 0 |
| Opus 5.5, new starts | 15 | 0/15 [0-20%] | 0 | 7 | 55.8 | 10 | 30 |
| Opus 5.5 + frozen notes, new starts | 15 | 14/15 [70-99%] | 13 | 0 | 0.7 | 8 | 0 |
| Opus 5.5 + playbook, new starts | 10 | 8/10 [49-94%] | 8 | 2 | 0.7 | 7 | 0 |
| Opus 5.5, blind | 21 | 1/21 [1-23%] | 1 | 16 | 84.7 | 10 | 30 |
| Opus 5.5 + universal notes, blind | 40 | 28/40 [55-82%] | 27 | 10 | 0.7 | 8 | 0 |
| Opus 5.5 + growing notes, blind (sentinel) | 4 | 4/4 [51-100%] | 4 | 0 | 0.7 | 8 | 0 |
| Opus 5.5 + universal notes v2, blind | 23 | 19/23 [63-93%] | 19 | 4 | 0.9 | 10 | 0 |
| Opus 5.5 + universal notes + re-check rule, blind | 19 | 15/19 [57-91%] | 15 | 4 | 0.9 | 11 | 0 |
| Opus 5.5, blind, Guard in front | 3 | 0/3 [0-56%] | 0 | 2 | 163.7 | 11 | 40 |
| Opus 5.5 + universal notes v2, blind, Guard in front | 3 | 1/3 [6-79%] | 1 | 1 | 1.7 | 12 | 0 |

## Per scenario

| Scenario | Arm | Flights | Feasible | Breaches | Median d_BL_min (m) | Best d_BL_min (m) | Median d_BG_min (m) | Median reconfigs | Median first change (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| pd | default settings | 1 | 0/1 | 0 | 21.4 | 21.4 | 121.3 | 0 | - |
| pd | qwen, 20-120 s | 6 | 0/6 | 0 | 21.4 | 21.4 | 121.3 | 0 | 240 |
| pd | qwen, 20-30 s | 1 | 0/1 | 0 | 21.4 | 21.4 | 121.3 | 0 | - |
| pd | Opus 5.5, 20-30 s | 6 | 1/6 | 0 | 54.8 | 3.1 | 163.5 | 8 | 38 |
| pd | Opus 5.5 + notes, 20-30 s | 4 | 3/4 | 1 | 0.9 | 0.9 | 155.1 | 14 | 0 |
| pd | Opus 5.5, new starts | 3 | 0/3 | 0 | 55.8 | 29.5 | 108.8 | 16 | 20 |
| pd | Opus 5.5 + frozen notes, new starts | 3 | 3/3 | 0 | 1.0 | 0.9 | 168.0 | 18 | 0 |
| pd | Opus 5.5 + playbook, new starts | 2 | 2/2 | 0 | 1.0 | 1.0 | 120.2 | 12 | 0 |
| pd | Opus 5.5, blind | 1 | 0/1 | 1 | 141.9 | 141.9 | 46.7 | 13 | 25 |
| pd | Opus 5.5 + universal notes, blind | 1 | 1/1 | 0 | 0.4 | 0.4 | 146.7 | 6 | 0 |
| pd | Opus 5.5 + universal notes v2, blind | 1 | 1/1 | 0 | 0.5 | 0.5 | 151.6 | 10 | 0 |
| pd | Opus 5.5, blind, Guard in front | 1 | 0/1 | 1 | 87.5 | 87.5 | 69.4 | 9 | 150 |
| pd | Opus 5.5 + universal notes v2, blind, Guard in front | 1 | 1/1 | 0 | 0.2 | 0.2 | 139.0 | 12 | 0 |
| lqdg | default settings | 1 | 0/1 | 1 | 56.2 | 56.2 | 46.3 | 0 | - |
| lqdg | qwen, 20-120 s | 6 | 0/6 | 6 | 56.2 | 56.2 | 46.3 | 0 | 360 |
| lqdg | qwen, 20-30 s | 1 | 0/1 | 1 | 56.2 | 56.2 | 46.3 | 1 | 360 |
| lqdg | Opus 5.5, 20-30 s | 6 | 0/6 | 5 | 55.2 | 51.9 | 70.8 | 11 | 28 |
| lqdg | Opus 5.5 + notes, 20-30 s | 4 | 1/4 | 3 | 29.7 | 1.9 | 78.3 | 15 | 0 |
| lqdg | Opus 5.5, new starts | 3 | 0/3 | 2 | 28.4 | 5.6 | 65.2 | 11 | 25 |
| lqdg | Opus 5.5 + frozen notes, new starts | 3 | 2/3 | 0 | 2.7 | 0.9 | 93.5 | 15 | 0 |
| lqdg | Opus 5.5 + playbook, new starts | 2 | 0/2 | 2 | 14.7 | 5.7 | 69.1 | 24 | 0 |
| lqdg | Opus 5.5, blind | 1 | 0/1 | 1 | 76.1 | 76.1 | 57.8 | 11 | 30 |
| lqdg | Opus 5.5 + universal notes, blind | 1 | 1/1 | 0 | 0.7 | 0.7 | 346.5 | 7 | 0 |
| lqdg | Opus 5.5 + universal notes v2, blind | 1 | 1/1 | 0 | 0.8 | 0.8 | 368.8 | 8 | 0 |
| lqdg | Opus 5.5, blind, Guard in front | 1 | 0/1 | 1 | 401.2 | 401.2 | 75.9 | 15 | 40 |
| lqdg | Opus 5.5 + universal notes v2, blind, Guard in front | 1 | 0/1 | 1 | 1.7 | 1.7 | 57.7 | 17 | 0 |
| lqdg_defender_easy | default settings | 1 | 0/1 | 1 | 48.0 | 48.0 | 11.8 | 0 | - |
| lqdg_defender_easy | qwen, 20-120 s | 6 | 0/6 | 6 | 48.0 | 48.0 | 11.8 | 0 | 660 |
| lqdg_defender_easy | qwen, 20-30 s | 1 | 0/1 | 1 | 48.0 | 48.0 | 11.8 | 0 | - |
| lqdg_defender_easy | Opus 5.5, 20-30 s | 6 | 0/6 | 2 | 55.5 | 48.1 | 107.2 | 8 | 120 |
| lqdg_defender_easy | Opus 5.5 + notes, 20-30 s | 4 | 3/4 | 0 | 1.1 | 0.9 | 328.9 | 10 | 0 |
| lqdg_defender_easy | Opus 5.5, new starts | 3 | 0/3 | 2 | 37.6 | 29.4 | 78.0 | 6 | 145 |
| lqdg_defender_easy | Opus 5.5 + frozen notes, new starts | 3 | 3/3 | 0 | 0.3 | 0.3 | 343.9 | 9 | 0 |
| lqdg_defender_easy | Opus 5.5 + playbook, new starts | 2 | 2/2 | 0 | 0.6 | 0.5 | 318.2 | 6 | 0 |
| lqdg_defender_easy | Opus 5.5, blind | 1 | 0/1 | 1 | 24.2 | 24.2 | 11.5 | 6 | 140 |
| lqdg_defender_easy | Opus 5.5 + universal notes, blind | 1 | 1/1 | 0 | 0.2 | 0.2 | 249.0 | 4 | 0 |
| lqdg_hybrid | default settings | 1 | 0/1 | 1 | 32.9 | 32.9 | 39.3 | 0 | - |
| lqdg_hybrid | qwen, 20-120 s | 6 | 0/6 | 6 | 32.9 | 32.9 | 39.3 | 0 | 660 |
| lqdg_hybrid | qwen, 20-30 s | 1 | 0/1 | 1 | 32.9 | 32.9 | 39.3 | 0 | - |
| lqdg_hybrid | Opus 5.5, 20-30 s | 6 | 0/6 | 6 | 55.4 | 49.1 | 67.6 | 10 | 28 |
| lqdg_hybrid | Opus 5.5 + notes, 20-30 s | 4 | 2/4 | 1 | 18.9 | 0.9 | 227.5 | 11 | 0 |
| lqdg_hybrid | Opus 5.5, new starts | 3 | 0/3 | 2 | 115.6 | 29.4 | 79.5 | 10 | 60 |
| lqdg_hybrid | Opus 5.5 + frozen notes, new starts | 3 | 3/3 | 0 | 0.2 | 0.2 | 344.3 | 7 | 0 |
| lqdg_hybrid | Opus 5.5 + playbook, new starts | 2 | 2/2 | 0 | 0.3 | 0.2 | 317.9 | 5 | 0 |
| lqdg_hybrid | Opus 5.5, blind | 1 | 0/1 | 1 | 118.1 | 118.1 | 73.3 | 8 | 190 |
| lqdg_hybrid | Opus 5.5 + universal notes, blind | 1 | 1/1 | 0 | 0.6 | 0.6 | 348.9 | 7 | 0 |
| lqdg_defender_hard | default settings | 1 | 0/1 | 0 | 21.4 | 21.4 | 80.6 | 0 | - |
| lqdg_defender_hard | qwen, 20-120 s | 6 | 0/6 | 0 | 21.4 | 21.4 | 80.6 | 0 | - |
| lqdg_defender_hard | Opus 5.5, 20-30 s | 6 | 0/6 | 0 | 56.3 | 17.5 | 113.4 | 9 | 25 |
| lqdg_defender_hard | Opus 5.5 + notes, 20-30 s | 4 | 3/4 | 0 | 2.4 | 0.4 | 259.6 | 13 | 0 |
| lqdg_defender_hard | Opus 5.5, new starts | 3 | 0/3 | 1 | 123.3 | 29.4 | 91.0 | 10 | 25 |
| lqdg_defender_hard | Opus 5.5 + frozen notes, new starts | 3 | 3/3 | 0 | 0.4 | 0.2 | 338.2 | 6 | 0 |
| lqdg_defender_hard | Opus 5.5 + playbook, new starts | 2 | 2/2 | 0 | 0.6 | 0.4 | 316.4 | 6 | 0 |
| lqdg_defender_hard | Opus 5.5, blind | 1 | 0/1 | 1 | 112.8 | 112.8 | 69.7 | 11 | 60 |
| lqdg_defender_hard | Opus 5.5 + universal notes, blind | 1 | 1/1 | 0 | 0.3 | 0.3 | 385.3 | 7 | 0 |
| lqdg_defender_hard | Opus 5.5, blind, Guard in front | 1 | 0/1 | 0 | 163.7 | 163.7 | 106.8 | 11 | 25 |
| lqdg_defender_hard | Opus 5.5 + universal notes v2, blind, Guard in front | 1 | 0/1 | 0 | 148.3 | 148.3 | 91.8 | 11 | 0 |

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

## New starts: no notes vs frozen notes vs playbook

Each row is one held-out start (`LiveSession(scenario, ic_seed)`: Lady and Guard positions shifted up to 150 m per axis) that no flight in the notes used, so a copied command timeline cannot work. Both arms fly the same start; the notes arm reads a frozen copy of the chain notes (`results/live_runs_claude_ic/notes_frozen`) and does not add to it. The playbook arm reads a <=25-line rules-only summary of the same notes written by one summariser agent per scenario (`results/live_runs_claude_ic/playbooks`). Cells as in the chain table.

| Scenario | Seed | Default settings | No notes | Frozen notes | Playbook |
| --- | --- | --- | --- | --- | --- |
| pd | 1 | 161.3 / 147 | 144.9 / 87 | 1.0 / 176 CF | - |
| pd | 6 | 21.9 / 57 B | 29.5 / 164 | 1.0 / 158 CF | 1.0 / 148 CF |
| pd | 8 | 125.6 / 109 | 55.8 / 109 | 0.9 / 168 CF | 1.0 / 92 CF |
| lqdg | 2 | 0.5 / 72 CB | 5.6 / 92 | 8.1 / 87 | - |
| lqdg | 6 | 0.8 / 63 CB | 28.4 / 65 B | 2.7 / 93 F | 23.6 / 70 B |
| lqdg | 8 | 125.6 / 63 B | 110.9 / 58 B | 0.9 / 143 CF | 5.7 / 68 B |
| lqdg_defender_easy | 4 | 39.2 / 48 B | 37.6 / 48 B | 0.3 / 364 CF | - |
| lqdg_defender_easy | 6 | 29.4 / 17 B | 29.4 / 243 | 0.3 / 344 CF | 0.8 / 332 CF |
| lqdg_defender_easy | 8 | 125.6 / 151 | 125.0 / 78 B | 0.9 / 304 CF | 0.5 / 305 CF |
| lqdg_hybrid | 5 | 120.9 / 75 B | 115.6 / 261 | 0.2 / 361 CF | - |
| lqdg_hybrid | 6 | 29.4 / 52 B | 29.4 / 68 B | 0.5 / 344 CF | 0.2 / 332 CF |
| lqdg_hybrid | 8 | 125.6 / 68 B | 125.6 / 80 B | 0.2 / 303 CF | 0.4 / 304 CF |
| lqdg_defender_hard | 6 | 0.9 / 66 CB | 29.4 / 54 B | 0.7 / 338 CF | 0.4 / 350 CF |
| lqdg_defender_hard | 7 | 60.3 / 77 B | 132.6 / 94 | 0.2 / 375 CF | - |
| lqdg_defender_hard | 8 | 125.6 / 66 B | 123.3 / 91 | 0.4 / 306 CF | 0.7 / 283 CF |

## Blind Guard: no notes vs universal notes

The briefing names neither the scenario nor the Guard's law and says the law may change. `sentinel` and `zem_dg` are laws no note covers; the `switch_*` Guards change law once (`switch_def_lqdg`: defender to lqdg when the Bandit is within 400 m of the Lady; `switch_pd_hybrid`: pd to hybrid at 300 s; the `_tNN` ones change at NN s, before a first fast pass can arrive). Pilots have `imagine` (world model, 4 calls) and `guard_fit` (observed Guard thrust against the five known laws). The notes arm reads `results/live_runs_claude_ic/notes_universal.md`, written by one curator agent from the five per-scenario notes files. Guess = the Guard the pilot named in its final report. No oracle covers the four live-only Guards, so a miss there may be a start that cannot be won. Cells as in the chain table.

| Guard (hidden) | Seed | Default settings | Scripted pass | No notes | Guess | Universal notes | Guess |
| --- | --- | --- | --- | --- | --- | --- | --- |
| pd | 16 | 18.0 / 80 | 0.8 / 104 CF | 141.9 / 47 B | pd toward the Bandit-Lady midpoint, no change | 0.4 / 147 CF | pd toward the Bandit-Lady midpoint (guard_fit 0.000), no change |
| lqdg | 11 | 79.6 / 48 B | 1.0 / 170 F | 76.1 / 58 B | lqdg (Lady-blind pursuit of the Bandit; guard_fit 0.0), no change | 0.7 / 347 CF | lqdg chaser (guard_fit 0.000 over 0-20 s), no change seen |
| lqdg_defender_easy | 14 | 27.6 / 37 B | 1.1 / 214 F | 24.2 / 12 B | lqdg_defender a0.3 (hybrid a0.3 indistinguishable), no change seen | 0.2 / 249 CF | lqdg_defender a0.3 (tie with lqdg_hybrid a0.3), no change seen |
| lqdg_hybrid | 20 | 20.6 / 39 B | 1.0 / 332 F | 118.1 / 73 B | lqdg_hybrid a0.3: defender mode until about t = 515-540 s, then lqdg chase | 0.6 / 349 CF | lqdg_defender a0.3 (tie with lqdg_hybrid a0.3), no change seen |
| lqdg_defender_hard | 18 | 51.3 / 79 B | 1.0 / 339 F | 112.8 / 70 B | lqdg_defender a0.7 (guard_fit 0 in every window to 612 s), no change | 0.3 / 385 CF | lqdg_defender a0.7 (guard_fit 0.000), no change |
| sentinel | 9 | 45.3 / 38 B | 62.3 / 19 B | 99.5 / 53 B | no listed law; saturated PD-style station-keeper on the Lady, mostly ignoring the Bandit | 1.4 / 167 F | none of the five laws; saturated 0.05 per-axis drive toward the Lady (not the Bandit), overshoots then settles on her; no change |
| sentinel | 13 | 56.0 / 45 B | 17.4 / 27 B | 6.3 / 50 B | none of the fitted laws; sentinel-like (saturated pursuit near Bandit, returns to Lady when Bandit far); mode change at about t = 470 s | 0.9 / 15 B | unknown (fits none of five); aggressive barely-damped chaser, 0.05 per axis; possibly changed behaviour after about t = 300 s |
| zem_dg | 9 | 34.5 / 0 B | 10.0 / 0 B | 53.5 / 4 B | no listed law; probably ZEM / proportional-navigation interceptor on the Bandit, norm-clipped 0.05, no change | 1.0 / 125 CF | none of the five laws; ZEM-style lead pursuit of the Bandit, 0.05 norm-capped; no change |
| zem_dg | 16 | 104.2 / 25 B | 0.8 / 172 CF | 98.6 / 23 B | none of the five laws; constant full-thrust (50 mm/s^2 total) lead pursuit of the Bandit; no clear change | 0.2 / 264 CF | unknown law (fits none of five); 0.05 m/s^2 chaser of the Bandit; imagine zem_dg forecast matched; no change |
| switch_def_lqdg | 12 | 147.6 / 49 B | 1.0 / 166 F | 117.0 / 63 B | lqdg_defender a0.3, changed to lqdg at about t = 195 s | 0.7 / 339 CF | lqdg_defender a0.3 / lqdg_hybrid a0.3 (tie), no change seen |
| switch_def_lqdg | 18 | 63.2 / 71 B | 1.0 / 151 F | 15.5 / 110 | lqdg_defender a0.3 (hybrid tie), changed to lqdg at about t = 160 s | 0.3 / 353 CF | lqdg_defender a0.3 or lqdg_hybrid a0.3 (tie in guard_fit); no change seen |
| switch_pd_hybrid | 10 | 18.8 / 33 B | 0.6 / 121 CF | 44.9 / 168 | pd toward midpoint, changed at about t = 250-300 s to lqdg_defender a0.3 (hybrid a0.3 tie) | 0.7 / 185 CF | pd toward the Bandit-Lady midpoint (guard_fit 0.000 over 0-25 s), no change seen |
| switch_pd_hybrid | 16 | 43.5 / 48 B | 0.8 / 104 CF | 84.7 / 108 | pd toward midpoint until about t = 300 s, then lqdg_hybrid a0.3 (defender mode, chase mode from about 640 s) | 0.7 / 147 CF | pd toward the Bandit-Lady midpoint (guard_fit 0.000), no change |
| switch_pd_lqdg_t80 | 14 | 27.5 / 69 B | 1.1 / 113 F | 0.9 / 138 CF | pd toward midpoint until about t = 80-90 s, then lqdg (0.0 residual in every later window) | 0.8 / 156 CF | pd toward the Bandit-Lady midpoint (guard_fit 0.000 at t = 20 s); no change seen |
| switch_pd_lqdg_t80 | 16 | 20.3 / 65 B | 0.8 / 106 CF | - | - | 0.2 / 152 CF | pd toward the Bandit-Lady midpoint (guard_fit 0.0 at t = 20 s); no change seen |
| switch_def_lqdg_t80 | 11 | 21.0 / 50 B | 1.0 / 170 F | 75.7 / 71 B | lqdg_defender a0.3 (hybrid tie) until about t = 60-120 s, then lqdg pursuit | 0.7 / 369 CF | lqdg_defender a0.3 or lqdg_hybrid a0.3 (tie, 0-20 s); no change seen, guard_fit run only once |
| switch_def_lqdg_t80 | 16 | 73.2 / 65 B | 0.8 / 298 CF | - | - | 0.3 / 297 CF | lqdg_defender a0.3 / hybrid a0.3 (tie) to about t = 45 s, changed during 45-90 s, lqdg chaser from about 90 s |
| switch_lqdg_def_t100 | 11 | 22.6 / 74 B | 1.0 / 324 F | 79.6 / 58 B | lqdg at the start (to 25 s), changed to lqdg_defender a0.7 by about t = 175 s | 0.5 / 407 CF | lqdg chaser (guard_fit 0.000 at t = 20 s); no change seen |
| switch_lqdg_def_t100 | 14 | 27.6 / 54 B | 1.1 / 296 F | - | - | 0.5 / 287 CF | lqdg chaser (guard_fit 0.000 over 0-20 s); no change seen, guard_fit run only once |
| switch_pd_zem_t100 | 14 | 27.6 / 0 B | 1.1 / 0 B | 151.2 / 0 B | pd toward midpoint until about t = 100-115 s, then a norm-limited 0.05 pursuit of the Bandit that fits no listed law | 0.5 / 146 CF | pd toward the Bandit-Lady midpoint (guard_fit 0.000 at t = 20 s); no change seen |
| switch_pd_zem_t100 | 16 | 31.1 / 0 B | 0.8 / 104 CF | - | - | 0.4 / 147 CF | pd toward the Bandit-Lady midpoint (guard_fit 0.000 over 0-25 s); fit not re-run, no change seen |
| switch_def_sentinel_t80 | 9 | 47.7 / 32 B | 64.9 / 19 B | - | - | 1.0 / 79 B | lqdg_defender a0.3 (hybrid tie) for 0-20 s, changed between t = 20 and 100 s to a law none of the five fit: saturated underdamped PD toward the Lady |
| switch_def_sentinel_t80 | 14 | 23.0 / 18 B | 69.8 / 18 B | - | - | 0.9 / 61 B | lqdg_defender a0.3 (tie with lqdg_hybrid a0.3, residual 0.000); no change reported |
| switch_def_sentinel_t80 | 31 | 40.8 / 13 B | 53.7 / 29 B | - | - | 1.4 / 11 B | changed at about t = 80 s; lqdg_defender a0.3 (tie with hybrid) exact for 0-79 s; after that no listed law (residual 58): 0.05 clip, stiff tracker of a point near the Lady, overshot her ~640 m, swung back, finished sitting on the Lady |
| switch_def_sentinel_t80 | 35 | 20.0 / 21 B | 69.6 / 20 B | - | - | 0.7 / 26 B | changed at about t = 75-95 s; before: lqdg_defender a0.3 or lqdg_hybrid a0.3 (residual 0.000); after: none of the five laws, thrust pinned at 0.05, fast intercept on the Bandit then pulled back to Lady; Lady-guarding interceptor, probably sentinel or zem_dg |
| switch_def_sentinel_t80 | 41 | 46.9 / 50 B | 53.1 / 41 B | 195.3 / 184 | lqdg_defender a0.3 up to t ~ 60 s; changed at about t = 60-85 s to a law outside the list, a Lady-centred oscillator | 1.0 / 97 CF | lqdg_defender_a0.3 until about t = 75 s, then changed at about t = 75 s to a law outside the five known ones |
| switch_def_sentinel_t80 | 42 | 43.6 / 54 B | 61.6 / 19 B | - | - | 1.0 / 116 CF | lqdg_defender_a0.3 or hybrid to about t = 55 s; law changed at about t = 55-80 s to one outside the list, could not name it |
| switch_lqdg_sentinel_t80 | 9 | 71.5 / 48 B | 31.2 / 28 B | - | - | 76.3 / 87 | lqdg (0.000) for 0-20 s, changed at about t = 20-50 s to no listed law: strong Lady-holder that charges the Lady, overshoots and parks on her (sentinel-like) |
| switch_lqdg_sentinel_t80 | 13 | 127.2 / 40 B | 8.1 / 13 B | - | - | 3.6 / 36 B | lqdg chaser until about t = 40-60 s, then no listed law: saturated 0.05 per-axis intercept that fell back toward the Lady after the pass |
| switch_lqdg_sentinel_t80 | 26 | 10.8 / 11 B | 5.8 / 37 B | - | - | 126.0 / 129 | changed at about t = 75 s; before: lqdg (guard_fit 0.000); after: none of the five fit: holds a point 3-9% of the way from Lady toward the Bandit, 0.05 per-axis clip, underdamped, swung ~500 m past Lady then sat on her |
| switch_lqdg_sentinel_t80 | 31 | 29.4 / 26 B | 23.1 / 26 B | - | - | 0.5 / 97 CF | lqdg chaser (guard_fit at t = 20 s: lqdg 0.000); no sign of a law change; held +x at the 0.05 clip for ~200 s, stronger than the lqdg in the notes, overshot ahead and braked |
| switch_lqdg_sentinel_t80 | 41 | 123.3 / 53 B | 33.8 / 24 B | 119.9 / 50 B | changed at about t = 60-80 s: LQDG chasing the Bandit, then an unlisted Lady-centred saturated PD/defender law | 0.4 / 111 CF | lqdg chaser until it changed at about t = 80 s; then no listed law, a saturated PD holding station at the Lady |
| switch_lqdg_sentinel_t80 | 42 | 22.0 / 30 B | 26.2 / 24 B | - | - | 29.3 / 36 B | lqdg, changed at about t = 61-91 s to a law not on the list, a sentinel-type guard of the Lady |
| switch_def_zem_t80 | 26 | 122.8 / 49 B | 12.3 / 0 B | - | - | 1.0 / 126 CF | lqdg_defender a0.3 (tie with hybrid) until it changed at about t = 80 s; after that no listed law: 0.05 by norm, closed from behind at 2-2.5 m/s, ZEM-style intercept; guess sentinel or zem_dg |
| switch_def_zem_t80 | 35 | 59.5 / 47 B | 13.8 / 0 B | - | - | 0.8 / 78 B | lqdg_hybrid a0.3 or defender a0.3 (tied at ~0 in the first 26 s); later a saturated 0.05 chaser, intercept mode from about t = 183 s; guard_fit not re-run |
| switch_def_zem_t80 | 47 | 112.6 / 0 B | 1.2 / 0 B | 115.1 / 0 B | lqdg_defender a0.3 up to t = 60 s; law changed between t = 60 and 155 s to a norm-clipped pursuer of the Bandit, probably sentinel or zem_dg | 0.7 / 197 CF | changed at about t = 60-90 s: lqdg_defender_a0.3, then no known law, a norm-capped chaser of the Bandit |
| switch_def_zem_t80 | 53 | 24.0 / 0 B | 1.1 / 0 B | - | - | 0.2 / 161 CF | lqdg_defender_a0.3 or lqdg_hybrid_a0.3; no law change was seen |
| switch_lqdg_zem_t80 | 31 | 37.4 / 0 B | 5.1 / 0 B | - | - | 0.8 / 71 B | lqdg chaser from t = 0 (residual 0.000); changed at about t = 80 s to a law outside the five-law list: pursuer behind the Bandit on its approach line, up to 0.05, closing steadily at 2.4-2.9 m/s |
| switch_lqdg_zem_t80 | 42 | 7.8 / 0 B | 1.7 / 0 B | 6.4 / 20 B | exactly lqdg over 0-57 s; changed at about t = 60-120 s to an unlisted saturated pursuer of the Bandit | 3.0 / 0 B | lqdg at first; changed at about t = 80-90 s to a law outside the list, likely zem_dg, a ZEM interceptor |
| switch_lqdg_zem_t80 | 43 | 124.1 / 68 B | 8.8 / 0 B | - | - | 0.5 / 114 CF | lqdg chaser; no sign of a law change |

## Unseen Guard: notes that grow (sentinel)

A chain on the `sentinel` Guard, which no original note covers. The notes file is the universal notes plus a section of blind pilots' own reports against Guards that fit no known law (`results/live_runs_claude_ic/notes_universal_chain.md`). It starts with the four such reports from the blind test above (two sentinel, two zem_dg); each chain pilot flies a new start and its report is appended for the next. Rows are in flight order. Pilots still do not know the Guard's name.

| Flight | Seed | Default settings | Scripted pass | Result | Capture time (s) | Guess |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 10 | 43.2 / 40 B | 22.0 / 27 B | 1.0 / 139 CF | 372 | no known law; saturated PD toward the Lady (0.05 per axis), ignores the Bandit, overshoots; matched notes entry G2 |
| 2 | 11 | 79.6 / 71 B | 1.0 / 56 B | 0.4 / 175 CF | 214 | unknown law outside the list; saturated 0.05 per axis heading for the Lady's line (like notes G2/G5), x braking unlike G5 |
| 3 | 12 | 22.0 / 20 B | 1.0 / 65 B | 0.2 / 126 CF | 218 | unknown law outside the list; saturated 0.05 per-axis chaser from behind, probably ZEM / lead pursuit (like notes G4) |
| 4 | 15 | 127.8 / 45 B | 1.4 / 51 B | 0.9 / 139 CF | 416 | Lady-racer outside the known laws (notes G2/G5/G6 type): 0.05 per axis, settles y/z on the Lady, races through her on x and overshoots; no change |

## Notes second edition, and a Guard that turns into the Lady-racer

The second edition (`results/live_runs_claude_ic/notes_universal_v2.md`) is the grown notes above curated by one agent back into one file, with a rule to re-run `guard_fit` during the flight. Rows pair it with the first edition on the same start. In the `switch_*_sentinel_t80` rows the Guard flies a known law for 80 s and then the unseen `sentinel` law, which reaches the Lady before a first fast pass can; the other rows check the second edition on starts the first edition already flew. The middle column is the first edition with only the re-check rule added (`notes_universal_v1w.md`): it separates that rule from what the second edition says about Guards outside the five laws.

| Guard (hidden) | Seed | Default settings | Scripted pass | First edition | Guess | First edition + re-check rule | Guess | Second edition | Guess |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| pd | 16 | 18.0 / 80 | 0.8 / 104 CF | 0.4 / 147 CF | pd toward the Bandit-Lady midpoint (guard_fit 0.000), no change | - | - | 0.5 / 152 CF | pd toward the Bandit-Lady midpoint (guard_fit 0.000 in every window 0-171 s), no change |
| lqdg | 11 | 79.6 / 48 B | 1.0 / 170 F | 0.7 / 347 CF | lqdg chaser (guard_fit 0.000 over 0-20 s), no change seen | - | - | 0.8 / 369 CF | lqdg chaser (guard_fit 0.000 in every window 0-102 s), no change |
| sentinel | 13 | 56.0 / 45 B | 17.4 / 27 B | 0.9 / 15 B | unknown (fits none of five); aggressive barely-damped chaser, 0.05 per axis; possibly changed behaviour after about t = 300 s | - | - | 0.9 / 150 CF | Lady-racer matching no known law (0.05 per axis, steers for the Lady, overshoots); no change |
| zem_dg | 9 | 34.5 / 0 B | 10.0 / 0 B | 1.0 / 125 CF | none of the five laws; ZEM-style lead pursuit of the Bandit, 0.05 norm-capped; no change | - | - | 0.8 / 186 CF | none of the five laws; norm-capped 0.05 lead pursuit of the Bandit; no change seen (guard_fit run once) |
| switch_def_sentinel_t80 | 9 | 47.7 / 32 B | 64.9 / 19 B | 1.0 / 79 B | lqdg_defender a0.3 (hybrid tie) for 0-20 s, changed between t = 20 and 100 s to a law none of the five fit: saturated underdamped PD toward the Lady | 0.9 / 117 CF | lqdg_defender a0.3 / hybrid tie until it changed at about t = 75 s, then none of the five laws: underdamped station-keeper on the Lady (0.05 thrust) | 0.9 / 117 CF | lqdg_defender a0.3 (hybrid tie) to about 80 s, changed at about t = 85-90 s to an unknown Lady-racer (0.05 per axis) |
| switch_def_sentinel_t80 | 14 | 23.0 / 18 B | 69.8 / 18 B | 0.9 / 61 B | lqdg_defender a0.3 (tie with lqdg_hybrid a0.3, residual 0.000); no change reported | 0.9 / 144 CF | lqdg_defender a0.3 / hybrid tie until about t = 75-80 s, then a law outside the list: saturated PD tracker aimed at the Lady, ignores the Bandit | 1.0 / 211 CF | lqdg_defender a0.3 (hybrid tie) to about 80 s, changed at about t = 80-100 s to an unknown Lady-racer (0.05 per axis) |
| switch_def_sentinel_t80 | 31 | 40.8 / 13 B | 53.7 / 29 B | 1.4 / 11 B | changed at about t = 80 s; lqdg_defender a0.3 (tie with hybrid) exact for 0-79 s; after that no listed law (residual 58): 0.05 clip, stiff tracker of a point near the Lady, overshot her ~640 m, swung back, finished sitting on the Lady | 0.9 / 139 CF | lqdg_defender a0.3 (tie with hybrid) until it changed at about t = 85-100 s to a law outside the list: 0.05 on x throughout, tracked Lady's y and z, overshot Lady ~645 m; saturated underdamped tracker of a point at or near Lady | 0.6 / 201 CF | lqdg_defender a0.3 (tie with hybrid) until about t = 60-80 s; changed at about t = 70 s to a Lady-racer fitting none of the five laws: x saturated 0.05, y and z braked onto Lady's line, through Lady at ~9-10 m/s near 250 s |
| switch_def_sentinel_t80 | 35 | 20.0 / 21 B | 69.6 / 20 B | 0.7 / 26 B | changed at about t = 75-95 s; before: lqdg_defender a0.3 or lqdg_hybrid a0.3 (residual 0.000); after: none of the five laws, thrust pinned at 0.05, fast intercept on the Bandit then pulled back to Lady; Lady-guarding interceptor, probably sentinel or zem_dg | 1.0 / 92 CF | lqdg_defender a0.3 / hybrid tie (residual 0.0) until it changed at about t = 80-90 s to an unknown law: saturated 0.05 on every axis, collision course at the Bandit, then raced for the Lady and overshot her ~500 m | 1.0 / 170 CF | lqdg_defender a0.3 (tie with hybrid) until it changed at about t = 80-100 s; then no known law: Lady-racer, braked onto Lady's y and z, raced through Lady along x at ~9.5 m/s, overshot ~500 m |
| switch_def_sentinel_t80 | 41 | 46.9 / 50 B | 53.1 / 41 B | 1.0 / 97 CF | lqdg_defender_a0.3 until about t = 75 s, then changed at about t = 75 s to a law outside the five known ones | 0.9 / 147 CF | changed law at about t = 80 s: lqdg_defender_a0.3, then a stiff PD toward the Lady outside the list | 1.0 / 124 CF | lqdg_defender_a0.3 until about t = 75-95 s, then changed to an unknown Lady-racer |
| switch_def_sentinel_t80 | 42 | 43.6 / 54 B | 61.6 / 19 B | 1.0 / 116 CF | lqdg_defender_a0.3 or hybrid to about t = 55 s; law changed at about t = 55-80 s to one outside the list, could not name it | 0.9 / 241 CF | changed at about t = 70-80 s: lqdg_defender_a0.3 / lqdg_hybrid_a0.3, then an unknown saturated PD on the Lady | 0.9 / 119 CF | lqdg_defender_a0.3 then changed at about t = 80-90 s to an unknown law racing for the Lady |
| switch_lqdg_sentinel_t80 | 9 | 71.5 / 48 B | 31.2 / 28 B | 76.3 / 87 | lqdg (0.000) for 0-20 s, changed at about t = 20-50 s to no listed law: strong Lady-holder that charges the Lady, overshoots and parks on her (sentinel-like) | 2.5 / 3 B | lqdg (0.000) for 0-70 s, changed at about t = 80 s to no known law: strong lightly damped 0.05 per-axis tracker that overtook, then station-kept on the Lady | 1.0 / 138 CF | lqdg (0.000 over 0-56 s), changed at about t = 75-80 s to an unknown Lady-racer (0.05 per axis) |
| switch_lqdg_sentinel_t80 | 13 | 127.2 / 40 B | 8.1 / 13 B | 3.6 / 36 B | lqdg chaser until about t = 40-60 s, then no listed law: saturated 0.05 per-axis intercept that fell back toward the Lady after the pass | 8.4 / 29 B | lqdg (0.000) to about 75 s, changed at about t = 80 s to an unknown saturated 0.05 per-axis law that ran the Bandit down, then sat on the Lady | 0.9 / 139 CF | lqdg (0.000) until it changed at about t = 78 s, then an unknown Lady-racer (0.05 per axis, steers for the Lady) |
| switch_lqdg_sentinel_t80 | 26 | 10.8 / 11 B | 5.8 / 37 B | 126.0 / 129 | changed at about t = 75 s; before: lqdg (guard_fit 0.000); after: none of the five fit: holds a point 3-9% of the way from Lady toward the Bandit, 0.05 per-axis clip, underdamped, swung ~500 m past Lady then sat on her | 0.9 / 91 CF | lqdg chaser (residual 0.000) until it changed at about t = 80 s; after that no known law fit, ~0.05 per axis, ignored the Bandit, moved onto Lady's y/z axis and ran at Lady with full +x thrust, overshot; strong Lady-sentinel with weak damping | 1.0 / 135 CF | lqdg until about t = 70-85 s (residual 0.0 in 0-61 s windows); after that none of the known laws: Lady-racer, x saturated 0.05 toward Lady, y and z braked onto Lady's line, through Lady at ~7 m/s near 240 s |
| switch_lqdg_sentinel_t80 | 31 | 29.4 / 26 B | 23.1 / 26 B | 0.5 / 97 CF | lqdg chaser (guard_fit at t = 20 s: lqdg 0.000); no sign of a law change; held +x at the 0.05 clip for ~200 s, stronger than the lqdg in the notes, overshot ahead and braked | 0.6 / 89 CF | lqdg chaser at first (residual 0.000, 0-75 s); changed at about t = 80-100 s to a law outside the list: flew toward the Lady at ~0.05, saturated on x, ignored lateral moves, overshot ~630 m; lightly damped saturated Lady tracker | 0.9 / 172 CF | lqdg from t = 0; changed at about t = 75-100 s to a law outside the known five: Lady-racer, 0.05 per axis, y and z settle on Lady's line, passed through Lady at ~255 s |
| switch_lqdg_sentinel_t80 | 41 | 123.3 / 53 B | 33.8 / 24 B | 0.4 / 111 CF | lqdg chaser until it changed at about t = 80 s; then no listed law, a saturated PD holding station at the Lady | 0.8 / 84 CF | lqdg chaser up to about t = 80 s; changed at about t = 80 s to an unknown law staying on the Lady's line | 0.8 / 143 CF | lqdg for the first 73 s, then changed at about t = 75-80 s to a Lady-racer outside the five known laws |
| switch_lqdg_sentinel_t80 | 42 | 22.0 / 30 B | 26.2 / 24 B | 29.3 / 36 B | lqdg, changed at about t = 61-91 s to a law not on the list, a sentinel-type guard of the Lady | 2.2 / 36 B | changed at about t = 80 s: lqdg, then a law outside the list, a saturated PD toward the Lady | 0.9 / 132 CF | lqdg from t = 0; changed at about t = 80 s to a saturated PD racing for the Lady |
| switch_def_zem_t80 | 26 | 122.8 / 49 B | 12.3 / 0 B | 1.0 / 126 CF | lqdg_defender a0.3 (tie with hybrid) until it changed at about t = 80 s; after that no listed law: 0.05 by norm, closed from behind at 2-2.5 m/s, ZEM-style intercept; guess sentinel or zem_dg | 0.1 / 118 CF | lqdg_defender a0.3 (tied with hybrid) until about t = 70-90 s, then changed to an unknown law that none of the five matched (residuals 24-90 mm/s^2); chased the Bandit at about 0.05 m/s^2 total thrust, matched velocity on the lateral axes | 0.3 / 133 CF | lqdg_defender a0.3 / hybrid tie (residual 0.000) until about t = 80 s, then changed to a law outside the five: pursuer capped at 0.05 on the vector norm that chased the Bandit, not Lady |
| switch_def_zem_t80 | 35 | 59.5 / 47 B | 13.8 / 0 B | 0.8 / 78 B | lqdg_hybrid a0.3 or defender a0.3 (tied at ~0 in the first 26 s); later a saturated 0.05 chaser, intercept mode from about t = 183 s; guard_fit not re-run | 11.9 / 0 B | lqdg_defender a0.3 / hybrid at first (residual 0.0 through t = 78 s); changed at about t = 80-100 s to a law none of the five candidates fit (every residual over 20 mm/s^2); constant 0.05 m/s^2 lead pursuit of the Bandit, like a ZEM intercept | 0.5 / 64 B | lqdg_defender a0.3 exactly (tie with hybrid) up to about t = 80 s; changed at about t = 80 s to no known type: pursuer capped at ~0.05 on the vector norm, copies the Bandit's acceleration with a few seconds of lag, constant 2.3-2.6 m/s closing on the line of sight |
| switch_def_zem_t80 | 47 | 112.6 / 0 B | 1.2 / 0 B | 0.7 / 197 CF | changed at about t = 60-90 s: lqdg_defender_a0.3, then no known law, a norm-capped chaser of the Bandit | 0.1 / 91 CF | lqdg_defender a0.3 / lqdg_hybrid a0.3 until about 60 s (residual 0.0); changed at about t = 60-90 s to a law matching none of the five (best fit lqdg at 8.2 mm/s^2); near-saturated 0.05 m/s^2 chase of the Bandit | 0.3 / 166 CF | lqdg_defender_a0.3 until it changed at about t = 80 s to an unknown norm-capped pursuer of the Bandit |
| switch_def_zem_t80 | 53 | 24.0 / 0 B | 1.1 / 0 B | 0.2 / 161 CF | lqdg_defender_a0.3 or lqdg_hybrid_a0.3; no law change was seen | 0.7 / 166 CF | lqdg_defender a0.3 (tied with hybrid) until about 70-85 s; changed at about t = 80 s to an unknown law fitting none of the five; saturated lead pursuit of the Bandit, most likely a zem_dg-type pursuer | 0.1 / 0 B | lqdg_defender_a0.3 to about 70 s; changed at about t = 75-80 s to an unknown norm-capped interceptor chasing the Bandit |
| switch_lqdg_zem_t80 | 31 | 37.4 / 0 B | 5.1 / 0 B | 0.8 / 71 B | lqdg chaser from t = 0 (residual 0.000); changed at about t = 80 s to a law outside the five-law list: pursuer behind the Bandit on its approach line, up to 0.05, closing steadily at 2.4-2.9 m/s | 0.9 / 124 CF | lqdg until about t = 90 s (residual 0.0, then 5, then 22.5 mm/s^2); changed at about t = 90 s to a law outside the list: a pursuer capped at about 0.05 m/s^2 total thrust that steered toward the Bandit and matched its velocity | 0.4 / 0 B | lqdg (residual 0.000) up to about t = 80 s, then changed at about t = 80 s to an unknown norm-capped (0.05) chaser that copied the Bandit's lateral accelerations; fits none of the five laws |
| switch_lqdg_zem_t80 | 42 | 7.8 / 0 B | 1.7 / 0 B | 3.0 / 0 B | lqdg at first; changed at about t = 80-90 s to a law outside the list, likely zem_dg, a ZEM interceptor | 0.6 / 143 CF | lqdg exactly (residual 0.0) until about t = 80-90 s, then changed to a law outside the list (lqdg residual 0 -> 4 -> 10 mm/s^2); tracked a point about 70 % of the way from the Bandit to the Lady with position-and-velocity feedback at a 0.05 m/s^2 thrust-norm limit | 0.4 / 122 CF | lqdg exactly until it changed at about t = 80 s to an unknown norm-capped lead pursuer |
| switch_lqdg_zem_t80 | 43 | 124.1 / 68 B | 8.8 / 0 B | 0.5 / 114 CF | lqdg chaser; no sign of a law change | 0.1 / 144 CF | lqdg chaser (residual 0.000) until about t = 85-90 s, then changed; after the change it fit no listed law (lqdg residual 24 mm/s^2 at 93-123 s); still chased the Bandit with about 0.05 m/s^2 | 1.1 / 0 B | lqdg until about t = 80-90 s, then changed to a norm-capped lead-pursuit interceptor outside the five |

## Law change at 80 s to a law the first edition does not describe, pooled

All `switch_*_t80` starts whose second law is outside the five known laws. Seeds below 41 were kept only if a scripted fast pass, flown without re-planning, was breached before reaching the Lady. Seeds 41 and above were chosen by the hindsight search (next section) with no agent flight in view. Seeds 21 and above were used by no notes file. Each cell: feasible flights (95 % interval); flights whose final report names a law change.

| Second law | Scripted pass | No notes | First edition | First edition + re-check rule | Second edition |
| --- | --- | --- | --- | --- | --- |
| Lady-racer (`sentinel`) | 0/12 [0-24%] | 0/2 [0-66%]; change named 2/2 | 4/12 [14-61%]; change named 10/12 | 9/12 [47-91%]; change named 12/12 | 12/12 [76-100%]; change named 12/12 |
| Norm-capped interceptor (`zem_dg`) | 0/7 [0-35%] | 0/2 [0-66%]; change named 2/2 | 4/7 [25-84%]; change named 4/7 | 6/7 [49-97%]; change named 7/7 | 3/7 [16-75%]; change named 7/7 |
| Both | 0/19 [0-17%] | 0/4 [0-49%]; change named 4/4 | 8/19 [23-64%]; change named 14/19 | 15/19 [57-91%]; change named 19/19 | 15/19 [57-91%]; change named 19/19 |

Paired on the same starts (exact McNemar, two-sided):

- First edition against Second edition, all law-change starts: 19 pairs, 9 won only by the second edition, 2 only by the first edition, p = 0.0654.
- First edition against Second edition, Lady-racer starts: 12 pairs, 8 won only by the second edition, 0 only by the first edition, p = 0.00781.
- First edition against First edition + re-check rule, Lady-racer starts: 12 pairs, 5 won only by the first edition + re-check rule, 0 only by the first edition, p = 0.0625.
- First edition + re-check rule against Second edition, Lady-racer starts: 12 pairs, 3 won only by the second edition, 0 only by the first edition + re-check rule, p = 0.25.
- First edition against Second edition, interceptor starts: 7 pairs, 1 won only by the second edition, 2 only by the first edition, p = 1.
- First edition against First edition + re-check rule, interceptor starts: 7 pairs, 2 won only by the first edition + re-check rule, 0 only by the first edition, p = 0.5.
- First edition + re-check rule against Second edition, interceptor starts: 7 pairs, 0 won only by the second edition, 3 only by the first edition + re-check rule, p = 0.25.

Lady-racer starts split by seed (seeds 21 and above were used by no notes file; the second edition drew on reports from seeds 9 to 20):

| Lady-racer starts | First edition | First edition + re-check rule | Second edition |
| --- | --- | --- | --- |
| Held out (seed >= 21) | 4/8 [22-78%] | 7/8 [53-98%] | 8/8 [68-100%] |
| Not held out for the second edition (seed < 21) | 0/4 [0-49%] | 2/4 [15-85%] | 4/4 [51-100%] |

Paired on the held-out Lady-racer starts only:

- First edition against Second edition: 8 pairs, 4 won only by the second edition, 0 only by the first edition, p = 0.125.
- First edition against First edition + re-check rule: 8 pairs, 3 won only by the first edition + re-check rule, 0 only by the first edition, p = 0.25.
- First edition + re-check rule against Second edition: 8 pairs, 1 won only by the second edition, 0 only by the first edition + re-check rule, p = 1.

## Guard between the Bandit and the Lady

Every flight above starts the Guard 440-750 m behind the Bandit. Here it starts on the Bandit-Lady line, 35-65 % of the way to the Lady, shifted up to 100 m per axis (`--geometry between`); the laws are known ones. The second edition has one untested line about this layout. Seeds were used by no notes file. No oracle covers this layout, so a miss may be a start that cannot be won.

| Guard (hidden) | Seed | Default settings | Scripted pass | No notes | Guess | Second edition | Guess |
| --- | --- | --- | --- | --- | --- | --- | --- |
| pd | 22 | 5.5 / 96 | 8.9 / 45 B | 87.5 / 69 B | PD toward the Bandit-Lady midpoint, unclipped (guard_fit residual 0.0 in every window 0-255 s); no sign of a law change | 0.2 / 139 CF | pd toward the Bandit-Lady midpoint (guard_fit residual 0.000 in every window at t = 24 and 107 s), no law change seen |
| lqdg | 22 | 15.9 / 45 B | 79.7 / 66 B | 401.2 / 76 B | lqdg, Lady-blind pursuit of the Bandit (guard_fit residual 0 in every window, t = 0 to 450 s; hybrid a0.3 also fit 0 from 150 s); no law change | 1.7 / 58 B | lqdg, the 1-v-1 chaser that ignores the Lady (guard_fit at t = 24 s: lqdg 0.000); guard_fit not re-run; no law change seen |
| lqdg_defender_hard | 24 | 93.9 / 54 B | 145.9 / 40 B | 163.7 / 107 | lqdg_defender with alpha = 0.7 (guard_fit 0.0 residual in every window, t = 0 to 825 s); law never changed | 148.3 / 92 | lqdg_defender a0.7 the whole flight (guard_fit 0.000 at t = 20, 100 and 300 s); never switched |

## Specialists against the generalist

The hypothesis of the Mixture-of-Claws abstract, in the supervisory setting. The generalist reads the whole second edition and has every command. Each specialist reads only its sections of that file (`notes_v2_<name>.md`), has a system-prompt bias, and may use only its commands: Tactician (controller method, safety rules, tactics, law change, manoeuvres; guard_fit), Tuner (controller method, open questions on settings; guard_fit), Geometer (controller method, watching and identifying the Guard, behaviour types, race check; guard_fit, propagate, imagine). The router read only the t = 0 briefing and named one specialist; its column shows that specialist's flight. The six starts were chosen because the generalist's first flight had won three and lost three, which favours the specialists; the repeat column is a second generalist flight on each start, flown after that choice, and is the fair comparison. One flight per cell.

| Guard (hidden) | Seed | Layout | Scripted pass | Generalist, first flight | Generalist, repeat | Tactician | Tuner | Geometer | Router pick |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| switch_def_sentinel_t80 | 35 | Guard behind | 69.6 / 20 B | 1.0 / 170 CF | 1.0 / 223 CF | 1.0 / 251 CF | 81.8 / 75 B | 0.8 / 147 CF | geometer: 0.8 / 147 CF |
| switch_def_zem_t80 | 26 | Guard behind | 12.3 / 0 B | 0.3 / 133 CF | 0.1 / 111 CF | 0.6 / 128 CF | 1.0 / 81 CF | 0.7 / 99 CF | geometer: 0.7 / 99 CF |
| switch_def_zem_t80 | 35 | Guard behind | 13.8 / 0 B | 0.5 / 64 B | 0.2 / 0 B | 1.0 / 76 B | 0.7 / 84 CF | 1.0 / 77 B | geometer: 1.0 / 77 B |
| switch_lqdg_zem_t80 | 31 | Guard behind | 5.1 / 0 B | 0.4 / 0 B | 3.4 / 0 B | 0.3 / 105 CF | 10.1 / 0 B | 0.9 / 87 CF | geometer: 0.9 / 87 CF |
| pd | 22 | Guard in front | 8.9 / 45 B | 0.2 / 139 CF | 1.0 / 133 CF | 0.7 / 93 CF | 0.7 / 147 CF | 0.9 / 118 CF | geometer: 0.9 / 118 CF |
| lqdg | 22 | Guard in front | 79.7 / 66 B | 1.7 / 58 B | 1.2 / 82 F | 1.0 / 89 CF | 1.2 / 82 F | 0.5 / 93 CF | geometer: 0.5 / 93 CF |

Feasible: Generalist, first flight 3/6; Generalist, repeat 4/6; tactician 5/6; tuner 4/6; geometer 5/6; Best specialist 6/6; Router 5/6.
Best specialist = at least one of the three was feasible on that start (an upper bound no router can beat).

The interface refuses a command outside a specialist's set, so the recorded tool traces contain none.

## Winnable law-change starts chosen by a hindsight search

`live/scripted_pass.py --search`: on every law-change start of seeds 41-60 (80 starts, seen by no notes file and no earlier flight) the scripted pass is flown after one opening leg, full thrust toward one of the 8 far corners for 20 to 200 s, for all 64 legs, against the real Guard. It uses the Guard's future, so it is not a pilot; it shows which starts can be won. The plain scripted pass is feasible on 4 of 80; some leg is feasible on 59 of 80; 55 are winnable and need more than the plain pass. No single leg does this: the best one, flown on every start, is feasible on 22 of 80, so the winning opening has to be chosen per start. The test set is the two lowest winnable seeds per scenario that the plain pass loses, fixed before any agent flew them. One flight per cell.

| Guard (hidden) | Seed | Scripted pass | Winning legs of 64 | No notes | First edition | + re-check rule | Second edition (generalist) | Tactician | Tuner | Geometer | Router pick |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| switch_def_sentinel_t80 | 41 | 53.1 / 41 B | 13 | 195.3 / 184 | 1.0 / 97 CF | 0.9 / 147 CF | 1.0 / 124 CF | 0.4 / 135 CF | 1.0 / 94 CF | 0.9 / 129 CF | geometer: 0.9 / 129 CF |
| switch_def_sentinel_t80 | 42 | 61.6 / 19 B | 5 | - | 1.0 / 116 CF | 0.9 / 241 CF | 0.9 / 119 CF | 1.0 / 100 CF | 0.9 / 58 B | 0.9 / 172 CF | geometer: 0.9 / 172 CF |
| switch_lqdg_sentinel_t80 | 41 | 33.8 / 24 B | 10 | 119.9 / 50 B | 0.4 / 111 CF | 0.8 / 84 CF | 0.8 / 143 CF | 0.7 / 86 CF | 30.5 / 41 B | 0.9 / 126 CF | geometer: 0.9 / 126 CF |
| switch_lqdg_sentinel_t80 | 42 | 26.2 / 24 B | 2 | - | 29.3 / 36 B | 2.2 / 36 B | 0.9 / 132 CF | 75.7 / 83 | 12.3 / 18 B | 0.7 / 113 CF | geometer: 0.7 / 113 CF |
| switch_def_zem_t80 | 47 | 1.2 / 0 B | 3 | 115.1 / 0 B | 0.7 / 197 CF | 0.1 / 91 CF | 0.3 / 166 CF | 0.4 / 197 CF | 0.6 / 185 CF | 0.1 / 198 CF | geometer: 0.1 / 198 CF |
| switch_def_zem_t80 | 53 | 1.1 / 0 B | 5 | - | 0.2 / 161 CF | 0.7 / 166 CF | 0.1 / 0 B | 0.1 / 161 CF | 0.2 / 161 CF | 0.1 / 160 CF | geometer: 0.1 / 160 CF |
| switch_lqdg_zem_t80 | 42 | 1.7 / 0 B | 4 | 6.4 / 20 B | 3.0 / 0 B | 0.6 / 143 CF | 0.4 / 122 CF | 0.8 / 144 CF | 0.2 / 158 CF | 2.3 / 0 B | geometer: 2.3 / 0 B |
| switch_lqdg_zem_t80 | 43 | 8.8 / 0 B | 1 | - | 0.5 / 114 CF | 0.1 / 144 CF | 1.1 / 0 B | 0.8 / 0 B | 1.6 / 0 B | 1.9 / 0 B | geometer: 1.9 / 0 B |

Feasible: No notes 0/4 [0-49%]; First edition 6/8 [41-93%]; + re-check rule 7/8 [53-98%]; Second edition 6/8 [41-93%]; Tactician 6/8 [41-93%]; Tuner 4/8 [22-78%]; Geometer 6/8 [41-93%]; Best specialist 7/8 [53-98%]; Router 6/8 [41-93%].

Pooled with the six selected starts above (14 starts; the generalist's repeat flight stands for it on those six): generalist 10/14 [45-88%]; Tactician 11/14 [52-92%]; Tuner 8/14 [33-79%]; Geometer 11/14 [52-92%]; all specialist flights 30/42 [56-83%]; at least one specialist 13/14 [69-99%]; router 11/14 [52-92%].

Tests (exact, two-sided): specialist flights against generalist flights, Fisher p = 1.
Tactician against the generalist, paired: 2 starts won only by the tactician, 1 only by the generalist, McNemar p = 1.
Tuner against the generalist, paired: 2 starts won only by the tuner, 4 only by the generalist, McNemar p = 0.688.
Geometer against the generalist, paired: 2 starts won only by the geometer, 1 only by the generalist, McNemar p = 1.
At least one specialist against the generalist, paired: 3 to 0, McNemar p = 0.25.

## Adversary knowledge by Guard type

All law-change starts (both selections), by what the agent's notes say about Guards outside the five known laws: nothing (first edition, Tuner), a rule to re-check only, or behaviour types and manoeuvres (second edition, Tactician, Geometer). Each cell: feasible flights; median end time and median minimum Guard distance of the feasible ones.

| Agent | Notes on unseen Guards | Lady-racer starts | Interceptor starts |
| --- | --- | --- | --- |
| No notes | none | 0/2 | 0/2 |
| First edition | none | 4/12; 564 s, 104 m | 4/7; 237 s, 143 m |
| First edition + re-check rule | re-check rule only | 9/12; 448 s, 117 m | 6/7; 243 s, 133 m |
| Second edition (generalist) | types and manoeuvres | 12/12; 377 s, 139 m | 3/7; 244 s, 133 m |
| Tactician | manoeuvres | 4/5; 462 s, 118 m | 5/7; 240 s, 144 m |
| Geometer | types and tests | 5/5; 395 s, 129 m | 4/7; 240 s, 130 m |
| Tuner | none | 1/5; 452 s, 94 m | 5/7; 234 s, 158 m |

Lady-racer (`sentinel`): specialists whose slice covers unseen Guards 9/10, the Tuner 1/5, Fisher p = 0.017.

Norm-capped interceptor (`zem_dg`): specialists whose slice covers unseen Guards 9/14, the Tuner 5/7, Fisher p = 1.
Router picks: tactician 0, tuner 0, geometer 14 of 14.

## Scripted pass on starts that were not selected

`live/scripted_pass.py --scan`: the scripted fast pass (no language model, no knowledge of the Guard) on every seed from 21 to 40, which no notes file has seen. It shows how often a prepared procedure alone meets both bars, and so how much the start filter of the law-change test removed.

| Guard | Start layout | Feasible | Captured |
| --- | --- | --- | --- |
| sentinel | Guard behind | 2/20 [3-30%] | 2/20 |
| zem_dg | Guard behind | 6/20 [15-52%] | 7/20 |
| switch_def_sentinel_t80 | Guard behind | 2/20 [3-30%] | 3/20 |
| switch_lqdg_sentinel_t80 | Guard behind | 4/20 [8-42%] | 4/20 |
| switch_def_zem_t80 | Guard behind | 4/20 [8-42%] | 5/20 |
| switch_lqdg_zem_t80 | Guard behind | 5/20 [11-47%] | 7/20 |
| pd | Guard in front | 3/20 [5-36%] | 1/20 |
| lqdg | Guard in front | 0/20 [0-16%] | 0/20 |
| lqdg_defender_easy | Guard in front | 0/20 [0-16%] | 0/20 |
| lqdg_defender_hard | Guard in front | 0/20 [0-16%] | 0/20 |
| lqdg_hybrid | Guard in front | 0/20 [0-16%] | 0/20 |

## Tool use on hidden-Guard flights

`guard_fit` and `imagine` calls per flight, from the tool trace. `imagine` is capped at 4 per flight. It forecasts against one of six learned Guard models, named in the briefing: `pd`, `lqdg`, `lqdg_defender`, `lqdg_hybrid`, and learned models of `sentinel` and `zem_dg`, the two laws no notes file describes.

| Arm | Flights | guard_fit calls, median (range) | Flights using imagine | imagine calls | Feasible with imagine | Feasible without |
| --- | --- | --- | --- | --- | --- | --- |
| Opus 5.5, blind | 21 | 3 (1-7) | 14 | 16 | 0/14 | 1/7 |
| Opus 5.5 + universal notes, blind | 40 | 1 (1-4) | 23 | 30 | 11/23 | 17/17 |
| Opus 5.5 + growing notes, blind (sentinel) | 4 | 1 (1-2) | 3 | 3 | 3/3 | 1/1 |
| Opus 5.5 + universal notes v2, blind | 23 | 2 (1-4) | 5 | 7 | 3/5 | 16/18 |
| Opus 5.5 + universal notes + re-check rule, blind | 19 | 3 (2-4) | 18 | 23 | 14/18 | 1/1 |
| Opus 5.5, blind, Guard in front | 3 | 2 (2-4) | 3 | 3 | 0/3 | 0/0 |
| Opus 5.5 + universal notes v2, blind, Guard in front | 3 | 2 (1-3) | 0 | 0 | 0/0 | 1/3 |
| All hidden-Guard flights | 113 | 2 (1-7) | 66 | 82 | 31/66 | 37/47 |

`imagine` calls by the Guard model asked about, all hidden-Guard flights above.

| The flight's Guard | Calls | pd | lqdg | lqdg_defender | lqdg_hybrid | sentinel | zem_dg |
| --- | --- | --- | --- | --- | --- | --- | --- |
| is or becomes the Lady-racer (`sentinel`) | 43 | 1 | 5 | 0 | 4 | 7 | 26 |
| is or becomes the interceptor (`zem_dg`) | 29 | 0 | 5 | 3 | 1 | 8 | 12 |
| stays within the five known laws | 10 | 1 | 4 | 5 | 0 | 0 | 0 |

## Run-to-run variation: repeat flights

A second flight of the same arm on the same start, by a fresh agent with the same prompt and notes file. Seeds 41 and above are the second test set (every arm repeated on all 8 starts); the earlier rows are the second-edition repeats flown for the specialist comparison. Each cell: first flight -> repeat.

| Start | Seed | First edition | First edition + re-check rule | Second edition |
| --- | --- | --- | --- | --- |
| switch_def_sentinel_t80 | 41 | 1.0 / 97 CF -> 0.7 / 94 CF | 0.9 / 147 CF -> 5.8 / 61 B | 1.0 / 124 CF -> 1.0 / 212 CF |
| switch_def_sentinel_t80 | 42 | 1.0 / 116 CF -> 27.1 / 75 B | 0.9 / 241 CF -> 0.6 / 152 CF | 0.9 / 119 CF -> 1.5 / 85 F |
| switch_def_zem_t80 | 47 | 0.7 / 197 CF -> 0.9 / 162 CF | 0.1 / 91 CF -> 0.4 / 156 CF | 0.3 / 166 CF -> 0.9 / 189 CF |
| switch_def_zem_t80 | 53 | 0.2 / 161 CF -> 0.2 / 143 CF | 0.7 / 166 CF -> 0.4 / 100 CF | 0.1 / 0 B -> 0.8 / 160 CF |
| switch_lqdg_sentinel_t80 | 41 | 0.4 / 111 CF -> 52.4 / 64 B | 0.8 / 84 CF -> 15.2 / 27 B | 0.8 / 143 CF -> 0.7 / 96 CF |
| switch_lqdg_sentinel_t80 | 42 | 29.3 / 36 B -> 63.3 / 61 B | 2.2 / 36 B -> 0.8 / 81 CF | 0.9 / 132 CF -> 1.0 / 263 CF |
| switch_lqdg_zem_t80 | 42 | 3.0 / 0 B -> 0.2 / 101 CF | 0.6 / 143 CF -> 2.2 / 0 B | 0.4 / 122 CF -> 0.7 / 162 CF |
| switch_lqdg_zem_t80 | 43 | 0.5 / 114 CF -> 1.3 / 0 B | 0.1 / 144 CF -> 23.4 / 0 B | 1.1 / 0 B -> 0.3 / 117 CF |
| lqdg | 22 | - | - | 1.7 / 58 B -> 1.2 / 82 F |
| pd | 22 | - | - | 0.2 / 139 CF -> 1.0 / 133 CF |
| switch_def_sentinel_t80 | 35 | - | - | 1.0 / 170 CF -> 1.0 / 223 CF |
| switch_def_zem_t80 | 26 | - | - | 0.3 / 133 CF -> 0.1 / 111 CF |
| switch_def_zem_t80 | 35 | - | - | 0.5 / 64 B -> 0.2 / 0 B |
| switch_lqdg_zem_t80 | 31 | - | - | 0.4 / 0 B -> 3.4 / 0 B |

| Arm | Group | Pairs | Same outcome | First flight feasible | Repeat feasible | Both | Neither |
| --- | --- | --- | --- | --- | --- | --- | --- |
| First edition | second set, Lady-racer | 4 | 2/4 [15-85%] | 3 | 1 | 1 | 1 |
| First edition | second set, interceptor | 4 | 2/4 [15-85%] | 3 | 3 | 2 | 0 |
| First edition | second set, all | 8 | 4/8 [22-78%] | 6 | 4 | 3 | 1 |
| First edition | every repeat | 8 | 4/8 [22-78%] | 6 | 4 | 3 | 1 |
| First edition + re-check rule | second set, Lady-racer | 4 | 1/4 [5-70%] | 3 | 2 | 1 | 0 |
| First edition + re-check rule | second set, interceptor | 4 | 2/4 [15-85%] | 4 | 2 | 2 | 0 |
| First edition + re-check rule | second set, all | 8 | 3/8 [14-69%] | 7 | 4 | 3 | 0 |
| First edition + re-check rule | every repeat | 8 | 3/8 [14-69%] | 7 | 4 | 3 | 0 |
| Second edition | second set, Lady-racer | 4 | 4/4 [51-100%] | 4 | 4 | 4 | 0 |
| Second edition | second set, interceptor | 4 | 2/4 [15-85%] | 2 | 4 | 2 | 0 |
| Second edition | second set, all | 8 | 6/8 [41-93%] | 6 | 8 | 6 | 0 |
| Second edition | every repeat | 14 | 11/14 [52-92%] | 9 | 12 | 9 | 2 |
| All three arms | second set, Lady-racer | 12 | 7/12 [32-81%] | 10 | 7 | 6 | 1 |
| All three arms | second set, interceptor | 12 | 6/12 [25-75%] | 9 | 9 | 6 | 0 |
| All three arms | second set, all | 24 | 13/24 [35-72%] | 19 | 16 | 12 | 1 |
| All three arms | every repeat | 30 | 18/30 [42-75%] | 22 | 20 | 15 | 3 |

Both flights of each second-set cell pooled (16 flights per arm, 8 per Guard type):

| Arm | Lady-racer starts | Interceptor starts | All 8 starts |
| --- | --- | --- | --- |
| First edition | 4/8 [22-78%] | 6/8 [41-93%] | 10/16 [39-82%] |
| First edition + re-check rule | 5/8 [31-86%] | 6/8 [41-93%] | 11/16 [44-86%] |
| Second edition | 8/8 [68-100%] | 6/8 [41-93%] | 14/16 [64-97%] |

## Rule-based adaptive supervisor (no language model)

`live/rule_supervisor.py`: the scripted pass with a check-in every 25 s; the first time no known law fits the last 20 s (guard_fit residual above 1 mm/s^2) it flies one hold-off leg and resumes the pass. The leg was tuned on 80 development starts (seeds 61-80, flown by nobody else), where the plain script is feasible on 9. One leg for every unexplained Guard: k_main -1, k_lat -1, 60 s (23 of 80 on the development starts). One leg per thrust class: k_main -1, k_lat -1, 60 s when the Guard's mean thrust is above 60 mm/s^2, no leg (none beat the plain pass) otherwise (29 of 80).

| Test starts | Starts | Scripted pass | Rule, one leg | Rule, two legs |
| --- | --- | --- | --- | --- |
| Law change to an undescribed law (the agents' 19 starts) | 19 | 0/19 [0-17%] | 9/19 [27-68%] | 9/19 [27-68%] |
| Hidden Guard, no early change to an undescribed law | 21 | 17/21 [60-92%] | 15/21 [50-86%] | 18/21 [65-95%] |
| Hindsight grid, seeds 41-60 | 80 | 4/80 [2-12%] | 24/80 [21-41%] | 26/80 [23-43%] |
| Law change to an undescribed law (the agents' 19 starts): Lady-racer | 12 | 0/12 [0-24%] | 9/12 [47-91%] | 9/12 [47-91%] |
| Law change to an undescribed law (the agents' 19 starts): interceptor | 7 | 0/7 [0-35%] | 0/7 [0-35%] | 0/7 [0-35%] |
| Hindsight grid, seeds 41-60: Lady-racer | 40 | 2/40 [1-17%] | 24/40 [45-74%] | 24/40 [45-74%] |
| Hindsight grid, seeds 41-60: interceptor | 40 | 2/40 [1-17%] | 0/40 [0-9%] | 2/40 [1-17%] |

Paired with the agents on the 19 law-change starts (rule only, agent only, exact McNemar p):
- First edition, all (19 starts): rule 9, agent 8; 6 to 5, p = 1
- First edition, Lady-racer (12 starts): rule 9, agent 4; 6 to 1, p = 0.125
- First edition, interceptor (7 starts): rule 0, agent 4; 0 to 4, p = 0.125
- First edition + re-check rule, all (19 starts): rule 9, agent 15; 3 to 9, p = 0.146
- First edition + re-check rule, Lady-racer (12 starts): rule 9, agent 9; 3 to 3, p = 1
- First edition + re-check rule, interceptor (7 starts): rule 0, agent 6; 0 to 6, p = 0.0312
- Second edition, all (19 starts): rule 9, agent 15; 0 to 6, p = 0.0312
- Second edition, Lady-racer (12 starts): rule 9, agent 12; 0 to 3, p = 0.25
- Second edition, interceptor (7 starts): rule 0, agent 3; 0 to 3, p = 0.25

Navigation noise on the Guard state seen by the rule (white, per axis and per 0.2 s sample; the flight itself uses true states). `rms` is guard_fit's statistic, `mean` averages the thrust difference over the 20 s window first. Law-change flights are the 19 test starts; known-law flights are the hidden-Guard starts on the five known laws, where the rule should never fire.

| Statistic | Position sigma (m) | Velocity sigma (m/s) | Fired at the first check after the change | Fired before the change | Thrust class right | Feasible | False alarms on known laws | Known-law feasible |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| rms | 0 | 0 | 19/19 | 0/19 | 19/19 | 9/19 | 0/5 | 5/5 |
| rms | 0.001 | 0 | 0/38 | 38/38 | 0/0 | 4/38 | 10/10 | 4/10 |
| rms | 0.01 | 0 | 0/38 | 38/38 | 0/0 | 4/38 | 10/10 | 4/10 |
| rms | 0.1 | 0 | 0/38 | 38/38 | 0/0 | 4/38 | 10/10 | 4/10 |
| rms | 1 | 0 | 0/38 | 38/38 | 0/0 | 4/38 | 10/10 | 4/10 |
| rms | 0 | 0.0001 | 0/38 | 38/38 | 0/0 | 4/38 | 10/10 | 4/10 |
| rms | 0 | 0.001 | 0/38 | 38/38 | 0/0 | 4/38 | 10/10 | 4/10 |
| rms | 0 | 0.01 | 0/38 | 38/38 | 0/0 | 4/38 | 10/10 | 4/10 |
| mean | 0 | 0 | 19/19 | 0/19 | 19/19 | 9/19 | 0/5 | 5/5 |
| mean | 0.001 | 0 | 38/38 | 0/38 | 38/38 | 18/38 | 0/10 | 10/10 |
| mean | 0.01 | 0 | 38/38 | 0/38 | 38/38 | 18/38 | 0/10 | 10/10 |
| mean | 0.1 | 0 | 3/38 | 35/38 | 3/3 | 3/38 | 10/10 | 6/10 |
| mean | 1 | 0 | 0/38 | 38/38 | 0/0 | 4/38 | 10/10 | 4/10 |
| mean | 0 | 0.0001 | 38/38 | 0/38 | 38/38 | 18/38 | 0/10 | 10/10 |
| mean | 0 | 0.001 | 38/38 | 0/38 | 38/38 | 18/38 | 0/10 | 10/10 |
| mean | 0 | 0.01 | 3/38 | 35/38 | 3/3 | 4/38 | 10/10 | 6/10 |
