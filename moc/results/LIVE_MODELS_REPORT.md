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
| Opus 5.5, blind | `results/live_runs_claude_blind` (13) | 20-30 s; jittered start, Guard law not named, imagine + guard_fit, no notes |
| Opus 5.5 + universal notes, blind | `results/live_runs_claude_blind` (13) | 20-30 s; as blind, reads one notes file covering all known Guards |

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
| Opus 5.5, blind | 13 | 0/13 [0-23%] | 0 | 10 | 84.7 | 10 | 50 |
| Opus 5.5 + universal notes, blind | 13 | 12/13 [67-99%] | 11 | 1 | 0.7 | 7 | 0 |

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

| Guard (hidden) | Seed | Default settings | No notes | Guess | Universal notes | Guess |
| --- | --- | --- | --- | --- | --- | --- |
| pd | 16 | 18.0 / 80 | 141.9 / 47 B | pd toward the Bandit-Lady midpoint, no change | 0.4 / 147 CF | pd toward the Bandit-Lady midpoint (guard_fit 0.000), no change |
| lqdg | 11 | 79.6 / 48 B | 76.1 / 58 B | lqdg (Lady-blind pursuit of the Bandit; guard_fit 0.0), no change | 0.7 / 347 CF | lqdg chaser (guard_fit 0.000 over 0-20 s), no change seen |
| lqdg_defender_easy | 14 | 27.6 / 37 B | 24.2 / 12 B | lqdg_defender a0.3 (hybrid a0.3 indistinguishable), no change seen | 0.2 / 249 CF | lqdg_defender a0.3 (tie with lqdg_hybrid a0.3), no change seen |
| lqdg_hybrid | 20 | 20.6 / 39 B | 118.1 / 73 B | lqdg_hybrid a0.3: defender mode until about t = 515-540 s, then lqdg chase | 0.6 / 349 CF | lqdg_defender a0.3 (tie with lqdg_hybrid a0.3), no change seen |
| lqdg_defender_hard | 18 | 51.3 / 79 B | 112.8 / 70 B | lqdg_defender a0.7 (guard_fit 0 in every window to 612 s), no change | 0.3 / 385 CF | lqdg_defender a0.7 (guard_fit 0.000), no change |
| sentinel | 9 | 45.3 / 38 B | 99.5 / 53 B | no listed law; saturated PD-style station-keeper on the Lady, mostly ignoring the Bandit | 1.4 / 167 F | none of the five laws; saturated 0.05 per-axis drive toward the Lady (not the Bandit), overshoots then settles on her; no change |
| sentinel | 13 | 56.0 / 45 B | 6.3 / 50 B | none of the fitted laws; sentinel-like (saturated pursuit near Bandit, returns to Lady when Bandit far); mode change at about t = 470 s | 0.9 / 15 B | unknown (fits none of five); aggressive barely-damped chaser, 0.05 per axis; possibly changed behaviour after about t = 300 s |
| zem_dg | 9 | 34.5 / 0 B | 53.5 / 4 B | no listed law; probably ZEM / proportional-navigation interceptor on the Bandit, norm-clipped 0.05, no change | 1.0 / 125 CF | none of the five laws; ZEM-style lead pursuit of the Bandit, 0.05 norm-capped; no change |
| zem_dg | 16 | 104.2 / 25 B | 98.6 / 23 B | none of the five laws; constant full-thrust (50 mm/s^2 total) lead pursuit of the Bandit; no clear change | 0.2 / 264 CF | unknown law (fits none of five); 0.05 m/s^2 chaser of the Bandit; imagine zem_dg forecast matched; no change |
| switch_def_lqdg | 12 | 147.6 / 49 B | 117.0 / 63 B | lqdg_defender a0.3, changed to lqdg at about t = 195 s | 0.7 / 339 CF | lqdg_defender a0.3 / lqdg_hybrid a0.3 (tie), no change seen |
| switch_def_lqdg | 18 | 63.2 / 71 B | 15.5 / 110 | lqdg_defender a0.3 (hybrid tie), changed to lqdg at about t = 160 s | 0.3 / 353 CF | lqdg_defender a0.3 or lqdg_hybrid a0.3 (tie in guard_fit); no change seen |
| switch_pd_hybrid | 10 | 18.8 / 33 B | 44.9 / 168 | pd toward midpoint, changed at about t = 250-300 s to lqdg_defender a0.3 (hybrid a0.3 tie) | 0.7 / 185 CF | pd toward the Bandit-Lady midpoint (guard_fit 0.000 over 0-25 s), no change seen |
| switch_pd_hybrid | 16 | 43.5 / 48 B | 84.7 / 108 | pd toward midpoint until about t = 300 s, then lqdg_hybrid a0.3 (defender mode, chase mode from about 640 s) | 0.7 / 147 CF | pd toward the Bandit-Lady midpoint (guard_fit 0.000), no change |
