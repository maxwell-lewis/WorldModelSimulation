# Pilot notes used in the live Opus flights

Copies of the notes files the Opus supervisors read (the working copies sit
beside the flight records in `results/live_runs_claude_*`).
`LIVE_MODELS_REPORT.md` has the results.

- `per_scenario/`: one file per study scenario, the notes chain after five
  flights each (frozen). Read by pilots who were told their Guard.
- `playbooks/`: <=25-line rules-only summaries of the per-scenario files, one
  summariser agent each. Lost the `lqdg` scenario.
- `notes_universal.md`: first edition for blind pilots (Guard law not named),
  written by one curator agent from the five per-scenario files.
- `notes_universal_chain.md`: the first edition plus section G, the reports of
  blind pilots against Guards that fit no known law, appended flight by flight
  (G1-G4 from the first blind test, G5-G8 from the sentinel chain).
- `notes_universal_v1w.md`: the first edition plus one section (W, re-run
  `guard_fit` in flight) and nothing about Guards outside the five laws. The
  ablation that separates the re-check rule from the second edition's content.
- `notes_universal_v2.md`: second edition, the chain file curated by one agent
  back into one 300-line file, with a rule to re-run `guard_fit` in flight.

No file names a Guard outside the five laws `guard_fit` knows; pilots describe
the unseen Guards by behaviour.
