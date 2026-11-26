# Universal notes and blind-guard live flights: implementation plan

Spec: `docs/superpowers/specs/2026-11-26-universal-notes-blind-guard-design.md`.
Executed inline in the authoring session (tasks are small and coupled). No
commits without the user's request.

## Global constraints

- Do not change `lbg_policies::known_policies()` (world-model guard bank) or
  `moc_policies()` (iterated by `every_moc_guard_builds` and exported to Python).
  Deviation from the spec: the new MoC guards are listed in a local constant in
  `guards.rs` instead of `moc_policies()`.
- Do not add scenarios to `oracle.evaluate.SCENARIOS` (the oracle, BO and the
  config-only study iterate it). Live-only scenarios live in `live/session.py`.
- Never regenerate `tests/fixtures/moc_session_golden.json`.
- Ollama stays off. Imagine cap 4 per CLI flight.

## Task 1: MoC guards (Rust)

File: `crates/lbg-moc/src/guards.rs`.

- `moc_guard_params`: arms `"sentinel"` and `"zem_dg"` pass kwargs through
  unchanged (serde rejects unknown fields only if the params struct denies
  them; no renaming).
- `build_guard`: if `p.guard_policy == "switching"`, build `SwitchingGuard`;
  otherwise as now.
- `SwitchingGuard { first, second: Box<dyn GuardPolicy>, trigger: Trigger,
  fired: AtomicBool }`, `enum Trigger { Time(f64), Range(f64) }`.
  - kwargs: `first`, `second` = `{"policy": str, "kwargs": {...}}`; exactly one
    of `switch_t_s`, `switch_range_m`; any other key is an error; a child policy
    of `"switching"` is an error.
  - `compute_acceleration`: fire when `t >= switch_t_s` or
    `|r_B − r_L| <= switch_range_m`; latched; delegate.
  - `predict_horizon`: delegate to the law active now (no state change).
  - `describe`: `{policy, first, second, trigger, fired}`.
- Tests (unit tests in `guards.rs`): sentinel/zem_dg build and give finite
  output; switching equals `first` before and `second` after for both
  triggers; latch holds; four invalid configs error.
- Run: `cargo test -p lbg-moc` (all pass, parity included).

## Task 2: binding for guard fitting

File: `crates/lbg-py/src/lib.rs`.

- `moc_guard_accels(params_json, x_b_seq, x_l_seq, x_g_seq) -> Vec<[f64; 3]>`:
  builds one guard and calls `compute_acceleration` on each state triple in
  order with `t = k·dt`, so stateful laws keep their hysteresis.
- Rebuild into `moc/.venv-live` with maturin; `cargo test -p lbg-py` if tests
  exist.

## Task 3: live-only scenarios

File: `moc/live/session.py`.

- `LIVE_SCENARIOS` = `sentinel`, `zem_dg`, `switch_def_lqdg`, `switch_pd_hybrid`
  (spec table), each with `FIXED_ICS` from `pd` and `d_min = 80`.
- `ALL_SCENARIOS = {**SCENARIOS, **LIVE_SCENARIOS}`; `LiveSession` looks up
  there.
- Test: `tests/test_live_blind.py` builds each new scenario, flies it to the
  end, checks finite minima; for the switching scenarios checks the Guard
  trajectory equals the first law's flight up to the switch and differs after.

## Task 4: CLI tools

Files: `moc/live/fly_cli.py`, `moc/live/live_lib.py`, `moc/live/guard_fit.py`.

- `live_lib.build_blind_prompt(start_view)`: objective text without scenario or
  Guard lines, plus "The Guard's policy is not given and may change during the
  flight."
- `fly_cli prompt --blind`; state `"blind": true`; record `"blind"`.
- `fly_cli imagine --guard-model M [--horizon-s N]`: cap 4; result stored in
  the action (`["imagine", {"guard_model", "horizon_s", "result"}]`); replay
  returns the stored result and bumps `flight.imagine_calls`; failures are
  stored as `noop_error`.
- `guard_fit.fit(session, window_s, windows)`: observed `u_G` by least squares
  on `x_{k+1} − A_d x_k = B_d u`; candidates `pd`, `lqdg`,
  `lqdg_defender(alpha 0.3)`, `lqdg_defender(alpha 0.7)`, `lqdg_hybrid(alpha
  0.3)` through `lbg.moc_guard_accels` over the whole trajectory; RMS residual
  per window; best law per window; mean `|u_G|`.
- `fly_cli guard_fit [--window-s 60] [--windows 4]`: one turn; on replay only
  the turn bookkeeping runs.
- `fly_cli record --guard-guess TEXT`; record also stores `guard_truth`
  (scenario guard policy and kwargs) and `imagine_calls`, `imagine_log`.
- `CLI_NOTE` gains the two commands (shown only when `--blind`, so earlier
  arms' briefings stay as flown).
- Tests in `tests/test_live_blind.py`: blind prompt has no scenario or policy
  name; `guard_fit` names the true law as best fit on `pd`, `lqdg`,
  `lqdg_defender_hard`; on `switch_pd_hybrid` the best fit is `pd` in a window
  before 300 s; replay with a stored imagine action does not call the world
  model.

## Task 5: universal notes

One curator agent (Opus 5.5) reads `results/live_runs_claude_ic/notes_frozen/*.md`
and the two lqdg playbook flight reports, runs `guard_fit` on short default
flights to record each known law's signature, and writes
`results/live_runs_claude_ic/notes_universal.md` with the spec's sections (a)–(f).

## Task 6: test flights and report

- Pick seeds per scenario with an infeasible default flight (known five: one
  seed not in {1..8}; new four: two seeds each).
- 26 flights, waves of 10, arms `live_claude_blind` / `live_claude_blind_notes`,
  records in `results/live_runs_claude_blind/`.
- `compare_models.py`: "Blind Guard" table with default, both arms, guess vs
  truth. Regenerate `LIVE_MODELS_REPORT.md`.
