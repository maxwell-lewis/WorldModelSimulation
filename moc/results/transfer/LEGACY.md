# Legacy transfer artifacts

`train_best_configs.json`, `reasoning_playbook_frozen.json` and
`novelty_screen.json` are copied unchanged from the original MetaAgentTest
study. They were produced on the **Python** simulator with a **frozen** Lady
(`lady_static=True`), OSQP at 1e-3 and the Claude/DeepSeek agents.

They are here because the harness tests (`tests/test_v*_harness.py`,
`test_auto_seed.py`, `test_refine_skill.py`, ...) use them as fixtures for
harness logic. Their scores do **not** describe the current simulator
(Rust, passive Lady, exact QP). Regenerate them with
`experiments/build_playbook.py` before citing any number from them.
