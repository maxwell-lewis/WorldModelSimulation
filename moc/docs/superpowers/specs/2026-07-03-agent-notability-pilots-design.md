# Agent Notability Pilots — Design

**Date:** 2026-07-03
**Status:** Approved in discussion; pending spec review
**Goal:** Turn the LBG meta-agent study into a writeup-worthy result by testing three candidate claims on the held-out transfer scenarios, after fixing a harness fairness problem and porting the agent from DeepSeek to Claude.

## Background / motivation

The completed study (`results/REPORT.md`) shows the agent beating BO on sims-to-feasible, but the headline win comes from the playbook replaying banked configs across reps — reviewers will read it as a cache, not reasoning. The transfer pilot (`results/transfer/agent_pilot.json`) shows the frozen-reasoning agent failing all held-out interposed scenarios (0/6 feasible, d_BL 60–100 m), while BO-warm seeded with banked train configs *does* transfer (`far`: 48–108 sims vs 102–258 cold). Diagnosis: the transfer experiment caps the agent at 50 sims on scenarios where even 300-sim BO struggles, and scores with a binary feasible-or-not metric — the agent never had a fair shot, and the reasoning playbook may also genuinely under-steer.

## Deliverables

Four workstreams, ordered:

### 0. LLM backend: DeepSeek → Claude via Agent SDK (prerequisite for all agent pilots)

Port the agent to the **Claude Agent SDK** (`claude-agent-sdk`, wraps Claude Code headless), running on the user's existing Claude Code subscription login — no per-token API billing. Direct `anthropic` SDK was rejected: API bills separately from the subscription and the user ruled out that cost.

- `agent/loop.py` — the hand-rolled chat-completions tool loop is replaced by the Agent SDK loop (`ClaudeSDKClient` / `query()`): the SDK drives tool use; our code supplies tools and counts iterations. Turn cap enforced via the SDK's max-turns option; the **sim cap stays enforced in our skill layer** (it is the headline metric and must not depend on SDK behavior).
- `agent/registry.py` — skills exposed as in-process MCP tools (`@tool` + `create_sdk_mcp_server`) instead of OpenAI function-calling schemas. Same `skill.py` `run()` functions underneath; `SKILL.md` frontmatter still the schema source.
- `agent/router.py` — single classification call through the same headless path, `--model haiku`.
- Specialist prompt bias and restricted skill subsets carry over (system prompt + per-server tool registration).
- Models: pilots on `haiku` first; escalate a condition to `sonnet` only if Haiku fails its quality gate. Model recorded in every run trace.
- Auth: inherited from the logged-in Claude Code CLI (subscription). No keys in repo code or env.
- Throughput constraint: subscription 5-hour usage windows — pilots (tens of runs) fit; a full 250-run-scale battery does not. Batteries must checkpoint per run and be resumable after a window resets.
- Offline test `tests/test_agent_offline.py` must be ported so the loop stays testable without network/subscription (scripted transport or injected fake client).
- **Comparability caveat:** results on Claude are not comparable to the 250-run DeepSeek study; every artifact records the backend + model.

### 1. Harness fix: matched-budget transfer metric (prerequisite for interpreting pilots)

- Primary transfer metric becomes **best d_BL at matched simulation budget** (agent and BO both evaluated at the same sim count, default 50), replacing binary sims-to-feasible@cap as headline.
- Sims-to-feasible stays as secondary metric with equal caps on both methods.
- Applies to `experiments/transfer_lib.py` / `analyze_transfer.py` reporting; no change to `oracle/evaluate.py` or anything under the reproducibility contract.

### 2. Pilot B — agent→BO hybrid (cheapest, run first)

One agent reasoning pass per held-out scenario emits: k seed configs, a shrunk BOUNDS box, and parameter-direction hints. BO then runs inside that prior.

- Conditions: BO-cold / BO-warm(banked configs) / BO-warm(agent-reasoned).
- Cost: one LLM call per scenario; the BO runs are offline.
- Gate: agent-reasoned warm start beats banked-config warm start on median sims-to-feasible (or best-d_BL@50) on ≥2/3 scenarios.

### 3. Pilot C — richer action space (highest upside)

Agent uses `plan_waypoints` → `Params.waypoints` (already plumbed through `lbg_core/simulate.py`) on the interposed scenarios — geometric routing the 10-param BOUNDS box cannot express.

- Fair BO counterpart: fixed 2-waypoint parameterization (+6 dims on the search box).
- Gate: waypoint agent solves `lqdg_interposed_near` (currently unsolved by any method at 50 sims) or materially cuts `far` sims-to-feasible.
- Claim if it works: tool-use reasoning exploits problem structure black-box optimizers can't parameterize.

### 4. Pilot A — repaired reasoning transfer (only if B/C leave room)

- Agent gets the frozen reasoning playbook **plus** nearest banked train config (by scenario-signature similarity) as its first-sim seed — removes the asymmetry where BO-warm gets configs but the agent gets prose only.
- Gate: beats agent-no-memory AND matches/beats BO-warm@50 on ≥2/3 held-out scenarios.

## Non-goals

- No change to `oracle/evaluate.py`, `lbg_core/simulate.py` behavior, `BOUNDS`, or anything else under the reproducibility contract (`tests/test_oracle_agent_roundtrip.py` stays green with |Δ|=0).
- No re-running the DeepSeek study; existing `results/` artifacts are frozen.
- No new guard policies or scenarios beyond the existing transfer set.

## Error handling / testing

- `tests/test_agent_offline.py` ported to the Anthropic loop shape (scripted LLM, no network) — gate for workstream 0.
- Roundtrip test run after any harness change — must stay |Δ|=0.
- Each pilot writes traces schema-compatible with `results/transfer/runs/` so `analyze_transfer.py` covers all conditions.
- Anthropic API errors: rely on SDK retries (429/5xx); a failed run records the error and is excluded, mirroring how the HTTP 402 incident was handled.

## Order of execution

0 (backend port) → 1 (harness metric) → 2 (Pilot B) and 3 (Pilot C) in parallel → 4 (Pilot A) only if needed.
