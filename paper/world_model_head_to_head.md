# Manuscript section draft — Head-to-head: configuration-layer adaptation vs. a learned opponent model

> Drop-in section for the full Mixture-of-Claws manuscript (extends the
> submitted abstract; does not alter its claims). All numbers below are from
> the Rust/Python testbed in this repository; scripts to reproduce each row
> are listed at the end.

## X. A second placement of adaptive intelligence: the world model

The submitted abstract frames the decisive design question as *where*
adaptive intelligence is placed relative to the dynamics model, optimizer,
safety layer, and maneuver interface, and places the Mixture-of-Claws agent
at the controller-configuration layer. Here we evaluate a complementary
placement suggested by the same analysis: put the learning in the **opponent
model** and leave both the dynamics and the optimizer classical.

The key structural observation is that in the LBG environment the transition
function has exactly one unknown. The HCW matrices (A_d, B_d) are known in
closed form, the Lady is ballistic between (unpredictable) evasive impulses,
and the Bandit's own control is the plan variable. Everything the Bandit
cannot compute is concentrated in the Guard's policy. We therefore train a
small MLP û_G(x; guard-class) on logged episodes — the *physics-informed
world model* — and give the Bandit's sampling-based MPC (CEM over a
100-step lifted horizon, receding at 4 s) rollouts through exact dynamics
plus the learned Guard. A deterministic 18-dimensional Δ-state model (v0)
serves as the unstructured ablation.

## X.1 Task-level equivalence with the oracle planner

Against all four abstract Guard classes the world-model planner is
statistically indistinguishable from the same MPC planning through the true
simulator (the oracle upper bound). Docking here is strict: the Bandit must
hold a continuous 5 s dwell inside a 1 m sphere of the moving Lady; Guard
contact within 1 m at any time is an intercept.

| scenario (5 episodes) | oracle (true sim) | world model (v2) |
|---|---|---|
| LQDG-hybrid, midpoint start, dwell dock, 1200 s | 5/5 · 360 s | 5/5 · 363 s |
| + evasive Lady (Poisson impulses, ≤0.3 m/s) | 5/5 · 309 s | 5/5 · 301 s |
| reference guards (pd / lqdg / defender), same rules | 5/5 each | 5/5 each, times within 1 s |
| 80 m ECBF keep-out, 25 m capture | 5/5 · 255 s (filter as backstop, ~6% of steps) | — |

The unstructured v0 ablation fails exactly where theory predicts: its
open-loop position error at k=100 (≈1.5 m held-out) straddles the 1 m dock
radius, and its capture rate collapses to 1–2/5. Concentrating the learning
on the single true unknown (v2) removes that failure mode by construction.

## X.2 Zero-shot transfer across scenario families

The preparation/inference tension of the abstract has a sharp corollary
here: which scenario changes force re-preparation? For the world model the
answer is *only a new Guard class*. Capture radius, dwell requirement,
episode clock, initial geometry, the ECBF radius, and the evasive Lady never
enter the model; every row in the table above uses one checkpoint with zero
per-scenario adaptation. The configuration-layer arm, by contrast, spends
full closed-loop episodes per scenario to adapt its interpretable
parameters — the same budget the Mixture-of-Claws Tuner spends through its
sweep and A/B skills (`train/tune_baseline.py` automates exactly that search
over braking authority, urgency and keep-out weights, and horizon/replan).

## X.3 A fifth adversary and a finding about model fidelity

To probe the comparison beyond the abstract's four Guards we add a
denial-first interceptor (`sentinel`): it holds a velocity-matched blocking
point 15 m from the Lady on the threat axis and switches to lead-pursuit
inside 50 m. With equal control authority (0.05 m/s² per axis) it denies
the oracle planner 4/5 episodes at 1200 s and forces ≈54 m/s of Δv.

Against this adversary the learned world model **outperforms the true
simulator as a planning substrate** — 4/5 vs. 1/5 captures on identical
seeds (fly-by rules; 2/5 vs. 1/5 under dwell-docking rules). The mechanism
is diagnostic rather than accidental: the oracle's candidate evaluation
rolls the sentinel's exact best response against *every* CEM candidate, so
all approaches appear refuted and the planner settles into the denial
equilibrium. The learned Guard is imprecise (the sentinel's stiff,
saturating, mode-switching law resists regression at ≈16% RMS of the
control clip; added capacity does not help), and that imprecision behaves
as optimism under uncertainty: the planner commits, the physical sentinel
counters only the executed trajectory with feedback lag, and 4 s replanning
absorbs the difference. A fidelity gradient confirms the effect is
monotone: perfect model 1/5, higher-fidelity net 3/5, lower-fidelity net
4/5. Model accuracy is not monotonically beneficial in adversarial
planning — a placement-level finding of the same kind as the abstract's
actuation-latency lesson.

## X.4 The head-to-head is two-sided

On the sentinel scenario the two placements decompose cleanly
(dwell-docking rules, 1200 s, 5 evaluation episodes on identical seeds):

| arm | adaptation budget | vs sentinel |
|---|---|---|
| default config, oracle planner | 0 | 1/5 |
| default config, world model (zero-shot) | 0 | 2/5 |
| tuned config, oracle planner (Tuner proxy) | 16 episodes | **5/5** · 289.8 s |
| tuned config + world model | 16 episodes (shared) | **5/5** · 290.3 s |

The composition row matters most: the tuned configuration transfers intact
to the world-model planner (capture times within half a second of the
oracle), so configuration-layer adaptation and the learned opponent model
compose without interference — and the composed system needs no simulator
access at planning time.

Configuration search wins when the *objective shape* is wrong for the
adversary: against the sentinel the tuned optimum shaves the guard keep-out
margin to 10 m and softens the approach — a change no opponent model can
express. The world model wins on the orthogonal axis: opponent knowledge
that transfers across scenario families for free, plus the fidelity effect
of §X.3 that improves even the untuned configuration. The placements are
complementary, which is the mixture thesis in mechanistic form: a natural
synthesis exposes the world model to the agent as a twelfth skill (fast
counterfactual rollouts without simulator access) and lets the router
choose, per scenario, between configuration search and model-based
planning.

## Reproduction

- world model: `train/train_guard.py` (v2, per-guard action regression);
  benchmark rows: `train/eval_task.py --challenge {hybrid_tight, evasive_lady,
  paper_ecbf, sentinel_dock, midpoint_dock} --planners sim,model
  --model-type physics --ckpt checkpoints/v2_guard5.pt`
- Tuner proxy (config-layer arm): `train/tune_baseline.py --challenge sentinel_dock`
- fidelity gradient: v2_guard4.pt (256×3) vs v2_guard4_big.pt (512×4) vs true sim
- animated episode replays: claude.ai artifact "LBG Mission Replay"
