# Guard-Identity Mixture of Experts Implementation Plan (S0 + S1)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Let the Bandit's world model infer which guard it is facing, and keep working when that guard changes its control law mid-episode.

**Architecture:** S0 makes the environment able to switch guards mid-episode — scripted for tests, seeded-random for data. S1 adds a router that recovers the Guard's action exactly from the state sequence (`B_d u_G = x_G(k+1) − A_d x_G(k)`, least squares, no approximation), runs an HMM forward filter over guard identity against the existing `GuardNet` heads, and hands the planner a *set* of plausible guards to plan minimax against. No new network is trained.

**Tech Stack:** Rust (nalgebra, serde, rand_chacha, rayon), Python 3 (torch, numpy), pytest.

## Global Constraints

- State is a 6-vector `[rx, ry, rz, vx, vy, vz]`, metres and m/s, LVLH frame.
- `dt = 0.2` s. Do not change.
- `GUARD_POLICIES = ["pd", "lqdg", "lqdg_defender", "sentinel", "lqdg_hybrid"]` in `train/dataset.py`. Order is load-bearing: it indexes the one-hot that trained checkpoints were fitted against. Append only, never reorder.
- `U_SCALE = 0.05`, `POS_SCALE = 1000.0`, `VEL_SCALE = 1.0`.
- Every new `EnvConfig` field defaults to today's behaviour. Existing rollouts stay bit-identical.
- Seeded randomness uses `ChaCha8Rng`, and each independent stream derives from the episode seed by XOR with a distinct constant, so enabling one feature never perturbs another's draws.
- Rayon parallelises across episodes, never within one.
- Rust tests: `cargo test --release` (debug is unusably slow: lbg-agent's CEM/MPC tests take minutes each unoptimised). Python tests: `python -m pytest train/tests -v`.

---

### Task 1: Scripted mid-episode guard switching

**Files:**
- Modify: `crates/lbg-env/src/lib.rs` (`EnvConfig`, `Env`, `Env::new`, `Env::reset`, `Env::step`)
- Test: `crates/lbg-env/src/lib.rs` (`mod tests`)

**Interfaces:**
- Consumes: `lbg_policies::make_guard(name, &params) -> Result<Box<dyn GuardPolicy>, String>`.
- Produces:
  - `pub struct GuardSwitch { pub t: f64, pub policy: String, pub params: serde_json::Value }`
  - `EnvConfig.guard_switches: Vec<GuardSwitch>` (default empty)
  - `Env::active_guard_name(&self) -> &str`

Tasks 2, 3 and 4 all depend on these exact names.

- [ ] **Step 1: Write the failing tests**

Add to `mod tests` in `crates/lbg-env/src/lib.rs`:

```rust
    /// With no schedule, the switch machinery must be invisible: the guard that
    /// acts is the configured one, for the whole episode, and the applied
    /// acceleration is exactly that policy's own output.
    ///
    /// Deliberately NOT a comparison of two identically-configured `Env`s.
    /// `EnvConfig::default()` already carries an empty `guard_switches`, so
    /// such a test compares a config with itself: it shows determinism and
    /// nothing else, and would pass even with the switch mechanism entirely
    /// broken, because both sides break alike. Assert the property directly.
    #[test]
    fn no_switches_is_inert() {
        let mut e = Env::new(EnvConfig {
            guard_policy: "lqdg".to_string(),
            ..EnvConfig::default()
        })
        .unwrap();
        e.reset(3);
        let reference = make_guard("lqdg", &serde_json::json!({})).unwrap();
        for _ in 0..300 {
            assert_eq!(e.active_guard_name(), "lqdg");
            let expect = reference.compute_acceleration(&e.x_b, &e.x_l, &e.x_g, e.t);
            let r = e.step(&Vec3::new(0.01, 0.0, 0.0));
            assert_eq!(r.u_g, expect, "an empty schedule must not change who acts");
            if r.done {
                break;
            }
        }
    }

    #[test]
    fn scripted_switch_changes_the_control_law() {
        let mut e = Env::new(EnvConfig {
            guard_policy: "pd".to_string(),
            guard_switches: vec![GuardSwitch {
                t: 10.0,
                policy: "lqdg".to_string(),
                params: serde_json::json!({}),
            }],
            ..EnvConfig::default()
        })
        .unwrap();
        e.reset(5);

        // Before the switch: the applied action is PD's.
        let pd = make_guard("pd", &serde_json::json!({})).unwrap();
        while e.t < 9.9 {
            let expect = pd.compute_acceleration(&e.x_b, &e.x_l, &e.x_g, e.t);
            assert_eq!(e.active_guard_name(), "pd");
            let r = e.step(&Vec3::zeros());
            assert_eq!(r.u_g, expect, "pre-switch action must be PD's");
            assert!(!r.done, "episode ended before the switch; pick another seed");
        }
        // Step across the boundary.
        while e.t < 10.1 {
            e.step(&Vec3::zeros());
        }
        assert_eq!(e.active_guard_name(), "lqdg");

        // After the switch: the applied action is LQDG's.
        let lqdg = make_guard("lqdg", &serde_json::json!({})).unwrap();
        let expect = lqdg.compute_acceleration(&e.x_b, &e.x_l, &e.x_g, e.t);
        let r = e.step(&Vec3::zeros());
        assert_eq!(r.u_g, expect, "post-switch action must be LQDG's");
    }

    #[test]
    fn unknown_switch_policy_fails_at_construction() {
        let err = Env::new(EnvConfig {
            guard_switches: vec![GuardSwitch {
                t: 1.0,
                policy: "nonesuch".to_string(),
                params: serde_json::json!({}),
            }],
            ..EnvConfig::default()
        })
        .err()
        .expect("constructing an Env with an unknown switch policy must fail");
        assert!(err.contains("nonesuch"), "{err}");
    }
```

Note `.err().expect(...)` rather than `.unwrap_err()`: the latter requires
`T: Debug`, and `Box<dyn GuardPolicy>` is not `Debug`, so it would force a
hand-written `impl Debug for Env` onto the crate's central type purely to
satisfy one test assertion. `Result::err` returns `Option<E>` and carries no
such bound.

`make_guard` is already imported at the top of `lib.rs`, so the test module's
`use super::*;` covers it.

- [ ] **Step 2: Run tests to verify they fail**

Run: `cargo test -p lbg-env switch`
Expected: FAIL to compile — no `GuardSwitch`, no field `guard_switches`, no method `active_guard_name`.

- [ ] **Step 3: Add the config type**

In `crates/lbg-env/src/lib.rs`, after the `LadyEvasion` struct:

```rust
/// A scheduled change of the Guard's control law, mid-episode.
///
/// `compute_acceleration` takes `&self`, and most policies hold only fixed
/// parameters (`PdGuard` two gains, the LQDG family a precomputed gain), so a
/// switch is a pointer swap and the discontinuity the Bandit observes is
/// genuine rather than a simulation artifact.
///
/// One policy is NOT stateless: `lqdg_hybrid` carries an `AtomicBool`
/// hysteresis flag. Switching builds a fresh instance, which resets that flag —
/// so a switch *to* `lqdg_hybrid`, including one from `lqdg_hybrid` itself,
/// changes behaviour even when the policy name does not change. Anything that
/// treats a same-name switch as a no-op is wrong for that policy.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GuardSwitch {
    /// Episode time at which this policy takes over, s.
    pub t: f64,
    pub policy: String,
    #[serde(default)]
    pub params: serde_json::Value,
}
```

In `pub struct EnvConfig`, after `guard_params`:

```rust
    /// Scripted mid-episode guard changes, sorted by `t` at construction.
    /// Empty (default) = one guard for the whole episode, as before.
    #[serde(default)]
    pub guard_switches: Vec<GuardSwitch>,
```

In `impl Default for EnvConfig`, after `guard_params: serde_json::json!({}),`:

```rust
            guard_switches: Vec::new(),
```

- [ ] **Step 4: Hold a bank of guards in `Env`**

Replace the `guard: Box<dyn GuardPolicy>,` field of `struct Env` with:

```rust
    /// Guard bank: index 0 is `cfg.guard_policy`, then one per scheduled
    /// switch, in time order. All are built at construction so an unknown
    /// policy name fails fast rather than mid-episode.
    guards: Vec<Box<dyn GuardPolicy>>,
    /// Switch times aligned with `guards[1..]`.
    switch_times: Vec<f64>,
    /// Index into `guards` of the policy currently flying.
    guard_idx: usize,
```

In `Env::new`, replace `let guard = make_guard(&cfg.guard_policy, &cfg.guard_params)?;` with:

```rust
        let mut switches = cfg.guard_switches.clone();
        switches.sort_by(|a, b| a.t.partial_cmp(&b.t).unwrap_or(std::cmp::Ordering::Equal));
        let mut guards: Vec<Box<dyn GuardPolicy>> =
            vec![make_guard(&cfg.guard_policy, &cfg.guard_params)?];
        let mut switch_times = Vec::with_capacity(switches.len());
        for s in &switches {
            guards.push(make_guard(&s.policy, &s.params)?);
            switch_times.push(s.t);
        }
```

and in the returned `Self { ... }` literal replace `guard,` with:

```rust
            guards,
            switch_times,
            guard_idx: 0,
```

Replace the `guard()` accessor with:

```rust
    /// The policy currently flying.
    pub fn guard(&self) -> &dyn GuardPolicy {
        self.guards[self.guard_idx].as_ref()
    }

    pub fn active_guard_name(&self) -> &str {
        self.guard().name()
    }
```

- [ ] **Step 5: Reset and advance the index**

In `Env::reset`, inside the `if ok { ... }` block, next to `self.dwell = 0.0;`:

```rust
                self.guard_idx = 0;
```

In `Env::step`, immediately before the guard computes its acceleration:

```rust
        // Advance through any switches whose time has arrived. A loop, not an
        // `if`: two switches can share a step when the schedule is dense.
        while self.guard_idx < self.switch_times.len()
            && self.t + 1e-9 >= self.switch_times[self.guard_idx]
        {
            self.guard_idx += 1;
        }
```

Then change the acceleration call to use the accessor:

```rust
        let u_g_raw = self
            .guard()
            .compute_acceleration(&self.x_b, &self.x_l, &self.x_g, self.t);
```

If the wide-10 km plan has already landed, `u_g` is derived from `u_g_raw` by
the `guard_u_max` match it introduced. If it has not, name the binding `u_g`
directly and drop the `_raw` suffix.

- [ ] **Step 6: Run tests to verify they pass**

Run: `cargo test -p lbg-env switch`
Expected: PASS, 3 tests.

- [ ] **Step 7: Run the workspace**

Run: `cargo test --release`
Expected: PASS. `no_switches_is_inert` is the guarantee that this task cannot have moved any existing number.

- [ ] **Step 8: Commit**

```bash
git add crates/lbg-env/src/lib.rs
git commit -m "feat(lbg-env): let the Guard change its control law mid-episode

EnvConfig.guard_policy was one string for the whole episode, so the
failure the router exists to fix -- a guard that switches laws under the
planner -- could not even be staged.

Policies hold fixed parameters, so the switch is a pointer swap and the
discontinuity is genuine. The whole bank is built in Env::new, so an
unknown policy name fails at construction rather than 400 steps in."
```

---

### Task 2: Seeded random switch schedules

**Files:**
- Modify: `crates/lbg-env/src/lib.rs`
- Test: `crates/lbg-env/src/lib.rs` (`mod tests`)

**Interfaces:**
- Consumes: `GuardSwitch`, `Env.guards`, `Env.switch_times` from Task 1.
- Produces: `pub struct SwitchConfig { pub mean_interval: f64, pub pool: Vec<String> }`, `EnvConfig.guard_switch_random: Option<SwitchConfig>`, and `Env::realized_switches(&self) -> &[GuardSwitch]`. Tasks 3 and 4 consume these.

- [ ] **Step 1: Write the failing tests**

Add to `mod tests`:

```rust
    fn random_switch_cfg() -> EnvConfig {
        EnvConfig {
            guard_policy: "pd".to_string(),
            guard_switch_random: Some(SwitchConfig {
                mean_interval: 40.0,
                pool: vec![
                    "pd".to_string(),
                    "lqdg".to_string(),
                    "lqdg_defender".to_string(),
                ],
            }),
            ..EnvConfig::default()
        }
    }

    #[test]
    fn random_schedule_is_seeded_and_fires() {
        let mut a = Env::new(random_switch_cfg()).unwrap();
        let mut b = Env::new(random_switch_cfg()).unwrap();
        a.reset(9);
        b.reset(9);
        let ta: Vec<f64> = a.realized_switches().iter().map(|s| s.t).collect();
        let tb: Vec<f64> = b.realized_switches().iter().map(|s| s.t).collect();
        assert_eq!(ta, tb, "the schedule must be a function of the seed alone");
        assert!(
            !ta.is_empty(),
            "a 240 s episode with a 40 s mean interval must switch at least once"
        );

        let mut seen = vec![a.active_guard_name().to_string()];
        for _ in 0..1200 {
            let r = a.step(&Vec3::zeros());
            let n = a.active_guard_name().to_string();
            if seen.last().map(String::as_str) != Some(n.as_str()) {
                seen.push(n);
            }
            if r.done {
                break;
            }
        }
        assert!(seen.len() > 1, "the active guard never changed: {seen:?}");
    }

    #[test]
    fn switching_does_not_perturb_initial_conditions() {
        let mut plain = Env::new(EnvConfig {
            guard_policy: "pd".to_string(),
            ..EnvConfig::default()
        })
        .unwrap();
        let mut switching = Env::new(random_switch_cfg()).unwrap();
        assert_eq!(plain.reset(17), switching.reset(17));
    }

    #[test]
    fn unknown_pool_policy_fails_at_construction() {
        let err = Env::new(EnvConfig {
            guard_switch_random: Some(SwitchConfig {
                mean_interval: 40.0,
                pool: vec!["nonesuch".to_string()],
            }),
            ..EnvConfig::default()
        })
        .err()
        .expect("an unknown policy name must fail at construction");
        assert!(err.contains("nonesuch"), "{err}");
    }
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cargo test -p lbg-env switch`
Expected: FAIL to compile — no `SwitchConfig`, no `realized_switches`.

- [ ] **Step 3: Add the config type**

After `GuardSwitch` in `crates/lbg-env/src/lib.rs`:

```rust
/// Seeded random guard switching, for generating training data in which the
/// control law changes under the Bandit.
///
/// Mirrors `LadyEvasion`: a per-step firing probability of `dt / mean_interval`
/// drawn from its own RNG stream, so enabling switching never perturbs the
/// sampled initial conditions.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SwitchConfig {
    /// Mean seconds between switches.
    pub mean_interval: f64,
    /// Policies to draw from. A draw equal to the current policy is kept —
    /// "the guard reconsidered and carried on" is a real case, and dropping it
    /// would bias the interval distribution.
    pub pool: Vec<String>,
}
```

In `EnvConfig`, after `guard_switches`:

```rust
    /// `None` (default) = no random switching.
    #[serde(default)]
    pub guard_switch_random: Option<SwitchConfig>,
```

In `impl Default for EnvConfig`, after `guard_switches: Vec::new(),`:

```rust
            guard_switch_random: None,
```

- [ ] **Step 4: Validate the pool and expose the realized schedule**

In `struct Env`, alongside `switch_times`:

```rust
    /// Switches actually drawn for the current episode. Empty for a scripted
    /// schedule, where `cfg.guard_switches` already holds them.
    realized: Vec<GuardSwitch>,
```

In `Env::new`, after building the scripted bank, validate the pool eagerly so a
bad name cannot surface mid-episode:

```rust
        if let Some(sc) = &cfg.guard_switch_random {
            if sc.pool.is_empty() {
                return Err("guard_switch_random.pool must not be empty".to_string());
            }
            for name in &sc.pool {
                make_guard(name, &serde_json::json!({}))?;
            }
        }
```

Add `realized: Vec::new(),` to the `Self { ... }` literal, and the accessor
next to `active_guard_name`:

```rust
    /// The switch schedule realized for the current episode.
    pub fn realized_switches(&self) -> &[GuardSwitch] {
        &self.realized
    }
```

- [ ] **Step 5: Draw the schedule at reset**

In `Env::reset`, inside the `if ok { ... }` block after `self.guard_idx = 0;`:

```rust
                self.realized.clear();
                if let Some(sc) = self.cfg.guard_switch_random.clone() {
                    // Own stream, like the evasion RNG, so enabling switching
                    // leaves the initial conditions above untouched.
                    let mut srng = ChaCha8Rng::seed_from_u64(seed ^ 0x5717_C4ED_0F1E_2D3C);
                    let n_steps = (self.cfg.t_max / self.cfg.dt).round() as usize;
                    let p = self.cfg.dt / sc.mean_interval;
                    let mut bank: Vec<Box<dyn GuardPolicy>> =
                        vec![make_guard(&self.cfg.guard_policy, &self.cfg.guard_params)
                            .expect("validated in Env::new")];
                    let mut times = Vec::new();
                    for k in 1..n_steps {
                        if srng.gen::<f64>() < p {
                            let pick = sc.pool[srng.gen_range(0..sc.pool.len())].clone();
                            let t = k as f64 * self.cfg.dt;
                            bank.push(
                                make_guard(&pick, &serde_json::json!({}))
                                    .expect("pool validated in Env::new"),
                            );
                            times.push(t);
                            self.realized.push(GuardSwitch {
                                t,
                                policy: pick,
                                params: serde_json::json!({}),
                            });
                        }
                    }
                    self.guards = bank;
                    self.switch_times = times;
                }
```

- [ ] **Step 6: Run tests to verify they pass**

Run: `cargo test -p lbg-env switch`
Expected: PASS, 6 tests (3 from Task 1, 3 from this one).

- [ ] **Step 7: Commit**

```bash
git add crates/lbg-env/src/lib.rs
git commit -m "feat(lbg-env): seeded random guard-switch schedules

Mirrors LadyEvasion, including the separate RNG stream, so turning
switching on leaves the sampled initial conditions bit-identical -- which
is what makes a switching run comparable to a non-switching one at the
same seed.

The pool is validated in Env::new so a bad policy name cannot surface
four hundred steps into a rollout."
```

---

### Task 3: Per-step guard provenance, and the dataset key it breaks

**Files:**
- Modify: `crates/lbg-env/src/lib.rs` (`StepRecord`, `EpisodeRecord`)
- Modify: `crates/lbg-data/src/lib.rs` (`rollout`, `Transition`, `to_transitions`)
- Modify: `train/dataset.py` (`load_transitions`)
- Modify: `train/train_guard.py` (`load_pairs`)
- Test: `crates/lbg-data/src/lib.rs` (`mod tests`); create `train/tests/test_dataset_keys.py`

**Interfaces:**
- Consumes: `Env::active_guard_name()`, `Env::realized_switches()` from Tasks 1-2.
- Produces:
  - `StepRecord.guard_policy: String` — the guard that produced this step's `u_g`.
  - `EpisodeRecord.guard_switches: Vec<GuardSwitch>`.
  - `Transition.episode_id: String` — unique per (guard config, seed).

- [ ] **Step 1: Write the failing Rust test**

In `crates/lbg-data/src/lib.rs`, `mod tests`:

```rust
    #[test]
    fn transitions_carry_the_active_guard_and_one_episode_id() {
        let c = EnvConfig {
            guard_policy: "pd".into(),
            guard_switch_random: Some(lbg_env::SwitchConfig {
                mean_interval: 20.0,
                pool: vec!["lqdg".into(), "lqdg_defender".into()],
            }),
            ..EnvConfig::default()
        };
        let ep = rollout(&c, BanditKind::Pursuit, 1).unwrap();
        assert!(
            !ep.guard_switches.is_empty(),
            "expected the episode to switch guards at least once"
        );
        let trs = to_transitions(&ep);
        let names: std::collections::BTreeSet<_> =
            trs.iter().map(|t| t.guard_policy.clone()).collect();
        assert!(
            names.len() > 1,
            "guard_policy must vary within a switching episode, saw {names:?}"
        );
        let ids: std::collections::BTreeSet<_> =
            trs.iter().map(|t| t.episode_id.clone()).collect();
        assert_eq!(
            ids.len(),
            1,
            "a switching episode must still be ONE episode for splitting purposes"
        );
    }
```

- [ ] **Step 2: Run it to verify it fails**

Run: `cargo test -p lbg-data transitions_carry`
Expected: FAIL to compile — `EpisodeRecord` has no `guard_switches`, `Transition` has no `episode_id`.

- [ ] **Step 3: Extend the records**

In `crates/lbg-env/src/lib.rs`, add to `pub struct StepRecord`:

```rust
    /// Guard policy that produced `u_g` on this step.
    #[serde(default)]
    pub guard_policy: String,
```

Add to `pub struct EpisodeRecord`, after `guard_policy`:

```rust
    /// Switches realized during this episode. Empty for a fixed-guard run.
    #[serde(default)]
    pub guard_switches: Vec<GuardSwitch>,
```

- [ ] **Step 4: Populate them in the rollout**

In `crates/lbg-data/src/lib.rs`, the initial `StepRecord` pushed before the
loop gains `guard_policy: env.active_guard_name().to_string(),`. Inside the
loop, the active guard must be read *after* `env.step`, because `step` advances
the index at its start and `r.u_g` is the action that index produced:

```rust
    let outcome = loop {
        let u_b = bandit.act(&env.x_b, &env.x_l, &env.x_g);
        let r = env.step(&u_b);
        steps.push(StepRecord {
            t: r.t,
            x_b: to_array6(&r.x_b),
            x_l: to_array6(&r.x_l),
            x_g: to_array6(&r.x_g),
            u_b: to_array3(&r.u_b),
            u_g: to_array3(&r.u_g),
            guard_policy: env.active_guard_name().to_string(),
        });
        if let Some(o) = r.outcome {
            break o;
        }
    };
```

In the returned `EpisodeRecord`, after `guard_policy: cfg.guard_policy.clone(),`:

```rust
        guard_switches: env.realized_switches().to_vec(),
```

- [ ] **Step 5: Give transitions a real episode id**

Add to `pub struct Transition`, after `guard_policy`:

```rust
    /// Stable identity of the source episode. Distinct from `guard_policy`,
    /// which now varies *within* an episode: keying a train/val split on the
    /// guard name would split one switching episode across both sides.
    ///
    /// Built from the episode's *configured* guard, its bandit kind and its
    /// seed. All three are needed: seeds repeat across files, so
    /// `guard_policy` + `seed` alone collides between e.g. `pd_pursuit` and
    /// `pd_evasive` — two genuinely different episodes sharing one id, which
    /// is the same class of silent mislabeling this field exists to prevent.
    #[serde(default)]
    pub episode_id: String,
```

In `to_transitions`, the guard of a transition is the one that produced the
action taking state `a` to state `b` — that is `b`'s:

```rust
            guard_policy: b.guard_policy.clone(),
            episode_id: format!("{}:{}:{}", ep.guard_policy, ep.bandit_policy, ep.seed),
            episode_seed: ep.seed,
```

- [ ] **Step 6: Run the Rust test**

Run: `cargo test -p lbg-data transitions_carry`
Expected: PASS.

- [ ] **Step 7: Write the failing Python test**

Create `train/tests/test_dataset_keys.py`:

```python
"""The train/val split keys on episode identity, not on the guard name.

Once a guard can change mid-episode, keying on the guard name splits one
episode into several keys, and the by-episode split can then put the
pre-switch transitions in train and the post-switch ones in validation --
leakage across exactly the boundary being evaluated.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dataset import load_transitions


def _write(tmp_path, rows):
    p = tmp_path / "transitions_pd_pursuit.jsonl"
    with open(p, "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    return tmp_path


def _row(guard, episode_id, seed):
    return {
        "state": [0.0] * 18,
        "u_b": [0.0, 0.0, 0.0],
        "next_state": [0.0] * 18,
        "done": False,
        "outcome": None,
        "guard_policy": guard,
        "episode_id": episode_id,
        "episode_seed": seed,
    }


def test_switching_episode_is_one_key(tmp_path):
    d = _write(tmp_path, [
        _row("pd", "pd:1", 1),
        _row("lqdg", "pd:1", 1),
        _row("lqdg_defender", "pd:1", 1),
    ])
    out = load_transitions(d)
    assert len(set(out["episode"])) == 1, set(out["episode"])


def test_onehot_follows_the_per_transition_guard(tmp_path):
    from dataset import GUARD_POLICIES

    d = _write(tmp_path, [_row("pd", "pd:1", 1), _row("lqdg", "pd:1", 1)])
    out = load_transitions(d)
    assert out["guard_onehot"][0].argmax() == GUARD_POLICIES.index("pd")
    assert out["guard_onehot"][1].argmax() == GUARD_POLICIES.index("lqdg")
```

- [ ] **Step 8: Run it to verify it fails**

Run: `python -m pytest train/tests/test_dataset_keys.py -v`
Expected: `test_switching_episode_is_one_key` FAILS with 3 distinct keys, because `dataset.py` builds the key from `tr["guard_policy"]`.

- [ ] **Step 9: Fix the key**

In `train/dataset.py`, replace:

```python
                # Seeds repeat across guard/bandit files — qualify the episode
                # key so the by-episode split never merges distinct episodes.
                eps.append(f"{tr['guard_policy']}:{f.name}:{tr['episode_seed']}")
```

with:

```python
                # Seeds repeat across guard/bandit files, so the key must be
                # qualified by file. It must NOT be qualified by the guard
                # name: that varies within a switching episode, which would
                # split one episode across both sides of the train/val split.
                ep_id = tr.get("episode_id", tr["guard_policy"])
                eps.append(f"{ep_id}:{f.name}:{tr['episode_seed']}")
```

- [ ] **Step 10: Fix the training-pair loader too**

`train/train_guard.py:load_pairs` reads `ep["guard_policy"]` once per episode
and stamps that one-hot on every step, which is simply the wrong label after
the first switch. Delete these two lines from the per-episode block:

```python
                onehot = np.zeros(len(GUARD_POLICIES))
                onehot[GUARD_POLICIES.index(ep["guard_policy"])] = 1.0
```

and inside `for i in range(len(steps) - 1):`, build the one-hot from the step
that produced the action — `steps[i + 1]`, the same step `u_g` is read from:

```python
                    nxt = steps[i + 1]
                    onehot = np.zeros(len(GUARD_POLICIES))
                    onehot[
                        GUARD_POLICIES.index(nxt.get("guard_policy") or ep["guard_policy"])
                    ] = 1.0
```

and use `nxt["u_g"]` where the loop currently reads `steps[i + 1]["u_g"]`.

- [ ] **Step 11: Run both test suites**

Run: `python -m pytest train/tests/test_dataset_keys.py -v && cargo test`
Expected: PASS.

- [ ] **Step 12: Commit**

```bash
git add crates/lbg-env/src/lib.rs crates/lbg-data/src/lib.rs \
        train/dataset.py train/train_guard.py train/tests/test_dataset_keys.py
git commit -m "feat(lbg-data): record which guard produced each step

Under switching, the guard label is a property of the step, not the
episode. Both loaders assumed otherwise: dataset.py built the train/val
episode key out of the guard name, so a switching episode would split
into several keys and leak across the switch; train_guard.py stamped one
episode-level one-hot onto every step, which is the wrong label after the
first switch.

Transitions now carry an explicit episode_id for splitting, and the
one-hot comes from the step that produced the action."
```

---

### Task 4: Generate switching data

**Files:**
- Modify: `crates/lbg-data/src/bin/gen_rollouts.rs`

**Interfaces:**
- Consumes: `EnvConfig.guard_switch_random`, `SwitchConfig` from Task 2.
- Produces: `--switch-interval <seconds>` on `gen-rollouts`. `0` (default) = no switching.

- [ ] **Step 1: Add the flag**

Near the other `let mut` bindings in `main`:

```rust
    let mut switch_interval: f64 = 0.0;
```

In the argument `match`:

```rust
            "--switch-interval" => {
                switch_interval = next(&args, &mut i)
                    .parse()
                    .unwrap_or_else(|e| die(&format!("bad --switch-interval: {e}")));
            }
```

- [ ] **Step 2: Build it into the config**

Where the per-guard `cfg` is constructed:

```rust
            let cfg = EnvConfig {
                guard_policy: g.to_string(),
                guard_switch_random: (switch_interval > 0.0).then(|| lbg_env::SwitchConfig {
                    mean_interval: switch_interval,
                    // The whole registry: the router has to cope with any of
                    // them, so the data must contain any of them.
                    pool: lbg_policies::known_policies()
                        .iter()
                        .map(|s| s.to_string())
                        .collect(),
                }),
                ..EnvConfig::default()
            };
```

- [ ] **Step 3: Document it in `--help`**

```
  --switch-interval <s>      mean seconds between mid-episode guard switches
                             (default 0 = fixed guard for the episode)
```

- [ ] **Step 4: Generate the two datasets the router needs**

Run:
```bash
# Fixed-guard data: used to calibrate the per-expert sigmas.
cargo run --release -p lbg-data --bin gen-rollouts -- \
    --guard all --bandit all --episodes 200 --transitions --seed 1000 --out data_router_fixed

# Switching data: used to measure detection latency and capture rate.
cargo run --release -p lbg-data --bin gen-rollouts -- \
    --guard all --bandit all --episodes 200 --transitions --seed 2000 \
    --switch-interval 40 --out data_router_switch
```
Expected: one line per `episodes_*.jsonl` written by each command. Confirm the
switching run actually switched:

```bash
head -1 data_router_switch/episodes_pd_pursuit.jsonl | python3 -c \
  "import json,sys; print(len(json.load(sys.stdin)['guard_switches']), 'switches')"
```
Expected: a count of at least 1.

- [ ] **Step 5: Commit**

```bash
git add crates/lbg-data/src/bin/gen_rollouts.rs
git commit -m "feat(lbg-data): generate episodes whose guard switches mid-run

The pool is the whole registry: the router has to cope with any guard, so
the data has to contain any guard."
```

---

### Task 5: Recover the Guard's action exactly

**Files:**
- Create: `train/router.py`
- Create: `train/tests/test_router.py`

**Interfaces:**
- Produces: `recover_u_g(x_g, x_g_next, a_d, b_d) -> np.ndarray` of shape `(3,)`.

- [ ] **Step 1: Note how `(A_d, B_d)` are reached from Python**

They are attributes of an `Env` **instance**, not module-level functions — the
`lbg` module exposes only `Env` and `KNOWN_GUARD_POLICIES`. `eval_task.py:384`
does exactly this:

```python
a_d, b_d = np.array(env.a_d), np.array(env.b_d)
```

Verified: `a_d` is 6x6, `b_d` is 6x3 with rank 3, and least squares recovers a
known `u_G` from `(x_g, x_g_next)` to 2.1e-15 — machine precision, which is the
empirical form of the exactness claim this whole task rests on.

- [ ] **Step 2: Write the failing test**

Create `train/tests/test_router.py`:

```python
"""The Guard's action is exactly recoverable, and the filter that rests on it."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from router import recover_u_g


def _dyn():
    import lbg

    # (A_d, B_d) live on an Env instance, not on the module.
    e = lbg.Env()
    return np.asarray(e.a_d), np.asarray(e.b_d)


def test_recovers_a_known_action_exactly():
    a_d, b_d = _dyn()
    x_g = np.array([120.0, -40.0, 7.0, 0.3, -0.1, 0.02])
    u = np.array([0.031, -0.017, 0.004])
    x_next = a_d @ x_g + b_d @ u
    assert np.allclose(recover_u_g(x_g, x_next, a_d, b_d), u, atol=1e-12)


def test_recovers_zero_for_a_drifting_guard():
    a_d, b_d = _dyn()
    x_g = np.array([-800.0, 300.0, 15.0, -0.4, 0.2, 0.0])
    x_next = a_d @ x_g
    assert np.allclose(recover_u_g(x_g, x_next, a_d, b_d), np.zeros(3), atol=1e-12)
```

- [ ] **Step 3: Run it to verify it fails**

Run: `python -m pytest train/tests/test_router.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'router'`.

- [ ] **Step 4: Write the recovery function**

Create `train/router.py`:

```python
"""Guard-identity router.

The Guard propagates through the same known dynamics as everything else:

    x_G(k+1) = A_d x_G(k) + B_d u_G(k)

`B_d` is 6x3 with full column rank and the residual lies exactly in its
range, so least squares returns `u_G(k)` with no approximation. The router
therefore receives a clean measurement of precisely the quantity its experts
predict, every 0.2 s. That is why the first router here is a Bayesian filter
rather than a learned one: there is nothing left to learn to extract.
"""
from __future__ import annotations

import numpy as np


def recover_u_g(x_g, x_g_next, a_d, b_d) -> np.ndarray:
    """The acceleration that took the Guard from `x_g` to `x_g_next`.

    Exact, not approximate: least squares on a full-column-rank `b_d` against
    a residual that lies in its range.
    """
    a_d = np.asarray(a_d, dtype=np.float64)
    b_d = np.asarray(b_d, dtype=np.float64)
    resid = np.asarray(x_g_next, dtype=np.float64) - a_d @ np.asarray(x_g, dtype=np.float64)
    u, *_ = np.linalg.lstsq(b_d, resid, rcond=None)
    return u
```

- [ ] **Step 5: Run it to verify it passes**

Run: `python -m pytest train/tests/test_router.py -v`
Expected: PASS, 2 tests.

- [ ] **Step 6: Commit**

```bash
git add train/router.py train/tests/test_router.py
git commit -m "feat(train): recover the Guard's action exactly from its states

B_d has full column rank and the residual lies in its range, so this is
an exact inverse, not an estimate. It is the observation the whole router
rests on."
```

---

### Task 6: The identity filter

**Files:**
- Modify: `train/router.py`
- Modify: `train/tests/test_router.py`

**Interfaces:**
- Consumes: `recover_u_g` from Task 5.
- Produces:
  - `class GuardRouter(n_guards, sigmas, switch_rate=1/40, dt=0.2, floor=1e-6)`
  - `GuardRouter.update(u_obs: np.ndarray, preds: np.ndarray) -> np.ndarray`, `preds` shape `(n_guards, 3)` in m/s²; returns the posterior, shape `(n_guards,)`.
  - `GuardRouter.belief`, `GuardRouter.map_index`, `GuardRouter.plausible(threshold=0.05) -> list[int]`, `GuardRouter.reset()`.

Task 7 supplies `sigmas`; Tasks 8 and 9 consume `plausible` and `map_index`.

- [ ] **Step 1: Write the failing tests**

Append to `train/tests/test_router.py`:

```python
from router import GuardRouter


def _router(n=3, switch_rate=0.0025):
    # sigma 0.005 m/s^2 -- a tenth of u_max, a plausible model error.
    return GuardRouter(n_guards=n, sigmas=np.full(n, 0.005), switch_rate=switch_rate)


PREDS = np.array([[0.05, 0.0, 0.0], [0.0, 0.05, 0.0], [0.0, 0.0, 0.05]])


def test_converges_to_the_acting_guard():
    r = _router()
    for _ in range(50):
        b = r.update(PREDS[1], PREDS)
    assert r.map_index == 1
    assert b[1] > 0.99


def test_follows_a_switch():
    r = _router()
    for _ in range(100):
        r.update(PREDS[0], PREDS)
    assert r.map_index == 0
    steps = 0
    for _ in range(200):
        steps += 1
        b = r.update(PREDS[2], PREDS)
        if r.map_index == 2 and b[2] > 0.9:
            break
    assert r.map_index == 2, "router never re-acquired after the switch"
    assert steps <= 25, f"detection took {steps} steps, budget is 25"


def test_indistinguishable_guards_do_not_collapse():
    """Two experts predicting the same action must stay tied.

    Correct behaviour, not a bug to tune away: the evidence really does not
    separate them. It is also the reason the consumer of this posterior is a
    minimax over the plausible set rather than an argmax.
    """
    preds = np.array([[0.05, 0.0, 0.0], [0.05, 0.0, 0.0], [0.0, 0.0, 0.05]])
    r = _router()
    for _ in range(200):
        b = r.update(preds[0], preds)
    assert abs(b[0] - b[1]) < 1e-6, b
    assert b[0] + b[1] > 0.99
    assert sorted(r.plausible()) == [0, 1]


def test_belief_never_underflows_to_zero():
    r = _router()
    for _ in range(5000):
        b = r.update(PREDS[0], PREDS)
    assert (b > 0).all(), "a collapsed hypothesis can never be re-acquired"


def test_plausible_is_never_empty():
    r = _router()
    r.update(np.array([9.0, 9.0, 9.0]), PREDS)  # absurd: every expert unlikely
    assert len(r.plausible()) >= 1


# Mildly separated experts: 0.005 apart with sigma 0.005, so a losing
# hypothesis takes a per-step likelihood hit of about e^-1 rather than the
# e^-100 that PREDS inflicts. That is the regime where the transition prior
# matters, because the floor is never reached.
MILD = np.array([[0.005, 0.0, 0.0], [0.0, 0.005, 0.0], [0.0, 0.0, 0.005]])


def test_transition_prior_holds_losers_above_the_floor():
    """The eps leak, not the floor, is what keeps a losing hypothesis alive."""
    leaky = GuardRouter(n_guards=3, sigmas=np.full(3, 0.005), switch_rate=0.0025)
    for _ in range(500):
        b = leaky.update(MILD[0], MILD)
    assert b.argmax() == 0
    assert b[1:].min() > 1e-4, f"eps leak should hold losers near 1e-4, got {b}"

    sealed = GuardRouter(n_guards=3, sigmas=np.full(3, 0.005), switch_rate=0.0)
    for _ in range(500):
        c = sealed.update(MILD[0], MILD)
    assert c.argmax() == 0
    assert c[1:].max() < 1e-5, f"with eps=0 losers should sink to the floor, got {c}"
    assert b[1] > 10.0 * c[1], "the transition prior must dominate the floor here"


def test_floor_prevents_underflow_when_the_prior_is_off():
    """With eps = 0 the floor is the only thing between a loser and zero."""
    sealed = GuardRouter(n_guards=3, sigmas=np.full(3, 0.005), switch_rate=0.0)
    for _ in range(5000):
        b = sealed.update(PREDS[0], PREDS)
    assert (b > 0.0).all(), f"a hypothesis at exactly zero is unrecoverable: {b}"
    assert b[1:].max() <= 1e-6 + 1e-18, f"losers should be sitting on the floor: {b}"
```

**Why the last two tests exist.** The five above them all pass with `eps = 0`
AND with `floor = 0` — verified by experiment. `PREDS` separates predictions by
10 sigma, so a loser's likelihood is `e^-100`, its belief lands around `1e-47`,
and the *floor* catches it; the transition prior's `2.5e-4` of leak never
matters. Two of the three load-bearing mechanisms would have had no coverage at
all. Each new test isolates one mechanism in the regime where that mechanism is
the thing doing the work, and each has been shown to fail when its mechanism is
removed: `eps = 0` drops the losers to `9.99998e-07` (the floor) against a
`> 1e-4` assertion, and `floor = 0` yields a belief of exactly `[1., 0., 0.]`.

- [ ] **Step 2: Run them to verify they fail**

Run: `python -m pytest train/tests/test_router.py -v`
Expected: FAIL — `ImportError: cannot import name 'GuardRouter'`.

- [ ] **Step 3: Implement the filter**

Append to `train/router.py`:

```python
class GuardRouter:
    """Discrete HMM forward filter over guard identity.

    Likelihood `p(u_G | i) ∝ exp(−‖u_G − û_g^i‖² / 2σ_i²)`, computed in the
    log domain so a long run of confident steps cannot underflow.

    `σ_i` is *calibrated* per expert from held-out residuals, never guessed.
    The residual carries the world model's own approximation error, not only
    wrong-guard error; an uncalibrated σ produces a posterior that reads
    converged when it is not, and the planner would then commit on evidence
    that was never there.

    The transition prior is what makes re-acquisition possible. Without it the
    posterior collapses onto one guard, the losing hypotheses underflow, and no
    amount of contradicting evidence can revive them.
    """

    def __init__(
        self,
        n_guards: int,
        sigmas,
        switch_rate: float = 1.0 / 40.0,
        dt: float = 0.2,
        floor: float = 1e-6,
    ):
        if n_guards < 1:
            raise ValueError("n_guards must be >= 1")
        self.n = int(n_guards)
        self.sigmas = np.asarray(sigmas, dtype=np.float64).reshape(self.n)
        if not np.all(self.sigmas > 0):
            raise ValueError("every sigma must be positive")
        # Per-step probability that the guard has changed law.
        self.eps = float(np.clip(switch_rate * dt, 0.0, 0.5))
        self.floor = float(floor)
        self.belief = np.full(self.n, 1.0 / self.n)

    def reset(self) -> None:
        self.belief = np.full(self.n, 1.0 / self.n)

    def update(self, u_obs, preds) -> np.ndarray:
        u_obs = np.asarray(u_obs, dtype=np.float64).reshape(3)
        preds = np.asarray(preds, dtype=np.float64).reshape(self.n, 3)

        # Predict: mass leaks uniformly to the other hypotheses.
        if self.n > 1 and self.eps > 0.0:
            b = (1.0 - self.eps) * self.belief + (self.eps / (self.n - 1)) * (
                self.belief.sum() - self.belief
            )
        else:
            b = self.belief

        # Update, in logs.
        resid = preds - u_obs[None, :]
        log_lik = -0.5 * np.einsum("ij,ij->i", resid, resid) / (self.sigmas ** 2)
        log_post = np.log(np.maximum(b, 1e-300)) + log_lik
        log_post -= log_post.max()
        post = np.exp(log_post)
        post /= post.sum()

        # Floor and renormalize: a hypothesis at exactly zero is unrecoverable.
        post = np.maximum(post, self.floor)
        post /= post.sum()
        self.belief = post
        return self.belief

    @property
    def map_index(self) -> int:
        return int(np.argmax(self.belief))

    def plausible(self, threshold: float = 0.05) -> list[int]:
        """Guards worth planning against.

        The MAP is always included, so the set is never empty -- which matters
        in the transient right after a switch, when every belief can sit below
        the threshold at once.
        """
        idx = {i for i in range(self.n) if self.belief[i] > threshold}
        idx.add(self.map_index)
        return sorted(idx)
```

- [ ] **Step 4: Run them to verify they pass**

Run: `python -m pytest train/tests/test_router.py -v`
Expected: PASS, 7 tests.

- [ ] **Step 5: Commit**

```bash
git add train/router.py train/tests/test_router.py
git commit -m "feat(train): HMM forward filter over guard identity

Log-domain likelihood with a per-expert sigma, a transition prior that
lets a hypothesis be re-acquired after a switch, and a probability floor
so no hypothesis can underflow to exactly zero and become unrecoverable.

The tests use synthetic experts rather than a checkpoint, so they pin the
filter's behaviour rather than any particular network's accuracy --
including the case where two experts agree and the posterior correctly
refuses to pick between them."
```

---

### Task 7: The expert bank and its calibrated sigmas

**Files:**
- Modify: `train/router.py`
- Create: `train/calibrate_router.py`
- Modify: `train/tests/test_router.py`

**Interfaces:**
- Consumes: `train_guard.GuardNet`, `dataset.GUARD_POLICIES`, `dataset.U_SCALE`, `dataset._state_scale`.
- Produces:
  - `class ExpertBank(ckpt_path)` with `predict(state18) -> np.ndarray` of shape `(n_guards, 3)` in m/s².
  - `train/checkpoints/router_sigma.json`, a JSON object `{"guard_name": sigma, ...}`.
  - `load_sigmas(path, guard_policies) -> np.ndarray`.

- [ ] **Step 1: Pick the checkpoint that matches the current one-hot width**

Run: `ls train/checkpoints/`

`dataset.py` warns that checkpoints trained on a shorter policy list cannot be
loaded against the current 5-entry `GUARD_POLICIES`. Use the one matching five
guards (`v2_guard5.pt` at time of writing) everywhere below.

- [ ] **Step 2: Write the failing test**

Append to `train/tests/test_router.py`:

```python
def test_expert_bank_predicts_one_row_per_guard():
    pytest.importorskip("torch")
    ckpt = Path(__file__).resolve().parents[1] / "checkpoints" / "v2_guard5.pt"
    if not ckpt.exists():
        pytest.skip(f"no checkpoint at {ckpt}")
    from dataset import GUARD_POLICIES
    from router import ExpertBank

    bank = ExpertBank(str(ckpt))
    state = np.concatenate([
        [500.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [200.0, 50.0, 0.0, 0.0, 0.0, 0.0],
    ])
    preds = bank.predict(state)
    assert preds.shape == (len(GUARD_POLICIES), 3)
    assert np.isfinite(preds).all()
    # The experts must not all agree, or the router has nothing to work on.
    assert preds.std(axis=0).max() > 1e-6
```

- [ ] **Step 3: Run it to verify it fails**

Run: `python -m pytest train/tests/test_router.py::test_expert_bank_predicts_one_row_per_guard -v`
Expected: FAIL — `ImportError: cannot import name 'ExpertBank'`.

- [ ] **Step 4: Implement the bank**

Append to `train/router.py`:

```python
class ExpertBank:
    """The trained `GuardNet` evaluated at every guard one-hot at once.

    All `N` experts go through in a single batched forward pass, so the router
    costs one network call per step rather than `N`.
    """

    def __init__(self, ckpt_path: str):
        import torch

        from dataset import GUARD_POLICIES, U_SCALE, _state_scale
        from train_guard import GuardNet

        obj = torch.load(ckpt_path, map_location="cpu")
        if isinstance(obj, dict) and "state_dict" in obj:
            self.net = GuardNet(hidden=obj["hidden"], depth=obj["depth"])
            self.net.load_state_dict(obj["state_dict"])
        else:  # legacy raw state_dict checkpoints
            self.net = GuardNet()
            self.net.load_state_dict(obj)
        self.net.eval()
        self.torch = torch
        self.guards = list(GUARD_POLICIES)
        self.u_scale = U_SCALE
        self.scale = _state_scale()
        self.onehots = torch.eye(len(self.guards), dtype=torch.float32)

    def predict(self, state18) -> np.ndarray:
        """û_g for every guard, m/s², shape (n_guards, 3)."""
        with self.torch.no_grad():
            s = np.asarray(state18, dtype=np.float64) / self.scale
            st = self.torch.as_tensor(s, dtype=self.torch.float32).repeat(
                len(self.guards), 1
            )
            out = self.net(st, self.onehots).numpy().astype(np.float64)
        return out * self.u_scale


def load_sigmas(path: str, guard_policies) -> np.ndarray:
    """Per-expert residual sigmas, in the order of `guard_policies`."""
    import json

    with open(path) as fh:
        table = json.load(fh)
    missing = [g for g in guard_policies if g not in table]
    if missing:
        raise KeyError(
            f"{path} has no sigma for {missing}; rerun train/calibrate_router.py"
        )
    return np.array([float(table[g]) for g in guard_policies], dtype=np.float64)
```

- [ ] **Step 5: Run the test**

Run: `python -m pytest train/tests/test_router.py -v`
Expected: PASS, 8 tests.

- [ ] **Step 6: Write the calibration script**

Create `train/calibrate_router.py`:

```python
"""Measure each expert's residual sigma on held-out fixed-guard episodes.

sigma is not a tuning knob. The residual `‖u_G − û_g^i‖` contains the world
model's own approximation error as well as wrong-guard error, so a guessed
sigma makes the posterior overconfident -- and an overconfident posterior is
precisely the failure the router exists to remove: the planner reads a
converged belief and commits, on evidence that was never there.

Run against fixed-guard data, never switching data: the point is to measure
how well expert i predicts guard i when guard i really is the one acting.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from dataset import GUARD_POLICIES
from router import ExpertBank


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data_router_fixed",
                    help="directory of episodes_*.jsonl from a NON-switching run")
    ap.add_argument("--ckpt", default="checkpoints/v2_guard5.pt")
    ap.add_argument("--out", default="checkpoints/router_sigma.json")
    ap.add_argument("--max-episodes-per-guard", type=int, default=20)
    args = ap.parse_args()

    bank = ExpertBank(args.ckpt)
    sq = {g: [] for g in GUARD_POLICIES}
    counts = {g: 0 for g in GUARD_POLICIES}

    for fpath in sorted(Path(args.data).glob("episodes_*.jsonl")):
        with open(fpath) as fh:
            for line in fh:
                ep = json.loads(line)
                if ep.get("guard_switches"):
                    raise SystemExit(
                        f"{fpath} contains switching episodes; calibrate on "
                        "fixed-guard data only"
                    )
                g = ep["guard_policy"]
                if g not in sq or counts[g] >= args.max_episodes_per_guard:
                    continue
                counts[g] += 1
                idx = GUARD_POLICIES.index(g)
                steps = ep["steps"]
                for i in range(len(steps) - 1):
                    s = steps[i]
                    state = np.concatenate([s["x_b"], s["x_l"], s["x_g"]])
                    pred = bank.predict(state)[idx]
                    r = np.asarray(steps[i + 1]["u_g"]) - pred
                    sq[g].append(float(r @ r))

    table = {}
    for g in GUARD_POLICIES:
        if not sq[g]:
            raise SystemExit(f"no samples for guard {g!r} under {args.data}")
        # Three degrees of freedom per residual, so the per-axis sigma is
        # sqrt(mean(‖r‖²)/3).
        table[g] = float(np.sqrt(np.mean(sq[g]) / 3.0))
        print(f"{g:16s} sigma = {table[g]:.6g} m/s^2  ({len(sq[g])} samples)")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(table, fh, indent=2)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 7: Run the calibration**

Run:
```bash
cd train && python calibrate_router.py --data ../data_router_fixed \
    --ckpt checkpoints/v2_guard5.pt --out checkpoints/router_sigma.json; cd ..
```
Expected: five lines, one per guard, each with a positive sigma, then
`wrote checkpoints/router_sigma.json`.

A sigma at or above `U_SCALE` (0.05) means that expert is no better than noise.
Report it rather than proceeding: the router cannot distinguish a guard whose
expert cannot predict it, and every downstream number would be measuring the
checkpoint's weakness rather than the router's design.

- [ ] **Step 8: Commit**

```bash
git add train/router.py train/calibrate_router.py train/tests/test_router.py \
        train/checkpoints/router_sigma.json
git commit -m "feat(train): expert bank and calibrated per-expert sigmas

All five experts go through in one batched forward pass, so the router
costs one network call per step rather than five.

The sigmas are measured on held-out fixed-guard episodes rather than
guessed, because the residual carries the model's own error as well as
wrong-guard error, and a guessed sigma yields a posterior that reads
converged when it is not."
```

---

### Task 8: Plan minimax over the plausible set

**Files:**
- Create: `train/robust.py`
- Create: `train/tests/test_robust_planner.py`
- Modify: `train/eval_task.py` (`PhysicsRollout`, `run_episode`, argparse)

**Interfaces:**
- Consumes: `GuardRouter`, `ExpertBank`, `load_sigmas`, `recover_u_g` (Tasks 5-7); `score_summary` from `eval_task.py`.
- Produces:
  - `PhysicsRollout.eval_batch(x_b, x_l, x_g, cand, guard_index=None)` — `None` keeps the constructor's guard, so every existing caller is unaffected.
  - `class RobustRollout(inner, indices)` with `eval_batch(x_b, x_l, x_g, cand)`, the signature the planner already expects.

- [ ] **Step 1: Write the failing test**

Create `train/tests/test_robust_planner.py`:

```python
"""The minimax wrapper must be inert when the posterior has converged."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


class _FakeRollout:
    """Stands in for PhysicsRollout: canned summaries per (guard, candidate)."""

    def __init__(self, table):
        self.table = table
        self.calls = []

    def eval_batch(self, x_b, x_l, x_g, cand, guard_index=None):
        self.calls.append(guard_index)
        return self.table[guard_index]


def _summary(final_bl, intercepted=None):
    return {
        "min_bl": final_bl,
        "min_gb": 1000.0,
        "final_bl": final_bl,
        "final_vbl": 0.0,
        "final_rel_r": np.array([final_bl, 0.0, 0.0]),
        "final_rel_v": np.array([0.0, 0.0, 0.0]),
        "captured_step": None,
        "intercepted_step": intercepted,
        "inside_steps": 0,
    }


def test_single_plausible_guard_is_passthrough():
    from eval_task import score_summary
    from robust import RobustRollout

    inner = _FakeRollout({0: [_summary(10.0), _summary(20.0)]})
    r = RobustRollout(inner, [0])
    out = r.eval_batch(None, None, None, np.zeros((2, 5, 3)))
    assert [score_summary(s) for s in out] == [
        score_summary(s) for s in inner.table[0]
    ]
    assert inner.calls == [0]


def test_worst_case_summary_is_selected_per_candidate():
    from eval_task import score_summary
    from robust import RobustRollout

    # Candidate 0 is safe under guard 0, fatal under guard 1; candidate 1 the
    # other way round. Minimax must judge each by the guard that kills it.
    inner = _FakeRollout({
        0: [_summary(5.0), _summary(5.0, intercepted=3)],
        1: [_summary(5.0, intercepted=3), _summary(5.0)],
    })
    r = RobustRollout(inner, [0, 1])
    out = r.eval_batch(None, None, None, np.zeros((2, 5, 3)))
    assert out[0]["intercepted_step"] == 3, "candidate 0 must be judged by guard 1"
    assert out[1]["intercepted_step"] == 3, "candidate 1 must be judged by guard 0"
    assert all(score_summary(s) < -1e4 for s in out)
```

- [ ] **Step 2: Run it to verify it fails**

Run: `python -m pytest train/tests/test_robust_planner.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'robust'`.

- [ ] **Step 3: Write the wrapper**

Create `train/robust.py`:

```python
"""Plan against the worst plausible guard, not the most likely one.

A posterior-weighted mixture was the obvious alternative and is wrong: the
mean of two guards' actions is a guard that exists in no episode, and the
planner can route into a trajectory neither real guard permits. Committing to
the MAP is best-case optimal and worst-case exactly the failure this system
exists to remove.

Once the posterior converges the plausible set is a singleton and this class
is a pure pass-through, so robustness costs nothing in steady state. It is
paid for only while identity is genuinely uncertain -- the early episode and
the window after a switch.
"""
from __future__ import annotations


class RobustRollout:
    """Wraps a rollout object, scoring each candidate by its worst guard."""

    def __init__(self, inner, indices):
        if not indices:
            raise ValueError("the plausible set must never be empty")
        self.inner = inner
        self.indices = list(indices)

    def eval_batch(self, x_b, x_l, x_g, cand):
        from eval_task import score_summary

        per_guard = [
            self.inner.eval_batch(x_b, x_l, x_g, cand, guard_index=i)
            for i in self.indices
        ]
        if len(per_guard) == 1:
            return per_guard[0]
        return [
            min((g[j] for g in per_guard), key=score_summary)
            for j in range(len(per_guard[0]))
        ]
```

- [ ] **Step 4: Let `PhysicsRollout` evaluate a chosen guard**

In `train/eval_task.py`, in `PhysicsRollout.__init__`, after
`self.onehot = torch.as_tensor(onehot)`:

```python
        self.onehot_eye = torch.eye(len(GUARD_POLICIES), dtype=torch.float32)
        from router import ExpertBank

        self.bank = ExpertBank(ckpt)
```

Change the `_rollout` signature and its one-hot row:

```python
    @torch.no_grad()
    def _rollout(self, x_b, x_l, x_g, u_seq, guard_index=None):
        """u_seq: (pop, H, 3) tensor float64. Yields (xb, xl, xg) per step."""
        pop = u_seq.shape[0]
        xb = torch.as_tensor(np.asarray(x_b), dtype=torch.float64).repeat(pop, 1)
        xl = torch.as_tensor(np.asarray(x_l), dtype=torch.float64).repeat(pop, 1)
        xg = torch.as_tensor(np.asarray(x_g), dtype=torch.float64).repeat(pop, 1)
        row = self.onehot if guard_index is None else self.onehot_eye[guard_index]
        onehot = row.repeat(pop, 1)
```

The remainder of `_rollout` is unchanged. Change `eval_batch` to accept and
forward the argument:

```python
    @torch.no_grad()
    def eval_batch(self, x_b, x_l, x_g, cand: np.ndarray, guard_index=None) -> list[dict]:
```

and its loop header:

```python
        for xb, xl, xg in self._rollout(x_b, x_l, x_g, u_seq, guard_index):
```

- [ ] **Step 5: Add the argparse options**

In `train/eval_task.py`, beside the other options:

```python
    ap.add_argument("--router", choices=["oracle", "map", "robust"], default="oracle",
                    help="oracle: ground-truth guard one-hot (upper bound). "
                         "map: router argmax. robust: minimax over the plausible set.")
    ap.add_argument("--router-sigma", default="checkpoints/router_sigma.json")
    ap.add_argument("--router-switch-rate", type=float, default=1.0 / 40.0)
    ap.add_argument("--router-threshold", type=float, default=0.05)
```

and, immediately after `args = ap.parse_args()`, reject the one combination
that cannot work:

```python
    # The router's experts ARE the physics model's GuardNet heads: it reads
    # them off `PhysicsRollout.bank`. `ModelRollout` (--model-type delta) has
    # no such attribute, so the combination below would build the router, plan
    # with it, and only then die with an AttributeError partway through the
    # first executed step. Reject it here, where the message can say why.
    if args.router != "oracle" and args.model_type != "physics":
        ap.error(
            f"--router {args.router} requires --model-type physics; the router's "
            "experts are the physics world model's guard heads, which the delta "
            "model does not have"
        )
```

`--model-type` defaults to `delta`, so without this guard the documented
`--router robust` invocation fails mid-episode rather than at the CLI.

- [ ] **Step 6: Wire the router into the episode loop**

At the top of `train/eval_task.py`:

```python
from robust import RobustRollout
```

In `run_episode`, after `env.reset(seed)` and after `a_d, b_d` are obtained:

```python
    router = None
    if args.router != "oracle" and planner != "sim":
        from dataset import GUARD_POLICIES
        from router import GuardRouter, load_sigmas

        router = GuardRouter(
            n_guards=len(GUARD_POLICIES),
            sigmas=load_sigmas(args.router_sigma, GUARD_POLICIES),
            switch_rate=args.router_switch_rate,
            dt=DT,
        )
```

Inside the `while True:` loop, after `x_b, x_l, x_g, _t = env.state()` and
before the planner runs, choose what to plan against. Note this only *reads*
the belief — the belief is updated in the execution loop below, once per
executed step:

```python
        if router is not None:
            idx = (
                [router.map_index]
                if args.router == "map"
                else router.plausible(args.router_threshold)
            )
            planning_rollout = RobustRollout(model_rollout, idx)
        else:
            planning_rollout = model_rollout
```

and change the model branch's `eval_batch` from `model_rollout.eval_batch(...)`
to:

```python
            eval_batch = lambda cand: planning_rollout.eval_batch(x_b, x_l, x_g, cand)
```

Then update the belief inside the execution loop, **once per executed step**:

```python
        for u in seq[:replan]:
            if ecbf is not None:
                xb_now, _, xg_now, _ = env.state()
                u = ecbf.filter(u, xb_now, xg_now)
            if router is not None:
                xb_k, xl_k, xg_k, _ = env.state()
            r = env.step(np.asarray(u).tolist())
            if router is not None:
                from router import recover_u_g

                _, _, xg_next, _ = env.state()
                # u_G(k) is recovered from the step k -> k+1, and the experts
                # are evaluated at state k -- the state the Guard actually
                # acted on. Evaluating them at state k+1 instead would compare
                # an action against predictions made one step late, and would
                # disagree with the convention Task 7 calibrated the sigmas
                # under (steps[i]'s state paired with steps[i+1]'s u_g). The
                # residuals would inflate for every expert at once, so the
                # posterior would read under-confident and nothing would fail
                # loudly enough to notice.
                u_obs = recover_u_g(xg_k, xg_next, a_d, b_d)
                router.update(
                    u_obs,
                    model_rollout.bank.predict(np.concatenate([xb_k, xl_k, xg_k])),
                )
            if r["done"]:
                outcome = r["outcome"]
                break
```

The router therefore sees every 0.2 s observation, not one in `replan`. Feeding
it one in five would hand it a fifth of the evidence and make the latency
numbers in Task 9 meaningless.

Give `PhysicsRollout` the expert bank it now needs, at the end of its
`__init__`:

```python
        from router import ExpertBank

        self.bank = ExpertBank(ckpt)
```

- [ ] **Step 7: Verify the three arms run**

Run:
```bash
cd train
python eval_task.py --ckpt checkpoints/v2_guard5.pt --guard lqdg --episodes 3 --router oracle
python eval_task.py --ckpt checkpoints/v2_guard5.pt --guard lqdg --episodes 3 --router map
python eval_task.py --ckpt checkpoints/v2_guard5.pt --guard lqdg --episodes 3 --router robust
cd ..
```
Expected: all three complete without a traceback and report a capture rate.
With a fixed guard, `oracle` and `robust` should be close, because the posterior
converges quickly and the plausible set becomes a singleton. A large gap means
the sigmas are miscalibrated — return to Task 7 rather than adjusting the
planner.

- [ ] **Step 8: Run the Python suite**

Run: `python -m pytest train/tests -v`
Expected: PASS.

- [ ] **Step 9: Commit**

```bash
git add train/robust.py train/eval_task.py train/tests/test_robust_planner.py
git commit -m "feat(train): plan minimax over the plausible guards

The planner no longer needs to be told which guard it faces. It infers a
posterior from the exactly-recovered guard action and scores each CEM
candidate by its worst plausible guard.

Once the posterior converges the plausible set is a singleton and the
wrapper is a pass-through, so the robustness is paid for only while
identity is genuinely uncertain -- the early episode and the window after
a switch, exactly when committing wrongly gets the Bandit intercepted."
```

---

### Task 9: Measure it

**Files:**
- Create: `train/eval_router.py`
- Modify: `train/README.md`

**Interfaces:**
- Consumes: everything above.
- Produces: switch-detection latency distribution, and the three-arm comparison.

- [ ] **Step 1: Write the harness**

Create `train/eval_router.py`:

```python
"""Switch-detection latency for the guard-identity router.

Latency is reported as a distribution, not a mean. The tail is what kills
episodes: one slow re-acquisition after a switch is an interception, and a
good average hides it.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from dataset import GUARD_POLICIES
from router import ExpertBank, GuardRouter, load_sigmas, recover_u_g


def detection_latency(episode, bank, router, a_d, b_d):
    """Steps from each switch until the MAP is correct and confident."""
    router.reset()
    steps = episode["steps"]
    pending = [(s["t"], s["policy"]) for s in episode.get("guard_switches", [])]
    out = []
    armed_at = None
    target = None

    for i in range(len(steps) - 1):
        s, nxt = steps[i], steps[i + 1]
        state = np.concatenate([s["x_b"], s["x_l"], s["x_g"]])
        router.update(recover_u_g(s["x_g"], nxt["x_g"], a_d, b_d), bank.predict(state))

        while pending and nxt["t"] >= pending[0][0]:
            armed_at, target = i, pending.pop(0)[1]

        if target is not None:
            idx = GUARD_POLICIES.index(target)
            if router.map_index == idx and router.belief[idx] > 0.9:
                out.append(i - armed_at)
                target = None
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="../data_router_switch")
    ap.add_argument("--ckpt", default="checkpoints/v2_guard5.pt")
    ap.add_argument("--sigma", default="checkpoints/router_sigma.json")
    ap.add_argument("--switch-rate", type=float, default=1.0 / 40.0)
    ap.add_argument("--max-episodes", type=int, default=50)
    args = ap.parse_args()

    import lbg

    _env = lbg.Env()
    a_d, b_d = np.asarray(_env.a_d), np.asarray(_env.b_d)
    bank = ExpertBank(args.ckpt)
    router = GuardRouter(
        len(GUARD_POLICIES),
        load_sigmas(args.sigma, GUARD_POLICIES),
        switch_rate=args.switch_rate,
    )

    lats: list[int] = []
    n_switches = 0
    for fpath in sorted(Path(args.data).glob("episodes_*.jsonl")):
        with open(fpath) as fh:
            for k, line in enumerate(fh):
                if k >= args.max_episodes:
                    break
                ep = json.loads(line)
                n_switches += len(ep.get("guard_switches", []))
                lats += detection_latency(ep, bank, router, a_d, b_d)

    if not lats:
        raise SystemExit("no switches detected; is --data a switching run?")
    a = np.array(lats)
    print(f"switches: {n_switches}, detected: {len(a)} "
          f"({100.0 * len(a) / max(n_switches, 1):.1f}%)")
    print(f"latency steps    median {np.median(a):.0f}  "
          f"p90 {np.percentile(a, 90):.0f}  max {a.max():.0f}")
    print(f"latency seconds  median {np.median(a) * 0.2:.2f}  "
          f"p90 {np.percentile(a, 90) * 0.2:.2f}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Run it**

Run:
```bash
cd train && python eval_router.py --data ../data_router_switch \
    --ckpt checkpoints/v2_guard5.pt --sigma checkpoints/router_sigma.json; cd ..
```
Expected: a detected fraction above 90% and a median latency in the low tens of
steps.

A detected fraction well below 90% means either the sigmas are wrong or some
guard pairs are genuinely indistinguishable in the sampled geometry. Find out
which by printing the confusion between the true and inferred guard before
concluding the filter is broken — indistinguishable guards are a fact about the
policies, not a defect in the router, and the minimax exists precisely to
survive them.

- [ ] **Step 3: Compare the three arms**

Run:
```bash
cd train
for arm in oracle map robust; do
  echo "=== $arm ==="
  python eval_task.py --ckpt checkpoints/v2_guard5.pt --guard all --episodes 20 --router $arm
done
cd ..
```
Record capture and intercept rates per arm. The two numbers that matter are
`robust` vs `map` on switching episodes (the benefit) and `robust` vs `oracle`
on fixed-guard episodes (the robustness tax, which should be near zero).

- [ ] **Step 4: Document the results**

Add a "Guard-identity router" section to `train/README.md` recording the three
arms, the measured latency distribution, the robustness tax, and the exact
commands above.

- [ ] **Step 5: Commit**

```bash
git add train/eval_router.py train/README.md
git commit -m "feat(train): measure switch-detection latency and the robustness tax

Latency is a distribution, not a mean: one slow re-acquisition after a
switch is an interception, and an average hides it."
```

---

## Done when

- `cargo test --release` passes, and `no_switches_is_inert` proves the env changes are inert by default.
- `python -m pytest train/tests -v` passes.
- `train/checkpoints/router_sigma.json` holds a positive, sub-`U_SCALE` sigma per guard.
- `train/eval_router.py` reports a detected fraction above 90%.
- The three arms' capture rates are recorded in `train/README.md`.
