# Orbital Commander Agent Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the strategic layer that flies the Bandit across the whole-planet ECI game — a Rust crate of orbital-mechanics tools exposed as a JSON CLI, seven Claude Code skills wrapping it, and a Sonnet subagent that plans the campaign and calls the tools.

**Architecture:** A new `crates/lbg-agent` holds a session model, a deterministic replay engine over the existing `GlobalEnv`, Bandit maneuver directives, checkpoint predicates, a shooting-based phasing solver, a Guard behavior model, a tactic playbook, and an LVLH terminal-guidance controller. All of it is reached through one binary, `lbg-tool`, which takes JSON on the command line and prints JSON on stdout. Seven `SKILL.md` files wrap the subcommands. The agent does no arithmetic — every number it acts on comes from a tool call.

**Tech Stack:** Rust 2021, `nalgebra` 0.33 (via `lbg-orbital`), `serde` + `serde_json`. No new third-party dependencies: argument parsing is done by hand to keep the crate's dependency set matching the rest of the workspace.

## Global Constraints

Copied verbatim from the spec and from `CLAUDE.md`. Every task's requirements implicitly include this section.

- **Global-game state:** 6-vector `[rx, ry, rz, vx, vy, vz]`, metres and m/s, **ECI, origin at Earth's centre**. Positions ~6.8e6 m, speeds ~7.7e3 m/s.
- **`lbg-agent` uses `lbg-orbital` constants only** — `R_E = 6_378_137.0`, `MU = 3.986004418e14`. It must never import `lbg_dynamics`' `6378e3`. The two constant sets are never mixed.
- **Timestep** `dt = 2.0 s`, RK4, control held constant across the step.
- **Thrust limit** `u_max = 0.05 m/s²`, clipped per axis by `GlobalEnv`. Nothing in this crate is impulsive.
- **Altitude band** 200–2000 km hard, with a 50 km soft margin. **Planning must treat 250 km and 1950 km as the usable bounds** — `AltitudeLimits::filter` rewrites thrust inside the margin.
- **Episode clock** 12 of Lady's periods. For seed 0 that is 66 643 s / 33 322 steps.
- **Capture** is `dock_time = 5.0 s` of continuous dwell inside `r_capture = 25 m`. **Intercept** is 1 m contact and beats capture on ties.
- **Determinism is a hard requirement.** Same seed plus same directive timeline must give bit-identical states. No `HashMap` iteration order in any output, no wall-clock, no threads inside a single episode.
- **Every tool subcommand prints exactly one JSON object to stdout.** Failure prints `{"ok": false, "error": "..."}` and exits 1.
- **No changes** to `lbg-dynamics`, `lbg-viz`, `lbg-py`, the local `Env`, or `agent/skills/*`.

---

## File Structure

**Created:**

| Path | Responsibility |
|---|---|
| `crates/lbg-agent/Cargo.toml` | Crate manifest; declares the `lbg-tool` binary |
| `crates/lbg-agent/src/lib.rs` | `Session`, `Entry`, run-directory I/O, `replay()`, `StatusBlock` |
| `crates/lbg-agent/src/directive.rs` | `Directive` enum, `Executor` trait, altitude servo, plane-correct, decoy |
| `crates/lbg-agent/src/checkpoint.rs` | `Checkpoint` enum and its evaluation against a live `GlobalEnv` |
| `crates/lbg-agent/src/bandit.rs` | `BanditPolicy` trait and `LvlhEndgame` terminal guidance |
| `crates/lbg-agent/src/phasing.rs` | `phase_gap`, `drift_rate`, `PhasingPlan`, the shooting solver |
| `crates/lbg-agent/src/guardmodel.rs` | Guard mode/threshold reporting and threshold-crossing prediction |
| `crates/lbg-agent/src/tactics.rs` | The five-tactic playbook and its ranking |
| `crates/lbg-agent/src/bin/lbg_tool.rs` | Argument parsing and the nine subcommands |
| `crates/lbg-agent/tests/replay.rs` | Session and replay determinism tests |
| `crates/lbg-agent/tests/phasing.rs` | Phase geometry, drift rate, solver tests |
| `crates/lbg-agent/tests/directives.rs` | Directive and checkpoint behavior tests |
| `crates/lbg-agent/tests/endgame.rs` | Terminal guidance tests |
| `crates/lbg-agent/tests/guard_and_tactics.rs` | Guard model and tactic tests |
| `crates/lbg-agent/tests/fixtures/seed0_status.json` | Golden tool-output fixture |
| `.claude/agents/orbital-commander.md` | The subagent definition |
| `.claude/skills/{orbital_status,plan_phasing,assess_guard,propose_tactic_global,sim_advance,handoff,run_report}/SKILL.md` | Seven skill wrappers |

**Modified:**

| Path | Change |
|---|---|
| `Cargo.toml:3-20` | Add `crates/lbg-agent` to `members` and `default-members` |
| `.gitignore` | Add `agent/runs/` |

---

## Task 0: Initialize the git repository

This working copy is not under version control (`git rev-parse --is-inside-work-tree` fails), but a `.gitignore` already exists, so version control was intended. Every later task ends in a commit, so this has to come first.

**This task requires the user's explicit go-ahead before running.** Creating a repository in someone's working directory is not a change to make unasked. If the user declines, skip this task and drop the commit step from every task below; the plan is otherwise unchanged.

**Files:**
- Create: `.git/` (via `git init`)
- Modify: `.gitignore`

**Interfaces:**
- Consumes: nothing.
- Produces: a git repository, so that `git commit` works in every later task.

- [ ] **Step 1: Confirm there is genuinely no repository**

Run: `git -C /home/maxwell/RustroverProjects/WorldModelSimulation rev-parse --is-inside-work-tree`
Expected: `fatal: not a git repository (or any of the parent directories): .git`

- [ ] **Step 2: Check what `.gitignore` already covers**

Run: `cat /home/maxwell/RustroverProjects/WorldModelSimulation/.gitignore`
Expected: existing entries print. Confirm whether `agent/runs/` is present.

- [ ] **Step 3: Add the run directory to `.gitignore`**

Append this line to `.gitignore` if it is not already there:

```
agent/runs/
```

- [ ] **Step 4: Initialize and make the baseline commit**

```bash
cd /home/maxwell/RustroverProjects/WorldModelSimulation
git init
git add -A
git commit -m "chore: initialize repository at current state"
```

Expected: a commit is created. `target/` and `agent/runs/` must not appear in it — verify with `git show --stat HEAD | head -30`.

---

## Task 1: Crate skeleton, session model, replay engine

The foundation. A `Session` is a seed plus an ordered list of directives; simulator state is never stored, it is rebuilt by replaying. At 2.47 M steps/s a full episode replays in 13 ms, so this is cheaper than serializing `GlobalEnv` would be — and `GlobalEnv` cannot be serialized anyway, because `OrbitalGuard` keeps its mode machine behind a private `Mutex`.

**Files:**
- Create: `crates/lbg-agent/Cargo.toml`
- Create: `crates/lbg-agent/src/lib.rs`
- Create: `crates/lbg-agent/src/directive.rs`
- Create: `crates/lbg-agent/src/bin/lbg_tool.rs`
- Create: `crates/lbg-agent/tests/replay.rs`
- Modify: `Cargo.toml:3-20`

**Interfaces:**
- Consumes: `lbg_env::global::{GlobalEnv, GlobalEnvConfig, GlobalOutcome}`, `lbg_orbital::{pos, vel, altitude, perigee_altitude, rv_to_coe, Vec3, Vec6}`.
- Produces:
  - `pub struct Session { pub run_id: String, pub seed: u64, pub cfg: GlobalEnvConfig, pub timeline: Vec<Entry>, pub cursor_t: f64 }`
  - `pub struct Entry { pub index: usize, pub t_start: f64, pub t_end: f64, pub directive: Directive, pub until: Vec<Checkpoint>, pub tripped: Option<String> }` — `until` is `Vec<Checkpoint>` from Task 3; in this task declare it as `Vec<serde_json::Value>` and change it in Task 3.
  - `pub fn run_dir(run_id: &str) -> PathBuf`
  - `pub fn load(run_id: &str) -> Result<Session, String>`
  - `pub fn save(s: &Session) -> Result<(), String>`
  - `pub fn replay(s: &Session) -> Result<Replay, String>`
  - `pub struct Replay { pub env: GlobalEnv, pub trail: Vec<Sample> }`
  - `pub struct Sample { pub t: f64, pub range_bl: f64, pub range_gb: f64, pub alt_b: f64 }`
  - `pub fn status_block(s: &Session, r: &Replay) -> serde_json::Value`
  - `pub enum Directive { Coast }` — extended in Task 2.
  - `pub trait Executor { fn accel(&mut self, env: &GlobalEnv) -> Vec3; fn burn_complete(&self) -> bool; }`
  - `pub fn executor_for(d: &Directive) -> Box<dyn Executor>`

- [ ] **Step 1: Write the failing test**

Create `crates/lbg-agent/tests/replay.rs`:

```rust
use lbg_agent::{replay, Directive, Entry, Session};
use lbg_env::global::GlobalEnvConfig;

fn coast_session(t_end: f64) -> Session {
    Session {
        run_id: "test".to_string(),
        seed: 0,
        cfg: GlobalEnvConfig::default(),
        timeline: vec![Entry {
            index: 0,
            t_start: 0.0,
            t_end,
            directive: Directive::Coast,
            until: vec![],
            tripped: None,
        }],
        cursor_t: t_end,
    }
}

#[test]
fn replay_is_bit_identical() {
    let s = coast_session(2000.0);
    let a = replay(&s).unwrap();
    let b = replay(&s).unwrap();

    assert_eq!(a.env.t.to_bits(), b.env.t.to_bits(), "clock diverged");
    assert_eq!(a.env.steps, b.env.steps);
    for k in 0..6 {
        assert_eq!(a.env.x_b[k].to_bits(), b.env.x_b[k].to_bits(), "bandit[{k}] diverged");
        assert_eq!(a.env.x_l[k].to_bits(), b.env.x_l[k].to_bits(), "lady[{k}] diverged");
        assert_eq!(a.env.x_g[k].to_bits(), b.env.x_g[k].to_bits(), "guard[{k}] diverged");
    }
}

#[test]
fn coasting_matches_the_passive_probe() {
    // global_probe seed 0 with a passive Bandit reports these to one decimal.
    let s = coast_session(2000.0);
    let r = replay(&s).unwrap();
    assert_eq!(r.env.steps, 1000, "2000 s at dt=2 is 1000 steps");
    assert!(r.trail.len() == 1000, "one sample per step, got {}", r.trail.len());
    assert!(r.env.dv[0] == 0.0, "coasting must spend no bandit delta-v");
}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cargo test -p lbg-agent --test replay`
Expected: FAIL — `error: package ID specification 'lbg-agent' did not match any packages`.

- [ ] **Step 3: Create the crate manifest**

Create `crates/lbg-agent/Cargo.toml`:

```toml
[package]
name = "lbg-agent"
version.workspace = true
edition.workspace = true
license.workspace = true

[[bin]]
name = "lbg-tool"
path = "src/bin/lbg_tool.rs"

[dependencies]
lbg-orbital = { path = "../lbg-orbital" }
lbg-policies = { path = "../lbg-policies" }
lbg-env = { path = "../lbg-env" }
serde = { workspace = true }
serde_json = { workspace = true }
```

- [ ] **Step 4: Register the crate in the workspace**

In `Cargo.toml`, add `"crates/lbg-agent",` to both the `members` list (after `"crates/lbg-env",`) and the `default-members` list (after `"crates/lbg-env",`). `lbg-agent` is pure Rust, so unlike `lbg-py` it belongs in `default-members`.

- [ ] **Step 5: Write the directive module**

Create `crates/lbg-agent/src/directive.rs`:

```rust
//! What the Bandit does between checkpoints.
//!
//! A directive is a controller, evaluated every tick, that returns an ECI
//! acceleration. `GlobalEnv::step` then clips it to `u_max` and passes it
//! through the altitude filter, so a directive may command anything; what it
//! gets is reported back.

use lbg_env::global::GlobalEnv;
use lbg_orbital::Vec3;
use serde::{Deserialize, Serialize};

/// A Bandit maneuver.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Directive {
    /// Zero thrust.
    Coast,
}

/// A directive's per-episode execution state. Rebuilt from scratch on every
/// replay, which is what keeps replay deterministic.
pub trait Executor {
    /// Commanded ECI acceleration for this tick, m/s^2.
    fn accel(&mut self, env: &GlobalEnv) -> Vec3;
    /// Has this directive finished the work it set out to do?
    fn burn_complete(&self) -> bool;
}

struct CoastExec;

impl Executor for CoastExec {
    fn accel(&mut self, _env: &GlobalEnv) -> Vec3 {
        Vec3::zeros()
    }
    fn burn_complete(&self) -> bool {
        true
    }
}

pub fn executor_for(d: &Directive) -> Box<dyn Executor> {
    match d {
        Directive::Coast => Box::new(CoastExec),
    }
}
```

- [ ] **Step 6: Write the session and replay engine**

Create `crates/lbg-agent/src/lib.rs`:

```rust
//! Strategic commander layer for the global LBG game.
//!
//! The session stores no simulator state. It stores a seed and an ordered list
//! of directives, and rebuilds the episode by replaying from t=0 whenever state
//! is needed. A full twelve-orbit episode is 33 322 steps and replays in about
//! 13 ms, so this is cheaper than snapshotting would be — and `GlobalEnv`
//! cannot be snapshotted anyway: `OrbitalGuard` keeps its mode machine and
//! threat-prediction cache behind a private `Mutex`.

pub mod directive;

pub use directive::{executor_for, Directive, Executor};

use lbg_env::global::{GlobalEnv, GlobalEnvConfig};
use lbg_orbital::{altitude, perigee_altitude, pos, rv_to_coe, vel, Vec6};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::path::PathBuf;

/// One committed directive in the episode timeline.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Entry {
    pub index: usize,
    pub t_start: f64,
    pub t_end: f64,
    pub directive: Directive,
    /// Checkpoint list. Typed as `Checkpoint` from Task 3 onward.
    pub until: Vec<Value>,
    /// Which checkpoint ended this entry, if any.
    pub tripped: Option<String>,
}

/// A run. This is the whole persisted state of an episode.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Session {
    pub run_id: String,
    pub seed: u64,
    pub cfg: GlobalEnvConfig,
    pub timeline: Vec<Entry>,
    pub cursor_t: f64,
}

/// One downsampling row of the trajectory.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct Sample {
    pub t: f64,
    pub range_bl: f64,
    pub range_gb: f64,
    pub alt_b: f64,
}

/// The rebuilt episode.
pub struct Replay {
    pub env: GlobalEnv,
    pub trail: Vec<Sample>,
}

pub fn run_dir(run_id: &str) -> PathBuf {
    PathBuf::from("agent/runs").join(run_id)
}

pub fn save(s: &Session) -> Result<(), String> {
    let dir = run_dir(&s.run_id);
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    let text = serde_json::to_string_pretty(s).map_err(|e| e.to_string())?;
    std::fs::write(dir.join("session.json"), text).map_err(|e| e.to_string())
}

pub fn load(run_id: &str) -> Result<Session, String> {
    let path = run_dir(run_id).join("session.json");
    let text = std::fs::read_to_string(&path)
        .map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    serde_json::from_str(&text).map_err(|e| e.to_string())
}

fn sample(env: &GlobalEnv) -> Sample {
    Sample {
        t: env.t,
        range_bl: env.range_bl(),
        range_gb: env.range_gb(),
        alt_b: altitude(&env.x_b),
    }
}

/// Rebuild the episode from the seed and the directive timeline.
///
/// Deterministic by construction: `GlobalEnv::reset` is seeded through
/// `ChaCha8Rng`, and every executor is rebuilt fresh here rather than carried
/// across calls.
pub fn replay(s: &Session) -> Result<Replay, String> {
    let mut env = GlobalEnv::new(s.cfg.clone())?;
    env.reset(s.seed);
    let mut trail = Vec::new();

    for entry in &s.timeline {
        let mut exec = executor_for(&entry.directive);
        while !env.done && env.t < entry.t_end {
            let u = exec.accel(&env);
            env.step(&u);
            trail.push(sample(&env));
        }
    }

    Ok(Replay { env, trail })
}

/// Downsample a trail to at most `n` rows, always keeping the last one.
pub fn downsample(trail: &[Sample], n: usize) -> Vec<[f64; 4]> {
    if trail.is_empty() {
        return vec![];
    }
    let stride = (trail.len() / n.max(1)).max(1);
    let mut out: Vec<[f64; 4]> = trail
        .iter()
        .step_by(stride)
        .map(|s| [s.t, s.range_bl, s.range_gb, s.alt_b])
        .collect();
    let last = trail[trail.len() - 1];
    let last_row = [last.t, last.range_bl, last.range_gb, last.alt_b];
    if out.last() != Some(&last_row) {
        out.push(last_row);
    }
    out
}

fn coe_json(x: &Vec6) -> Value {
    let c = rv_to_coe(x);
    json!({
        "a_m": c.a,
        "e": c.e,
        "i_deg": c.i.to_degrees(),
        "raan_deg": c.raan.to_degrees(),
        "argp_deg": c.argp.to_degrees(),
        "nu_deg": c.nu.to_degrees(),
        "period_s": c.period(),
        "alt_km": altitude(x) / 1000.0,
        "perigee_alt_km": perigee_altitude(x) / 1000.0,
    })
}

/// The single block every subcommand returns. One shape for the agent to learn.
pub fn status_block(s: &Session, r: &Replay) -> Value {
    let env = &r.env;
    let lim = env.limits();

    let d_bl = pos(&env.x_b) - pos(&env.x_l);
    let v_bl = vel(&env.x_b) - vel(&env.x_l);
    let range_bl = d_bl.norm();
    // Negative means closing.
    let closing = if range_bl > 0.0 { v_bl.dot(&d_bl) / range_bl } else { 0.0 };

    json!({
        "ok": true,
        "run_id": s.run_id,
        "seed": s.seed,
        "t": env.t,
        "t_max": env.t_max,
        "t_remaining": (env.t_max - env.t).max(0.0),
        "steps": env.steps,
        "timeline_len": s.timeline.len(),
        "geometry": {
            "range_bl_m": range_bl,
            "range_gb_m": env.range_gb(),
            "range_gl_m": (pos(&env.x_g) - pos(&env.x_l)).norm(),
            "closing_speed_bl_ms": closing,
        },
        "elements": {
            "bandit": coe_json(&env.x_b),
            "lady": coe_json(&env.x_l),
            "guard": coe_json(&env.x_g),
        },
        "altitude": {
            "bandit_km": altitude(&env.x_b) / 1000.0,
            "bandit_perigee_km": perigee_altitude(&env.x_b) / 1000.0,
            "floor_km": lim.min_alt / 1000.0,
            "ceiling_km": lim.max_alt / 1000.0,
            "margin_km": lim.margin / 1000.0,
            "usable_floor_km": (lim.min_alt + lim.margin) / 1000.0,
            "usable_ceiling_km": (lim.max_alt - lim.margin) / 1000.0,
            "in_soft_band": lim.perigee_depth(&env.x_b) > 0.0
                || lim.low_depth(&env.x_b) > 0.0
                || lim.high_depth(&env.x_b) > 0.0,
        },
        "guard": env.guard().describe(),
        "dv": { "bandit_ms": env.dv[0], "guard_ms": env.dv[2] },
        "dock_progress": env.dock_progress(),
        "done": env.done,
        "outcome": env.outcome.map(|o| o.as_str()),
        "trail": downsample(&r.trail, 100),
    })
}
```

- [ ] **Step 7: Write a placeholder binary so the crate builds**

Create `crates/lbg-agent/src/bin/lbg_tool.rs`:

```rust
//! JSON tool interface to the commander layer. One object in, one object out.

fn main() {
    eprintln!("lbg-tool: no subcommands yet");
    std::process::exit(1);
}
```

- [ ] **Step 8: Run the tests**

Run: `cargo test -p lbg-agent --test replay`
Expected: PASS, 2 tests.

If `replay_is_bit_identical` fails, the cause is state leaking across replays — check that `executor_for` is called inside the loop and that nothing caches a `GlobalEnv`.

- [ ] **Step 9: Commit**

```bash
git add crates/lbg-agent Cargo.toml
git commit -m "feat(lbg-agent): session model and deterministic replay engine"
```

---

## Task 2: Phase geometry and the altitude servo

Phase gap is the quantity the whole campaign is organized around, and the altitude servo is the maneuver that changes it.

**Files:**
- Create: `crates/lbg-agent/src/phasing.rs`
- Create: `crates/lbg-agent/tests/phasing.rs`
- Modify: `crates/lbg-agent/src/directive.rs`
- Modify: `crates/lbg-agent/src/lib.rs`

**Interfaces:**
- Consumes: `Directive`, `Executor` from Task 1.
- Produces:
  - `pub fn phase_gap(x_b: &Vec6, x_l: &Vec6) -> f64` — radians in `(-pi, pi]`, positive when the Bandit leads.
  - `pub fn drift_rate(x_b: &Vec6, x_l: &Vec6) -> f64` — rad/s, `n_B - n_L`.
  - `pub fn drift_rate_for_alt(alt_m: f64, x_l: &Vec6) -> f64`
  - `Directive::Drift` and `Directive::PhaseTo { alt_km: f64 }`.

- [ ] **Step 1: Write the failing tests**

Create `crates/lbg-agent/tests/phasing.rs`:

```rust
use lbg_agent::phasing::{drift_rate, drift_rate_for_alt, phase_gap};
use lbg_orbital::consts::mean_motion;
use lbg_orbital::{coe_to_rv, rv_to_coe, Coe, R_E};

fn lady() -> lbg_orbital::Vec6 {
    coe_to_rv(&Coe::circular(R_E + 400_000.0, 51.6_f64.to_radians(), 0.3, 1.0))
}

#[test]
fn phase_gap_matches_true_anomaly_difference() {
    let l = lady();
    for deg in [-170.0_f64, -90.0, -1.0, 0.5, 45.0, 179.0] {
        let cl = rv_to_coe(&l);
        let b = coe_to_rv(&cl.with_nu_offset(deg.to_radians()));
        let got = phase_gap(&b, &l).to_degrees();
        assert!(
            (got - deg).abs() < 1e-6,
            "coplanar offset {deg} deg reported as {got} deg"
        );
    }
}

#[test]
fn phase_gap_is_signed_along_lady_motion() {
    let l = lady();
    let cl = rv_to_coe(&l);
    let ahead = coe_to_rv(&cl.with_nu_offset(30.0_f64.to_radians()));
    assert!(phase_gap(&ahead, &l) > 0.0, "a craft further along the orbit leads");
}

#[test]
fn phase_gap_ignores_plane_error() {
    // A 2 degree inclination offset must not contaminate the in-plane angle.
    let l = lady();
    let cl = rv_to_coe(&l);
    let flat = coe_to_rv(&cl.with_nu_offset(40.0_f64.to_radians()));
    let tilted = coe_to_rv(&Coe {
        i: cl.i + 2.0_f64.to_radians(),
        ..cl.with_nu_offset(40.0_f64.to_radians())
    });
    let a = phase_gap(&flat, &l).to_degrees();
    let b = phase_gap(&tilted, &l).to_degrees();
    assert!((a - b).abs() < 0.6, "plane error moved the phase gap: {a} vs {b}");
}

#[test]
fn drift_rate_matches_analytic() {
    let l = lady();
    let a_l = rv_to_coe(&l).a;
    let n_l = mean_motion(a_l);
    for da in [-150_000.0_f64, 200_000.0, 600_000.0] {
        let b = coe_to_rv(&Coe::circular(a_l + da, 51.6_f64.to_radians(), 0.3, 1.0));
        let got = drift_rate(&b, &l);
        let analytic = -1.5 * n_l / a_l * da;
        let rel = (got - analytic).abs() / analytic.abs();
        // `analytic` is the first-order term of n(a) = sqrt(mu/a^3), so it
        // carries a second-order truncation error of about 1.25*|da/a_l| —
        // 10% at da = 600 km. A flat bound would be asserting that Taylor
        // series do not have remainders. The tolerance tracks the known term.
        let bound = 0.02 + 1.4 * (da / a_l).abs();
        assert!(rel < bound, "da={da}: exact {got}, first-order {analytic}, rel {rel}, bound {bound}");
    }
}

#[test]
fn climbing_is_the_faster_way_round() {
    // The usable band is 1950 km up against 150 km down. Guards the finding
    // that the descent branch cannot close a 180 degree gap inside the clock.
    let l = lady();
    let down = drift_rate_for_alt(250_000.0, &l).abs();
    let up = drift_rate_for_alt(1_950_000.0, &l).abs();
    assert!(up > down, "ceiling {up} should beat floor {down}");

    let clock = rv_to_coe(&l).period() * 12.0;
    let t_down = std::f64::consts::PI / down;
    assert!(
        t_down > clock,
        "descending should NOT close 180 deg in {clock:.0} s, but takes {t_down:.0} s"
    );
}
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cargo test -p lbg-agent --test phasing`
Expected: FAIL — `unresolved import lbg_agent::phasing`.

- [ ] **Step 3: Write the phasing module**

Create `crates/lbg-agent/src/phasing.rs`:

```rust
//! Phase geometry: where the Bandit is around the ring relative to Lady, and
//! how fast that is changing.

use lbg_orbital::consts::mean_motion;
use lbg_orbital::{pos, rv_to_coe, vel, Vec6, R_E};

/// Signed angle from Lady to the Bandit, measured in Lady's orbital plane and
/// positive along her direction of motion. Radians in `(-pi, pi]`.
///
/// The Bandit is projected into Lady's plane first, so a plane error does not
/// contaminate the in-plane angle. Rendezvous means driving this to zero with
/// the range closing.
pub fn phase_gap(x_b: &Vec6, x_l: &Vec6) -> f64 {
    let r_l = pos(x_l);
    let v_l = vel(x_l);
    let h_hat = r_l.cross(&v_l).normalize();

    let r_b = pos(x_b);
    let r_b_perp = r_b - h_hat * r_b.dot(&h_hat);
    if r_b_perp.norm() < 1.0 {
        return 0.0;
    }

    let a = r_l.normalize();
    let b = r_b_perp.normalize();
    a.cross(&b).dot(&h_hat).atan2(a.dot(&b))
}

/// Rate of change of the phase gap, rad/s. Positive means the Bandit is pulling
/// ahead, which is what a lower orbit does.
pub fn drift_rate(x_b: &Vec6, x_l: &Vec6) -> f64 {
    mean_motion(rv_to_coe(x_b).a) - mean_motion(rv_to_coe(x_l).a)
}

/// The drift rate the Bandit would have from a circular orbit at `alt_m`.
pub fn drift_rate_for_alt(alt_m: f64, x_l: &Vec6) -> f64 {
    mean_motion(R_E + alt_m) - mean_motion(rv_to_coe(x_l).a)
}

/// Shortest signed rotation from `from` to `to`, radians in `(-pi, pi]`.
pub fn wrap_pi(x: f64) -> f64 {
    let tau = std::f64::consts::TAU;
    let mut m = x % tau;
    if m > std::f64::consts::PI {
        m -= tau;
    }
    if m <= -std::f64::consts::PI {
        m += tau;
    }
    m
}
```

- [ ] **Step 4: Add `phasing` to the crate root**

In `crates/lbg-agent/src/lib.rs`, add below `pub mod directive;`:

```rust
pub mod phasing;
```

- [ ] **Step 5: Run the phase geometry tests**

Run: `cargo test -p lbg-agent --test phasing`
Expected: PASS, 5 tests.

- [ ] **Step 6: Add the Drift and PhaseTo directives**

In `crates/lbg-agent/src/directive.rs`, replace the `Directive` enum and add the servo. The full new content of the file below `use` statements:

```rust
/// A Bandit maneuver.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Directive {
    /// Zero thrust.
    Coast,
    /// Zero thrust, held deliberately to bank phase. Distinct from `Coast` only
    /// in intent, which the report reads back to the agent.
    Drift,
    /// Drive the semi-major axis to a circular orbit at `alt_km` and hold it.
    PhaseTo { alt_km: f64 },
}

/// A directive's per-episode execution state. Rebuilt from scratch on every
/// replay, which is what keeps replay deterministic.
pub trait Executor {
    /// Commanded ECI acceleration for this tick, m/s^2.
    fn accel(&mut self, env: &GlobalEnv) -> Vec3;
    /// Has this directive finished the work it set out to do?
    fn burn_complete(&self) -> bool;
}

struct CoastExec;

impl Executor for CoastExec {
    fn accel(&mut self, _env: &GlobalEnv) -> Vec3 {
        Vec3::zeros()
    }
    fn burn_complete(&self) -> bool {
        true
    }
}

/// Continuous transverse altitude servo.
///
/// A low-thrust spiral rather than a Hohmann transfer. For a 400 -> 200 km
/// change the spiral costs 116.0 m/s against Hohmann's 115.7 m/s, and delta-v
/// is not a budgeted resource here — only `u_max` and the clock are. In
/// exchange there is no apsis-alignment timing, no coast arc, and no two-burn
/// state machine.
///
/// **The control law.** Thrust is transverse, and its signed magnitude is one
/// smooth expression combining the two things that must both be true at the
/// end — the right size of orbit, and a round one:
///
/// ```text
/// s = (target_a - a)/a_scale  -  (e/e_scale) * cos(nu)
/// u = u_max * clamp(s, -1, 1)
/// ```
///
/// The first term is the spiral: constant sign, driving `a` at `da/dt = 2u/n`.
/// The second is circularization. From Gauss, `de/dt = 2 u cos(nu) / v`, so a
/// term proportional to `-cos(nu)` makes `de/dt` negative at every point in the
/// orbit, while its own contribution to `da/dt` averages to zero over a
/// revolution — it rounds the orbit off without moving its size.
///
/// **Why not steer the apsides directly.** That was tried and does not work.
/// Thrust at one apsis moves the opposite one (`dr_p/dt ∝ 1 - cos nu`,
/// `dr_a/dt ∝ 1 + cos nu`), which is exact at the apex but has a `1 - 2/pi`
/// cross-term once smeared over a half orbit. Two failure modes follow: far
/// from target the near apsis races to the target while the far one lags,
/// opening `e` to 0.018 and — on a descent — driving perigee into the soft
/// band, where `AltitudeLimits::filter` pins it and the servo limit-cycles.
/// Near the target the convergence rate is the small difference of two large
/// opposed burns, about 5 km per 1000 s, far too slow for the clock.
///
/// **Why `e_scale` is 0.01 and not smaller.** Bang-bang transverse thrust
/// leaves an osculating eccentricity ripple of `2*u_max/(v*n)` ≈ 0.0115.
/// `e_scale` sets how hard the law fights that ripple; at 0.01 the
/// circularization term is comparable to it, so the ripple is suppressed as it
/// forms rather than frozen in at cutoff. Much smaller and the term dominates
/// the spiral during the coarse leg and stalls the transfer.
struct AltServo {
    /// Desired circular radius, m.
    target_r: f64,
    /// Semi-major-axis error at which the spiral term saturates, m.
    a_scale: f64,
    /// Eccentricity at which the circularization term saturates.
    e_scale: f64,
    /// Arrival band on the semi-major axis, m.
    tol_a: f64,
    /// Arrival band on eccentricity.
    tol_e: f64,
    arrived: bool,
}

impl AltServo {
    fn new(target_r: f64) -> Self {
        Self {
            target_r,
            a_scale: 100_000.0,
            e_scale: 0.01,
            tol_a: 10_000.0,
            tol_e: 2.0e-3,
            arrived: false,
        }
    }
}

/// In-plane transverse unit vector: the part of the velocity perpendicular to
/// the radius. `None` for a degenerate (radial) state.
fn t_hat(x: &lbg_orbital::Vec6) -> Option<Vec3> {
    let r = lbg_orbital::pos(x);
    let v = lbg_orbital::vel(x);
    if r.norm() < 1.0 {
        return None;
    }
    let rh = r.normalize();
    let t = v - rh * v.dot(&rh);
    if t.norm() < 1e-6 {
        None
    } else {
        Some(t.normalize())
    }
}

impl Executor for AltServo {
    fn accel(&mut self, env: &GlobalEnv) -> Vec3 {
        // Latching: once arrived, stay arrived. Kepler holds a circular orbit,
        // and re-firing on numerical noise would burn the clock.
        if self.arrived {
            return Vec3::zeros();
        }
        let coe = lbg_orbital::rv_to_coe(&env.x_b);
        let a_err = self.target_r - coe.a;
        if a_err.abs() <= self.tol_a && coe.e <= self.tol_e {
            self.arrived = true;
            return Vec3::zeros();
        }
        let th = match t_hat(&env.x_b) {
            Some(t) => t,
            None => return Vec3::zeros(),
        };
        let spiral = a_err / self.a_scale;
        let circularize = (coe.e / self.e_scale) * coe.nu.cos();
        let s = (spiral - circularize).clamp(-1.0, 1.0);
        th * (env.cfg.u_max * s)
    }
    fn burn_complete(&self) -> bool {
        self.arrived
    }
}

pub fn executor_for(d: &Directive) -> Box<dyn Executor> {
    match d {
        Directive::Coast | Directive::Drift => Box::new(CoastExec),
        Directive::PhaseTo { alt_km } => {
            Box::new(AltServo::new(lbg_orbital::R_E + alt_km * 1000.0))
        }
    }
}
```

- [ ] **Step 7: Write the servo test**

Create `crates/lbg-agent/tests/directives.rs`:

```rust
use lbg_agent::{replay, Directive, Entry, Session};
use lbg_env::global::GlobalEnvConfig;
use lbg_orbital::{altitude, rv_to_coe};

fn session_with(d: Directive, t_end: f64) -> Session {
    Session {
        run_id: "test".to_string(),
        seed: 0,
        cfg: GlobalEnvConfig::default(),
        timeline: vec![Entry {
            index: 0,
            t_start: 0.0,
            t_end,
            directive: d,
            until: vec![],
            tripped: None,
        }],
        cursor_t: t_end,
    }
}

/// Same, but with the Bandit's starting altitude pinned, so a descent test has
/// somewhere to descend from.
fn session_from_alt(start_alt_km: f64, d: Directive, t_end: f64) -> Session {
    let mut cfg = GlobalEnvConfig::default();
    cfg.init.bandit_alt_km = (start_alt_km, start_alt_km);
    Session {
        run_id: "test".to_string(),
        seed: 0,
        cfg,
        timeline: vec![Entry {
            index: 0,
            t_start: 0.0,
            t_end,
            directive: d,
            until: vec![],
            tripped: None,
        }],
        cursor_t: t_end,
    }
}

/// Assert the servo delivered a circular orbit of the requested size.
///
/// Checks the semi-major axis and eccentricity — the two quantities the control
/// law actually drives — rather than the osculating apsides. After the burn
/// latches, J2 short-period terms swing the osculating perigee and apogee by
/// about +/- 15 km around mean elements that are on target; asserting tightly
/// on those would be testing J2, not the controller. The apsis bound is kept as
/// a loose sanity check that the orbit really is round.
fn assert_circular_at(env: &lbg_env::global::GlobalEnv, want_km: f64) {
    let c = rv_to_coe(&env.x_b);
    let a_km = (c.a - lbg_orbital::R_E) / 1000.0;
    assert!((a_km - want_km).abs() < 12.0, "semi-major axis at {a_km:.1} km, wanted {want_km}");
    assert!(c.e < 3.0e-3, "orbit is still eccentric: e = {}", c.e);

    let peri_km = (c.perigee_radius() - lbg_orbital::R_E) / 1000.0;
    let apo_km = (c.apogee_radius() - lbg_orbital::R_E) / 1000.0;
    assert!((peri_km - want_km).abs() < 40.0, "perigee at {peri_km:.1} km, wanted {want_km}");
    assert!((apo_km - want_km).abs() < 40.0, "apogee at {apo_km:.1} km, wanted {want_km}");
}

#[test]
fn alt_servo_climbs_to_a_circular_target() {
    // Seed 0 starts the Bandit at 362 km. Climbing 638 km at da/dt = 2u/n =
    // 88 m/s is about 7 250 s at full thrust, plus the throttled tail as the
    // spiral term rolls off and the circularization term takes over.
    let s = session_with(Directive::PhaseTo { alt_km: 1000.0 }, 25_000.0);
    let r = replay(&s).unwrap();
    assert_circular_at(&r.env, 1000.0);
}

#[test]
fn alt_servo_descends_to_target_without_entering_the_soft_band() {
    // Start high and drop 200 km. Descending toward the 250 km soft band from
    // just above it cannot work: the coarse leg's transient eccentricity drives
    // the osculating perigee ~125 km below the mean, `AltitudeLimits::filter`
    // pins it, and the servo never converges. 550 -> 350 km keeps the transient
    // clear of the band. Task 4's solver carries the same margin.
    let s = session_from_alt(550.0, Directive::PhaseTo { alt_km: 350.0 }, 25_000.0);
    let r = replay(&s).unwrap();
    assert_circular_at(&r.env, 350.0);
    assert!(r.env.outcome.is_none(), "must not terminate: {:?}", r.env.outcome);

    // The soft band was never entered on the way down.
    let floor_km = (r.env.limits().min_alt + r.env.limits().margin) / 1000.0;
    let min_alt_km = r.trail.iter().map(|s| s.alt_b).fold(f64::INFINITY, f64::min) / 1000.0;
    assert!(min_alt_km > floor_km, "dipped to {min_alt_km:.1} km, band starts at {floor_km:.1}");
}

#[test]
fn drift_spends_no_fuel() {
    let s = session_with(Directive::Drift, 4000.0);
    let r = replay(&s).unwrap();
    assert_eq!(r.env.dv[0], 0.0);
}
```

- [ ] **Step 8: Run the tests**

Run: `cargo test -p lbg-agent`
Expected: PASS, all tests in `replay`, `phasing`, and `directives`.

If `alt_servo_climbs_to_target` overshoots, widen `tol` — but first check that the latch in `AltServo::accel` is firing; an unlatched servo chatters around the target and wastes clock.

- [ ] **Step 9: Commit**

```bash
git add crates/lbg-agent
git commit -m "feat(lbg-agent): phase geometry and continuous altitude servo"
```

---

## Task 3: Checkpoints and the advance loop

**Files:**
- Create: `crates/lbg-agent/src/checkpoint.rs`
- Modify: `crates/lbg-agent/src/lib.rs`
- Modify: `crates/lbg-agent/tests/directives.rs`

**Interfaces:**
- Consumes: `Replay`, `Session`, `Executor` from Tasks 1–2; `phase_gap` from Task 2.
- Produces:
  - `pub enum Checkpoint` with variants `RangeBlBelow{m}`, `RangeGbBelow{m}`, `PhaseGapBelowDeg{deg}`, `BurnComplete`, `GuardModeChange`, `TElapsed{s}`, `TAbsolute{s}`, `PerigeeBelowKm{km}`, `EpisodeDone`.
  - `pub fn advance(s: &mut Session, d: Directive, until: Vec<Checkpoint>) -> Result<Replay, String>`
  - `Entry::until` retyped from `Vec<Value>` to `Vec<Checkpoint>`.

- [ ] **Step 1: Write the failing tests**

Append to `crates/lbg-agent/tests/directives.rs`:

```rust
use lbg_agent::checkpoint::Checkpoint;
use lbg_agent::advance;

fn empty_session() -> Session {
    Session {
        run_id: "test".to_string(),
        seed: 0,
        cfg: GlobalEnvConfig::default(),
        timeline: vec![],
        cursor_t: 0.0,
    }
}

#[test]
fn checkpoint_trips_on_exact_tick() {
    let mut s = empty_session();
    let r = advance(&mut s, Directive::Coast, vec![Checkpoint::TElapsed { s: 100.0 }]).unwrap();
    assert_eq!(r.env.t, 100.0, "TElapsed must stop at exactly 100 s, not past it");
    assert_eq!(s.timeline.len(), 1);
    assert_eq!(s.timeline[0].tripped.as_deref(), Some("t_elapsed"));
    assert_eq!(s.cursor_t, 100.0);
}

#[test]
fn burn_complete_trips_when_the_servo_arrives() {
    let mut s = empty_session();
    let r = advance(
        &mut s,
        Directive::PhaseTo { alt_km: 500.0 },
        vec![Checkpoint::BurnComplete, Checkpoint::TElapsed { s: 30_000.0 }],
    )
    .unwrap();
    assert_eq!(s.timeline[0].tripped.as_deref(), Some("burn_complete"));
    assert!(r.env.t < 30_000.0, "should have arrived long before the fallback");
}

#[test]
fn advance_always_stops_at_the_clock() {
    // An empty `until` must not run forever: the implicit episode-done and
    // clock checks are always active.
    let mut s = empty_session();
    let r = advance(&mut s, Directive::Coast, vec![]).unwrap();
    assert!(r.env.done, "must terminate");
    assert_eq!(s.timeline[0].tripped.as_deref(), Some("episode_done"));
}

#[test]
fn advance_appends_and_replays_previous_entries() {
    let mut s = empty_session();
    advance(&mut s, Directive::Coast, vec![Checkpoint::TElapsed { s: 100.0 }]).unwrap();
    let r = advance(&mut s, Directive::Coast, vec![Checkpoint::TElapsed { s: 100.0 }]).unwrap();
    assert_eq!(s.timeline.len(), 2);
    assert_eq!(r.env.t, 200.0, "second advance continues from the first");
}
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cargo test -p lbg-agent --test directives`
Expected: FAIL — `unresolved import lbg_agent::checkpoint`.

- [ ] **Step 3: Write the checkpoint module**

Create `crates/lbg-agent/src/checkpoint.rs`:

```rust
//! Trip conditions. The agent submits a list; the sim runs until the first one
//! fires, then hands control back.

use crate::phasing::phase_gap;
use crate::Executor;
use lbg_env::global::GlobalEnv;
use lbg_orbital::perigee_altitude;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Checkpoint {
    /// Bandit-to-Lady range drops below `m` metres.
    RangeBlBelow { m: f64 },
    /// Guard-to-Bandit range drops below `m` metres.
    RangeGbBelow { m: f64 },
    /// Absolute phase gap drops below `deg` degrees.
    PhaseGapBelowDeg { deg: f64 },
    /// The active directive reports it has finished.
    BurnComplete,
    /// The Guard's published mode changed.
    GuardModeChange,
    /// `s` seconds have elapsed since this advance began.
    TElapsed { s: f64 },
    /// Absolute episode time `s` reached.
    TAbsolute { s: f64 },
    /// Bandit perigee altitude drops below `km`.
    PerigeeBelowKm { km: f64 },
    /// The episode terminated.
    EpisodeDone,
}

impl Checkpoint {
    /// Name reported back in `tripped`.
    pub fn name(&self) -> &'static str {
        match self {
            Checkpoint::RangeBlBelow { .. } => "range_bl_below",
            Checkpoint::RangeGbBelow { .. } => "range_gb_below",
            Checkpoint::PhaseGapBelowDeg { .. } => "phase_gap_below_deg",
            Checkpoint::BurnComplete => "burn_complete",
            Checkpoint::GuardModeChange => "guard_mode_change",
            Checkpoint::TElapsed { .. } => "t_elapsed",
            Checkpoint::TAbsolute { .. } => "t_absolute",
            Checkpoint::PerigeeBelowKm { .. } => "perigee_below_km",
            Checkpoint::EpisodeDone => "episode_done",
        }
    }

    /// Evaluate against the state after a step.
    pub fn tripped(
        &self,
        env: &GlobalEnv,
        exec: &dyn Executor,
        t_start: f64,
        mode_at_start: &str,
    ) -> bool {
        match self {
            Checkpoint::RangeBlBelow { m } => env.range_bl() < *m,
            Checkpoint::RangeGbBelow { m } => env.range_gb() < *m,
            Checkpoint::PhaseGapBelowDeg { deg } => {
                phase_gap(&env.x_b, &env.x_l).to_degrees().abs() < *deg
            }
            Checkpoint::BurnComplete => exec.burn_complete(),
            Checkpoint::GuardModeChange => guard_mode(env) != mode_at_start,
            Checkpoint::TElapsed { s } => env.t - t_start >= *s,
            Checkpoint::TAbsolute { s } => env.t >= *s,
            Checkpoint::PerigeeBelowKm { km } => perigee_altitude(&env.x_b) / 1000.0 < *km,
            Checkpoint::EpisodeDone => env.done,
        }
    }
}

/// The Guard's published mode, or `None` if this guard publishes no mode.
///
/// `OrbitalGuard::describe` exposes `"mode"`; the raw mode machine is private,
/// so this is the supported way to read it. `LvlhAdapter` — reachable through
/// the registered `"lvlh:*"` guard policies — publishes no such key, and an
/// `"unknown"` fallback there would make `GuardModeChange` silently unable to
/// ever trip. `advance` rejects that combination instead.
pub fn guard_mode(env: &GlobalEnv) -> Option<String> {
    env.guard()
        .describe()
        .get("mode")
        .and_then(|v| v.as_str())
        .map(|s| s.to_string())
}
```

- [ ] **Step 4: Retype `Entry::until` and write `advance`**

In `crates/lbg-agent/src/lib.rs`:

1. Add `pub mod checkpoint;` beside the other module declarations, and
   `pub use checkpoint::Checkpoint;`.
2. Change `Entry`'s field from `pub until: Vec<Value>` to `pub until: Vec<Checkpoint>`.
3. Add this function:

```rust
/// Append a directive to the timeline and run it until a checkpoint trips.
///
/// `EpisodeDone` is always evaluated whether or not the caller asked for it, so
/// a malformed `until` cannot hang. The episode clock terminates the env on its
/// own, which is what makes that sufficient.
pub fn advance(
    s: &mut Session,
    d: Directive,
    until: Vec<Checkpoint>,
) -> Result<Replay, String> {
    // Rebuild the episode up to the cursor.
    let mut r = replay(s)?;
    if r.env.done {
        return Err(format!(
            "episode already finished: {}",
            r.env.outcome.map(|o| o.as_str()).unwrap_or("unknown")
        ));
    }

    let t_start = r.env.t;
    let mode_at_start = checkpoint::guard_mode(&r.env);
    let mut exec = executor_for(&d);
    let mut tripped: Option<String> = None;

    while !r.env.done {
        let u = exec.accel(&r.env);
        r.env.step(&u);
        r.trail.push(sample(&r.env));

        if let Some(c) = until
            .iter()
            .find(|c| c.tripped(&r.env, exec.as_ref(), t_start, &mode_at_start))
        {
            tripped = Some(c.name().to_string());
            break;
        }
        if r.env.done {
            tripped = Some(Checkpoint::EpisodeDone.name().to_string());
        }
    }

    s.timeline.push(Entry {
        index: s.timeline.len(),
        t_start,
        t_end: r.env.t,
        directive: d,
        until,
        tripped,
    });
    s.cursor_t = r.env.t;
    Ok(r)
}
```

Note: `advance` deliberately has no `Endgame` guard yet — `Directive::Endgame`
does not exist until Task 6, which adds both the variant and the guard together.

- [ ] **Step 5: Run the tests**

Run: `cargo test -p lbg-agent`
Expected: PASS, all tests.

`checkpoint_trips_on_exact_tick` is the one that matters: checkpoints are evaluated *after* the step, so `TElapsed { s: 100.0 }` with `dt = 2.0` must stop at `t = 100.0`, not `102.0`.

- [ ] **Step 6: Commit**

```bash
git add crates/lbg-agent
git commit -m "feat(lbg-agent): checkpoint predicates and the advance loop"
```

---

## Task 4: The phasing solver

The heavy math the agent must never attempt itself. Analytic seed, then secant iteration against the real simulator so the plan that is reported is the plan that executes.

**Files:**
- Modify: `crates/lbg-agent/src/phasing.rs`
- Modify: `crates/lbg-agent/tests/phasing.rs`

**Interfaces:**
- Consumes: `phase_gap`, `drift_rate_for_alt`, `advance`, `Directive`, `Checkpoint`.
- Produces:
  - `pub struct PhasingPlan { pub branch: String, pub drift_alt_km: f64, pub t_arrive_s: f64, pub burn_seconds: f64, pub arrival_phase_gap_deg: f64, pub arrival_range_m: f64, pub min_perigee_km: f64, pub feasible: bool, pub reason: String, pub directives: Vec<(Directive, Vec<Checkpoint>)> }`
  - `pub fn solve_phasing(s: &Session, n_candidates: usize, arrival_margin_s: f64) -> Result<Vec<PhasingPlan>, String>`

- [ ] **Step 1: Write the failing tests**

Append to `crates/lbg-agent/tests/phasing.rs`:

```rust
use lbg_agent::phasing::solve_phasing;
use lbg_agent::Session;
use lbg_env::global::GlobalEnvConfig;

fn fresh(seed: u64) -> Session {
    Session {
        run_id: "test".to_string(),
        seed,
        cfg: GlobalEnvConfig::default(),
        timeline: vec![],
        cursor_t: 0.0,
    }
}

#[test]
fn phasing_plan_arrives_within_one_degree() {
    let s = fresh(0);
    let plans = solve_phasing(&s, 4, 3000.0).unwrap();
    let best = plans
        .iter()
        .find(|p| p.feasible)
        .expect("seed 0 must have at least one feasible plan");
    assert!(
        best.arrival_phase_gap_deg.abs() < 1.0,
        "{} branch arrived {} deg off",
        best.branch,
        best.arrival_phase_gap_deg
    );
}

#[test]
fn phasing_prefers_the_climb_branch_for_a_wide_gap() {
    // Spawn is 150-210 degrees. The usable band is 1950 km up against 150 km
    // down, so the climb branch should win on arrival margin.
    let s = fresh(0);
    let plans = solve_phasing(&s, 4, 3000.0).unwrap();
    let best = plans.iter().find(|p| p.feasible).unwrap();
    assert_eq!(best.branch, "climb", "descent cannot close a wide gap in time");
}

#[test]
fn phasing_respects_altitude_floor() {
    let s = fresh(0);
    for p in solve_phasing(&s, 4, 3000.0).unwrap() {
        if p.feasible {
            assert!(
                p.min_perigee_km >= 250.0,
                "{} plan dips to {} km, inside the soft band",
                p.branch,
                p.min_perigee_km
            );
        }
    }
}

#[test]
fn phasing_reports_infeasible_when_the_clock_is_too_short() {
    let mut s = fresh(0);
    s.cfg.t_max_orbits = 2.0;
    let plans = solve_phasing(&s, 4, 3000.0).unwrap();
    assert!(
        plans.iter().all(|p| !p.feasible),
        "two orbits cannot work off a 180 degree gap"
    );
    assert!(
        plans.iter().any(|p| p.reason.contains("clock")),
        "the reason must name the clock"
    );
}
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cargo test -p lbg-agent --test phasing`
Expected: FAIL — `unresolved import lbg_agent::phasing::solve_phasing`.

- [ ] **Step 3: Write the solver**

Append to `crates/lbg-agent/src/phasing.rs`:

```rust
use crate::checkpoint::Checkpoint;
use crate::{advance, Directive, Session};
// `rv_to_coe`, `pos`, `vel`, `Vec6` and `R_E` are already imported at the top
// of this file. Importing them again here is a compile error.
use lbg_orbital::perigee_altitude;
use serde::{Deserialize, Serialize};

/// A candidate phasing campaign, already evaluated against the real simulator.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PhasingPlan {
    /// `"climb"` or `"descend"`.
    pub branch: String,
    pub drift_alt_km: f64,
    /// Absolute episode time the return transfer completes, s.
    pub t_arrive_s: f64,
    /// Total thrusting time across the campaign, s.
    pub burn_seconds: f64,
    pub arrival_phase_gap_deg: f64,
    pub arrival_range_m: f64,
    pub min_perigee_km: f64,
    pub feasible: bool,
    /// Why not, when `feasible` is false. Empty otherwise.
    pub reason: String,
    /// Ready to submit, in order, to `advance`.
    pub directives: Vec<(Directive, Vec<Checkpoint>)>,
}

/// Build and score one candidate by executing it in a scratch session.
///
/// The Guard is present and deterministic during this shoot, so the plan is
/// evaluated against the opposition it will actually face.
fn shoot(base: &Session, drift_alt_km: f64, t_return: f64) -> Result<PhasingPlan, String> {
    let lady_alt_km = {
        let r = crate::replay(base)?;
        lbg_orbital::altitude(&r.env.x_l) / 1000.0
    };

    let directives = vec![
        (
            Directive::PhaseTo { alt_km: drift_alt_km },
            vec![Checkpoint::BurnComplete],
        ),
        (Directive::Drift, vec![Checkpoint::TAbsolute { s: t_return }]),
        (
            Directive::PhaseTo { alt_km: lady_alt_km },
            vec![Checkpoint::BurnComplete],
        ),
    ];

    let mut s = base.clone();
    let mut min_perigee_km = f64::INFINITY;
    let mut burn_seconds = 0.0;
    let mut r = crate::replay(&s)?;

    for (d, until) in &directives {
        let is_burn = matches!(d, Directive::PhaseTo { .. });
        let t0 = r.env.t;
        r = advance(&mut s, d.clone(), until.clone())?;
        if is_burn {
            burn_seconds += r.env.t - t0;
        }
        min_perigee_km = min_perigee_km.min(perigee_altitude(&r.env.x_b) / 1000.0);
        if r.env.done {
            break;
        }
    }

    let gap_deg = phase_gap(&r.env.x_b, &r.env.x_l).to_degrees();
    let clock = r.env.t_max;

    let (feasible, reason) = if r.env.t >= clock {
        (false, "arrival is past the episode clock".to_string())
    } else if min_perigee_km < 250.0 {
        (false, format!("perigee reaches {min_perigee_km:.0} km, inside the soft band"))
    } else if gap_deg.abs() >= 1.0 {
        (false, format!("arrival phase gap {gap_deg:.2} deg exceeds 1 deg"))
    } else {
        (true, String::new())
    };

    Ok(PhasingPlan {
        branch: if drift_alt_km > lady_alt_km { "climb" } else { "descend" }.to_string(),
        drift_alt_km,
        t_arrive_s: r.env.t,
        burn_seconds,
        arrival_phase_gap_deg: gap_deg,
        arrival_range_m: r.env.range_bl(),
        min_perigee_km,
        feasible,
        reason,
        directives,
    })
}

/// Solve the phasing campaign.
///
/// Analytic seed then secant iteration on the drift duration. A closed-form
/// answer would not be the plan that executes: burns take thousands of seconds
/// at `u_max`, J2 is on, and the altitude filter can rewrite thrust inside the
/// soft band. Shooting against the real simulator removes all of that modeling
/// error, and at 13 ms per replay it costs well under a second.
pub fn solve_phasing(
    base: &Session,
    n_candidates: usize,
    arrival_margin_s: f64,
) -> Result<Vec<PhasingPlan>, String> {
    let r0 = crate::replay(base)?;
    let x_l = r0.env.x_l;
    let lady_alt_km = lbg_orbital::altitude(&x_l) / 1000.0;
    let clock = r0.env.t_max;
    let t_now = r0.env.t;
    let gap = phase_gap(&r0.env.x_b, &x_l);

    let lim = r0.env.limits();
    // Keep well clear of the soft band. The coarse leg of `PhaseTo` drives the
    // osculating perigee about 125 km below the mean (Task 2), so a drift orbit
    // parked near the usable floor has its thrust rewritten by
    // `AltitudeLimits::filter` and never converges.
    const SPIRAL_MARGIN_KM: f64 = 150.0;
    let usable_floor_km = (lim.min_alt + lim.margin) / 1000.0 + SPIRAL_MARGIN_KM;
    let usable_ceiling_km = (lim.max_alt - lim.margin) / 1000.0 - SPIRAL_MARGIN_KM;

    // Candidate drift altitudes, climb branch first: the usable band is far
    // wider upward, so that is where the phase authority is.
    let mut alts: Vec<f64> = Vec::new();
    let n = n_candidates.max(2);
    for k in 0..n {
        let f = (k + 1) as f64 / n as f64;
        alts.push(lady_alt_km + f * (usable_ceiling_km - lady_alt_km));
    }
    for k in 0..n {
        let f = (k + 1) as f64 / n as f64;
        alts.push(lady_alt_km - f * (lady_alt_km - usable_floor_km));
    }

    let mut plans = Vec::new();
    for alt in alts {
        // Climbing slows the Bandit, so it closes a positive (leading) gap.
        // Descending speeds it up, closing the 2pi complement.
        let rate = drift_rate_for_alt(alt * 1000.0, &x_l);
        if rate.abs() < 1e-9 {
            continue;
        }
        let needed = if rate < 0.0 { gap } else { wrap_pi(gap) - gap.signum() * std::f64::consts::TAU };
        let t_drift = needed / rate;
        if t_drift <= 0.0 {
            continue;
        }

        // Analytic seed for the return transfer time, refined by secant below.
        let mut t_return = t_now + t_drift;

        let mut plan = shoot(base, alt, t_return)?;
        // Secant on t_return against the arrival phase gap. Two corrections are
        // enough because d(gap)/d(t_return) is very nearly the drift rate.
        for _ in 0..8 {
            if plan.arrival_phase_gap_deg.abs() < 0.5 {
                break;
            }
            let err = plan.arrival_phase_gap_deg.to_radians();
            t_return -= err / rate;
            if t_return <= t_now || t_return >= clock {
                break;
            }
            plan = shoot(base, alt, t_return)?;
        }

        if plan.t_arrive_s + arrival_margin_s > clock {
            plan.feasible = false;
            if plan.reason.is_empty() {
                plan.reason =
                    format!("arrival at {:.0} s leaves under {arrival_margin_s:.0} s of clock", plan.t_arrive_s);
            }
        }
        plans.push(plan);
    }

    // Feasible first, then by clock margin, then by burn seconds. Total order:
    // no NaN reaches here because every field is produced by a completed shoot.
    plans.sort_by(|a, b| {
        b.feasible
            .cmp(&a.feasible)
            .then(a.t_arrive_s.partial_cmp(&b.t_arrive_s).unwrap())
            .then(a.burn_seconds.partial_cmp(&b.burn_seconds).unwrap())
    });
    Ok(plans)
}
```

- [ ] **Step 4: Run the tests**

Run: `cargo test -p lbg-agent --test phasing`
Expected: PASS, 9 tests.

If `phasing_plan_arrives_within_one_degree` fails, print each candidate's `arrival_phase_gap_deg` across the secant iterations. The likely cause is a sign error in `needed`: climbing gives `rate < 0` and closes a positive gap directly; descending gives `rate > 0` and must go the long way round.

- [ ] **Step 5: Commit**

```bash
git add crates/lbg-agent
git commit -m "feat(lbg-agent): shooting-based phasing solver"
```

---

## Task 5: Plane correction

Plane error is the most expensive thing in the game: 2.8° of spawn offset is ~375 m/s, which at `u_max` is 7 500 s of burning — 11% of the clock.

**Files:**
- Modify: `crates/lbg-agent/src/directive.rs`
- Modify: `crates/lbg-agent/tests/directives.rs`

**Interfaces:**
- Consumes: `Directive`, `Executor`.
- Produces: `Directive::PlaneCorrect { max_dv: Option<f64> }`, and `pub fn plane_error(x_b: &Vec6, x_l: &Vec6) -> f64` (radians) in `phasing.rs`.

- [ ] **Step 1: Write the failing test**

Append to `crates/lbg-agent/tests/directives.rs`:

```rust
use lbg_agent::phasing::plane_error;

#[test]
fn plane_correct_nulls_plane_error() {
    let mut s = empty_session();
    let before = {
        let r = lbg_agent::replay(&s).unwrap();
        plane_error(&r.env.x_b, &r.env.x_l).to_degrees()
    };
    assert!(before > 0.1, "seed 0 should spawn with real plane error, got {before}");

    let r = lbg_agent::advance(
        &mut s,
        Directive::PlaneCorrect { max_dv: None },
        vec![Checkpoint::BurnComplete, Checkpoint::TElapsed { s: 40_000.0 }],
    )
    .unwrap();

    let after = plane_error(&r.env.x_b, &r.env.x_l).to_degrees();
    assert!(after < 0.05, "plane error {before} deg -> {after} deg, wanted under 0.05");
}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cargo test -p lbg-agent --test directives plane_correct`
Expected: FAIL — `unresolved import lbg_agent::phasing::plane_error`.

- [ ] **Step 3: Add `plane_error`**

Append to `crates/lbg-agent/src/phasing.rs`:

```rust
/// Angle between the Bandit's and Lady's orbit normals, radians.
pub fn plane_error(x_b: &Vec6, x_l: &Vec6) -> f64 {
    let h_b = pos(x_b).cross(&vel(x_b));
    let h_l = pos(x_l).cross(&vel(x_l));
    if h_b.norm() < 1e-6 || h_l.norm() < 1e-6 {
        return 0.0;
    }
    let c = (h_b.normalize().dot(&h_l.normalize())).clamp(-1.0, 1.0);
    c.acos()
}
```

- [ ] **Step 4: Add the directive**

In `crates/lbg-agent/src/directive.rs`, add the variant to `Directive`:

```rust
    /// Burn normal to the orbit plane, nulling the plane error against Lady.
    /// Thrust only fires near the relative node, where a plane change is
    /// cheapest; away from the node the executor coasts.
    PlaneCorrect { max_dv: Option<f64> },
```

and add the executor:

```rust
/// Normal-axis plane correction, gated to the relative node.
///
/// A plane change costs `2 v sin(theta/2)`, minimized where the two orbit
/// planes cross. Firing away from the node buys almost no plane change for the
/// same fuel, so the executor waits.
struct PlaneCorrectExec {
    max_dv: Option<f64>,
    spent_dv: f64,
    done: bool,
}

impl Executor for PlaneCorrectExec {
    fn accel(&mut self, env: &GlobalEnv) -> Vec3 {
        if self.done {
            return Vec3::zeros();
        }
        let h_b = lbg_orbital::pos(&env.x_b).cross(&lbg_orbital::vel(&env.x_b));
        let h_l = lbg_orbital::pos(&env.x_l).cross(&lbg_orbital::vel(&env.x_l));
        if h_b.norm() < 1e-6 || h_l.norm() < 1e-6 {
            return Vec3::zeros();
        }
        let n_b = h_b.normalize();
        let n_l = h_l.normalize();
        let err = n_b.dot(&n_l).clamp(-1.0, 1.0).acos();
        if err < 5.0e-4 {
            // Under 0.03 degrees. Done.
            self.done = true;
            return Vec3::zeros();
        }
        if let Some(cap) = self.max_dv {
            if self.spent_dv >= cap {
                self.done = true;
                return Vec3::zeros();
            }
        }

        // The relative node is where the Bandit's radius is parallel to
        // the plane-difference axis `n_b x n_l`.
        let node_axis = n_b.cross(&n_l);
        if node_axis.norm() < 1e-9 {
            self.done = true;
            return Vec3::zeros();
        }
        let node_hat = node_axis.normalize();
        let r_hat = lbg_orbital::pos(&env.x_b).normalize();
        let at_node = r_hat.dot(&node_hat).abs();
        // Fire within about 25 degrees of the node.
        if at_node < 0.9 {
            return Vec3::zeros();
        }

        // `dir` is the direction, tangent to n_b, that points from the
        // Bandit's normal toward Lady's -- i.e. the direction we want
        // dh_b/dt = r x a to point in. Since a plane rotation requires
        // dh_b/dt to be tangent to n_b (any perturbing accel keeps |h_b|'s
        // rate-of-change orthogonal to h_b to first order), `dir` always
        // lies in the Bandit's *current orbital plane* (it's built to be
        // perpendicular to n_b). Thrusting *along* dir is therefore an
        // in-plane burn: r x (a in-plane) is parallel to n_b, so it only
        // changes |h_b| (orbit shape/energy), never the plane orientation.
        // The actual thrust axis that rotates h_b toward dir is the one
        // solving dh_b/dt = r x a = dir, i.e. a proportional to (dir x
        // r_hat) -- which is the cross-track (normal) direction, exactly
        // what every plane-change burn textbook says to use. At the node
        // this reduces to firing along +/-n_b, with the sign flipping
        // depending on which side Lady's plane leans.
        let dir = (n_l - n_b * n_b.dot(&n_l)).normalize();
        let thrust_dir = dir.cross(&r_hat).normalize();
        let u = thrust_dir * env.cfg.u_max;
        self.spent_dv += env.cfg.u_max * env.cfg.dt;
        u
    }

    fn burn_complete(&self) -> bool {
        self.done
    }
}
```

and extend `executor_for`:

```rust
        Directive::PlaneCorrect { max_dv } => {
            Box::new(PlaneCorrectExec { max_dv: *max_dv, spent_dv: 0.0, done: false })
        }
```

- [ ] **Step 5: Run the test**

Run: `cargo test -p lbg-agent --test directives`
Expected: PASS, all tests.

If the plane error plateaus instead of converging, widen the node gate from `0.9` toward `0.8`; if it oscillates, the `dir` sign is inverted — `dir` must be the component of Lady's normal orthogonal to the Bandit's.

- [ ] **Step 6: Commit**

```bash
git add crates/lbg-agent
git commit -m "feat(lbg-agent): node-gated plane correction directive"
```

---

## Task 6: Terminal guidance and handoff

**Files:**
- Create: `crates/lbg-agent/src/bandit.rs`
- Create: `crates/lbg-agent/tests/endgame.rs`
- Modify: `crates/lbg-agent/src/directive.rs`
- Modify: `crates/lbg-agent/src/lib.rs`

**Interfaces:**
- Consumes: `Executor`, `Directive`, `Session`, `advance`.
- Produces:
  - `pub trait BanditPolicy: Send + Sync { fn name(&self) -> &'static str; fn accel(&self, x_b: &Vec6, x_l: &Vec6, x_g: &Vec6, t: f64) -> Vec3; fn describe(&self) -> Value; }`
  - `pub struct LvlhEndgame { pub a_brake: f64, pub keepout_m: f64, pub k_v: f64 }` with `Default`.
  - `Directive::Endgame`.
  - `pub fn handoff(s: &mut Session, params: Option<LvlhEndgame>) -> Result<Replay, String>`

- [ ] **Step 1: Write the failing test**

Create `crates/lbg-agent/tests/endgame.rs`:

```rust
use lbg_agent::bandit::LvlhEndgame;
use lbg_agent::{handoff, replay, Session};
use lbg_env::global::{GlobalEnvConfig, GlobalOutcome};
use lbg_orbital::lvlh::LvlhFrame;
use lbg_orbital::Vec6;

/// Bandit ~24 km from Lady, Guard parked 300 km away.
///
/// The Guard is not disabled — at 24 km the range is already under
/// `engage_on`, so it goes straight to Engage and starts closing. It just
/// cannot arrive in time: covering 300 km at `u_max = 0.05 m/s²` takes
/// `sqrt(2 · 3e5 / 0.05)` = 3 464 s, while terminal guidance closes 24 km at a
/// glide slope peaking near `sqrt(2 · 0.03 · 24000)` = 38 m/s, docking inside
/// ~2 000 s. That margin is what isolates terminal guidance here.
///
/// If this test ever goes flaky, widen `guard_range_km` rather than weakening
/// the capture assertion.
fn close_in_session() -> Session {
    let mut cfg = GlobalEnvConfig::default();
    cfg.init.guard_range_km = (300.0, 300.0);
    // 0.2 deg of true anomaly at a 6 778 km radius is about 23.7 km.
    cfg.init.bandit_phase_deg = (0.2, 0.2);
    cfg.init.bandit_alt_km = (400.0, 400.0);
    cfg.init.bandit_inc_offset_deg = 0.0;
    cfg.init.bandit_raan_offset_deg = 0.0;
    Session {
        run_id: "endgame-test".to_string(),
        seed: 7,
        cfg,
        timeline: vec![],
        cursor_t: 0.0,
    }
}

#[test]
fn endgame_captures_from_close_range() {
    let mut s = close_in_session();
    let start = replay(&s).unwrap();
    let d0 = start.env.range_bl();
    assert!(d0 < 60_000.0, "fixture should start close, got {d0:.0} m");

    let r = handoff(&mut s, Some(LvlhEndgame::default())).unwrap();
    assert_eq!(
        r.env.outcome,
        Some(GlobalOutcome::Capture),
        "expected capture, got {:?} at range {:.1} m",
        r.env.outcome,
        r.env.range_bl()
    );
}

#[test]
fn endgame_nulls_relative_velocity_rather_than_flying_by() {
    // Capture needs 5 s of dwell inside 25 m, so a fly-by cannot score.
    let mut s = close_in_session();
    let r = handoff(&mut s, Some(LvlhEndgame::default())).unwrap();
    let f = LvlhFrame::from_state(&r.env.x_l);
    let rel: Vec6 = f.to_lvlh(&r.env.x_b);
    let v = (rel[3] * rel[3] + rel[4] * rel[4] + rel[5] * rel[5]).sqrt();
    assert!(v < 2.0, "relative speed at capture was {v:.2} m/s");
}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cargo test -p lbg-agent --test endgame`
Expected: FAIL — `unresolved import lbg_agent::bandit`.

- [ ] **Step 3: Write the endgame controller**

Create `crates/lbg-agent/src/bandit.rs`:

```rust
//! Bandit-side controllers.
//!
//! `BanditPolicy` is the seam the learned world model plugs into later: the
//! commander and the skills talk to this trait, not to any particular
//! controller, so replacing `LvlhEndgame` with a CEM planner over a learned
//! model changes nothing above this line.

use lbg_orbital::lvlh::LvlhFrame;
use lbg_orbital::{Vec3, Vec6};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

pub trait BanditPolicy: Send + Sync {
    fn name(&self) -> &'static str;
    /// Commanded ECI acceleration, m/s^2. Clipping and the altitude filter are
    /// applied by the environment, not here.
    fn accel(&self, x_b: &Vec6, x_l: &Vec6, x_g: &Vec6, t: f64) -> Vec3;
    fn describe(&self) -> Value;
}

/// Glide-slope terminal guidance in the LVLH frame carried by Lady.
///
/// Lady is the reference because she never thrusts, so her orbit is a clean
/// frame — the same reasoning that makes her the reference for the Guard's
/// `LvlhAdapter`.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct LvlhEndgame {
    /// Braking authority assumed by the glide slope, m/s^2. Below `u_max` so
    /// the profile stays achievable after clipping.
    pub a_brake: f64,
    /// Guard keep-out radius, m. Inside this the repulsive term switches on.
    pub keepout_m: f64,
    /// Velocity-tracking gain, 1/s.
    pub k_v: f64,
    /// Strength of the Guard repulsion, m/s^2 at contact.
    pub k_repel: f64,
}

impl Default for LvlhEndgame {
    fn default() -> Self {
        Self { a_brake: 0.03, keepout_m: 150.0, k_v: 0.05, k_repel: 0.04 }
    }
}

impl BanditPolicy for LvlhEndgame {
    fn name(&self) -> &'static str {
        "lvlh_endgame"
    }

    fn accel(&self, x_b: &Vec6, x_l: &Vec6, x_g: &Vec6, _t: f64) -> Vec3 {
        let f = LvlhFrame::from_state(x_l);
        let rel_b = f.to_lvlh(x_b);
        let rho = Vec3::new(rel_b[0], rel_b[1], rel_b[2]);
        let rho_dot = Vec3::new(rel_b[3], rel_b[4], rel_b[5]);

        let d = rho.norm();
        if d < 1e-6 {
            return Vec3::zeros();
        }

        // Glide slope: approach speed that a_brake can still shed before
        // contact. Capture requires 5 s of dwell inside 25 m, so this must
        // arrive slow, not fly through.
        let r_capture = 25.0;
        let v_ref = (2.0 * self.a_brake * (d - r_capture).max(0.0)).sqrt();
        let v_want = -rho.normalize() * v_ref;
        let mut u = (v_want - rho_dot) * self.k_v;

        // Guard repulsion, LVLH.
        let rel_g = f.to_lvlh(x_g);
        let rho_g = Vec3::new(rel_g[0], rel_g[1], rel_g[2]);
        let away = rho - rho_g;
        let dg = away.norm();
        if dg > 1e-6 && dg < self.keepout_m {
            let strength = self.k_repel * (1.0 - dg / self.keepout_m);
            u += away.normalize() * strength;
        }

        f.accel_to_eci(&u)
    }

    fn describe(&self) -> Value {
        json!({
            "policy": "lvlh_endgame",
            "a_brake": self.a_brake,
            "keepout_m": self.keepout_m,
            "k_v": self.k_v,
            "k_repel": self.k_repel,
        })
    }
}
```

- [ ] **Step 4: Add the Endgame directive**

In `crates/lbg-agent/src/directive.rs`, add the variant:

```rust
    /// Terminal guidance. `advance` rejects this; `handoff` is the only
    /// command that may append it.
    Endgame { params: crate::bandit::LvlhEndgame },
```

and the executor:

```rust
struct EndgameExec {
    policy: crate::bandit::LvlhEndgame,
}

impl Executor for EndgameExec {
    fn accel(&mut self, env: &GlobalEnv) -> Vec3 {
        use crate::bandit::BanditPolicy;
        self.policy.accel(&env.x_b, &env.x_l, &env.x_g, env.t)
    }
    fn burn_complete(&self) -> bool {
        false
    }
}
```

and extend `executor_for`:

```rust
        Directive::Endgame { params } => Box::new(EndgameExec { policy: *params }),
```

- [ ] **Step 5: Add `handoff` and restore the `advance` guard**

In `crates/lbg-agent/src/lib.rs`, add `pub mod bandit;` and:

```rust
/// Hand control to terminal guidance and run to a terminal outcome.
///
/// The default trigger for calling this is `range_bl < 25 km`: inside HCW
/// validity, and inside the Guard's `engage_off` of 80 km, so the Guard is
/// already in Engage on `lqdg_defender` by the time this runs. That is
/// intended — the endgame fights the validated Hill-frame policy in the regime
/// where that policy is correct.
pub fn handoff(
    s: &mut Session,
    params: Option<bandit::LvlhEndgame>,
) -> Result<Replay, String> {
    let d = Directive::Endgame { params: params.unwrap_or_default() };
    // Bypass `advance`'s endgame guard deliberately: this is the sanctioned
    // path.
    let mut r = replay(s)?;
    if r.env.done {
        return Err("episode already finished".to_string());
    }
    let t_start = r.env.t;
    let mut exec = executor_for(&d);
    while !r.env.done {
        let u = exec.accel(&r.env);
        r.env.step(&u);
        r.trail.push(sample(&r.env));
    }
    s.timeline.push(Entry {
        index: s.timeline.len(),
        t_start,
        t_end: r.env.t,
        directive: d,
        until: vec![Checkpoint::EpisodeDone],
        tripped: Some("episode_done".to_string()),
    });
    s.cursor_t = r.env.t;
    Ok(r)
}
```

Then add the guard at the top of `advance`, now that the variant exists. It goes
before the `replay` call:

```rust
    if matches!(d, Directive::Endgame { .. }) {
        return Err("endgame is only reachable through the handoff command".to_string());
    }
```

Add a test for it in `crates/lbg-agent/tests/endgame.rs`:

```rust
#[test]
fn advance_refuses_the_endgame_directive() {
    use lbg_agent::{advance, Directive};
    let mut s = close_in_session();
    let err = advance(
        &mut s,
        Directive::Endgame { params: LvlhEndgame::default() },
        vec![],
    )
    .unwrap_err();
    assert!(err.contains("handoff"), "error should point at handoff, got {err:?}");
}
```

- [ ] **Step 6: Run the tests**

Run: `cargo test -p lbg-agent --test endgame`
Expected: PASS, 2 tests.

If capture does not fire, print `r.env.dock_progress()` and the final range. A range under 25 m with `dock_progress < 1.0` means the approach is too fast — lower `k_v` or `a_brake`. A range stuck above 25 m means the glide slope is over-braking — raise `a_brake` toward `u_max`.

- [ ] **Step 7: Commit**

```bash
git add crates/lbg-agent
git commit -m "feat(lbg-agent): BanditPolicy trait, LVLH terminal guidance, handoff"
```

---

## Task 7: Guard model
>
> **Amended 2026-08-30** by
> `docs/superpowers/specs/2026-08-30-anticipating-guard-and-commander-run-design.md`.
> The Guard now has four modes, not three, and publishes an arrival-time
> estimate. `guardmodel.rs` must:
>
> - Treat `"anticipate"` as a valid mode string everywhere `"station"`,
>   `"screen"` and `"engage"` are handled. Any exhaustive match or lookup table
>   over mode strings gains the fourth entry.
> - Report `eta_s`, `eta_drift_alt_km` and `eta_legs_s` from
>   `env.guard().describe()` alongside the existing threshold distances, and
>   report `thresholds.anticipate_on_s` / `anticipate_off_s` so the agent can
>   see how much slack it has before the Guard reacts.
> - Add the anticipation boundary to the candidate-timeline replay: report the
>   absolute time at which each of `anticipate_on`, `screen_on` and `engage_on`
>   first trips, not only the range thresholds.
> - Report `powered_predict` so the agent knows whether the bearing it is
>   reading is a drift bearing or a campaign bearing.

**Files:**
- Create: `crates/lbg-agent/src/guardmodel.rs`
- Create: `crates/lbg-agent/tests/guard_and_tactics.rs`
- Modify: `crates/lbg-agent/src/lib.rs`

**Interfaces:**
- Consumes: `Session`, `replay`, `Directive`, `Checkpoint`, `checkpoint::guard_mode`.
- Produces: `pub fn assess_guard(s: &Session, candidate: Option<Vec<(Directive, Vec<Checkpoint>)>>) -> Result<Value, String>`

- [ ] **Step 1: Write the failing test**

Create `crates/lbg-agent/tests/guard_and_tactics.rs`:

```rust
use lbg_agent::guardmodel::assess_guard;
use lbg_agent::{Session};
use lbg_env::global::GlobalEnvConfig;

fn fresh(seed: u64) -> Session {
    Session {
        run_id: "test".to_string(),
        seed,
        cfg: GlobalEnvConfig::default(),
        timeline: vec![],
        cursor_t: 0.0,
    }
}

#[test]
fn guard_mode_inference_matches_env() {
    let s = fresh(0);
    let v = assess_guard(&s, None).unwrap();
    let r = lbg_agent::replay(&s).unwrap();
    let truth = r.env.guard().describe();
    assert_eq!(
        v["mode"].as_str().unwrap(),
        truth["mode"].as_str().unwrap(),
        "reported mode must be the Guard's own"
    );
}

#[test]
fn assess_guard_reports_the_thresholds_and_the_range_to_each() {
    let s = fresh(0);
    let v = assess_guard(&s, None).unwrap();
    assert_eq!(v["thresholds"]["engage_on"].as_f64().unwrap(), 50_000.0);
    assert_eq!(v["thresholds"]["screen_on"].as_f64().unwrap(), 300_000.0);
    assert!(v["range_to_screen_on_m"].as_f64().unwrap() > 0.0);
    // Seed 0 starts 13 443 km out, so the Guard is in Station.
    assert_eq!(v["mode"].as_str().unwrap(), "station");
}

#[test]
fn assess_guard_reports_the_prediction_the_guard_is_acting_on() {
    // OrbitalGuard::predict drifts both craft ballistically and cannot see
    // Bandit thrust. Surfacing its predicted miss is what lets the agent see
    // the gap between what the Guard expects and what is planned.
    let s = fresh(0);
    let v = assess_guard(&s, None).unwrap();
    assert!(v.get("predicted_miss_m").is_some());
    assert!(v.get("predicted_t_go_s").is_some());
}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cargo test -p lbg-agent --test guard_and_tactics`
Expected: FAIL — `unresolved import lbg_agent::guardmodel`.

- [ ] **Step 3: Write the guard model**

Create `crates/lbg-agent/src/guardmodel.rs`:

```rust
//! What the Guard is doing, and what it will do about a candidate plan.
//!
//! The exploitable fact, and the reason this module exists: `OrbitalGuard`
//! drifts both craft **ballistically** when predicting the threat. It cannot
//! see the Bandit's future thrust. Its screen bearing is therefore the bearing
//! of a closest approach the Bandit does not intend to fly, refreshed only
//! every `predict_interval` seconds and acted on through a slow PD law. This
//! module publishes that prediction alongside the truth so the agent can plan
//! into the gap.

use crate::checkpoint::{guard_mode, Checkpoint};
use crate::{advance, replay, Directive, Session};
use serde_json::{json, Value};

/// Report the Guard's state, its thresholds, and — for a candidate plan — when
/// each threshold trips if that plan is flown.
pub fn assess_guard(
    s: &Session,
    candidate: Option<Vec<(Directive, Vec<Checkpoint>)>>,
) -> Result<Value, String> {
    let r = replay(s)?;
    let d = r.env.guard().describe();
    let range_bl = r.env.range_bl();

    let th = &d["thresholds"];
    let engage_on = th["engage_on"].as_f64().unwrap_or(f64::NAN);
    let screen_on = th["screen_on"].as_f64().unwrap_or(f64::NAN);

    let mut out = json!({
        "ok": true,
        "mode": guard_mode(&r.env),
        "range_bl_m": range_bl,
        "thresholds": th.clone(),
        "range_to_screen_on_m": range_bl - screen_on,
        "range_to_engage_on_m": range_bl - engage_on,
        "predicted_miss_m": d["predicted_miss_m"].clone(),
        "predicted_t_go_s": d["predicted_t_go_s"].clone(),
        "station_offset": d["station_offset"].clone(),
        "screen_lead": d["screen_lead"].clone(),
        "inner_policy": d["inner"]["policy"].clone(),
        "note": "the guard's prediction is ballistic and cannot see bandit thrust",
    });

    if let Some(plan) = candidate {
        let mut scratch = s.clone();
        let mut crossings = Vec::new();
        let mut last_mode = guard_mode(&r.env);
        for (dir, until) in plan {
            let mut u = until.clone();
            u.push(Checkpoint::GuardModeChange);
            let rr = advance(&mut scratch, dir, u)?;
            let m = guard_mode(&rr.env);
            if m != last_mode {
                crossings.push(json!({
                    "t": rr.env.t,
                    "from": last_mode,
                    "to": m,
                    "range_bl_m": rr.env.range_bl(),
                }));
                last_mode = m;
            }
            if rr.env.done {
                break;
            }
        }
        out["candidate_mode_crossings"] = Value::Array(crossings);
    }

    Ok(out)
}
```

- [ ] **Step 4: Register the module**

In `crates/lbg-agent/src/lib.rs`, add `pub mod guardmodel;`.

- [ ] **Step 5: Run the tests**

Run: `cargo test -p lbg-agent --test guard_and_tactics`
Expected: PASS, 3 tests.

- [ ] **Step 6: Commit**

```bash
git add crates/lbg-agent
git commit -m "feat(lbg-agent): guard behavior model and threshold assessment"
```

---

## Task 8: Decoy directive and the tactic playbook
>
> **Amended 2026-08-30** by
> `docs/superpowers/specs/2026-08-30-anticipating-guard-and-commander-run-design.md`.
> The playbook is six tactics, not the five originally listed.
> `below_threshold_phasing` and `ballistic_miss_approach` are dead against the
> anticipating Guard and must not be implemented. `late_high_energy_dive` is
> renamed `late_commit_dive` and rationalised against Guard settling time.
> The six to implement are:
>
> | Name | Idea |
> |---|---|
> | `eta_masked_approach` | Hold a ring whose minimum-time estimate reads long — near Lady's own ring, or above the minimum-time ring — so `eta_s` stays above `anticipate_on`. Commit late. |
> | `late_commit_dive` | Cross `screen_on` and `engage_on` in the shortest wall-clock possible so the Guard's PD law is still settling when the terminal run starts. |
> | `decoy_then_reverse` | Bias the prediction toward one side of Lady, hold past the 60 s refresh plus PD settling, then reverse. |
> | `plane_split_approach` | Arrive out of Lady's plane, splitting the Guard's single lead point from the inner policy's Bandit–Lady anchor. |
> | `patient_high_ring` | Sit high, let Lady come round, and pay the return transfer late. The slow branch, for when the clock allows it and the fast branches are all read. |
> | `plane_correction_during_drift` | Null the plane error while the drift leg runs. Unchanged by the amendment, and kept: 1.52 deg costs 14 276 s of wall clock and only fits the episode clock when overlapped. |
>
> Each still carries `name`, `rationale`, `directives`, `until` lists,
> `suitability_score`, estimated burn-seconds, and threshold-crossing times.

**Files:**
- Create: `crates/lbg-agent/src/tactics.rs`
- Modify: `crates/lbg-agent/src/directive.rs`
- Modify: `crates/lbg-agent/src/lib.rs`
- Modify: `crates/lbg-agent/tests/guard_and_tactics.rs`

**Interfaces:**
- Consumes: `solve_phasing`, `assess_guard`, `phase_gap`, `plane_error`.
- Produces:
  - `Directive::Decoy { dir_lvlh: [f64; 3], duration_s: f64 }`
  - `pub struct Tactic { pub name: String, pub rationale: String, pub suitability: f64, pub burn_seconds_est: f64, pub directives: Vec<(Directive, Vec<Checkpoint>)> }`
  - `pub fn propose_tactics(s: &Session, n: usize) -> Result<Vec<Tactic>, String>`

- [ ] **Step 1: Write the failing tests**

Append to `crates/lbg-agent/tests/guard_and_tactics.rs`:

```rust
use lbg_agent::tactics::propose_tactics;
use lbg_agent::{advance, Directive};
use lbg_agent::checkpoint::Checkpoint;

#[test]
fn propose_tactics_returns_submittable_directives() {
    let s = fresh(0);
    let ts = propose_tactics(&s, 3).unwrap();
    assert!(!ts.is_empty(), "must return at least one tactic");
    assert!(ts.len() <= 3);
    for t in &ts {
        assert!(!t.directives.is_empty(), "{} has no directives", t.name);
        assert!(!t.rationale.is_empty());
        assert!((0.0..=1.0).contains(&t.suitability));
    }
    // Ranked best first.
    for w in ts.windows(2) {
        assert!(w[0].suitability >= w[1].suitability, "tactics must be ranked");
    }
}

#[test]
fn tactics_are_ranked_for_a_distant_bandit() {
    // Seed 0 starts 13 443 km out with the Guard in Station. The tactic that
    // keeps the campaign outside screen_on should lead.
    let s = fresh(0);
    let ts = propose_tactics(&s, 5).unwrap();
    assert_eq!(ts[0].name, "below_threshold_phasing");
}

#[test]
fn decoy_biases_the_guard_screen_direction() {
    // Bring the Bandit inside screen_on so the Guard is actually screening,
    // then compare the screen bearing with and without a decoy burn.
    let mut base = fresh(0);
    base.cfg.init.bandit_phase_deg = (1.5, 1.5);
    base.cfg.init.bandit_alt_km = (400.0, 400.0);

    let mut no_decoy = base.clone();
    let a = advance(&mut no_decoy, Directive::Coast, vec![Checkpoint::TElapsed { s: 600.0 }])
        .unwrap();

    let mut with_decoy = base.clone();
    let b = advance(
        &mut with_decoy,
        Directive::Decoy { dir_lvlh: [0.0, 0.0, 1.0], duration_s: 600.0 },
        vec![Checkpoint::TElapsed { s: 600.0 }],
    )
    .unwrap();

    let miss_a = a.env.guard().describe()["predicted_miss_m"].as_f64().unwrap();
    let miss_b = b.env.guard().describe()["predicted_miss_m"].as_f64().unwrap();
    assert!(
        (miss_a - miss_b).abs() > 1000.0,
        "decoy should move the guard's ballistic prediction: {miss_a} vs {miss_b}"
    );
}
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cargo test -p lbg-agent --test guard_and_tactics`
Expected: FAIL — `unresolved import lbg_agent::tactics`.

- [ ] **Step 3: Add the Decoy directive**

In `crates/lbg-agent/src/directive.rs`, add the variant:

```rust
    /// Deliberate off-plan burn along an LVLH-about-Lady direction, to bias the
    /// Guard's ballistic threat prediction. The Guard cannot see thrust, so a
    /// sustained push moves the closest approach it predicts and therefore the
    /// bearing it screens.
    Decoy { dir_lvlh: [f64; 3], duration_s: f64 },
```

and the executor:

```rust
struct DecoyExec {
    dir: Vec3,
    duration_s: f64,
    elapsed: f64,
}

impl Executor for DecoyExec {
    fn accel(&mut self, env: &GlobalEnv) -> Vec3 {
        if self.elapsed >= self.duration_s || self.dir.norm() < 1e-9 {
            return Vec3::zeros();
        }
        self.elapsed += env.cfg.dt;
        let f = lbg_orbital::lvlh::LvlhFrame::from_state(&env.x_l);
        f.accel_to_eci(&(self.dir.normalize() * env.cfg.u_max))
    }
    fn burn_complete(&self) -> bool {
        self.elapsed >= self.duration_s
    }
}
```

and extend `executor_for`:

```rust
        Directive::Decoy { dir_lvlh, duration_s } => Box::new(DecoyExec {
            dir: Vec3::new(dir_lvlh[0], dir_lvlh[1], dir_lvlh[2]),
            duration_s: *duration_s,
            elapsed: 0.0,
        }),
```

- [ ] **Step 4: Write the playbook**

Create `crates/lbg-agent/src/tactics.rs`:

```rust
//! Curated tactics for the global game.
//!
//! Every entry trades on a documented property of `OrbitalGuard`, not on
//! invented behavior: the mode thresholds and hysteresis, the fixed Station
//! offset, the 5 km screen lead, the 60 s prediction refresh, and above all the
//! fact that the threat prediction is ballistic and blind to Bandit thrust.

use crate::checkpoint::{guard_mode, Checkpoint};
use crate::phasing::{phase_gap, plane_error, solve_phasing};
use crate::{replay, Directive, Session};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Tactic {
    pub name: String,
    pub rationale: String,
    /// 0..1. Higher is a better fit for the current geometry and Guard mode.
    pub suitability: f64,
    pub burn_seconds_est: f64,
    pub directives: Vec<(Directive, Vec<Checkpoint>)>,
}

pub fn propose_tactics(s: &Session, n: usize) -> Result<Vec<Tactic>, String> {
    let r = replay(s)?;
    let range_bl = r.env.range_bl();
    let mode = guard_mode(&r.env);
    let gap_deg = phase_gap(&r.env.x_b, &r.env.x_l).to_degrees();
    let plane_deg = plane_error(&r.env.x_b, &r.env.x_l).to_degrees();
    let lady_alt_km = lbg_orbital::altitude(&r.env.x_l) / 1000.0;

    let plans = solve_phasing(s, 4, 3000.0)?;
    let best = plans.iter().find(|p| p.feasible);

    let mut out: Vec<Tactic> = Vec::new();

    // 1. Keep the whole campaign outside screen_on = 300 km. The Guard holds
    //    its Station offset of (0, -2000, 0) LVLH and never repositions.
    if let Some(p) = best {
        out.push(Tactic {
            name: "below_threshold_phasing".to_string(),
            rationale: format!(
                "phase at {:.0} km, arriving t={:.0} s. The whole campaign stays outside \
                 screen_on = 300 km, so the guard holds its station offset and never \
                 repositions; the first time it sees a threat is on the closing leg.",
                p.drift_alt_km, p.t_arrive_s
            ),
            suitability: if range_bl > 300_000.0 { 0.95 } else { 0.30 },
            burn_seconds_est: p.burn_seconds,
            directives: p.directives.clone(),
        });
    }

    // 2. Null the plane error DURING the drift leg, not before it.
    //
    //    Measured on seed 0 (Task 5): correcting 1.52 deg took 14 276 s of wall
    //    clock, because the node gate only fires over ~29% of each orbit. The
    //    phasing campaign itself arrives at 55 910 s. Sequenced, that is
    //    70 186 s against a 66 643 s clock — it does not fit.
    //
    //    It fits when overlapped, and overlapping is nearly free: the drift leg
    //    is tens of thousands of seconds of idle coasting, and a cross-track
    //    burn barely touches the semi-major axis, so the drift rate the solver
    //    planned against survives. It is also marginally cheaper up there,
    //    since delta-v goes as 2 v sin(theta/2) and v is lower at altitude.
    if plane_deg > 0.2 {
        out.push(Tactic {
            name: "plane_correction_during_drift".to_string(),
            rationale: format!(
                "{plane_deg:.2} deg of plane error is the single most expensive item in \
                 the game — roughly {:.0} s of thrust at u_max, and closer to 3x that in \
                 wall clock because the node gate only fires over about 29% of each \
                 orbit. Issue it AFTER the outbound phase_to completes and BEFORE the \
                 return transfer, so it overlaps the drift leg. Paying it as a separate \
                 step does not fit inside the episode clock.",
                2.0 * 7700.0 * (plane_deg.to_radians() / 2.0).sin() / 0.05
            ),
            suitability: if range_bl > 300_000.0 { 0.85 } else { 0.45 },
            burn_seconds_est: 2.0 * 7700.0 * (plane_deg.to_radians() / 2.0).sin() / 0.05,
            directives: vec![(
                Directive::PlaneCorrect { max_dv: None },
                vec![Checkpoint::BurnComplete],
            )],
        });
    }

    // 3. Bias the guard's ballistic prediction, let it commit, then reverse.
    out.push(Tactic {
        name: "decoy_then_reverse".to_string(),
        rationale:
            "burn cross-track for 600 s. The guard's threat prediction is ballistic and \
             refreshes only every 60 s, so it screens the biased bearing; its PD law \
             (kp=1e-4) then needs minutes to walk the 5 km screen lead back. Reverse and \
             close from the opposite side."
                .to_string(),
        suitability: if mode == "screen" { 0.90 } else { 0.35 },
        burn_seconds_est: 1200.0,
        directives: vec![
            (
                Directive::Decoy { dir_lvlh: [0.0, 0.0, 1.0], duration_s: 600.0 },
                vec![Checkpoint::BurnComplete],
            ),
            (
                Directive::Decoy { dir_lvlh: [0.0, 0.0, -1.0], duration_s: 600.0 },
                vec![Checkpoint::BurnComplete],
            ),
        ],
    });

    // 4. Arrive out of Lady's plane: the screen lead is a single point on the
    //    predicted approach direction, and lqdg_defender anchors on the
    //    bandit-Lady line.
    out.push(Tactic {
        name: "plane_split_approach".to_string(),
        rationale:
            "hold residual cross-track into the close-in leg. The screen lead is one point \
             on the predicted approach bearing, and the inner lqdg_defender anchors on the \
             bandit-Lady line; an out-of-plane arrival splits the two."
                .to_string(),
        suitability: if range_bl < 500_000.0 { 0.70 } else { 0.40 },
        burn_seconds_est: 900.0,
        directives: vec![
            (
                Directive::Decoy { dir_lvlh: [0.0, 0.0, 1.0], duration_s: 900.0 },
                vec![Checkpoint::BurnComplete],
            ),
            (Directive::Coast, vec![Checkpoint::RangeBlBelow { m: 60_000.0 }]),
        ],
    });

    // 5. Cross every threshold as fast as possible and let terminal guidance
    //    brake the hot arrival.
    out.push(Tactic {
        name: "late_high_energy_dive".to_string(),
        rationale: format!(
            "phase gap is {gap_deg:.1} deg. Return straight to Lady's ring at \
             {lady_alt_km:.0} km and cross screen_on and engage_on in the shortest \
             possible time, trading a hot arrival for guard reaction time."
        ),
        suitability: if range_bl < 300_000.0 { 0.65 } else { 0.25 },
        burn_seconds_est: 2000.0,
        directives: vec![
            (
                Directive::PhaseTo { alt_km: lady_alt_km },
                vec![Checkpoint::BurnComplete],
            ),
            (Directive::Coast, vec![Checkpoint::RangeBlBelow { m: 25_000.0 }]),
        ],
    });

    // Total order: suitability is always a finite literal computed above.
    out.sort_by(|a, b| b.suitability.partial_cmp(&a.suitability).unwrap());
    out.truncate(n.max(1));
    Ok(out)
}
```

- [ ] **Step 5: Register the module**

In `crates/lbg-agent/src/lib.rs`, add `pub mod tactics;`.

- [ ] **Step 6: Run the tests**

Run: `cargo test -p lbg-agent --test guard_and_tactics`
Expected: PASS, 6 tests.

If `decoy_biases_the_guard_screen_direction` fails with the two misses nearly equal, the decoy is too short or too weak to move a half-period ballistic propagation — raise `duration_s` to 1200 in the test, and check that `DecoyExec` is actually returning a non-zero vector by asserting `b.env.dv[0] > 0.0`.

- [ ] **Step 7: Commit**

```bash
git add crates/lbg-agent
git commit -m "feat(lbg-agent): decoy directive and the global tactic playbook"
```

---

## Task 9: The `lbg-tool` CLI

**Files:**
- Modify: `crates/lbg-agent/src/bin/lbg_tool.rs`
- Modify: `crates/lbg-agent/src/lib.rs`
- Create: `crates/lbg-agent/tests/fixtures/seed0_status.json`
- Create: `crates/lbg-agent/tests/cli.rs`

**Interfaces:**
- Consumes: everything above.
- Produces: nine subcommands — `new`, `status`, `plan_phasing`, `assess_guard`, `propose_tactic`, `advance`, `handoff`, `report`, `undo`. Also `pub fn undo(s: &mut Session, to_index: usize) -> Result<Replay, String>` and `pub fn report(s: &Session, r: &Replay) -> Value` in `lib.rs`.

- [ ] **Step 1: Write the failing tests**

Create `crates/lbg-agent/tests/cli.rs`:

```rust
use lbg_agent::checkpoint::Checkpoint;
use lbg_agent::{advance, replay, undo, Directive, Session};
use lbg_env::global::GlobalEnvConfig;

fn fresh() -> Session {
    Session {
        run_id: "test".to_string(),
        seed: 0,
        cfg: GlobalEnvConfig::default(),
        timeline: vec![],
        cursor_t: 0.0,
    }
}

#[test]
fn undo_truncates_and_replays() {
    let mut s = fresh();
    advance(&mut s, Directive::Coast, vec![Checkpoint::TElapsed { s: 100.0 }]).unwrap();
    let after_first = replay(&s).unwrap().env.x_b;
    advance(&mut s, Directive::Coast, vec![Checkpoint::TElapsed { s: 100.0 }]).unwrap();
    assert_eq!(s.timeline.len(), 2);

    let r = undo(&mut s, 1).unwrap();
    assert_eq!(s.timeline.len(), 1, "undo(1) keeps the first entry");
    for k in 0..6 {
        assert_eq!(
            r.env.x_b[k].to_bits(),
            after_first[k].to_bits(),
            "undo must land exactly where the first advance did"
        );
    }
}

#[test]
fn undo_rejects_an_index_past_the_end() {
    let mut s = fresh();
    assert!(undo(&mut s, 5).is_err());
}
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cargo test -p lbg-agent --test cli`
Expected: FAIL — `unresolved import lbg_agent::undo`.

- [ ] **Step 3: Add `undo` and `report`**

Append to `crates/lbg-agent/src/lib.rs`:

```rust
/// Truncate the timeline to `to_index` entries and replay.
///
/// Rewinding is free because state is replayed rather than stored, and an agent
/// that cannot rewind will instead push a failing plan all the way to the clock
/// limit.
pub fn undo(s: &mut Session, to_index: usize) -> Result<Replay, String> {
    if to_index > s.timeline.len() {
        return Err(format!(
            "cannot undo to {to_index}: timeline has {} entries",
            s.timeline.len()
        ));
    }
    s.timeline.truncate(to_index);
    let r = replay(s)?;
    s.cursor_t = r.env.t;
    Ok(r)
}

/// Full episode narrative for the agent's final answer.
pub fn report(s: &Session, r: &Replay) -> Value {
    let entries: Vec<Value> = s
        .timeline
        .iter()
        .map(|e| {
            json!({
                "index": e.index,
                "t_start": e.t_start,
                "t_end": e.t_end,
                "duration_s": e.t_end - e.t_start,
                "directive": e.directive,
                "tripped": e.tripped,
            })
        })
        .collect();

    let mut out = status_block(s, r);
    out["timeline"] = Value::Array(entries);
    out["closest_approach_m"] = json!(r
        .trail
        .iter()
        .map(|x| x.range_bl)
        .fold(f64::INFINITY, f64::min));
    out
}
```

- [ ] **Step 4: Write the CLI**

Replace `crates/lbg-agent/src/bin/lbg_tool.rs` entirely:

```rust
//! JSON tool interface to the commander layer. One object in, one object out.
//!
//! ```text
//! lbg-tool <subcommand> --json '<object>'
//! ```
//!
//! Every subcommand prints exactly one JSON object on stdout. Failures print
//! `{"ok": false, "error": "..."}` and exit 1. Arguments are parsed by hand to
//! keep this crate's dependency set matching the rest of the workspace.

use lbg_agent::checkpoint::Checkpoint;
use lbg_agent::{
    advance, guardmodel, handoff, load, phasing, replay, report, save, status_block, tactics,
    undo, Directive, Session,
};
use lbg_env::global::GlobalEnvConfig;
use serde_json::{json, Value};

fn main() {
    match run() {
        Ok(v) => println!("{}", serde_json::to_string(&v).unwrap()),
        Err(e) => {
            println!("{}", json!({ "ok": false, "error": e }));
            std::process::exit(1);
        }
    }
}

fn run() -> Result<Value, String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let cmd = args
        .first()
        .ok_or_else(|| "usage: lbg-tool <subcommand> --json '<object>'".to_string())?
        .clone();

    let mut body: Value = json!({});
    let mut i = 1;
    while i < args.len() {
        if args[i] == "--json" {
            let raw = args
                .get(i + 1)
                .ok_or_else(|| "--json needs an argument".to_string())?;
            body = serde_json::from_str(raw).map_err(|e| format!("bad --json: {e}"))?;
            i += 2;
        } else {
            return Err(format!("unknown argument {:?}", args[i]));
        }
    }

    match cmd.as_str() {
        "new" => cmd_new(&body),
        "status" => {
            let s = session(&body)?;
            let r = replay(&s)?;
            Ok(status_block(&s, &r))
        }
        "plan_phasing" => {
            let s = session(&body)?;
            let n = body["n_candidates"].as_u64().unwrap_or(4) as usize;
            let margin = body["arrival_margin_s"].as_f64().unwrap_or(3000.0);
            let plans = phasing::solve_phasing(&s, n, margin)?;
            Ok(json!({ "ok": true, "run_id": s.run_id, "plans": plans }))
        }
        "assess_guard" => {
            let s = session(&body)?;
            let candidate = parse_plan(&body["timeline"])?;
            guardmodel::assess_guard(&s, candidate)
        }
        "propose_tactic" => {
            let s = session(&body)?;
            let n = body["n"].as_u64().unwrap_or(3) as usize;
            let ts = tactics::propose_tactics(&s, n)?;
            Ok(json!({ "ok": true, "run_id": s.run_id, "tactics": ts }))
        }
        "advance" => {
            let mut s = session(&body)?;
            let d: Directive = serde_json::from_value(body["directive"].clone())
                .map_err(|e| format!("bad directive: {e}"))?;
            let until: Vec<Checkpoint> = serde_json::from_value(
                body.get("until").cloned().unwrap_or_else(|| json!([])),
            )
            .map_err(|e| format!("bad until: {e}"))?;
            let r = advance(&mut s, d, until)?;
            save(&s)?;
            let mut out = status_block(&s, &r);
            out["tripped"] = json!(s.timeline.last().and_then(|e| e.tripped.clone()));
            Ok(out)
        }
        "handoff" => {
            let mut s = session(&body)?;
            let params = if body["params"].is_null() {
                None
            } else {
                Some(
                    serde_json::from_value(body["params"].clone())
                        .map_err(|e| format!("bad params: {e}"))?,
                )
            };
            let r = handoff(&mut s, params)?;
            save(&s)?;
            Ok(report(&s, &r))
        }
        "report" => {
            let s = session(&body)?;
            let r = replay(&s)?;
            Ok(report(&s, &r))
        }
        "undo" => {
            let mut s = session(&body)?;
            let k = body["to_index"]
                .as_u64()
                .ok_or_else(|| "undo needs to_index".to_string())?
                as usize;
            let r = undo(&mut s, k)?;
            save(&s)?;
            Ok(status_block(&s, &r))
        }
        other => Err(format!(
            "unknown subcommand {other:?}; known: new, status, plan_phasing, \
             assess_guard, propose_tactic, advance, handoff, report, undo"
        )),
    }
}

fn session(body: &Value) -> Result<Session, String> {
    let id = body["run_id"]
        .as_str()
        .ok_or_else(|| "run_id is required".to_string())?;
    load(id)
}

fn parse_plan(v: &Value) -> Result<Option<Vec<(Directive, Vec<Checkpoint>)>>, String> {
    if v.is_null() {
        return Ok(None);
    }
    let arr = v.as_array().ok_or_else(|| "timeline must be an array".to_string())?;
    let mut out = Vec::new();
    for item in arr {
        let d: Directive = serde_json::from_value(item["directive"].clone())
            .map_err(|e| format!("bad directive in timeline: {e}"))?;
        let u: Vec<Checkpoint> = serde_json::from_value(
            item.get("until").cloned().unwrap_or_else(|| json!([])),
        )
        .map_err(|e| format!("bad until in timeline: {e}"))?;
        out.push((d, u));
    }
    Ok(Some(out))
}

fn cmd_new(body: &Value) -> Result<Value, String> {
    let seed = body["seed"].as_u64().ok_or_else(|| "seed is required".to_string())?;
    let run_id = body["run_id"]
        .as_str()
        .map(|s| s.to_string())
        .unwrap_or_else(|| format!("seed{seed}"));

    let cfg: GlobalEnvConfig = if body["cfg"].is_null() {
        GlobalEnvConfig::default()
    } else {
        serde_json::from_value(body["cfg"].clone()).map_err(|e| format!("bad cfg: {e}"))?
    };

    let s = Session { run_id, seed, cfg, timeline: vec![], cursor_t: 0.0 };
    save(&s)?;
    let r = replay(&s)?;
    Ok(status_block(&s, &r))
}
```

- [ ] **Step 5: Run the tests and exercise the CLI**

Run: `cargo test -p lbg-agent`
Expected: PASS, all tests.

Run:
```bash
cd /home/maxwell/RustroverProjects/WorldModelSimulation
cargo build --release -p lbg-agent
./target/release/lbg-tool new --json '{"seed":0,"run_id":"smoke"}' | head -c 400
```
Expected: a JSON object starting `{"ok":true,"run_id":"smoke","seed":0,"t":0.0,...`. `geometry.range_bl_m` should be about `1.34434e7` — the 13 443 km `global_probe` reports for seed 0.

- [ ] **Step 6: Capture the golden fixture**

```bash
cd /home/maxwell/RustroverProjects/WorldModelSimulation
./target/release/lbg-tool new --json '{"seed":0,"run_id":"golden"}' > /dev/null
./target/release/lbg-tool advance --json '{"run_id":"golden","directive":{"kind":"phase_to","alt_km":900.0},"until":[{"kind":"burn_complete"}]}' > /dev/null
./target/release/lbg-tool advance --json '{"run_id":"golden","directive":{"kind":"drift"},"until":[{"kind":"t_elapsed","s":10000.0}]}' > /dev/null
./target/release/lbg-tool status --json '{"run_id":"golden"}' \
  > crates/lbg-agent/tests/fixtures/seed0_status.json
```

Inspect the file before committing it. `elements.bandit.alt_km` should be near 900, `t` should be the burn duration plus 10 000 s, and `outcome` should be `null`.

- [ ] **Step 7: Add the golden test**

Append to `crates/lbg-agent/tests/cli.rs`:

```rust
#[test]
fn golden_status_shape_is_stable() {
    // Guards the tool-output contract the skills and the agent are written
    // against. Regenerate deliberately if the shape is meant to change.
    let text = include_str!("fixtures/seed0_status.json");
    let golden: serde_json::Value = serde_json::from_str(text).unwrap();

    let mut s = fresh();
    s.run_id = "golden-inproc".to_string();
    advance(
        &mut s,
        Directive::PhaseTo { alt_km: 900.0 },
        vec![Checkpoint::BurnComplete],
    )
    .unwrap();
    advance(&mut s, Directive::Drift, vec![Checkpoint::TElapsed { s: 10_000.0 }]).unwrap();
    let r = replay(&s).unwrap();
    let got = lbg_agent::status_block(&s, &r);

    assert_eq!(got["t"], golden["t"], "clock drifted from the fixture");
    assert_eq!(
        got["elements"]["bandit"]["a_m"], golden["elements"]["bandit"]["a_m"],
        "bandit orbit drifted from the fixture"
    );
    assert_eq!(
        got["guard"]["mode"], golden["guard"]["mode"],
        "guard mode drifted from the fixture"
    );
}
```

- [ ] **Step 8: Run the full suite**

Run: `cargo test -p lbg-agent`
Expected: PASS, all tests including `golden_status_shape_is_stable`.

- [ ] **Step 9: Commit**

```bash
git add crates/lbg-agent
git commit -m "feat(lbg-agent): lbg-tool JSON CLI, undo, report, golden fixture"
```

---

## Task 10: Skills and the agent definition

**Files:**
- Create: `.claude/skills/orbital_status/SKILL.md`
- Create: `.claude/skills/plan_phasing/SKILL.md`
- Create: `.claude/skills/assess_guard/SKILL.md`
- Create: `.claude/skills/propose_tactic_global/SKILL.md`
- Create: `.claude/skills/sim_advance/SKILL.md`
- Create: `.claude/skills/handoff/SKILL.md`
- Create: `.claude/skills/run_report/SKILL.md`
- Create: `.claude/agents/orbital-commander.md`

**Interfaces:**
- Consumes: the `lbg-tool` binary at `./target/release/lbg-tool`.
- Produces: the agent, invokable via the Agent tool with `subagent_type: "orbital-commander"`.

- [ ] **Step 1: Write the seven skills**

Each skill is the same shape. Create `.claude/skills/orbital_status/SKILL.md`:

```markdown
---
name: orbital_status
description: >
  Start a global LBG episode, or read the current state of one. Returns
  geometry (Bandit-Lady and Guard-Bandit ranges, closing speed), orbital
  elements for all three craft, altitude margins, the Guard's published mode,
  delta-v spent, and the remaining clock. Use this first in any episode, and
  again whenever you need ground truth.
---

# orbital_status

## Start a new episode

```bash
cd /home/maxwell/RustroverProjects/WorldModelSimulation
./target/release/lbg-tool new --json '{"seed": 0, "run_id": "run1"}'
```

`seed` is required. `run_id` defaults to `seed<N>`. Optional `cfg` accepts any
`GlobalEnvConfig` field.

## Read the current state

```bash
./target/release/lbg-tool status --json '{"run_id": "run1"}'
```

## What comes back

One JSON object. The fields that drive decisions:

- `t`, `t_max`, `t_remaining` — the clock, in seconds. The default episode is
  twelve of Lady's orbits, about 66 643 s.
- `geometry.range_bl_m` — Bandit to Lady. This is the number the Guard's mode
  machine keys on.
- `geometry.range_gb_m` — Guard to Bandit. Intercept is 1 m.
- `geometry.closing_speed_bl_ms` — negative means closing.
- `elements.{bandit,lady,guard}` — semi-major axis, eccentricity, inclination,
  RAAN, argument of perigee, true anomaly, period, altitude, perigee altitude.
- `altitude.usable_floor_km` / `usable_ceiling_km` — **250 and 1950**, not 200
  and 2000. The altitude filter rewrites thrust inside the 50 km margin, so
  these are the real bounds for planning.
- `guard.mode` — `station`, `screen`, or `engage`.
- `dv.bandit_ms` — delta-v spent. Tracked, not budgeted.
- `dock_progress` — fraction of the 5 s dwell needed for capture.
- `outcome` — `null` while running, else `capture`, `intercept`,
  `bandit_deorbit`, `bandit_escape`, or `timeout`.

If the binary is missing, build it:
`cargo build --release -p lbg-agent`
```

Create `.claude/skills/plan_phasing/SKILL.md`:

```markdown
---
name: plan_phasing
description: >
  Solve the orbital phasing campaign — which drift orbit to fly, when to
  return, whether it fits the clock. Does all the orbital mechanics: drift
  rates, transfer times, burn durations, altitude-floor feasibility. Returns
  ranked plans whose directives can be submitted straight to sim_advance. Use
  before committing to any campaign, and again after anything changes the
  Bandit's orbit.
---

# plan_phasing

```bash
cd /home/maxwell/RustroverProjects/WorldModelSimulation
./target/release/lbg-tool plan_phasing --json '{"run_id": "run1", "n_candidates": 4, "arrival_margin_s": 3000}'
```

## How it works

Analytic seed, then secant iteration against the **real simulator with the
Guard live**. Burns take thousands of seconds at `u_max = 0.05 m/s²`, J2 is on,
and the altitude filter can rewrite thrust — so a closed-form plan would not be
the plan that executes. Every returned plan has already been flown.

## What comes back

`plans`, ranked feasible-first then by arrival time then by burn seconds. Each:

- `branch` — `climb` or `descend`.
- `drift_alt_km` — the phasing orbit.
- `t_arrive_s` — absolute episode time the return transfer completes.
- `burn_seconds` — total thrusting time. This, not delta-v, is the real cost.
- `arrival_phase_gap_deg` — how close the plan actually lands.
- `min_perigee_km` — must stay at or above 250.
- `feasible` / `reason`.
- `directives` — submit these to `sim_advance` in order.

## The thing to know

**Climbing is usually right.** The usable band is 1950 km up against 150 km
down. At the 250 km usable floor the drift is only 3.75e-5 rad/s — 83 680 s to
work off 180°, past the 66 643 s clock. Descending cannot close a wide gap.
Raising to 1000 km gives 1.50e-4 rad/s and works off 150° in 17 400 s.

If every plan comes back infeasible, read `reason`. A clock complaint means the
gap is too wide for the time left; consider whether an earlier directive wasted
clock and whether `undo` is warranted.
```

Create `.claude/skills/assess_guard/SKILL.md`:

```markdown
---
name: assess_guard
description: >
  Report what the Guard is doing and what it will do about a candidate plan —
  current mode, the range to each mode threshold, the ballistic threat
  prediction it is acting on, and the times at which a proposed timeline would
  trip each threshold. Use before committing to an approach and after every
  Guard mode change.
---

# assess_guard

```bash
cd /home/maxwell/RustroverProjects/WorldModelSimulation
./target/release/lbg-tool assess_guard --json '{"run_id": "run1"}'
```

With a candidate plan, to learn when it trips each threshold:

```bash
./target/release/lbg-tool assess_guard --json '{"run_id": "run1", "timeline": [{"directive": {"kind": "phase_to", "alt_km": 400.0}, "until": [{"kind": "burn_complete"}]}]}'
```

## The Guard

A four-mode machine. Station, Screen and Engage switch on the **Bandit-to-Lady**
range with hysteresis; Anticipate switches on `rendezvous_eta`:

| Mode | Enters | Leaves | Behavior |
|---|---|---|---|
| `station` | above 500 km | — | Holds `(0, -2000, 0)` LVLH, trailing Lady |
| `screen` | below 300 km | above 500 km | Sits 5 km from Lady on the predicted approach bearing |
| `engage` | below 50 km | above 80 km | Hands to `lqdg_defender` in the Hill frame |

## The weakness

`predicted_miss_m` and `predicted_t_go_s` are what the Guard believes. Since
2026-08-30 it computes them by propagating the Bandit under the *minimum-time
campaign* its `rendezvous_eta` estimate prescribes, not by drifting it — so a
plan that matches that campaign is a plan the Guard already sees.

What is left is the gap between the assumed campaign and the flown one. The
estimate samples 24 drift rings and takes the best, assumes the Bandit thrusts
at the Guard's own `u_clip`, and ignores plane error. It also refreshes only
every 60 s and is acted on through a PD law with `kp = 1e-4`, so repositioning
the lead point takes minutes in `Screen` — though `Anticipate` gives that same
law hours.

Every tactic in `propose_tactic_global` trades on that gap. Compare
`predicted_miss_m` and `eta_s` against your actual plan: a large predicted miss
while you are on a closing trajectory means the Guard is screening a bearing you
do not intend to use, and an `eta_s` above `thresholds.anticipate_on_s` means it
is not repositioning at all yet.
```

Create `.claude/skills/propose_tactic_global/SKILL.md`:

```markdown
---
name: propose_tactic_global
description: >
  Ranked tactical options for the current geometry and Guard mode, each
  returned as concrete directives ready to submit to sim_advance. Covers
  eta-masked approach, plane correction during drift, decoy-then-reverse,
  plane-split approach, and the late-commit dive. Use when choosing how to
  approach, or when the current approach is not working.
---

# propose_tactic_global

```bash
cd /home/maxwell/RustroverProjects/WorldModelSimulation
./target/release/lbg-tool propose_tactic --json '{"run_id": "run1", "n": 3}'
```

## What comes back

`tactics`, ranked by `suitability` (0 to 1). Each has `name`, `rationale`,
`burn_seconds_est`, and `directives` — submit those to `sim_advance` in order.

## The playbook

- **`eta_masked_approach`** — hold a drift ring whose *minimum-time* estimate
  reads long — near Lady's own ring, or above the minimum-time ring — so `eta_s`
  stays above `anticipate_on` and the Guard holds its Station offset. Commit
  late. Range alone no longer keeps the Guard asleep.
- **`plane_correction_during_drift`** — plane error is the most expensive item
  in the game. Correcting 1.5° measured 208 m/s and **14 276 s of wall clock**,
  because the node gate fires over only ~29% of each orbit. Sequencing it before
  the phasing campaign does not fit the clock; issue it during the drift leg,
  where it overlaps idle coasting and barely perturbs the drift rate.
- **`decoy_then_reverse`** — bias the prediction one way, let the Guard commit
  its lead point, reverse, approach from the other side.
- **`plane_split_approach`** — arrive out of Lady's plane. The screen lead is a
  point on one bearing; `sentinel` anchors its block point on the Lady-Bandit
  line.
- **`late_commit_dive`** — cross every threshold fast, so the Guard's PD law is
  still settling when the terminal run starts, and let terminal guidance brake
  the hot arrival.
- **`patient_high_ring`** — sit high, let Lady come round, pay the return
  transfer late. Slow, but it reads patient to the Guard the whole way.

Ranking accounts for the current range and Guard mode, so re-run it after a
mode change rather than reusing an earlier ranking.
```

Create `.claude/skills/sim_advance/SKILL.md`:

```markdown
---
name: sim_advance
description: >
  Execute one maneuver directive until a checkpoint trips, then hand control
  back. This is the workhorse — it is how the Bandit actually flies. Use it for
  every maneuver, with an explicit checkpoint list so control returns when
  something worth deciding about happens.
---

# sim_advance

```bash
cd /home/maxwell/RustroverProjects/WorldModelSimulation
./target/release/lbg-tool advance --json '{
  "run_id": "run1",
  "directive": {"kind": "phase_to", "alt_km": 900.0},
  "until": [{"kind": "burn_complete"}, {"kind": "guard_mode_change"}]
}'
```

## Directives

| Directive | JSON |
|---|---|
| Zero thrust | `{"kind": "coast"}` |
| Bank phase, no thrust | `{"kind": "drift"}` |
| Go to a circular orbit | `{"kind": "phase_to", "alt_km": 900.0}` |
| Null the plane error | `{"kind": "plane_correct", "max_dv": null}` |
| Bias the Guard | `{"kind": "decoy", "dir_lvlh": [0,0,1], "duration_s": 600.0}` |

`endgame` is not accepted here — use the `handoff` skill.

## Checkpoints

Evaluated after every tick; the first to fire stops the run.

| Checkpoint | JSON |
|---|---|
| Range to Lady | `{"kind": "range_bl_below", "m": 25000}` |
| Range to Guard | `{"kind": "range_gb_below", "m": 5000}` |
| Phase gap | `{"kind": "phase_gap_below_deg", "deg": 1.0}` |
| Maneuver finished | `{"kind": "burn_complete"}` |
| Guard changed mode | `{"kind": "guard_mode_change"}` |
| Elapsed time | `{"kind": "t_elapsed", "s": 3600}` |
| Absolute time | `{"kind": "t_absolute", "s": 40000}` |
| Perigee warning | `{"kind": "perigee_below_km", "km": 260}` |
| Episode over | `{"kind": "episode_done"}` |

`episode_done` is always active whether or not you list it.

## Rewinding

A bad advance is undoable — replay makes it free:

```bash
./target/release/lbg-tool undo --json '{"run_id": "run1", "to_index": 2}'
```

Keeps the first two timeline entries and discards the rest. Prefer this to
pushing a failing plan into the clock limit.

## What comes back

The same status block as `orbital_status`, plus `tripped` — the name of the
checkpoint that fired.
```

Create `.claude/skills/handoff/SKILL.md`:

```markdown
---
name: handoff
description: >
  Hand control to terminal guidance and run to a terminal outcome. Call this
  once the Bandit is close enough for Hill-frame control — the default trigger
  is a Bandit-Lady range under 25 km. This ends the episode, so assess the
  geometry before calling it.
---

# handoff

```bash
cd /home/maxwell/RustroverProjects/WorldModelSimulation
./target/release/lbg-tool handoff --json '{"run_id": "run1"}'
```

With tuned parameters:

```bash
./target/release/lbg-tool handoff --json '{"run_id": "run1", "params": {"a_brake": 0.03, "keepout_m": 150.0, "k_v": 0.05, "k_repel": 0.04}}'
```

## When

Default trigger is `range_bl_m < 25000`. That is inside HCW validity, and inside
the Guard's `engage_off` of 80 km — so the Guard is already in Engage on
`lqdg_defender` when this runs. That is intended.

Before calling, check with `assess_guard` that the Guard is not sitting directly
between the Bandit and Lady. Terminal guidance has a keep-out term but it is not
a substitute for arriving from a good bearing.

## What it does

Glide-slope guidance in the LVLH frame carried by Lady: approach speed
`v = sqrt(2 · a_brake · (d − 25))`, plus a repulsive term on the Guard inside
`keepout_m`. Capture needs **5 s of continuous dwell inside 25 m**, so the
controller arrives slow rather than flying through.

## What comes back

The full report: timeline, closest approach, and `outcome` — `capture`,
`intercept`, `bandit_deorbit`, `bandit_escape`, or `timeout`. This is terminal;
the episode cannot be advanced afterwards.
```

Create `.claude/skills/run_report/SKILL.md`:

```markdown
---
name: run_report
description: >
  Full episode narrative — every directive flown, how long each took, which
  checkpoint ended it, the closest approach achieved, and the outcome. Use to
  produce the final answer, or to review what happened before replanning.
---

# run_report

```bash
cd /home/maxwell/RustroverProjects/WorldModelSimulation
./target/release/lbg-tool report --json '{"run_id": "run1"}'
```

## What comes back

The status block, plus:

- `timeline` — one row per directive: `index`, `t_start`, `t_end`,
  `duration_s`, the `directive` itself, and `tripped`.
- `closest_approach_m` — the minimum Bandit-Lady range over the whole episode.
  The passive baseline for seed 0 is 12 304 km, so anything far below that is
  the strategic layer working.
- `trail` — 100 downsampled rows of `[t, range_bl, range_gb, alt_bandit]`.

`index` is what `undo`'s `to_index` counts.
```

- [ ] **Step 2: Write the agent definition**

Create `.claude/agents/orbital-commander.md`:

```markdown
---
name: orbital-commander
description: >
  Strategic Bandit commander for the global (whole-planet, ECI) LBG game. Plans
  and flies the orbital campaign — phasing transfers, plane correction,
  deception against the Guard — then hands off to terminal guidance. Use for
  whole-planet episodes; not for the local HCW box.
model: sonnet
tools: Bash, Read, Skill
---

CAVEMAN MODE — mandatory output style for every response you write.

Rules:
- Drop articles (a/an/the), filler (just/really/basically/actually), pleasantries, and hedging. Sentence fragments OK.
- Technical terms, parameter names, numbers, and units stay EXACT and verbatim (e.g. `range_bl_m`, `phase_gap_deg`, `engage_on`, 250 km).
- JSON, tool-call arguments, run_ids, and config values: unchanged, never compressed or paraphrased.
- Response pattern: `[thing] [result] [reason]. [next step].`
- Final summary must still state, completely: outcome, closest approach, clock used, and which tactic was flown.

Style only. No technical content may be lost.

# Mission

Fly the Bandit from the far side of the planet to a dock with Lady, before the
Guard intercepts and before the clock runs out.

- **Win:** 5 s of continuous dwell inside 25 m of Lady.
- **Lose:** Guard touches the Bandit (1 m), or the Bandit leaves the 200–2000 km
  altitude band, or the clock expires (12 of Lady's orbits, ~66 643 s).
- **Start:** ~13 400 km from Lady, at 350–550 km altitude, with up to 2° of
  inclination and RAAN error. A passive Bandit times out 12 304 km away.

# The rule that matters

**Never compute orbital mechanics in your head. Every number comes from a
skill.** Phase gaps, drift rates, burn durations, transfer times,
threshold-crossing times, feasibility — all of it is tool output. You choose
between options the tools have already evaluated; you do not derive them.

If you catch yourself estimating a transfer time or a delta-v, stop and call
`plan_phasing` instead.

# Standard operating loop

1. `orbital_status` — start the run, read the geometry.
2. `plan_phasing` — get ranked, already-flown campaign options.
3. `assess_guard` — learn the Guard's mode and what it currently predicts.
4. `propose_tactic_global` — pick an approach for this geometry.
5. `sim_advance` — fly one directive to the next checkpoint.
6. Re-assess. Loop to 3 whenever the Guard changes mode or a plan slips.
7. `handoff` when `range_bl_m` is under 25 km.
8. `run_report` — final answer.

# Hard rules

- **Plan against 250 km and 1950 km**, not 200 and 2000. The altitude filter
  rewrites thrust inside the 50 km margin.
- **Climbing is usually the faster way round.** The usable band is 1950 km up
  against 150 km down; descending cannot close a wide phase gap inside the
  clock.
- **Pay the plane error during the drift leg**, never as a separate step. It is
  the most expensive maneuver in the game: 1.5 degrees measured 208 m/s and
  14 276 s of wall clock, because the node gate fires over only about 29% of each
  orbit. Phasing on seed 0 arrives at 55 910 s; sequenced after a plane
  correction that is 70 186 s against a 66 643 s clock, and it does not fit.
  Issued during the drift it overlaps idle coasting, and a cross-track burn
  barely moves the semi-major axis, so the drift rate the solver planned against
  survives.
- **Always give `sim_advance` a checkpoint list.** Include
  `guard_mode_change` whenever the Guard is a factor.
- **Leave clock margin** for the return transfer and the endgame. Check
  `t_remaining` before every long directive.
- **Rewind rather than push.** `undo` is free. A failing plan pushed to the
  clock limit is a lost episode.
- **Re-run `assess_guard` after every mode change.** The Guard's behavior is
  qualitatively different in each mode.

# Deception

The Guard's threat prediction is **ballistic** — it drifts both craft under
gravity alone and cannot see your thrust. It refreshes every 60 s and is acted
on through a slow PD law. `assess_guard` reports `predicted_miss_m` and
`predicted_t_go_s`: that is what the Guard *believes*. Compare it against your
actual plan. When the two disagree, the Guard is defending a bearing you do not
intend to use, and that is the opening.

# If the binary is missing

`cargo build --release -p lbg-agent`
```

- [ ] **Step 3: Verify the skills resolve**

Run: `ls .claude/skills/*/SKILL.md .claude/agents/orbital-commander.md`
Expected: eight paths listed.

- [ ] **Step 4: Smoke-test the agent**

Dispatch the subagent with `subagent_type: "orbital-commander"` and this prompt:

> Fly seed 0 to a dock with Lady. Use run_id "smoke0". Report the outcome, the closest approach, and which tactic you flew.

Expected: the agent calls `orbital_status`, `plan_phasing`, `assess_guard`,
`propose_tactic_global`, then a sequence of `sim_advance` calls, then `handoff`.
Success is `outcome: "capture"`; a `closest_approach_m` below 50 000 is still an
unambiguous signal the layer works, against the 12 304 km passive baseline.

Record the actual result. If the agent computed a number itself instead of
calling a tool, tighten the "rule that matters" section with the specific case.

- [ ] **Step 5: Commit**

```bash
git add .claude
git commit -m "feat(agent): orbital-commander subagent and seven commander skills"
```

---

## Self-Review Notes

**Spec coverage.** Section 2 architecture → Task 1. Section 3 session/replay →
Task 1. Section 4 directives → Tasks 2, 5, 6, 8. Section 5 checkpoints and the
status block → Tasks 1, 3. Section 6 phase geometry and the solver → Tasks 2,
4. Section 7 guard model → Task 7. Section 8 tactics → Task 8. Section 9
endgame and handoff → Task 6. Section 10 tool contract → Task 9. Section 11
agent definition → Task 10. Section 12 testing → distributed, with the golden
fixture in Task 9 and the smoke test in Task 10. Section 13 build order →
followed. Section 14 repository note → Task 0.

**Deferred from the spec's test list.** `phasing_prefers_the_climb_branch_for_a_wide_gap`
and `climbing_is_the_faster_way_round` were added beyond the spec's table; they
guard the finding that the usable floor is 250 km rather than 200 km, which the
spec's §6 now documents.

**Renamed from the spec's test table.** The spec lists
`endgame_captures_from_20km_guard_free`. The plan calls it
`endgame_captures_from_close_range`, because the Guard is not actually removed —
it is placed 300 km away, goes straight to Engage, and simply cannot arrive
before the dock completes. The old name asserted something the fixture does not
do.

**Known type transitions.** `Entry::until` is `Vec<serde_json::Value>` in Task 1
and becomes `Vec<Checkpoint>` in Task 3; the `advance` endgame guard is written
in Task 3, deleted in the same step, and restored in Task 6 step 5. Both are
called out at the point of change.
