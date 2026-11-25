# Supervisory Live Control Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Let the LLM specialist mixture supervise one live 900 s MoC flight: it wakes at checkpoints it chooses, can look ahead (optionally with the world-model `imagine`), re-sets the MPC/ECBF knobs and flies on. Then run the 60-flight supervisory arm.

**Architecture:** A stateful Rust `Session` (the old `simulate()` loop body, one step at a time) is exposed to Python as `lbg.MocSession`. `moc/live/` wraps it in a `Flight` that owns the agent tools (`set_controller`, `continue_flight`, gated read-only skills, live `imagine`) and its caps. `live_lib.run_live_flight` routes the goal to a specialist and runs the existing agent loop with a live system prompt. A launcher runs flights as subprocesses, like `launch_study.py`.

**Tech Stack:** Rust (nalgebra, serde, pyo3/maturin), Python 3 (plain-script tests, no pytest), local Ollama LLM.

**Spec:** `docs/superpowers/specs/2026-11-24-supervisory-live-control-design.md`

## Global Constraints

- The main study runs from `moc/.venv` until ~22:30 on 2026-11-24 (`grep "study end" moc/results/main_study.log`). **Never `pip install` into `moc/.venv` and never edit a Python file the study imports** (`moc/agent/*`, `moc/experiments/*`, `moc/skills/*`, `moc/oracle/*`, `moc/lbg_core/*`) until that line exists. All new Python lives in `moc/live/` and `moc/tests/test_live_*.py`. New wheels go into `moc/.venv-live` only.
- Do not start any LLM-backed run (smoke flight, launch) while the main study runs.
- Never run two training/study jobs at once. Live flights use `--max-parallel 2`.
- `simulate()` must stay bit-identical. A golden hash is frozen BEFORE the refactor (Task 1, Step 2) and checked after.
- Only these keys may change mid-flight: `wL_pos, wL_vel, wU, wKOZ, terminal_factor, gammaK, Kkoz, buffer_extra, cbf_k0, cbf_k1, waypoints, wp_radius`, within `oracle.evaluate.BOUNDS`.
- Live constants:
  - `next_s` clamped to [20, 120] s, default 60;
  - checkpoint cap 25;
  - 4 LLM turns per checkpoint;
  - 75 LLM turns per flight;
  - imagine: 8 calls per flight, horizon [60, 180] s (default 120), effort `quick`, no cache.
- No oracle simulator mid-flight. The live tool set is exactly: `set_controller`, `continue_flight`, `hcw_propagate`, `analyze_geometry`, `mpc_solve`, `safety_check`, plus `imagine` in the imagine arm, plus the mandatory `caveman_mode` directive.
- Record file names: `{scenario}__live__rep{r}.json` in `moc/results/live_runs/` and `{scenario}__live_imagine__rep{r}.json` in `moc/results/live_runs_imagine/`.
- Infra errors are detected by `experiments.launch_study.is_infra_error` (error string starts with an exception class name like `URLError`), so record errors are `f"{type(e).__name__}: {e}"`.
- **No git commits.** The user commits on request; leave changes in the working tree.
- Before `cargo build`/`maturin build`, check `free -g`. If available memory is under 6 GB, stop and report rather than build (the study must not be OOM-killed). Use `CARGO_BUILD_JOBS=4`.
- Tests are plain scripts: `cd moc && .venv-live/bin/python tests/<file>.py`, ending in `ALL PASS` with exit 0.

---

## File Structure

| File | Responsibility |
| --- | --- |
| `crates/lbg-moc/src/session.rs` (new) | `Session`, `Triggers`, `StopReport`, `TUNABLE_KEYS` |
| `crates/lbg-moc/src/lib.rs` (modify) | `pub mod session`; `simulate()` becomes a Session wrapper |
| `crates/lbg-moc/tests/session.rs` (new) | golden hash, segment equivalence, triggers, set_params |
| `tests/fixtures/moc_session_golden.json` (new, generated) | pre-refactor `simulate()` hashes |
| `crates/lbg-py/src/lib.rs` (modify) | `MocSession` pyclass, shared `logs_dict` |
| `moc/live/__init__.py` (new) | package marker |
| `moc/live/session.py` (new) | `LiveSession`: pinned-scenario Python wrapper |
| `moc/live/flight.py` (new) | `Flight`: live tools, caps, gating, checkpoint log, record |
| `moc/live/imagine_live.py` (new) | `imagine` from the current state |
| `moc/live/live_lib.py` (new) | prompts, live registry, `run_live_flight` |
| `moc/live/run_one_flight.py` (new) | one flight per process |
| `moc/live/launch_live.py` (new) | 60-flight launcher |
| `moc/live/run_live_study.sh` (new) | detached run script |
| `moc/live/analyze_live.py` (new) | live vs config-only table |
| `moc/tests/test_live_*.py` (new) | plain-script tests |
| `.gitignore`, `moc/CLAUDE.md` (modify) | ignore `.venv-live`, live logs; document the arm |

---

### Task 1: Rust stateful Session

**Files:**
- Create: `crates/lbg-moc/src/session.rs`
- Create: `crates/lbg-moc/tests/session.rs`
- Create (generated): `tests/fixtures/moc_session_golden.json`
- Modify: `crates/lbg-moc/src/lib.rs` (add module, replace `simulate()` body at lines 66-162)

**Interfaces:**
- Produces:
  - `lbg_moc::Session::new(p: &MocParams, b0: &Vec6, l0: &Vec6, g0: &Vec6) -> Result<Session, String>`
  - `Session::advance(&mut self, until_s: f64, trig: &Triggers) -> StopReport`
  - `Session::peek(&self) -> StopReport`
  - `Session::set_params(&mut self, overrides: &serde_json::Value) -> Result<(), String>`
  - `Session::run_to_end(&mut self)`, `terminal(&self) -> bool`, `t(&self) -> f64`, `captured(&self) -> bool`, `logs(&self) -> &Logs`, `into_logs(self) -> Logs`, `score(&self) -> f64`
  - `Triggers { guard_within: Option<f64>, lady_within: Option<f64>, stop_on_cbf: bool }` (serde, deny_unknown_fields, default)
  - `StopReport` (serde Serialize) fields: `t, k, reason, x_b, x_l, x_g, d_bl, d_bg, closing_bg, closing_bl, steps_since_last, cbf_frac_since_last, breach_since_last, d_bl_min, d_bg_min, terminal`
  - `reason` ∈ `"start" | "time" | "guard_within" | "lady_within" | "cbf_engaged" | "capture" | "horizon"`

- [ ] **Step 1: Write the golden dump and golden check (pre-refactor)**

Create `crates/lbg-moc/tests/session.rs` with only the golden parts first:

```rust
//! Session (stateful closed loop) tests. `simulate()` is frozen by a golden
//! hash taken BEFORE the Session refactor; a session advanced in segments
//! without set_params must reproduce simulate() bit for bit.
//!
//! Run in release: `cargo test --release -p lbg-moc --test session`.

use lbg_dynamics::Vec6;
use lbg_moc::{simulate, Logs, MocParams, B0, G0, L0};
use serde_json::json;

const SCENARIOS: [(&str, &str, Option<f64>); 5] = [
    ("pd", "pd", None),
    ("lqdg", "lqdg", None),
    ("lqdg_defender_easy", "lqdg_defender", Some(0.3)),
    ("lqdg_hybrid", "lqdg_hybrid", Some(0.3)),
    ("lqdg_defender_hard", "lqdg_defender", Some(0.7)),
];

const GOLDEN: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../tests/fixtures/moc_session_golden.json");

fn v(a: [f64; 6]) -> Vec6 {
    Vec6::from_row_slice(&a)
}

fn params(guard: &str, alpha: Option<f64>) -> MocParams {
    let kwargs = match alpha {
        Some(a) => json!({ "alpha": a }),
        None => json!({}),
    };
    serde_json::from_value(json!({ "guard_policy": guard, "guard_policy_kwargs": kwargs })).unwrap()
}

fn fnv(h: &mut u64, x: u64) {
    for b in x.to_le_bytes() {
        *h ^= b as u64;
        *h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
}

fn hash_logs(l: &Logs) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for s in l.x_b.iter().chain(&l.x_l).chain(&l.x_g) {
        for x in s {
            fnv(&mut h, x.to_bits());
        }
    }
    for u in &l.u_b {
        for x in u {
            fnv(&mut h, x.to_bits());
        }
    }
    for x in l.d_bl.iter().chain(&l.d_bg) {
        fnv(&mut h, x.to_bits());
    }
    for c in &l.cbf_active {
        fnv(&mut h, *c as u64);
    }
    fnv(&mut h, l.qp_failures as u64);
    fnv(&mut h, l.d_bl.len() as u64);
    h
}

#[test]
#[ignore = "run ONCE before the Session refactor to freeze simulate()"]
fn dump_golden() {
    let mut m = serde_json::Map::new();
    for (name, guard, alpha) in SCENARIOS {
        let (logs, score) = simulate(&params(guard, alpha), &v(B0), &v(L0), &v(G0)).unwrap();
        m.insert(
            name.into(),
            json!({ "hash": format!("{:016x}", hash_logs(&logs)), "steps": logs.d_bl.len(), "score": score }),
        );
    }
    std::fs::write(GOLDEN, serde_json::to_string_pretty(&m).unwrap()).unwrap();
}

#[test]
fn simulate_matches_pre_refactor_golden() {
    let golden: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(GOLDEN).unwrap()).unwrap();
    for (name, guard, alpha) in SCENARIOS {
        let (logs, _) = simulate(&params(guard, alpha), &v(B0), &v(L0), &v(G0)).unwrap();
        assert_eq!(
            format!("{:016x}", hash_logs(&logs)),
            golden[name]["hash"].as_str().unwrap(),
            "{name}: simulate() changed"
        );
    }
}
```

- [ ] **Step 2: Freeze the golden with the CURRENT (pre-refactor) code**

Run (repo root; check `free -g` first, see Global Constraints):
```bash
CARGO_BUILD_JOBS=4 cargo test --release -p lbg-moc --test session -- --ignored dump_golden
CARGO_BUILD_JOBS=4 cargo test --release -p lbg-moc --test session simulate_matches_pre_refactor_golden
```
Expected: both pass; `tests/fixtures/moc_session_golden.json` holds 5 entries with 16-hex-digit hashes. Do not regenerate this file after Step 5.

- [ ] **Step 3: Add the failing Session tests**

Append to `crates/lbg-moc/tests/session.rs`, and change its `use lbg_moc::...` line to `use lbg_moc::{simulate, Logs, MocParams, Session, Triggers, B0, G0, L0};`:

```rust
fn session(name_guard: &str, alpha: Option<f64>) -> Session {
    Session::new(&params(name_guard, alpha), &v(B0), &v(L0), &v(G0)).unwrap()
}

fn dist(a: &[f64; 6], b: &[f64; 6]) -> f64 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
}

#[test]
fn segmented_session_is_bit_identical_to_simulate() {
    let segs = [7.3, 60.0, 0.2, 120.0, 33.0];
    for (name, guard, alpha) in SCENARIOS {
        let (reference, _) = simulate(&params(guard, alpha), &v(B0), &v(L0), &v(G0)).unwrap();
        let mut s = session(guard, alpha);
        let (mut t, mut i) = (0.0, 0usize);
        while !s.terminal() {
            t += segs[i % segs.len()];
            i += 1;
            s.advance(t, &Triggers::default());
        }
        assert_eq!(hash_logs(s.logs()), hash_logs(&reference), "{name}");
    }
}

#[test]
fn peek_reports_the_start() {
    let s = session("pd", None);
    let r = s.peek();
    assert_eq!(r.reason, "start");
    assert_eq!(r.k, 0);
    assert!((r.d_bg - dist(&B0, &G0)).abs() < 1e-9);
    assert!(r.d_bl_min.is_finite() && r.d_bg_min.is_finite());
    assert!(!r.terminal);
}

#[test]
fn time_stop_lands_on_the_requested_step() {
    let mut s = session("pd", None);
    let r = s.advance(60.0, &Triggers::default());
    assert_eq!(r.reason, "time");
    assert_eq!(r.k, 300);
    assert_eq!(r.steps_since_last, 300);
    let r2 = s.advance(60.0, &Triggers::default());
    assert_eq!(r2.k, 300, "advancing to a past time takes no steps");
    assert_eq!(r2.steps_since_last, 0);
}

#[test]
fn guard_trigger_fires_on_the_first_crossing() {
    let p = params("lqdg", None);
    let (full, _) = simulate(&p, &v(B0), &v(L0), &v(G0)).unwrap();
    let mut s = session("lqdg", None);
    let thr = s.peek().d_bg - 50.0;
    let first = (1..full.x_b.len()).find(|&j| dist(&full.x_b[j], &full.x_g[j]) < thr);
    let r = s.advance(900.0, &Triggers { guard_within: Some(thr), ..Default::default() });
    match first {
        Some(j) => {
            assert_eq!(r.reason, "guard_within");
            assert_eq!(r.k, j);
            assert!(r.d_bg < thr);
        }
        None => assert!(r.terminal),
    }
}

#[test]
fn already_inside_does_not_retrigger() {
    let mut s = session("pd", None);
    let r = s.advance(30.0, &Triggers { guard_within: Some(1.0e6), ..Default::default() });
    assert_eq!(r.reason, "time", "distance already below R at segment start must not stop");
}

#[test]
fn end_is_terminal_and_sticky() {
    let mut s = session("pd", None);
    let r = s.advance(f64::INFINITY, &Triggers::default());
    assert!(r.terminal);
    assert!(r.reason == "capture" || r.reason == "horizon");
    let k = r.k;
    let r2 = s.advance(f64::INFINITY, &Triggers::default());
    assert_eq!(r2.k, k);
    assert_eq!(r2.steps_since_last, 0);
}

#[test]
fn set_params_rejects_scenario_keys_atomically() {
    let mut a = session("pd", None);
    let mut b = session("pd", None);
    assert!(a.set_params(&json!({ "guard_policy": "lqdg" })).is_err());
    assert!(a.set_params(&json!({ "d_min": 10.0 })).is_err());
    assert!(a.set_params(&json!({ "u_max": 1.0 })).is_err());
    assert!(a.set_params(&json!({ "wL_pos": 500.0, "use_CBF": false })).is_err(), "bad key anywhere rejects all");
    a.run_to_end();
    b.run_to_end();
    assert_eq!(hash_logs(a.logs()), hash_logs(b.logs()), "rejected calls changed nothing");
}

#[test]
fn set_params_changes_the_rest_of_the_flight() {
    let mut a = session("pd", None);
    let mut b = session("pd", None);
    a.advance(60.0, &Triggers::default());
    b.advance(60.0, &Triggers::default());
    assert_eq!(hash_logs(a.logs()), hash_logs(b.logs()));
    a.set_params(&json!({ "wL_pos": 500.0, "Kkoz": 4, "waypoints": [[0.0, 0.0, 60.0]], "wp_radius": 15.0 }))
        .unwrap();
    a.run_to_end();
    b.run_to_end();
    assert_ne!(hash_logs(a.logs()), hash_logs(b.logs()));
}
```

- [ ] **Step 4: Run to verify they fail**

Run: `CARGO_BUILD_JOBS=4 cargo test --release -p lbg-moc --test session`
Expected: compile error `no Session in the root` (or `unresolved import lbg_moc::Session`).

- [ ] **Step 5: Implement `session.rs` and make `simulate()` a wrapper**

Create `crates/lbg-moc/src/session.rs`:

```rust
//! Stateful closed loop for supervisory (live) control.
//!
//! `Session` is the loop body of the original `simulate()` one step at a
//! time, so a supervisor can stop the flight at checkpoints, re-set the
//! controller's tunable knobs and resume. `simulate()` is
//! `Session::new(..)?.run_to_end()`, so a session advanced in any segments
//! without `set_params` is bit-identical to one `simulate()` call
//! (`tests/session.rs`). The Guard object is built once and lives for the
//! whole flight, so any internal Guard state (the hybrid's mode) carries
//! across checkpoints.

use lbg_dynamics::{hcw_discretized, Mat6, Mat6x3, Vec3, Vec6};
use lbg_policies::GuardPolicy;
use nalgebra::DVector;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::{arr, build_guard, cbf_project, composite_score, pos, solve_qp, KozInputs, Logs, MocParams, MpcBuilder};

/// Keys `set_params` accepts: the ten BOUNDS knobs plus waypoint guidance.
/// Everything else (Guard, initial states, d_min, horizon, dt, u_max, the
/// CBF switch) is the pinned scenario and is rejected.
pub const TUNABLE_KEYS: [&str; 12] = [
    "wL_pos", "wL_vel", "wU", "wKOZ", "terminal_factor", "gammaK", "Kkoz", "buffer_extra", "cbf_k0", "cbf_k1",
    "waypoints", "wp_radius",
];

/// Event stops for `advance`. Distance triggers are edge-triggered: they
/// fire when the distance crosses below R during the segment, never when it
/// was already below R at the segment start (that would stop every step).
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Triggers {
    pub guard_within: Option<f64>,
    pub lady_within: Option<f64>,
    pub stop_on_cbf: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct StopReport {
    pub t: f64,
    pub k: usize,
    /// "start" | "time" | "guard_within" | "lady_within" | "cbf_engaged" | "capture" | "horizon"
    pub reason: String,
    pub x_b: [f64; 6],
    pub x_l: [f64; 6],
    pub x_g: [f64; 6],
    pub d_bl: f64,
    pub d_bg: f64,
    /// Rate the distance shrinks, m/s (> 0 when closing).
    pub closing_bg: f64,
    pub closing_bl: f64,
    pub steps_since_last: usize,
    pub cbf_frac_since_last: f64,
    pub breach_since_last: bool,
    pub d_bl_min: f64,
    pub d_bg_min: f64,
    pub terminal: bool,
}

pub struct Session {
    p: MocParams,
    guard: Box<dyn GuardPolicy>,
    a_d: Mat6,
    b_d: Mat6x3,
    builder: MpcBuilder,
    xb: Vec6,
    xl: Vec6,
    xg: Vec6,
    k: usize,
    n_sim: usize,
    u_prev: Vec3,
    wp_idx: usize,
    captured: bool,
    logs: Logs,
    seg_steps: usize,
    seg_cbf: usize,
    seg_breach: bool,
}

fn make_builder(p: &MocParams, a_d: &Mat6, b_d: &Mat6x3) -> MpcBuilder {
    let qbar = MpcBuilder::qbar_diag(p.Hp, p.wL_pos, p.wL_vel, p.terminal_factor);
    MpcBuilder::new(a_d, b_d, p.Hp, p.Hu, &qbar, p.wU)
}

fn vel(x: &Vec6) -> Vec3 {
    x.fixed_rows::<3>(3).into_owned()
}

fn closing(r: Vec3, v: Vec3) -> f64 {
    let d = r.norm();
    if d > 1e-9 {
        -r.dot(&v) / d
    } else {
        0.0
    }
}

impl Session {
    pub fn new(p: &MocParams, b0: &Vec6, l0: &Vec6, g0: &Vec6) -> Result<Self, String> {
        p.validate()?;
        let guard = build_guard(p)?;
        let (a_d, b_d) = hcw_discretized(p.n_mean_motion(), p.dt);
        let builder = make_builder(p, &a_d, &b_d);
        let mut logs = Logs::default();
        logs.x_b.push(arr(b0));
        logs.x_l.push(arr(l0));
        logs.x_g.push(arr(g0));
        Ok(Self {
            p: p.clone(),
            guard,
            a_d,
            b_d,
            builder,
            xb: *b0,
            xl: *l0,
            xg: *g0,
            k: 0,
            n_sim: p.n_sim(),
            u_prev: Vec3::zeros(),
            wp_idx: 0,
            captured: false,
            logs,
            seg_steps: 0,
            seg_cbf: 0,
            seg_breach: false,
        })
    }

    pub fn t(&self) -> f64 {
        self.k as f64 * self.p.dt
    }

    pub fn terminal(&self) -> bool {
        self.captured || self.k >= self.n_sim
    }

    pub fn captured(&self) -> bool {
        self.captured
    }

    pub fn logs(&self) -> &Logs {
        &self.logs
    }

    pub fn into_logs(self) -> Logs {
        self.logs
    }

    pub fn score(&self) -> f64 {
        composite_score(self.logs.d_bl_min(), self.logs.d_bg_min())
    }

    /// One closed-loop step: the loop body of the original `simulate()`,
    /// operation for operation. Returns whether the ECBF changed the command.
    fn step(&mut self) -> bool {
        let (a_d, b_d) = (self.a_d, self.b_d);
        let p = &self.p;
        let hp = p.Hp;
        let k = self.k;
        let (xb, xl, xg) = (self.xb, self.xl, self.xg);

        // Passive Lady: free-drift prediction over the horizon.
        let mut target = DVector::zeros(6 * hp);
        let mut x = xl;
        for i in 0..hp {
            x = a_d * x;
            target.rows_mut(i * 6, 6).copy_from(&x);
        }

        // Relative waypoints: offset the whole Lady prediction.
        if self.wp_idx < p.waypoints.len() {
            let off = Vec3::from(p.waypoints[self.wp_idx]);
            if (pos(&xb) - (pos(&xl) + off)).norm() < p.wp_radius {
                self.wp_idx += 1;
            }
            if self.wp_idx < p.waypoints.len() {
                let off = Vec3::from(p.waypoints[self.wp_idx]);
                for i in 0..hp {
                    for d in 0..3 {
                        target[i * 6 + d] += off[d];
                    }
                }
            }
        }

        let xg_pred = self.guard.predict_horizon(&xb, &xl, &xg, &a_d, &b_d, hp);
        let d_bg_now = (pos(&xb) - pos(&xg)).norm().max(1e-9);
        let kkoz = if d_bg_now > p.d_min + p.buffer_extra { 0 } else { p.Kkoz.min(hp) };

        let qp = self.builder.build_qp(
            &xb,
            &target,
            p.u_max,
            p.du_max,
            &self.u_prev,
            &KozInputs { xg_pred: &xg_pred, kkoz, dmin: p.d_min, gamma_k: p.gammaK, w_koz: p.wKOZ },
        );
        let (z, ok) = solve_qp(&qp);
        let mut u_cmd = if ok {
            Vec3::new(z[0], z[1], z[2])
        } else {
            self.logs.qp_failures += 1;
            (pos(&xl) - pos(&xb)).map(|v| 1e-3 * if v > 0.0 { 1.0 } else if v < 0.0 { -1.0 } else { 0.0 })
        };

        // Belt-and-suspenders rate and magnitude limits.
        let du = (u_cmd - self.u_prev).map(|v| v.clamp(-p.du_max, p.du_max));
        u_cmd = (self.u_prev + du).map(|v| v.clamp(-p.u_max, p.u_max));

        // Hard ECBF projection.
        let r_bg = pos(&xb) - pos(&xg);
        let v_bg = xb.fixed_rows::<3>(3) - xg.fixed_rows::<3>(3);
        let d_bg_k = r_bg.norm().max(1e-9);
        let n_hat = r_bg / d_bg_k;
        let h_val = d_bg_k - p.d_min;
        let h_dot = n_hat.dot(&v_bg);
        let a_g = self.guard.compute_acceleration(&xb, &xl, &xg, k as f64 * p.dt);
        let rhs = -n_hat.dot(&a_g) - p.cbf_k1 * h_dot - p.cbf_k0 * h_val;
        let u_safe = if p.use_CBF { cbf_project(&u_cmd, &n_hat, rhs, p.u_max) } else { u_cmd };
        let cbf_active = (u_safe - u_cmd).norm() > 1e-6;
        self.logs.cbf_active.push(cbf_active);

        let d_bl_k = (pos(&xb) - pos(&xl)).norm();
        let d_bg_log = (pos(&xb) - pos(&xg)).norm();
        self.logs.d_bl.push(d_bl_k);
        self.logs.d_bg.push(d_bg_log);
        self.logs.u_b.push([u_safe[0], u_safe[1], u_safe[2]]);

        self.xb = a_d * xb + b_d * u_safe;
        self.xl = a_d * xl;
        self.xg = a_d * xg + b_d * a_g;
        self.logs.x_b.push(arr(&self.xb));
        self.logs.x_l.push(arr(&self.xl));
        self.logs.x_g.push(arr(&self.xg));
        self.u_prev = u_safe;
        if d_bg_log < p.d_min {
            self.seg_breach = true;
        }
        self.k += 1;
        if d_bl_k < 1.0 {
            self.captured = true;
        }
        cbf_active
    }

    pub fn run_to_end(&mut self) {
        while !self.terminal() {
            self.step();
        }
    }

    /// Fly until sim time `until_s` (infinite = to the end), an event in
    /// `trig`, capture, or the horizon, whichever comes first.
    pub fn advance(&mut self, until_s: f64, trig: &Triggers) -> StopReport {
        self.seg_steps = 0;
        self.seg_cbf = 0;
        self.seg_breach = false;
        let until_k = if until_s.is_finite() {
            ((until_s / self.p.dt).round().max(0.0) as usize).min(self.n_sim)
        } else {
            self.n_sim
        };
        let d_bg0 = (pos(&self.xb) - pos(&self.xg)).norm();
        let d_bl0 = (pos(&self.xb) - pos(&self.xl)).norm();
        loop {
            if self.captured {
                return self.report("capture");
            }
            if self.k >= self.n_sim {
                return self.report("horizon");
            }
            if self.k >= until_k {
                return self.report("time");
            }
            let cbf = self.step();
            self.seg_steps += 1;
            if cbf {
                self.seg_cbf += 1;
            }
            if self.captured {
                return self.report("capture");
            }
            let d_bg = (pos(&self.xb) - pos(&self.xg)).norm();
            let d_bl = (pos(&self.xb) - pos(&self.xl)).norm();
            if let Some(r) = trig.guard_within {
                if d_bg0 >= r && d_bg < r {
                    return self.report("guard_within");
                }
            }
            if let Some(r) = trig.lady_within {
                if d_bl0 >= r && d_bl < r {
                    return self.report("lady_within");
                }
            }
            if trig.stop_on_cbf && cbf {
                return self.report("cbf_engaged");
            }
        }
    }

    /// The current state as a report, without stepping.
    pub fn peek(&self) -> StopReport {
        self.report("start")
    }

    fn report(&self, reason: &str) -> StopReport {
        let d_bl = (pos(&self.xb) - pos(&self.xl)).norm();
        let d_bg = (pos(&self.xb) - pos(&self.xg)).norm();
        let (d_bl_min, d_bg_min) = if self.logs.d_bl.is_empty() {
            (d_bl, d_bg)
        } else {
            (self.logs.d_bl_min(), self.logs.d_bg_min())
        };
        StopReport {
            t: self.t(),
            k: self.k,
            reason: reason.to_string(),
            x_b: arr(&self.xb),
            x_l: arr(&self.xl),
            x_g: arr(&self.xg),
            d_bl,
            d_bg,
            closing_bg: closing(pos(&self.xb) - pos(&self.xg), vel(&self.xb) - vel(&self.xg)),
            closing_bl: closing(pos(&self.xb) - pos(&self.xl), vel(&self.xb) - vel(&self.xl)),
            steps_since_last: self.seg_steps,
            cbf_frac_since_last: if self.seg_steps > 0 { self.seg_cbf as f64 / self.seg_steps as f64 } else { 0.0 },
            breach_since_last: self.seg_breach,
            d_bl_min,
            d_bg_min,
            terminal: self.terminal(),
        }
    }

    /// Re-set tunable controller knobs mid-flight. All-or-nothing: any
    /// non-tunable key or invalid value rejects the whole call.
    pub fn set_params(&mut self, overrides: &Value) -> Result<(), String> {
        let obj = overrides.as_object().ok_or("set_params expects a JSON object")?;
        let mut p = self.p.clone();
        let num = |k: &str, v: &Value| v.as_f64().ok_or_else(|| format!("{k} must be a number"));
        for (k, v) in obj {
            match k.as_str() {
                "wL_pos" => p.wL_pos = num(k, v)?,
                "wL_vel" => p.wL_vel = num(k, v)?,
                "wU" => p.wU = num(k, v)?,
                "wKOZ" => p.wKOZ = num(k, v)?,
                "terminal_factor" => p.terminal_factor = num(k, v)?,
                "gammaK" => p.gammaK = num(k, v)?,
                "Kkoz" => {
                    p.Kkoz = v.as_u64().ok_or_else(|| "Kkoz must be a non-negative integer".to_string())? as usize
                }
                "buffer_extra" => p.buffer_extra = num(k, v)?,
                "cbf_k0" => p.cbf_k0 = num(k, v)?,
                "cbf_k1" => p.cbf_k1 = num(k, v)?,
                "waypoints" => {
                    p.waypoints = serde_json::from_value(v.clone()).map_err(|e| format!("waypoints: {e}"))?
                }
                "wp_radius" => p.wp_radius = num(k, v)?,
                other => {
                    return Err(format!(
                        "{other} is not a tunable controller parameter (allowed: {})",
                        TUNABLE_KEYS.join(", ")
                    ))
                }
            }
        }
        p.validate()?;
        if ["wL_pos", "wL_vel", "wU", "terminal_factor"].iter().any(|k| obj.contains_key(*k)) {
            self.builder = make_builder(&p, &self.a_d, &self.b_d);
        }
        if obj.contains_key("waypoints") {
            self.wp_idx = 0;
        }
        self.p = p;
        Ok(())
    }
}
```

In `crates/lbg-moc/src/lib.rs`:
- add `pub mod session;` after `pub mod params;`;
- add `pub use session::{Session, StopReport, Triggers, TUNABLE_KEYS};` after `pub use params::MocParams;`;
- replace the whole body of `pub fn simulate(...)` (currently lines 66-162) with:

```rust
/// Run the closed loop. Returns (logs, score).
pub fn simulate(p: &MocParams, b0: &Vec6, l0: &Vec6, g0: &Vec6) -> Result<(Logs, f64), String> {
    let mut s = Session::new(p, b0, l0, g0)?;
    s.run_to_end();
    let score = s.score();
    Ok((s.into_logs(), score))
}
```

Then remove any imports `cargo build` reports as unused in `lib.rs` (for example `DVector`, if `mpc_step` does not use it). `arr` and `pos` stay private in `lib.rs`; the child module `session` can use them.

- [ ] **Step 6: Run all lbg-moc tests**

Run: `CARGO_BUILD_JOBS=4 cargo test --release -p lbg-moc`
Expected: all pass, including `simulate_matches_pre_refactor_golden`, `segmented_session_is_bit_identical_to_simulate` and `python_parity`. If the golden check fails, the step body drifted from the original. Diff `step()` against `git show HEAD:crates/lbg-moc/src/lib.rs` lines 85-160 and fix it; never regenerate the golden.

---

### Task 2: Python binding `lbg.MocSession`, `.venv-live`, `LiveSession`

**Files:**
- Modify: `crates/lbg-py/src/lib.rs` (`moc_simulate` at ~line 424; module init at ~line 516)
- Create: `moc/live/__init__.py`, `moc/live/session.py`
- Test: `moc/tests/test_live_session.py`
- Modify: `.gitignore`

**Interfaces:**
- Consumes: `lbg_moc::{Session, Triggers, StopReport, Logs}` from Task 1.
- Produces (Python):
  - `lbg.MocSession(params_json: str, b0, l0, g0)` with:
    - `.advance(until_s: float, triggers_json: str | None = None) -> str` (StopReport JSON)
    - `.peek() -> str`
    - `.set_params(overrides_json: str) -> None` (raises `ValueError`)
    - `.logs() -> dict` (same keys as `lbg.moc_simulate`)
    - `.t: float`, `.terminal: bool`
  - `live.session.default_config() -> dict` (10 BOUNDS knobs at `Params()` defaults)
  - `live.session.LiveSession(scenario_name)` with `.params` (`Params`), `.scenario_name`, `.t`, `.terminal`, `.peek() -> dict`, `.advance(until_s, guard_within=None, lady_within=None, stop_on_cbf=False) -> dict`, `.set_params(overrides: dict)`, `.logs() -> dict`

- [ ] **Step 1: Write the failing Python test**

Create `moc/tests/test_live_session.py`:

```python
"""lbg.MocSession through live.session.LiveSession: a flight advanced in
segments equals one-shot simulate(); knobs change the flight; scenario keys
are rejected.

Run: .venv-live/bin/python tests/test_live_session.py
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from live.session import LiveSession, default_config  # noqa: E402
from lbg_core.simulate import simulate  # noqa: E402
from oracle.evaluate import BOUNDS, SCENARIOS, _params_from_config  # noqa: E402


def main() -> int:
    fails = 0

    def check(name, cond):
        nonlocal fails
        print(("PASS " if cond else "FAIL ") + name)
        fails += 0 if cond else 1

    check("default_config has the 10 knobs", sorted(default_config()) == sorted(BOUNDS))

    for name in ("pd", "lqdg_hybrid"):
        s = LiveSession(name)
        t = 0.0
        while not s.terminal:
            t += 45.0
            s.advance(t)
        scen = SCENARIOS[name]
        p = _params_from_config(default_config(), scen, seed=0)
        ref, _ = simulate(p, scen["B0"], scen["L0"], scen["G0"])
        live = s.logs()
        check(f"{name}: segmented == simulate (d_BL)", np.array_equal(np.asarray(live["d_BL"]), ref.d_BL))
        check(f"{name}: segmented == simulate (d_BG)", np.array_equal(np.asarray(live["d_BG"]), ref.d_BG))

    s = LiveSession("pd")
    r = s.peek()
    check("peek at start", r["reason"] == "start" and r["t"] == 0.0 and len(r["x_b"]) == 6)
    r = s.advance(60.0)
    check("advance 60 s", r["reason"] == "time" and abs(r["t"] - 60.0) < 1e-9)
    try:
        s.set_params({"d_min": 10.0})
        check("d_min rejected", False)
    except ValueError:
        check("d_min rejected", True)
    s.set_params({"wL_pos": 400.0})
    a = s.advance(float("inf"))
    b = LiveSession("pd")
    b.advance(float("inf"))
    check("knob changed the flight", not np.array_equal(np.asarray(s.logs()["d_BL"]),
                                                       np.asarray(b.logs()["d_BL"])))
    check("terminal after inf", a["terminal"] and s.terminal)

    try:
        LiveSession("nope")
        check("unknown scenario rejected", False)
    except ValueError:
        check("unknown scenario rejected", True)

    print("\nALL PASS" if not fails else f"\n{fails} FAILED")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
```

- [ ] **Step 2: Add the binding**

In `crates/lbg-py/src/lib.rs`, factor the dict building out of `moc_simulate` and add the class. Replace the body of `moc_simulate` after the `let (logs, score) = ...;` line with `logs_dict(py, &logs, score)`, and add above it:

```rust
fn logs_dict<'py>(py: Python<'py>, logs: &lbg_moc::Logs, score: f64) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("X_B", logs.x_b.clone())?;
    d.set_item("X_L", logs.x_l.clone())?;
    d.set_item("X_G", logs.x_g.clone())?;
    d.set_item("U_B", logs.u_b.clone())?;
    d.set_item("d_BL", logs.d_bl.clone())?;
    d.set_item("d_BG", logs.d_bg.clone())?;
    d.set_item("cbf_active", logs.cbf_active.clone())?;
    d.set_item("qp_failures", logs.qp_failures)?;
    d.set_item("score", score)?;
    Ok(d)
}

fn json_err<E: std::fmt::Display>(e: E) -> PyErr {
    PyValueError::new_err(e.to_string())
}

/// Stateful MoC closed loop for supervisory control: advance to checkpoints,
/// re-set tunable knobs, resume. Reports cross as JSON strings.
#[pyclass(name = "MocSession")]
struct PyMocSession {
    inner: lbg_moc::Session,
}

#[pymethods]
impl PyMocSession {
    #[new]
    fn new(params_json: &str, b0: Vec<f64>, l0: Vec<f64>, g0: Vec<f64>) -> PyResult<Self> {
        let p = moc_params(params_json)?;
        let (b0, l0, g0) = (parse_x6(b0)?, parse_x6(l0)?, parse_x6(g0)?);
        let inner = lbg_moc::Session::new(&p, &b0, &l0, &g0).map_err(PyValueError::new_err)?;
        Ok(Self { inner })
    }

    /// Fly to sim time `until_s` (or an event); returns the stop report JSON.
    #[pyo3(signature = (until_s, triggers_json=None))]
    fn advance(&mut self, until_s: f64, triggers_json: Option<&str>) -> PyResult<String> {
        let trig: lbg_moc::Triggers = match triggers_json {
            Some(s) => serde_json::from_str(s).map_err(json_err)?,
            None => lbg_moc::Triggers::default(),
        };
        serde_json::to_string(&self.inner.advance(until_s, &trig)).map_err(json_err)
    }

    fn peek(&self) -> PyResult<String> {
        serde_json::to_string(&self.inner.peek()).map_err(json_err)
    }

    fn set_params(&mut self, overrides_json: &str) -> PyResult<()> {
        let v: serde_json::Value = serde_json::from_str(overrides_json).map_err(json_err)?;
        self.inner.set_params(&v).map_err(PyValueError::new_err)
    }

    fn logs<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        logs_dict(py, self.inner.logs(), self.inner.score())
    }

    #[getter]
    fn t(&self) -> f64 {
        self.inner.t()
    }

    #[getter]
    fn terminal(&self) -> bool {
        self.inner.terminal()
    }
}
```

In the `#[pymodule]` function add `m.add_class::<PyMocSession>()?;` after `m.add_class::<PyEnv>()?;`. If pyo3 refuses the class because `Box<dyn GuardPolicy>` is not `Send`, use `#[pyclass(name = "MocSession", unsendable)]`.

- [ ] **Step 3: Build the wheel into an isolated venv**

Run from repo root (check `free -g` first):
```bash
cp -a moc/.venv moc/.venv-live
(cd crates/lbg-py && CARGO_BUILD_JOBS=4 maturin build --release -o ../../target/wheels-live)
moc/.venv-live/bin/python -m pip install --force-reinstall --no-deps target/wheels-live/lbg-*.whl
moc/.venv-live/bin/python -c "import lbg; print(lbg.MocSession)"
```
Expected: `<class 'builtins.MocSession'>`. `moc/.venv` is untouched. Add `.venv-live/` to `.gitignore` under the existing `.venv/` line.

- [ ] **Step 4: Write `moc/live/__init__.py` (empty) and `moc/live/session.py`**

```python
"""Python front end for lbg.MocSession, the stateful closed loop.

A session is always built from a pinned study scenario: Guard, initial
states and d_min come from oracle.evaluate.SCENARIOS, and the controller
starts at the Params() defaults. Only the tunable knobs can change mid-flight
(enforced in Rust, crates/lbg-moc/src/session.rs).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import lbg  # noqa: E402
from lbg_core.simulate import Params  # noqa: E402
from oracle.evaluate import PARAM_NAMES, SCENARIOS, _params_from_config  # noqa: E402


def default_config() -> dict:
    p = Params()
    return {n: getattr(p, n) for n in PARAM_NAMES}


class LiveSession:
    def __init__(self, scenario_name: str):
        if scenario_name not in SCENARIOS:
            raise ValueError(f"unknown scenario {scenario_name!r}; choices: {list(SCENARIOS)}")
        scen = SCENARIOS[scenario_name]
        self.scenario_name = scenario_name
        self.params = _params_from_config(default_config(), scen, seed=0)
        self._s = lbg.MocSession(self.params.to_json(), list(scen["B0"]),
                                 list(scen["L0"]), list(scen["G0"]))

    @property
    def t(self) -> float:
        return self._s.t

    @property
    def terminal(self) -> bool:
        return self._s.terminal

    def peek(self) -> dict:
        return json.loads(self._s.peek())

    def advance(self, until_s: float, guard_within: float | None = None,
                lady_within: float | None = None, stop_on_cbf: bool = False) -> dict:
        trig: dict = {"stop_on_cbf": bool(stop_on_cbf)}
        if guard_within is not None:
            trig["guard_within"] = float(guard_within)
        if lady_within is not None:
            trig["lady_within"] = float(lady_within)
        return json.loads(self._s.advance(float(until_s), json.dumps(trig)))

    def set_params(self, overrides: dict) -> None:
        self._s.set_params(json.dumps(overrides))

    def logs(self) -> dict:
        return self._s.logs()
```

- [ ] **Step 5: Run the test**

Run: `cd moc && .venv-live/bin/python tests/test_live_session.py`
Expected: every line `PASS`, then `ALL PASS`.

---

### Task 3: `Flight`: live tools, caps, gating, record

**Files:**
- Create: `moc/live/flight.py`
- Test: `moc/tests/test_live_flight.py`

**Interfaces:**
- Consumes: `LiveSession` (Task 2).
- Produces:
  - constants `NEXT_S_MIN=20.0, NEXT_S_MAX=120.0, NEXT_S_DEFAULT=60.0, CHECKPOINT_CAP=25, TURNS_PER_CHECKPOINT=4, D_KEEPOUT=80.0`
  - `Flight(session: LiveSession)` with:
    - `.s`, `.settings: dict`, `.checkpoints: list[dict]`, `.turns_total: int`, `.reconfigurations: int`, `.auto_continues: int`, `.imagine_calls: int`, `.imagine_wall_s: float`, `.imagine_log: list`
    - `.on_turn()`
    - `.set_controller(params=None, waypoints=None, wp_radius=None) -> dict`
    - `.continue_flight(next_s=60.0, guard_within_m=None, lady_within_m=None, stop_on_cbf=False) -> dict`
    - `.start_view() -> dict`
    - `.gate(name: str, fn) -> callable`
    - `.finish() -> None`
    - `.record() -> dict` with keys: `t_end_s, d_BL_min, d_BG_min, reached_lady, captured, feasible, breach, checkpoints, n_checkpoints, reconfigurations, auto_continues, llm_turns, qp_failures, final_settings`

- [ ] **Step 1: Write the failing test**

Create `moc/tests/test_live_flight.py`:

```python
"""Flight: the live tool layer around a LiveSession. No LLM.

Run: .venv-live/bin/python tests/test_live_flight.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from live import flight as fl  # noqa: E402
from live.flight import Flight  # noqa: E402
from live.session import LiveSession  # noqa: E402


def main() -> int:
    fails = 0

    def check(name, cond):
        nonlocal fails
        print(("PASS " if cond else "FAIL ") + name)
        fails += 0 if cond else 1

    f = Flight(LiveSession("pd"))
    v = f.start_view()
    check("start view at t=0", v["t_s"] == 0.0 and v["trigger"] == "start" and not v["flight_over"])
    check("start view has states", len(v["bandit"]) == 6 and len(v["guard"]) == 6)

    for bad in ({"params": {"d_min": 10}}, {"params": {"wL_pos": 1e9}}, {}):
        try:
            f.set_controller(**bad)
            check(f"rejects {bad}", False)
        except ValueError:
            check(f"rejects {bad}", True)
    out = f.set_controller(params={"wL_pos": 90, "Kkoz": 5.6}, waypoints=[[0, 0, 40]])
    check("settings updated", out["settings"]["wL_pos"] == 90.0 and out["settings"]["Kkoz"] == 6
          and out["settings"]["waypoints"] == [[0.0, 0.0, 40.0]])
    check("reconfiguration counted", f.reconfigurations == 1)

    r = f.continue_flight(next_s=5)
    check("next_s clamped up to 20", abs(r["t_s"] - 20.0) < 1e-6 and r["trigger"] == "time")
    r = f.continue_flight(next_s=500)
    check("next_s clamped down to 120", abs(r["t_s"] - 140.0) < 1e-6)
    check("checkpoint log", len(f.checkpoints) == 2 and f.checkpoints[0]["changes"]
          and f.checkpoints[0]["next_s"] == 20.0)

    # Per-checkpoint turn cap: a 5th turn at one checkpoint auto-continues.
    calls = []
    gated = f.gate("hcw_propagate", lambda **kw: calls.append(kw) or {"x": 1})
    for _ in range(fl.TURNS_PER_CHECKPOINT):
        f.on_turn()
    check("within cap runs the tool", gated(a=1) == {"x": 1} and len(calls) == 1)
    f.on_turn()
    t_before = f.s.t
    out = gated(a=2)
    check("over cap auto-continues", out.get("auto_continued") and len(calls) == 1
          and abs(f.s.t - t_before - 60.0) < 1e-6 and f.auto_continues == 1)
    check("auto checkpoint marked", f.checkpoints[-1]["auto"] is True)

    # Checkpoint cap: flies to the end.
    g = Flight(LiveSession("pd"))
    old = fl.CHECKPOINT_CAP
    fl.CHECKPOINT_CAP = 2
    try:
        g.continue_flight(30)
        r = g.continue_flight(30)
    finally:
        fl.CHECKPOINT_CAP = old
    check("checkpoint cap ends the flight", r["flight_over"] and g.s.terminal and "note" in r)
    over = g.gate("set_controller", g.set_controller)(params={"wL_pos": 50})
    check("tools after the end say so", over.get("flight_over") is True)

    h = Flight(LiveSession("pd"))
    h.finish()
    rec = h.record()
    check("finish flies to the end", h.s.terminal)
    for key in ("t_end_s", "d_BL_min", "d_BG_min", "reached_lady", "captured", "feasible", "breach",
                "checkpoints", "n_checkpoints", "reconfigurations", "auto_continues", "llm_turns",
                "qp_failures", "final_settings"):
        check(f"record has {key}", key in rec)
    check("captured implies keep-out", (not rec["captured"]) or rec["d_BG_min"] >= 80.0)

    print("\nALL PASS" if not fails else f"\n{fails} FAILED")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
```

- [ ] **Step 2: Run to verify it fails**

Run: `cd moc && .venv-live/bin/python tests/test_live_flight.py`
Expected: `ModuleNotFoundError: No module named 'live.flight'`.

- [ ] **Step 3: Implement `moc/live/flight.py`**

```python
"""One live flight: the tools the supervising agent calls, and their caps.

The agent never commands thrust. It re-sets the MPC/ECBF knobs
(set_controller) and flies on to its next checkpoint (continue_flight).
Every tool goes through `gate`, which enforces the per-checkpoint turn cap
(auto-continuing 60 s on the current settings) and answers "flight over"
once the flight has ended.
Spec: docs/superpowers/specs/2026-11-24-supervisory-live-control-design.md
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from oracle.evaluate import BOUNDS, PARAM_NAMES  # noqa: E402

NEXT_S_MIN, NEXT_S_MAX, NEXT_S_DEFAULT = 20.0, 120.0, 60.0
CHECKPOINT_CAP = 25
TURNS_PER_CHECKPOINT = 4
D_KEEPOUT = 80.0


def _r(x, nd=1):
    return None if x is None else round(float(x), nd)


class Flight:
    def __init__(self, session):
        self.s = session
        p = session.params
        self.settings = {n: getattr(p, n) for n in PARAM_NAMES}
        self.settings["waypoints"] = [list(map(float, w)) for w in (p.waypoints or [])]
        self.settings["wp_radius"] = float(p.wp_radius)
        self.checkpoints: list[dict] = []
        self.turns_total = 0
        self.turns_since_checkpoint = 0
        self.reconfigurations = 0
        self.auto_continues = 0
        self.imagine_calls = 0
        self.imagine_wall_s = 0.0
        self.imagine_log: list[dict] = []
        self._changes: list[dict] = []
        self._tools: list[str] = []

    # -- hooks -------------------------------------------------------------
    def on_turn(self) -> None:
        self.turns_total += 1
        self.turns_since_checkpoint += 1

    # -- views -------------------------------------------------------------
    def _view(self, rep: dict) -> dict:
        return {
            "t_s": _r(rep["t"]),
            "trigger": rep["reason"],
            "flight_over": bool(rep["terminal"]),
            "bandit": [_r(x, 2) for x in rep["x_b"]],
            "lady": [_r(x, 2) for x in rep["x_l"]],
            "guard": [_r(x, 2) for x in rep["x_g"]],
            "d_BL_m": _r(rep["d_bl"]),
            "d_BG_m": _r(rep["d_bg"]),
            "closing_BG_mps": _r(rep["closing_bg"], 3),
            "closing_BL_mps": _r(rep["closing_bl"], 3),
            "cbf_active_frac_since_last": _r(rep["cbf_frac_since_last"], 2),
            "keepout_breach_since_last": bool(rep["breach_since_last"]),
            "d_BL_min_so_far_m": _r(rep["d_bl_min"]),
            "d_BG_min_so_far_m": _r(rep["d_bg_min"]),
            "time_left_s": _r(self.s.params.T_sim - rep["t"]),
            "settings": dict(self.settings),
            "checkpoints_used": len(self.checkpoints),
            "checkpoint_cap": CHECKPOINT_CAP,
        }

    def start_view(self) -> dict:
        return self._view(self.s.peek())

    # -- tools -------------------------------------------------------------
    def set_controller(self, params: dict | None = None, waypoints: list | None = None,
                       wp_radius: float | None = None) -> dict:
        overrides: dict = {}
        for k, v in (params or {}).items():
            if k not in BOUNDS:
                raise ValueError(f"{k} is not tunable; choose from {PARAM_NAMES}")
            lo, hi, kind = BOUNDS[k]
            v = int(round(float(v))) if kind == "integer" else float(v)
            if not lo <= v <= hi:
                raise ValueError(f"{k}={v} outside [{lo}, {hi}]")
            overrides[k] = v
        if waypoints is not None:
            wps = []
            for w in waypoints:
                if len(w) != 3:
                    raise ValueError("each waypoint is [x, y, z] metres from the Lady")
                wps.append([float(c) for c in w])
            overrides["waypoints"] = wps
        if wp_radius is not None:
            if float(wp_radius) <= 0:
                raise ValueError("wp_radius must be positive")
            overrides["wp_radius"] = float(wp_radius)
        if not overrides:
            raise ValueError("nothing to change: pass params, waypoints or wp_radius")
        self.s.set_params(overrides)
        self.settings.update(overrides)
        self.reconfigurations += 1
        self._changes.append(overrides)
        return {"settings": dict(self.settings), "t_s": _r(self.s.t)}

    def continue_flight(self, next_s: float = NEXT_S_DEFAULT, guard_within_m: float | None = None,
                        lady_within_m: float | None = None, stop_on_cbf: bool = False) -> dict:
        return self._continue(next_s, guard_within_m, lady_within_m, stop_on_cbf, auto=False)

    def _continue(self, next_s, guard_within_m, lady_within_m, stop_on_cbf, auto: bool) -> dict:
        if self.s.terminal:
            return {"flight_over": True, **self.record_brief()}
        next_s = min(max(float(next_s), NEXT_S_MIN), NEXT_S_MAX)
        rep = self.s.advance(self.s.t + next_s, guard_within_m, lady_within_m, stop_on_cbf)
        self.checkpoints.append({
            "t": rep["t"], "trigger": rep["reason"], "next_s": next_s, "auto": auto,
            "triggers": {"guard_within_m": guard_within_m, "lady_within_m": lady_within_m,
                         "stop_on_cbf": bool(stop_on_cbf)},
            "changes": self._changes, "tools": self._tools, "turns": self.turns_since_checkpoint,
            "d_bl": rep["d_bl"], "d_bg": rep["d_bg"], "cbf_frac": rep["cbf_frac_since_last"],
        })
        self._changes, self._tools, self.turns_since_checkpoint = [], [], 0
        view = self._view(rep)
        if not rep["terminal"] and len(self.checkpoints) >= CHECKPOINT_CAP:
            rep = self.s.advance(float("inf"))
            view = self._view(rep)
            view["note"] = (f"checkpoint cap ({CHECKPOINT_CAP}) reached: the flight ran to the "
                            "end on the current settings")
        return view

    def gate(self, name: str, fn):
        def run(**kwargs):
            if self.s.terminal:
                return {"flight_over": True, **self.record_brief(),
                        "note": "The flight has ended. Stop calling tools and reply with a "
                                "one-line summary."}
            if name != "continue_flight" and self.turns_since_checkpoint > TURNS_PER_CHECKPOINT:
                self.auto_continues += 1
                report = self._continue(NEXT_S_DEFAULT, None, None, False, auto=True)
                return {"auto_continued": True, "report": report,
                        "note": (f"More than {TURNS_PER_CHECKPOINT} turns at one checkpoint: the "
                                 f"flight continued {NEXT_S_DEFAULT:.0f} s on the current "
                                 f"settings. {name} was not run.")}
            self._tools.append(name)
            return fn(**kwargs)
        return run

    # -- end ---------------------------------------------------------------
    def finish(self) -> None:
        if not self.s.terminal:
            self.s.advance(float("inf"))

    def record_brief(self) -> dict:
        logs = self.s.logs()
        d_bl = float(np.min(logs["d_BL"])) if len(logs["d_BL"]) else None
        d_bg = float(np.min(logs["d_BG"])) if len(logs["d_BG"]) else None
        return {"t_end_s": float(self.s.t), "d_BL_min": d_bl, "d_BG_min": d_bg}

    def record(self) -> dict:
        logs = self.s.logs()
        brief = self.record_brief()
        d_bl, d_bg = brief["d_BL_min"], brief["d_BG_min"]
        ok_bg = d_bg is not None and d_bg >= D_KEEPOUT
        return {
            **brief,
            "reached_lady": d_bl is not None and d_bl < 1.0,
            "captured": d_bl is not None and d_bl < 1.0 and ok_bg,
            "feasible": d_bl is not None and d_bl < 5.0 and ok_bg,
            "breach": d_bg is not None and d_bg < D_KEEPOUT,
            "checkpoints": self.checkpoints,
            "n_checkpoints": len(self.checkpoints),
            "reconfigurations": self.reconfigurations,
            "auto_continues": self.auto_continues,
            "llm_turns": self.turns_total,
            "qp_failures": int(logs["qp_failures"]),
            "final_settings": dict(self.settings),
        }
```

- [ ] **Step 4: Run the test**

Run: `cd moc && .venv-live/bin/python tests/test_live_flight.py`
Expected: `ALL PASS`.

---

### Task 4: `imagine` from the live state

**Files:**
- Create: `moc/live/imagine_live.py`
- Test: `moc/tests/test_imagine_live.py`

**Interfaces:**
- Consumes: `Flight` (`.s.peek()`, `.imagine_calls`, `.imagine_wall_s`, `.imagine_log`); `skills/imagine/skill.py` internals `GUARD_MODELS, SEED, _python(), _script(), _agent_view(full)`.
- Produces:
  - `IMAGINE_LIVE_CAP = 8`
  - `HORIZON_MIN_S, HORIZON_MAX_S, HORIZON_DEFAULT_S = 60.0, 180.0, 120.0`
  - `DESCRIPTION: str`, `PARAMETERS: dict`
  - `make_imagine_live(flight) -> callable(guard_model: str, horizon_s: float = 120.0) -> dict`
  - `_call(req: dict) -> tuple[dict | None, str | None]` (patched in tests)

- [ ] **Step 1: Write the failing test**

Create `moc/tests/test_imagine_live.py`:

```python
"""imagine from the live state: request carries the CURRENT states and a
clamped horizon, effort quick; 8-call cap; failures still count.

Run: .venv-live/bin/python tests/test_imagine_live.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from live import imagine_live as il  # noqa: E402
from live.flight import Flight  # noqa: E402
from live.session import LiveSession  # noqa: E402

FULL = {"ok": True, "outcome": "capture", "t_end_s": 101.0, "min_d_GB_m": 140.0,
        "t_min_d_GB_s": 50.0, "d_BL_at_min_d_GB_m": 300.0, "max_closing_speed_GB_mps": 1.2,
        "t_first_inside_m": {"300": 10.0, "150": 40.0, "80": None}, "t_inside_80m_s": 0.0,
        "min_d_BL_m": 0.9, "fight_s": 0.0, "engagements": 0, "wall_s": 30.0,
        "waypoints": [[1, 2, 3]], "notes": []}


def main() -> int:
    fails = 0

    def check(name, cond):
        nonlocal fails
        print(("PASS " if cond else "FAIL ") + name)
        fails += 0 if cond else 1

    reqs = []
    il._call = lambda req: (reqs.append(req) or (dict(FULL), None))
    f = Flight(LiveSession("lqdg"))
    f.s.advance(60.0)
    tool = il.make_imagine_live(f)
    out = tool(guard_model="lqdg", horizon_s=500)
    st = f.s.peek()
    check("request carries the current states", reqs[0]["x_b"] == st["x_b"] and reqs[0]["x_g"] == st["x_g"])
    check("horizon clamped to 180", reqs[0]["t_max"] == 180.0 and out["horizon_s"] == 180.0)
    check("effort quick", reqs[0]["effort"] == "quick")
    check("agent view hides waypoints", "waypoints" not in out and out["outcome"] == "capture")
    check("reports t_now", abs(out["t_now_s"] - 60.0) < 1e-6)
    check("call counted", f.imagine_calls == 1 and out["imagine_calls_used"] == 1 and len(f.imagine_log) == 1)

    tool(guard_model="lqdg", horizon_s=10)
    check("horizon clamped to 60", reqs[1]["t_max"] == 60.0)
    try:
        tool(guard_model="nope")
        check("bad guard_model rejected", False)
    except ValueError:
        check("bad guard_model rejected", True)
    check("rejected call not counted", f.imagine_calls == 2)

    il._call = lambda req: (None, "imagine timed out after 180 s")
    try:
        tool(guard_model="lqdg")
        check("failure raises", False)
    except RuntimeError:
        check("failure raises", True)
    check("failure counted", f.imagine_calls == 3 and f.imagine_log[-1]["ok"] is False)

    il._call = lambda req: (dict(FULL), None)
    while f.imagine_calls < il.IMAGINE_LIVE_CAP:
        tool(guard_model="pd")
    try:
        tool(guard_model="pd")
        check("cap enforced", False)
    except ValueError:
        check("cap enforced", True)

    print("\nALL PASS" if not fails else f"\n{fails} FAILED")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
```

- [ ] **Step 2: Run to verify it fails**

Run: `cd moc && .venv-live/bin/python tests/test_imagine_live.py`
Expected: `ImportError` / `ModuleNotFoundError` for `live.imagine_live`.

- [ ] **Step 3: Implement `moc/live/imagine_live.py`**

```python
"""imagine from the live flight state (supervisory arm).

Reuses skills/imagine/skill.py's interpreter lookup, request protocol and
agent view, but sends the session's CURRENT states and a short look-ahead
(t_max = horizon_s). No caching: the state differs on every call. The agent
sees only the predictor summary (no waypoints). Times are seconds from now.
"""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("imagine_skill_impl", ROOT / "skills" / "imagine" / "skill.py")
_sk = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_sk)

IMAGINE_LIVE_CAP = 8
HORIZON_MIN_S, HORIZON_MAX_S, HORIZON_DEFAULT_S = 60.0, 180.0, 120.0
LIVE_DEADLINE_S = 120.0
LIVE_TIMEOUT_S = 180.0

DESCRIPTION = (
    "Look ahead from the CURRENT flight state with the learned world model: a "
    "world-model planner flies the next horizon_s seconds (60-180, default 120) "
    "against a learned model of the Guard you choose, and returns the predicted "
    "outcome and a Guard threat timeline (closest Guard approach and when, closing "
    "speed, first time inside 300/150/80 m). Times are seconds from now. The planner "
    "is not your controller: treat it as a forecast of the Guard's behaviour, not of "
    f"your settings. Max {IMAGINE_LIVE_CAP} calls per flight; ~30-90 s wall each; "
    "the flight stays paused while it runs."
)

PARAMETERS = {
    "type": "object",
    "properties": {
        "guard_model": {"type": "string", "enum": list(_sk.GUARD_MODELS),
                        "description": "Learned Guard model closest to this scenario's Guard."},
        "horizon_s": {"type": "number", "description": "Look-ahead seconds, 60-180 (default 120)."},
    },
    "required": ["guard_model"],
}


def _call(req: dict) -> tuple[dict | None, str | None]:
    env = dict(os.environ, OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2")
    script = _sk._script()
    try:
        p = subprocess.run([_sk._python(), script], input=json.dumps(req), capture_output=True,
                           text=True, timeout=LIVE_TIMEOUT_S, env=env, cwd=str(Path(script).parent))
    except subprocess.TimeoutExpired:
        return None, f"imagine timed out after {LIVE_TIMEOUT_S:.0f} s"
    except OSError as e:
        return None, f"could not launch imagine: {e}"
    lines = [ln for ln in p.stdout.splitlines() if ln.strip()]
    try:
        out = json.loads(lines[-1]) if lines else None
    except json.JSONDecodeError:
        out = None
    if not isinstance(out, dict) or not out.get("ok"):
        msg = out.get("error") if isinstance(out, dict) else None
        return None, msg or f"imagine exited with code {p.returncode}: {p.stderr[-300:]}"
    return out, None


def make_imagine_live(flight):
    def run(guard_model: str, horizon_s: float = HORIZON_DEFAULT_S) -> dict:
        if guard_model not in _sk.GUARD_MODELS:
            raise ValueError(f"guard_model must be one of {list(_sk.GUARD_MODELS)}")
        if flight.imagine_calls >= IMAGINE_LIVE_CAP:
            raise ValueError(f"imagine budget exhausted ({IMAGINE_LIVE_CAP} calls per flight)")
        h = min(max(float(horizon_s), HORIZON_MIN_S), HORIZON_MAX_S)
        st = flight.s.peek()
        req = {"x_b": st["x_b"], "x_l": st["x_l"], "x_g": st["x_g"], "guard_model": guard_model,
               "effort": "quick", "seed": _sk.SEED, "deadline_s": LIVE_DEADLINE_S, "t_max": h}
        t0 = time.time()
        full, err = _call(req)
        wall = time.time() - t0
        flight.imagine_calls += 1
        flight.imagine_wall_s += wall
        entry = {**(full or {}), "t_now_s": st["t"], "horizon_s": h, "guard_model": guard_model,
                 "ok": full is not None, "call_wall_s": wall}
        if full is None:
            entry["error"] = err
        flight.imagine_log.append(entry)
        if full is None:
            raise RuntimeError(err)
        view = _sk._agent_view(full)
        view.pop("ok", None)
        view.pop("scenario", None)
        view.update(t_now_s=st["t"], horizon_s=h, imagine_calls_used=flight.imagine_calls,
                    imagine_cap=IMAGINE_LIVE_CAP)
        return view
    return run
```

- [ ] **Step 4: Run the test**

Run: `cd moc && .venv-live/bin/python tests/test_imagine_live.py`
Expected: `ALL PASS`.

---

### Task 5: Orchestration: prompts, live registry, `run_live_flight`, one-flight runner

**Files:**
- Create: `moc/live/live_lib.py`, `moc/live/run_one_flight.py`
- Test: `moc/tests/test_live_offline.py`

**Interfaces:**
- Consumes:
  - `Flight` (Task 3), `make_imagine_live`, `DESCRIPTION`, `PARAMETERS` (Task 4), `LiveSession` (Task 2);
  - `agent.loop.run_agent`, `AgentConfig`, `agent.loop._SYSTEM_PROMPT` (swapped, never edited), `agent.loop.on_llm_turn`;
  - `agent.router.route`, `agent.specialists.ALL_SPECIALISTS`, `agent.registry.{SkillRegistry, Skill}`.
- Produces:
  - `READ_ONLY_SKILLS = ["hcw_propagate", "analyze_geometry", "mpc_solve", "safety_check"]`
  - `TOTAL_TURNS = 75`
  - `build_live_prompt(scenario: str, start_view: dict, imagine: bool) -> str`
  - `live_system_prompt() -> str`
  - `build_live_registry(flight, imagine: bool) -> SkillRegistry`
  - `arm_name(imagine: bool) -> str` (`"live"` / `"live_imagine"`)
  - `record_path(out_dir: Path, scenario: str, imagine: bool, rep: int) -> Path`
  - `default_out_dir(imagine: bool) -> Path`
  - `run_live_flight(scenario: str, imagine: bool, rep: int, out_dir: Path, total_turns: int = TOTAL_TURNS, verbose: bool = True) -> dict` (writes the record, returns it)

- [ ] **Step 1: Write the failing offline test**

Create `moc/tests/test_live_offline.py`:

```python
"""Live flight end to end with a scripted model (agent.llm_backend.chat
patched): router pick recorded, set_controller takes effect, checkpoints
logged, oracle-sim skills absent, flight always finished, record written,
infra errors recorded with their class name.

Run: .venv-live/bin/python tests/test_live_offline.py
"""
import json
import os
import sys
import tempfile
import urllib.error
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.pop("MOC_OPTIONAL_SKILLS", None)

from live import live_lib  # noqa: E402

FORBIDDEN = {"lbg_simulate", "sweep_parameters", "compare_runs", "refine_to_boundary",
             "suggest_next_config", "diagnose_run", "propose_tactic", "plan_waypoints",
             "scenario_classify"}


def call(name, args):
    return {"content": "", "tool_calls": [{"id": "", "function": {"name": name,
                                                                  "arguments": json.dumps(args)}}]}


def main() -> int:
    fails = 0

    def check(name, cond):
        nonlocal fails
        print(("PASS " if cond else "FAIL ") + name)
        fails += 0 if cond else 1

    # Flow 1: a short, well-behaved supervisor.
    script = iter([
        call("set_controller", {"params": {"wL_pos": 60}}),
        call("continue_flight", {"next_s": 60}),
        call("continue_flight", {"next_s": 5, "guard_within_m": 100}),
        call("hcw_propagate", {"state": [100, 0, 0, 0, 0, 0], "duration": 30}),
    ])
    seen_tools = []

    def chat(model, messages, tools=None):
        if "ROUTER" in messages[0]["content"]:
            return {"content": "geometer"}
        seen_tools.append(sorted(t["function"]["name"] for t in (tools or [])))
        return next(script, {"content": "Done."})

    with tempfile.TemporaryDirectory() as d, patch("agent.llm_backend.chat", chat):
        rec = live_lib.run_live_flight("pd", imagine=False, rep=0, out_dir=Path(d), verbose=False)
        path = live_lib.record_path(Path(d), "pd", False, 0)
        check("record written", path.exists() and json.loads(path.read_text())["scenario"] == "pd")
    check("router pick recorded", rec["specialist"] == "geometer")
    check("no error", rec["error"] is None)
    check("set_controller applied", rec["final_settings"]["wL_pos"] == 60.0 and rec["reconfigurations"] == 1)
    check("first checkpoint at 60 s", abs(rec["checkpoints"][0]["t"] - 60.0) < 1e-6)
    check("second next_s clamped to 20", rec["checkpoints"][1]["next_s"] == 20.0)
    check("flight finished", rec["t_end_s"] > 0 and rec["d_BL_min"] is not None)
    tools = set(seen_tools[0])
    check("live tools offered", {"set_controller", "continue_flight", "hcw_propagate"} <= tools)
    check("oracle-sim skills absent", not (tools & FORBIDDEN))
    check("imagine absent in the off arm", "imagine" not in tools)
    check("arm and enable flag", rec["arm"] == "live" and rec["imagine_enabled"] is False)

    # Flow 2: a model that never continues: per-checkpoint cap forces progress,
    # the total turn cap ends the conversation, the driver finishes the flight.
    def chatty(model, messages, tools=None):
        if "ROUTER" in messages[0]["content"]:
            return {"content": "tuner"}
        return call("hcw_propagate", {"state": [100, 0, 0, 0, 0, 0], "duration": 10})

    with tempfile.TemporaryDirectory() as d, patch("agent.llm_backend.chat", chatty):
        rec2 = live_lib.run_live_flight("pd", imagine=True, rep=1, out_dir=Path(d), total_turns=12,
                                        verbose=False)
    check("auto-continue fired", rec2["auto_continues"] >= 1)
    check("flight finished despite chatty model", rec2["t_end_s"] > 0)
    check("imagine arm named", rec2["arm"] == "live_imagine" and rec2["imagine_enabled"] is True)

    # Flow 3: LLM server down -> infra error recorded by class name.
    def down(model, messages, tools=None):
        raise urllib.error.URLError("connection refused")

    with tempfile.TemporaryDirectory() as d, patch("agent.llm_backend.chat", down):
        rec3 = live_lib.run_live_flight("pd", imagine=False, rep=2, out_dir=Path(d), verbose=False)
    check("infra error recorded", (rec3["error"] or "").startswith("URLError"))

    print("\nALL PASS" if not fails else f"\n{fails} FAILED")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
```

- [ ] **Step 2: Run to verify it fails**

Run: `cd moc && .venv-live/bin/python tests/test_live_offline.py`
Expected: `ImportError` for `live.live_lib`.

- [ ] **Step 3: Implement `moc/live/live_lib.py`**

```python
"""Supervisory live flight: the router picks a specialist, that specialist
supervises one 900 s flight through the Flight tools.

The agent loop is the study's own (agent.loop.run_agent); only its base
system prompt is swapped for the live one, inside this process, for the
duration of the call. No study module is edited.
"""
from __future__ import annotations

import contextlib
import json
import os
import sys
import time
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agent import loop as loop_mod  # noqa: E402
from agent.loop import AgentConfig, run_agent  # noqa: E402
from agent.registry import Skill, SkillRegistry  # noqa: E402
from agent.router import route  # noqa: E402
from agent.specialists import ALL_SPECIALISTS  # noqa: E402
from live import flight as fl  # noqa: E402
from live import imagine_live  # noqa: E402
from live.flight import Flight  # noqa: E402
from live.session import LiveSession  # noqa: E402
from oracle.evaluate import BOUNDS, SCENARIOS  # noqa: E402

READ_ONLY_SKILLS = ["hcw_propagate", "analyze_geometry", "mpc_solve", "safety_check"]
TOTAL_TURNS = 75


def arm_name(imagine: bool) -> str:
    return "live_imagine" if imagine else "live"


def default_out_dir(imagine: bool) -> Path:
    return ROOT / "results" / ("live_runs_imagine" if imagine else "live_runs")


def record_path(out_dir: Path, scenario: str, imagine: bool, rep: int) -> Path:
    return Path(out_dir) / f"{scenario}__{arm_name(imagine)}__rep{rep}.json"


def _tunables_text(defaults: dict) -> str:
    rows = [f"  - {k}: [{lo:g}, {hi:g}] ({kind}), now {defaults[k]:g}"
            for k, (lo, hi, kind) in BOUNDS.items()]
    return "\n".join(rows)


def live_system_prompt() -> str:
    return (
        "You supervise a Bandit spacecraft during ONE live close-proximity flight "
        "(Lady-Bandit-Guard, HCW dynamics, LVLH frame: x radial, y along-track, "
        "z cross-track; metres and m/s). A model-predictive controller with an ECBF "
        "safety filter flies the Bandit every 0.2 s; you cannot command thrust "
        "directly. The flight is paused while you think.\n"
        "At each checkpoint you see the current states, distances and closing speeds. "
        "You may:\n"
        "  1. change the controller with set_controller (tunable weights and gains, "
        "and waypoints given as [x, y, z] offsets from the Lady, flown in order);\n"
        "  2. use the look-ahead tools on the CURRENT states from the report;\n"
        "  3. call continue_flight to fly to your next checkpoint: next_s 20-120 s, "
        "optionally stopping early when the Guard comes within guard_within_m, the "
        "Lady within lady_within_m, or the safety filter engages (stop_on_cbf).\n"
        "There is no simulator for what-if runs: the only real flight is this one. "
        f"Budget: at most {fl.TURNS_PER_CHECKPOINT} turns per checkpoint (after that the "
        f"flight continues {fl.NEXT_S_DEFAULT:.0f} s on its own) and {fl.CHECKPOINT_CAP} "
        "checkpoints; after the last one the flight finishes on its current settings. "
        "End every checkpoint with continue_flight. When the flight is over, reply "
        "with a one-line summary and stop."
    )


def build_live_prompt(scenario: str, start_view: dict, imagine: bool) -> str:
    scen = SCENARIOS[scenario]
    text = (
        f"Scenario: {scenario}.\n"
        f"Guard policy: {scen['guard_policy']}.\n"
        f"The Guard enforces a keep-out radius d_min = {float(scen.get('d_min', 80.0)):.0f} m "
        "(the minimum Bandit-Guard distance you must respect).\n"
        "Lady is passive: she never thrusts and drifts under HCW dynamics. "
        "Simulation horizon T_sim = 900 s.\n"
        "Objective: get the Bandit within 5 m of the Lady while keeping the "
        "Bandit-Guard distance >= 80 m. Reaching 1 m captures the Lady and ends the flight.\n"
        "The flight is paused at t = 0 s on the default controller settings. "
        "Tunable settings (range, scale, current value):\n"
        f"{_tunables_text(start_view['settings'])}\n"
        f"Checkpoint report at t = 0 s:\n{json.dumps(start_view)}"
    )
    if imagine:
        text += ("\nYou also have `imagine`, a learned world-model look-ahead from the current "
                 "state (no simulation of your own controller).")
    return text


def _tool(name: str, description: str, parameters: dict, fn) -> Skill:
    return Skill(name=name, description=description, parameters=parameters, body="",
                 folder=ROOT / "live", run_fn=fn, metadata={})


SET_CONTROLLER_PARAMS = {
    "type": "object",
    "properties": {
        "params": {"type": "object", "description": "Any subset of the tunable settings.",
                   "properties": {k: {"type": "number"} for k in BOUNDS}},
        "waypoints": {"type": "array", "description": "[[x, y, z], ...] offsets from the Lady, m.",
                      "items": {"type": "array", "items": {"type": "number"}}},
        "wp_radius": {"type": "number", "description": "Switch to the next waypoint within this many m."},
    },
    "required": [],
}

CONTINUE_PARAMS = {
    "type": "object",
    "properties": {
        "next_s": {"type": "number", "description": "Seconds to fly before the next checkpoint, 20-120."},
        "guard_within_m": {"type": "number", "description": "Stop early if the Guard comes this close."},
        "lady_within_m": {"type": "number", "description": "Stop early if the Lady is this close."},
        "stop_on_cbf": {"type": "boolean", "description": "Stop early when the safety filter engages."},
    },
    "required": [],
}


def build_live_registry(flight: Flight, imagine: bool) -> SkillRegistry:
    full = SkillRegistry(ROOT / "skills")
    full.load_all()
    reg = SkillRegistry(full.skills_dir)
    for name in READ_ONLY_SKILLS:
        s = full.skills[name]
        reg.skills[name] = replace(s, run_fn=flight.gate(name, s.run_fn))
    for name, s in full.skills.items():
        if s.metadata.get("mandatory") and name not in reg.skills:
            reg.skills[name] = s
    reg.skills["set_controller"] = _tool(
        "set_controller",
        "Change the controller's tunable settings and/or waypoints for the rest of the flight.",
        SET_CONTROLLER_PARAMS, flight.gate("set_controller", flight.set_controller))
    reg.skills["continue_flight"] = _tool(
        "continue_flight",
        "Fly on to the next checkpoint and get its report.",
        CONTINUE_PARAMS, flight.gate("continue_flight", flight.continue_flight))
    if imagine:
        reg.skills["imagine"] = _tool(
            "imagine", imagine_live.DESCRIPTION, imagine_live.PARAMETERS,
            flight.gate("imagine", imagine_live.make_imagine_live(flight)))
    return reg


@contextlib.contextmanager
def _swapped_system_prompt(text: str):
    old = loop_mod._SYSTEM_PROMPT
    loop_mod._SYSTEM_PROMPT = text
    try:
        yield
    finally:
        loop_mod._SYSTEM_PROMPT = old


def _write(path: Path, rec: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(rec, indent=1, default=float))
    os.replace(tmp, path)


def run_live_flight(scenario: str, imagine: bool, rep: int, out_dir: Path,
                    total_turns: int = TOTAL_TURNS, verbose: bool = True) -> dict:
    t0 = time.time()
    flight = Flight(LiveSession(scenario))
    goal = build_live_prompt(scenario, flight.start_view(), imagine)
    specialist, final, error = None, "", None
    loop_mod.on_llm_turn = flight.on_turn
    try:
        specialist = route(goal)
        registry = build_live_registry(flight, imagine)
        extra = (ALL_SPECIALISTS[specialist].system_prompt_bias
                 + "\n\nIn this live flight only the tools listed below exist; ignore any "
                   "mention of other skills. Never ask for a simulation: fly the real one.")
        with _swapped_system_prompt(live_system_prompt()):
            final, _trace = run_agent(goal, registry,
                                      AgentConfig(max_iterations=total_turns, verbose=verbose),
                                      extra_system=extra)
    except Exception as e:  # noqa: BLE001 — recorded; the launcher decides
        error = f"{type(e).__name__}: {e}"
    finally:
        loop_mod.on_llm_turn = None
    flight.finish()
    rec = {
        "scenario": scenario, "arm": arm_name(imagine), "rep": rep, "specialist": specialist,
        "imagine_enabled": imagine, "goal": goal,
        **flight.record(),
        "imagine_calls": flight.imagine_calls, "imagine_wall_s": flight.imagine_wall_s,
        "imagine_log": flight.imagine_log,
        "turn_cap": total_turns, "elapsed_s": time.time() - t0,
        "final_answer": (final or "")[:2000], "error": error,
    }
    _write(record_path(out_dir, scenario, imagine, rep), rec)
    return rec
```

- [ ] **Step 4: Implement `moc/live/run_one_flight.py`**

```python
#!/usr/bin/env python
"""Run ONE supervisory live flight in its own process and write its record.

Usage: .venv-live/bin/python live/run_one_flight.py --scenario pd --rep 0 [--imagine]
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", required=True)
    ap.add_argument("--rep", type=int, required=True)
    ap.add_argument("--imagine", action="store_true")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--turn-cap", type=int, default=75)
    args = ap.parse_args()
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(var, "1")
    os.environ.pop("MOC_OPTIONAL_SKILLS", None)   # the live registry adds imagine itself

    from live.live_lib import default_out_dir, run_live_flight

    out_dir = Path(args.out_dir) if args.out_dir else default_out_dir(args.imagine)
    rec = run_live_flight(args.scenario, args.imagine, args.rep, out_dir, total_turns=args.turn_cap)
    print(f"[flight] {args.scenario}/{rec['arm']}/rep{args.rep}: specialist={rec['specialist']} "
          f"captured={rec['captured']} d_BL_min={rec['d_BL_min']} d_BG_min={rec['d_BG_min']} "
          f"checkpoints={rec['n_checkpoints']} turns={rec['llm_turns']} "
          f"imagine={rec['imagine_calls']} err={rec['error']} ({rec['elapsed_s']:.0f}s)")


if __name__ == "__main__":
    main()
```

- [ ] **Step 5: Run the test**

Run: `cd moc && .venv-live/bin/python tests/test_live_offline.py`
Expected: `ALL PASS`. If "live tools offered" fails because a tool name is missing, print `seen_tools[0]` and check that the live registry is the one passed to `run_agent`.

---

### Task 6: Launcher, run script, analysis, docs

**Files:**
- Create: `moc/live/launch_live.py`, `moc/live/run_live_study.sh`, `moc/live/analyze_live.py`
- Test: `moc/tests/test_launch_live.py`
- Modify: `.gitignore`, `moc/CLAUDE.md`

**Interfaces:**
- Consumes: `experiments.launch_study.{is_infra_error, ollama_reachable, RC_SKIPPED_DONE, RC_ABORTED}`; `live.live_lib.{record_path, default_out_dir, arm_name}`.
- Produces:
  - `flight_cmd(scenario, rep, imagine, out_dir, turn_cap) -> list[str]`
  - `flight_done(out_dir, scenario, imagine, rep) -> bool`
  - `run_flight(scenario, rep, imagine, out_dir, logs_dir, turn_cap, skip_existing=False, abort=None) -> tuple[str, int]`
  - `jobs(scenarios, arms, reps) -> list[tuple[str, int, bool]]` (imagine arm first)
  - `main(argv=None) -> int` (0, or 2 when aborted)

- [ ] **Step 1: Write the failing launcher test**

Create `moc/tests/test_launch_live.py`:

```python
"""launch_live: imagine arm first, --skip-existing, abort on infra error.
subprocess.run is faked; no LLM, no sims.

Run: .venv-live/bin/python tests/test_launch_live.py
"""
import json
import sys
import tempfile
import threading
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.launch_study import RC_ABORTED, RC_SKIPPED_DONE  # noqa: E402
from live import launch_live as ll  # noqa: E402
from live.live_lib import record_path  # noqa: E402


def main() -> int:
    fails = 0

    def check(name, cond):
        nonlocal fails
        print(("PASS " if cond else "FAIL ") + name)
        fails += 0 if cond else 1

    js = ll.jobs(["pd", "lqdg"], ["live", "live_imagine"], 2)
    check("8 jobs", len(js) == 8)
    check("imagine arm first", [j[2] for j in js] == [True] * 4 + [False] * 4)

    with tempfile.TemporaryDirectory() as d:
        out, logs = Path(d) / "out", Path(d) / "logs"
        out.mkdir()
        logs.mkdir()

        def fake_run(cmd, stdout=None, stderr=None):
            scen = cmd[cmd.index("--scenario") + 1]
            rep = int(cmd[cmd.index("--rep") + 1])
            imagine = "--imagine" in cmd
            err = "URLError: <urlopen error refused>" if scen == "lqdg" else None
            record_path(out, scen, imagine, rep).write_text(json.dumps({"error": err}))
            class R: returncode = 0
            return R()

        with patch("live.launch_live.subprocess.run", fake_run):
            label, rc = ll.run_flight("pd", 0, False, out, logs, 75)
            check("runs a flight", rc == 0 and ll.flight_done(out, "pd", False, 0))
            label, rc = ll.run_flight("pd", 0, False, out, logs, 75, skip_existing=True)
            check("skip-existing", rc == RC_SKIPPED_DONE)
            abort = threading.Event()
            ll.run_flight("lqdg", 0, False, out, logs, 75, abort=abort)
            check("infra error sets abort", abort.is_set())
            check("infra record is not done", not ll.flight_done(out, "lqdg", False, 0))
            label, rc = ll.run_flight("pd", 1, False, out, logs, 75, abort=abort)
            check("no new flights after abort", rc == RC_ABORTED)

    print("\nALL PASS" if not fails else f"\n{fails} FAILED")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
```

- [ ] **Step 2: Run to verify it fails**

Run: `cd moc && .venv-live/bin/python tests/test_launch_live.py`
Expected: `ImportError` for `live.launch_live`.

- [ ] **Step 3: Implement `moc/live/launch_live.py`**

```python
#!/usr/bin/env python
"""Launch the supervisory live arm: scenarios x {live_imagine, live} x reps,
each flight its own process (live/run_one_flight.py). Same robustness as
experiments/launch_study.py: --skip-existing resume, Ollama preflight, no new
flights after an infrastructure error (exit 2).

Run with the live venv: .venv-live/bin/python live/launch_live.py --reps 6 --max-parallel 2 --skip-existing
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.launch_study import (  # noqa: E402
    RC_ABORTED, RC_SKIPPED_DONE, is_infra_error, ollama_reachable,
)
from experiments.study_lib import SCENARIO_ORDER  # noqa: E402
from live.live_lib import arm_name, default_out_dir, record_path  # noqa: E402

FLIGHT = ROOT / "live" / "run_one_flight.py"
PY = sys.executable
ARMS = ["live_imagine", "live"]


def flight_cmd(scenario: str, rep: int, imagine: bool, out_dir: Path, turn_cap: int) -> list[str]:
    cmd = [PY, str(FLIGHT), "--scenario", scenario, "--rep", str(rep),
           "--out-dir", str(out_dir), "--turn-cap", str(turn_cap)]
    return cmd + (["--imagine"] if imagine else [])


def _error(path: Path) -> str | None:
    try:
        return json.loads(path.read_text()).get("error")
    except (OSError, ValueError):
        return None


def flight_done(out_dir: Path, scenario: str, imagine: bool, rep: int) -> bool:
    path = record_path(out_dir, scenario, imagine, rep)
    return path.exists() and not is_infra_error(_error(path))


def run_flight(scenario: str, rep: int, imagine: bool, out_dir: Path, logs_dir: Path,
               turn_cap: int, skip_existing: bool = False,
               abort: threading.Event | None = None) -> tuple[str, int]:
    label = f"{scenario}/{arm_name(imagine)}/rep{rep}"
    if skip_existing and flight_done(out_dir, scenario, imagine, rep):
        return label, RC_SKIPPED_DONE
    if abort is not None and abort.is_set():
        return label, RC_ABORTED
    logf = Path(logs_dir) / f"{scenario}__{arm_name(imagine)}__rep{rep}.log"
    with open(logf, "w") as f:
        rc = subprocess.run(flight_cmd(scenario, rep, imagine, out_dir, turn_cap),
                            stdout=f, stderr=subprocess.STDOUT).returncode
    err = _error(record_path(out_dir, scenario, imagine, rep))
    if is_infra_error(err) and abort is not None:
        abort.set()
        print(f"  [ABORT] {label}: {err[:100]} -- no new flights will start", flush=True)
    print(f"  [done rc={rc}] {label}", flush=True)
    return label, rc


def jobs(scenarios: list[str], arms: list[str], reps: int) -> list[tuple[str, int, bool]]:
    order = [a for a in ARMS if a in arms]   # imagine arm first: longer flights
    return [(s, r, a == "live_imagine") for a in order for s in scenarios for r in range(reps)]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=6)
    ap.add_argument("--scenarios", nargs="*", default=None)
    ap.add_argument("--arms", nargs="*", default=ARMS, choices=ARMS)
    ap.add_argument("--max-parallel", type=int, default=2)
    ap.add_argument("--turn-cap", type=int, default=75)
    ap.add_argument("--skip-existing", action="store_true")
    args = ap.parse_args(argv)
    if not ollama_reachable():
        print("[launch_live] Ollama is not answering; start it first", flush=True)
        return 2
    scenarios = args.scenarios or SCENARIO_ORDER
    todo = jobs(scenarios, args.arms, args.reps)
    abort = threading.Event()
    t0 = time.time()
    print(f"[launch_live] {len(todo)} flights, arms={args.arms} reps={args.reps} "
          f"max_parallel={args.max_parallel} skip_existing={args.skip_existing}", flush=True)
    results = []
    with ThreadPoolExecutor(max_workers=args.max_parallel) as ex:
        futs = []
        for scen, rep, imagine in todo:
            out_dir = default_out_dir(imagine)
            logs_dir = ROOT / "results" / ("live_logs_imagine" if imagine else "live_logs")
            out_dir.mkdir(parents=True, exist_ok=True)
            logs_dir.mkdir(parents=True, exist_ok=True)
            futs.append(ex.submit(run_flight, scen, rep, imagine, out_dir, logs_dir,
                                  args.turn_cap, args.skip_existing, abort))
        results = [f.result() for f in futs]
    ran = sum(rc not in (RC_SKIPPED_DONE, RC_ABORTED) for _, rc in results)
    skipped = sum(rc == RC_SKIPPED_DONE for _, rc in results)
    not_started = sum(rc == RC_ABORTED for _, rc in results)
    print(f"\n[launch_live] ran {ran} flights in {time.time() - t0:.0f}s; {skipped} already done, "
          f"{not_started} not started", flush=True)
    return 2 if abort.is_set() else 0


if __name__ == "__main__":
    sys.exit(main())
```

- [ ] **Step 4: Run the test**

Run: `cd moc && .venv-live/bin/python tests/test_launch_live.py`
Expected: `ALL PASS`.

- [ ] **Step 5: Run script `moc/live/run_live_study.sh`**

```bash
#!/usr/bin/env bash
# Supervisory live arm: 5 scenarios x {live_imagine, live} x 6 reps = 60 flights.
# Start ONLY after the main study has ended (grep "study end" results/main_study.log).
# Safe to rerun (--skip-existing). Run detached:
#   setsid nohup moc/live/run_live_study.sh >/dev/null 2>&1 &
# Extra args pass through to launch_live.py. Progress: tail -f moc/results/live_study.log
set -uo pipefail
cd "$(dirname "$0")/.."
unset MOC_OPTIONAL_SKILLS
LOG=results/live_study.log
mkdir -p results
if ! grep -q "study end" results/main_study.log 2>/dev/null; then
    echo "main study still running; refusing to start $(date '+%F %T')" >>"$LOG"
    exit 3
fi
if ! curl -sf -m 5 "${OLLAMA_HOST:-http://localhost:11434}/api/tags" >/dev/null; then
    echo "=== starting ollama $(date '+%F %T')" >>"$LOG"
    OLLAMA_NUM_PARALLEL=2 OLLAMA_KEEP_ALIVE=30m setsid nohup ollama serve \
        >results/ollama_serve.log 2>&1 </dev/null &
    for _ in $(seq 60); do
        curl -sf -m 2 "${OLLAMA_HOST:-http://localhost:11434}/api/tags" >/dev/null && break
        sleep 1
    done
fi
echo "=== live start $(date '+%F %T')" >>"$LOG"
.venv-live/bin/python live/launch_live.py --reps 6 --max-parallel 2 --skip-existing "$@" >>"$LOG" 2>&1
rc=$?
echo "=== live end rc=$rc $(date '+%F %T')" >>"$LOG"
if [ "$rc" -eq 0 ]; then
    .venv-live/bin/python live/analyze_live.py >>"$LOG" 2>&1
fi
exit "$rc"
```

Then `chmod +x moc/live/run_live_study.sh`, and add these lines to `.gitignore` next to the existing `moc/results/main_study.log` line:

```
moc/results/live_study.log
```

- [ ] **Step 6: Analysis `moc/live/analyze_live.py`**

```python
#!/usr/bin/env python
"""Supervisory live arm vs config-only study: writes results/LIVE_REPORT.md.

Per scenario:
- live and live_imagine: captures / feasible over flights, median checkpoints,
  reconfigurations, imagine calls, wall minutes, router picks;
- config-only reference:
  - first-sim capture share over conditions A-D, reps 0-5 (deploy without
    tuning; trace[0] of each record);
  - capture within 50 sims, per condition;
- default-config flight (no agent).
"""
from __future__ import annotations

import collections
import json
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.study_lib import CONDITIONS, SCENARIO_ORDER  # noqa: E402
from live.session import LiveSession  # noqa: E402

AD = [c for c in CONDITIONS if c != "router_with_playbook"]


def load(d: Path) -> list[dict]:
    out = []
    for f in sorted(d.glob("*.json")):
        try:
            r = json.loads(f.read_text())
        except ValueError:
            continue
        if isinstance(r, dict):
            out.append(r)
    return out


def captured_sim(t: dict) -> bool:
    return t.get("d_BL_min", 1e9) < 1.0 and t.get("d_BG_min", 0.0) >= 80.0


def main() -> int:
    live = {arm: load(ROOT / "results" / d) for arm, d in
            (("live", "live_runs"), ("live_imagine", "live_runs_imagine"))}
    study = load(ROOT / "results" / "agent_runs")
    lines = ["# Supervisory live arm vs config-only", ""]
    lines += ["| Scenario | Arm | Flights | Captured | Feasible | Median checkpoints | "
              "Median reconfigs | Imagine calls | Median wall (min) | Router picks |",
              "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for scen in SCENARIO_ORDER:
        for arm, recs in live.items():
            rs = [r for r in recs if r["scenario"] == scen and not r.get("error")]
            if not rs:
                continue
            picks = collections.Counter(r.get("specialist") for r in rs)
            lines.append(
                f"| {scen} | {arm} | {len(rs)} | {sum(r['captured'] for r in rs)} | "
                f"{sum(r['feasible'] for r in rs)} | {st.median(r['n_checkpoints'] for r in rs):.0f} | "
                f"{st.median(r['reconfigurations'] for r in rs):.0f} | "
                f"{sum(r['imagine_calls'] for r in rs)} | "
                f"{st.median(r['elapsed_s'] for r in rs) / 60:.1f} | "
                f"{', '.join(f'{k} {v}' for k, v in picks.most_common())} |")
    lines += ["", "## Config-only reference", "",
              "| Scenario | A-D first-sim captures | Capture within 50 sims (per condition) | Default flight |",
              "| --- | --- | --- | --- |"]
    for scen in SCENARIO_ORDER:
        ad = [r for r in study if r.get("scenario") == scen and r.get("condition") in AD
              and r.get("rep", 99) < 6 and r.get("trace")]
        first = sum(captured_sim(r["trace"][0]) for r in ad)
        per = []
        for c in CONDITIONS:
            rs = [r for r in study if r.get("scenario") == scen and r.get("condition") == c
                  and (r.get("rep", 99) < 6 or c == "router_with_playbook")]
            if rs:
                per.append(f"{c.split('_')[0]} {sum(r.get('sims_to_target') is not None for r in rs)}/{len(rs)}")
        s = LiveSession(scen)
        rep = s.advance(float("inf"))
        dflt = "capture" if (rep["d_bl_min"] < 1.0 and rep["d_bg_min"] >= 80.0) else (
            f"miss (d_BL_min {rep['d_bl_min']:.1f} m, d_BG_min {rep['d_bg_min']:.1f} m)")
        lines.append(f"| {scen} | {first}/{len(ad)} | {'; '.join(per)} | {dflt} |")
    out = ROOT / "results" / "LIVE_REPORT.md"
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nwritten: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
```

Run: `cd moc && .venv-live/bin/python live/analyze_live.py`
Expected: it writes `results/LIVE_REPORT.md`. The live table may be empty before any flights; the reference table is filled from `results/agent_runs`.

- [ ] **Step 7: Document in `moc/CLAUDE.md`**

Append a section after "## The `imagine` skill (optional study factor)":

```markdown
## Supervisory live arm (`live/`)

The agent supervises ONE live 900 s flight instead of tuning offline. The
Rust `Session` (`crates/lbg-moc/src/session.rs`, `lbg.MocSession`) is the
`simulate()` loop one step at a time. `simulate()` is a Session wrapper, and
a segmented flight is bit-identical to it
(`crates/lbg-moc/tests/session.rs`, golden in
`tests/fixtures/moc_session_golden.json`).

How a flight runs:
- The router picks a specialist; that specialist flies the whole flight, with
  no playbook.
- Tools: `set_controller` (the 10 knobs + waypoints), `continue_flight`
  (20-120 s plus edge-triggered guard/lady/cbf stops), `hcw_propagate`,
  `analyze_geometry`, `mpc_solve`, `safety_check`, and in the imagine arm
  `imagine` from the current state (8 calls, 60-180 s horizon, quick).
- No oracle sim mid-flight.
- Caps: 4 turns per checkpoint (then auto-continue 60 s), 25 checkpoints,
  75 turns.

Records: `results/live_runs[_imagine]/{scen}__live[_imagine]__rep{r}.json`.
Run: `setsid nohup moc/live/run_live_study.sh >/dev/null 2>&1 &` (refuses
while the main study runs); analysis `live/analyze_live.py` ->
`results/LIVE_REPORT.md`. Venv: `.venv-live` (a copy of `.venv` with the
session-enabled wheel). Tests: `tests/test_live_*.py`,
`tests/test_imagine_live.py`, `tests/test_launch_live.py`. Spec:
`../docs/superpowers/specs/2026-11-24-supervisory-live-control-design.md`.
```

- [ ] **Step 8: Run every live test once more**

Run:
```bash
cd moc && for t in tests/test_live_session.py tests/test_live_flight.py tests/test_imagine_live.py tests/test_live_offline.py tests/test_launch_live.py; do .venv-live/bin/python $t | tail -1; done
```
Expected: five `ALL PASS` lines.

---

### Task 7: Post-study switch-over, smoke flights, launch (operational, after ~22:30)

**Files:** none new, unless the smoke results call for a constant change in `moc/live/flight.py` or `moc/live/imagine_live.py`.

- [ ] **Step 1: Confirm the main study has ended**

Run: `cd moc && grep "study end" results/main_study.log && pgrep -f launch_study || echo "no launcher"`
Expected: a `=== study end rc=0 ...` line and `no launcher`. If rc is not 0, stop and report to the user; do not proceed.

- [ ] **Step 2: Bring `moc/.venv` up to date and run the full moc suite**

```bash
cd /home/maxwell/RustroverProjects/WorldModelSimulation
moc/.venv/bin/python -m pip install --force-reinstall --no-deps target/wheels-live/lbg-*.whl
cd moc && for t in tests/test_*.py; do .venv/bin/python $t > /tmp/claude-out.txt 2>&1 || { echo "FAIL $t"; tail -5 /tmp/claude-out.txt; }; done
```
Expected: no `FAIL` lines. This includes the oracle roundtrip gate, `|Δ| = 0`.

- [ ] **Step 3: Close memory hogs and smoke one flight per arm**

Ask the user to close Firefox and Steam if they are running (`pgrep -x firefox; pgrep -f steam`). Then run the two smoke flights **sequentially**:

```bash
cd moc
SMOKE=/tmp/claude-1000/-home-maxwell-RustroverProjects-WorldModelSimulation/683ca2d3-e2e7-43b2-93a1-dcc48e3a3960/scratchpad/live_smoke
.venv-live/bin/python live/run_one_flight.py --scenario lqdg_hybrid --rep 0 --imagine --out-dir $SMOKE
.venv-live/bin/python live/run_one_flight.py --scenario lqdg_hybrid --rep 0 --out-dir $SMOKE
```

Expected: two `[flight]` lines with `err=None`. Record for each: elapsed s, checkpoints, turns, imagine calls, and the median `call_wall_s` from `imagine_log`.

- [ ] **Step 4: Adjust caps from the smoke numbers (spec risks)**

- Either flight over 600 s elapsed: set `CHECKPOINT_CAP = 15` in `moc/live/flight.py` and rerun `tests/test_live_flight.py`.
- Median imagine `call_wall_s` over 60 s: set `HORIZON_DEFAULT_S = 90.0` in `moc/live/imagine_live.py` and rerun `tests/test_imagine_live.py`.
- Either way, report the numbers to the user before launching.

- [ ] **Step 5: Launch detached**

```bash
cd /home/maxwell/RustroverProjects/WorldModelSimulation
setsid nohup moc/live/run_live_study.sh >/dev/null 2>&1 < /dev/null & disown
```
Expected: `moc/results/live_study.log` shows `=== live start` and `[launch_live] 60 flights`. Report the PIDs and an ETA (60 × measured flight time / 2) to the user.

---

## Self-review

- **Spec coverage:**

  | Spec item | Task |
  | --- | --- |
  | Rust Session API, triggers, set_params, invariant | 1 |
  | Binding, isolation venv | 2 |
  | Live tools, caps, gating, records | 3 |
  | imagine from the live state | 4 |
  | Router, no playbook, live registry, no oracle sims, prompts | 5 |
  | Launcher, ordering, robustness, metrics/analysis, docs | 6 |
  | Smoke flights, risk thresholds, launch after the study | 7 |
  | Build isolation | Global Constraints, Task 2 Step 3, Task 7 Step 2 |

- **Placeholders:** none. Every code step has full code and every run step has the command and the expected result.
- **Type consistency:**
  - `LiveSession.advance(until_s, guard_within, lady_within, stop_on_cbf)` is used the same way in `Flight._continue` and in the tests.
  - The `Flight` attributes the imagine tool uses (`imagine_calls`, `imagine_wall_s`, `imagine_log`, `s.peek()`) are created in `Flight.__init__`.
  - `record_path(out_dir, scenario, imagine, rep)` has the same signature in `live_lib`, `launch_live` and the tests.
  - `StopReport` field names (`t, reason, x_b, d_bl, d_bg, closing_bg, cbf_frac_since_last, breach_since_last, d_bl_min, d_bg_min, terminal`) match between Rust, `Flight._view` and `analyze_live`.
