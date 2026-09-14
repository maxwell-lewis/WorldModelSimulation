# Anticipating Guard Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Give the global-game Guard a sense of the Bandit's *fastest possible arrival time* and a new `Anticipate` mode that repositions it hours before the Bandit is close, then hand the terminal fight to `sentinel` instead of `lqdg_defender`.

**Architecture:** Phase geometry moves down into `lbg-orbital` so the Guard and the Bandit's phasing solver share one definition of the phase gap. `lbg-policies` gains `rendezvous_eta`, a closed-form minimum-time phasing estimate over sampled drift orbits. `OrbitalGuard`'s mode machine gains a fourth state driven by that ETA, and its threat prediction gains a powered branch that propagates the Bandit under the assumed minimum-time thrust profile instead of ballistically.

**Tech Stack:** Rust 2021, `nalgebra` 0.33 fixed-size linear algebra, `serde`/`serde_json`, workspace at repo root.

**Spec:** `docs/superpowers/specs/2026-08-30-anticipating-guard-and-commander-run-design.md`

## Global Constraints

- `cargo` is installed via rustup to `~/.cargo/bin` and is **not** on the default PATH. Every cargo command in this plan must be prefixed with `export PATH="$HOME/.cargo/bin:$PATH";`.
- `crates/lbg-agent/tests/phasing.rs` takes ~192 s in debug. Run agent solver tests with `--release`.
- `lbg-orbital` uses WGS84 `R_E = 6_378_137.0`. `lbg-dynamics` keeps `6378e3`. **The two sets of constants are never mixed.** Nothing in this plan touches `lbg-dynamics`.
- Global game state is a 6-vector `[rx, ry, rz, vx, vy, vz]` in metres and m/s, **ECI, origin at Earth's centre**. Timestep `dt = 2.0 s`, RK4, ZOH control.
- Guard `u_clip` default `0.05` m/s². Game `u_max` default `0.05` m/s².
- Usable altitude band is 250 km to 1950 km: the hard 200–2000 km band inset by the 50 km soft margin. A plan targeting the hard floor gets its thrust rewritten by `AltitudeLimits::filter` mid-burn.
- `OrbitalGuardParams` is `#[serde(default)]`. Every new field must have a `Default` value and must not break `make_global_guard("orbital", &json!({}))`.
- `SentinelParams` is `#[serde(default, deny_unknown_fields)]`. Any JSON handed to it may only contain its declared fields.
- The **local** game — `lbg-dynamics`, `lbg-env/src/lib.rs`'s `Env`, the five Hill-frame policies' own `Default` impls, and every fixture in `tests/fixtures/` — is untouched by this plan.
- Baseline at the start of this plan: 87 tests green workspace-wide (`cargo test --workspace`). That number only goes up.

---

## File Structure

| File | Responsibility |
|---|---|
| `crates/lbg-orbital/src/geometry.rs` | **Create.** Phase gap, drift rate, plane error, transverse unit vector, angle wrapping. Pure two-state orbital geometry, no game state. |
| `crates/lbg-orbital/src/lib.rs` | **Modify.** Register and re-export `geometry`. |
| `crates/lbg-agent/src/phasing.rs` | **Modify.** Delete the moved functions; re-export them from `lbg_orbital::geometry` under their existing names. |
| `crates/lbg-agent/src/directive.rs` | **Modify.** Delete the private `t_hat`; use `lbg_orbital::geometry::transverse_hat`. |
| `crates/lbg-policies/src/eta.rs` | **Create.** `EtaEstimate` and `rendezvous_eta` — the minimum-time phasing estimate. |
| `crates/lbg-policies/src/global.rs` | **Modify.** `GuardMode::Anticipate`, the ETA-aware mode machine, the powered prediction branch, new params, extended `describe()`. |
| `crates/lbg-policies/src/lib.rs` | **Modify.** Register and re-export `eta`. |
| `crates/lbg-policies/tests/global_guard.rs` | **Modify.** Pin `anticipate_on: 0.0` in the tests that assert the *range* machine, so they keep testing what they claim. |
| `crates/lbg-policies/tests/guard_regression.rs` | **Create.** Golden fixture proving `powered_predict: false` + `anticipate_on: 0.0` reproduces today's Guard. |
| `crates/lbg-policies/tests/eta.rs` | **Create.** `rendezvous_eta` unit tests. |
| `crates/lbg-policies/tests/anticipate.rs` | **Create.** Anticipate mode, powered prediction, sentinel global gains. |
| `crates/lbg-agent/tests/eta_agreement.rs` | **Create.** Cross-check `rendezvous_eta` against the shooting solver. |
| `tests/fixtures/global_guard_ballistic.json` | **Create.** The pre-change Guard's outputs, dumped from current HEAD. |
| `docs/superpowers/plans/2026-08-29-orbital-commander-agent.md` | **Modify** (Task 7 only). Amend its Task 7 and Task 8 for the new mode and the revised tactic table. |

---

## Task 1: Freeze today's Guard as a golden fixture

The regression baseline has to be captured **before** any Guard change, or there is nothing to regress against. This task therefore adds only test code and a data file; `src/global.rs` is not touched.

**Files:**
- Create: `crates/lbg-policies/tests/guard_regression.rs`
- Create: `tests/fixtures/global_guard_ballistic.json` (generated, then committed)

**Interfaces:**
- Consumes: `OrbitalGuard`, `OrbitalGuardParams`, `GlobalGuardPolicy`, `LvlhFrame`, `Coe`, `coe_to_rv`, `rk4_step`, `GravityModel` — all as they exist today.
- Produces: `tests/fixtures/global_guard_ballistic.json`, read by `ballistic_mode_matches_old_behaviour` in Task 5.

The fixture pins `inner: "lqdg_defender"` explicitly. Task 6 changes the *default* inner policy; this fixture must keep testing the **mode machine and prediction**, not the inner policy, so it names its inner policy rather than inheriting it.

- [ ] **Step 1: Write the fixture generator and the comparison test**

Create `crates/lbg-policies/tests/guard_regression.rs`:

```rust
//! Golden regression for the pre-anticipation Guard.
//!
//! Captured from the Guard as it stood before `Anticipate` and the powered
//! threat prediction existed. Task 5 makes this test assert that
//! `powered_predict: false` plus `anticipate_on: 0.0` still reproduces it
//! exactly, which is both a regression guard and the control arm for measuring
//! whether anticipation helped.
//!
//! Regenerate (only ever to *create* it, never to paper over a diff):
//!   export PATH="$HOME/.cargo/bin:$PATH"
//!   cargo test -p lbg-policies --test guard_regression -- --ignored dump

use lbg_orbital::consts::R_E;
use lbg_orbital::elements::{coe_to_rv, Coe};
use lbg_orbital::gravity::GravityModel;
use lbg_orbital::lvlh::LvlhFrame;
use lbg_orbital::propagate::rk4_step;
use lbg_orbital::{Vec3, Vec6};
use lbg_policies::global::{GlobalGuardPolicy, OrbitalGuard, OrbitalGuardParams};
use serde_json::{json, Value};

const ALT: f64 = 400_000.0;
const INC_DEG: f64 = 51.6;
/// Matches the convention in `crates/lbg-policies/tests/fixtures.rs` and
/// `crates/lbg-dynamics/tests/fixtures.rs`: anchored at the manifest dir, not
/// at whatever the working directory happens to be.
const FIXTURE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../tests/fixtures/global_guard_ballistic.json"
);

fn lady() -> Vec6 {
    coe_to_rv(&Coe::circular(R_E + ALT, INC_DEG.to_radians(), 0.4, 1.0))
}

fn near_lady(rho: [f64; 3], rho_dot: [f64; 3]) -> Vec6 {
    let f = LvlhFrame::from_state(&lady());
    f.to_eci(&Vec6::new(rho[0], rho[1], rho[2], rho_dot[0], rho_dot[1], rho_dot[2]))
}

/// The Guard under test. `inner` is named, not inherited: this fixture is about
/// the mode machine, and Task 6 changes the inner default.
fn guard_params() -> OrbitalGuardParams {
    let mut p = OrbitalGuardParams::default();
    p.inner = "lqdg_defender".to_string();
    p
}

/// Scenario A: a fresh Guard, one call, at each of six separations. Fresh each
/// time, so the mode is a pure function of the range and the prediction is
/// computed from scratch.
fn scenario_a() -> Vec<Value> {
    let ranges = [1.30e7_f64, 1.0e6, 4.0e5, 2.0e5, 6.0e4, 4.0e4];
    let x_l = lady();
    let x_g = near_lady([0.0, -2000.0, 0.0], [0.0, 0.0, 0.0]);
    ranges
        .iter()
        .map(|&r| {
            // Beyond a few hundred km an LVLH offset stops being a sensible
            // way to place a craft, so the far samples go round the ring.
            let x_b = if r > 1.0e6 {
                let c = Coe::circular(R_E + ALT, INC_DEG.to_radians(), 0.4, 1.0);
                coe_to_rv(&c.with_nu_offset(std::f64::consts::PI))
            } else {
                near_lady([r, 0.0, 0.0], [0.0, 0.0, 0.0])
            };
            let g = OrbitalGuard::new(guard_params()).unwrap();
            let u = g.accel(&x_b, &x_l, &x_g, 0.0);
            json!({
                "range_request": r,
                "mode": g.describe()["mode"],
                "u": [u[0], u[1], u[2]],
            })
        })
        .collect()
}

/// Scenario B: one Guard, 600 steps of closed loop, sampled every 20. The
/// Bandit starts 400 km out and coasts inward on a slightly lower ring; the
/// Guard integrates its own commands. This is what catches cache-timing and
/// hysteresis regressions that the stateless samples cannot.
fn scenario_b() -> Vec<Value> {
    let dt = 2.0;
    let gravity = GravityModel { j2: true };
    let g = OrbitalGuard::new(guard_params()).unwrap();

    let mut x_l = lady();
    let mut x_b = near_lady([0.0, 400_000.0, 0.0], [0.0, -40.0, 0.0]);
    let mut x_g = near_lady([0.0, -2000.0, 0.0], [0.0, 0.0, 0.0]);
    let zero = Vec3::zeros();

    let mut out = Vec::new();
    for k in 0..600 {
        let t = k as f64 * dt;
        let u = g.accel(&x_b, &x_l, &x_g, t);
        if k % 20 == 0 {
            out.push(json!({
                "k": k,
                "mode": g.describe()["mode"],
                "u": [u[0], u[1], u[2]],
                "x_g": [x_g[0], x_g[1], x_g[2], x_g[3], x_g[4], x_g[5]],
            }));
        }
        x_g = rk4_step(&x_g, &u, dt, &gravity);
        x_b = rk4_step(&x_b, &zero, dt, &gravity);
        x_l = rk4_step(&x_l, &zero, dt, &gravity);
    }
    out
}

fn build() -> Value {
    json!({ "scenario_a": scenario_a(), "scenario_b": scenario_b() })
}

#[test]
#[ignore = "generator; run explicitly to create the fixture"]
fn dump() {
    let text = serde_json::to_string_pretty(&build()).unwrap();
    std::fs::write(FIXTURE, text).unwrap();
    eprintln!("wrote {FIXTURE}");
}

/// Compare two JSON trees, requiring every number to match to `tol` absolute.
fn assert_close(got: &Value, want: &Value, path: &str, tol: f64) {
    match (got, want) {
        (Value::Array(a), Value::Array(b)) => {
            assert_eq!(a.len(), b.len(), "{path}: length {} vs {}", a.len(), b.len());
            for (i, (x, y)) in a.iter().zip(b).enumerate() {
                assert_close(x, y, &format!("{path}[{i}]"), tol);
            }
        }
        (Value::Object(a), Value::Object(b)) => {
            assert_eq!(a.len(), b.len(), "{path}: key count differs");
            for (k, x) in a {
                let y = b.get(k).unwrap_or_else(|| panic!("{path}: missing key {k}"));
                assert_close(x, y, &format!("{path}.{k}"), tol);
            }
        }
        (Value::Number(a), Value::Number(b)) => {
            let (x, y) = (a.as_f64().unwrap(), b.as_f64().unwrap());
            assert!((x - y).abs() <= tol, "{path}: {x} vs {y}");
        }
        _ => assert_eq!(got, want, "{path}"),
    }
}

#[test]
fn ballistic_mode_matches_old_behaviour() {
    let want: Value = serde_json::from_str(
        &std::fs::read_to_string(FIXTURE).expect("fixture missing; run the `dump` test"),
    )
    .unwrap();
    assert_close(&build(), &want, "$", 1e-12);
}
```

- [ ] **Step 2: Generate the fixture**

```bash
export PATH="$HOME/.cargo/bin:$PATH"
mkdir -p tests/fixtures
cargo test -p lbg-policies --test guard_regression -- --ignored dump --nocapture
```

Expected: a `wrote …/tests/fixtures/global_guard_ballistic.json` line and test result `ok. 1 passed`.

- [ ] **Step 3: Verify the comparison test passes against its own fixture**

```bash
export PATH="$HOME/.cargo/bin:$PATH"
cargo test -p lbg-policies --test guard_regression ballistic_mode_matches_old_behaviour
```

Expected: PASS.

Sanity-check the fixture before committing it — `scenario_a` must show `mode` walking `station, station, screen, screen, screen, engage` across the six ranges, and `scenario_b` must contain at least one `engage` row. If it does not, the scenario is not exercising the machine and the fixture is worthless:

```bash
python3 -c "
import json; d=json.load(open('tests/fixtures/global_guard_ballistic.json'))
print('A:', [r['mode'] for r in d['scenario_a']])
print('B:', sorted({r['mode'] for r in d['scenario_b']}))"
```

- [ ] **Step 4: Commit**

```bash
git add crates/lbg-policies/tests/guard_regression.rs tests/fixtures/global_guard_ballistic.json
git commit -m "test(lbg-policies): golden fixture for the pre-anticipation guard"
```

---

## Task 2: Move phase geometry into lbg-orbital

**Files:**
- Create: `crates/lbg-orbital/src/geometry.rs`
- Modify: `crates/lbg-orbital/src/lib.rs`
- Modify: `crates/lbg-agent/src/phasing.rs:1-49`
- Modify: `crates/lbg-agent/src/directive.rs` (the private `t_hat`)
- Create: `crates/lbg-orbital/tests/geometry.rs`

**Interfaces:**
- Consumes: `lbg_orbital::{pos, vel, Vec3, Vec6, R_E}`, `lbg_orbital::consts::mean_motion`, `lbg_orbital::elements::rv_to_coe`.
- Produces, all in `lbg_orbital::geometry` and re-exported from the `lbg_orbital` crate root:
  - `pub fn phase_gap(x_b: &Vec6, x_l: &Vec6) -> f64`
  - `pub fn drift_rate(x_b: &Vec6, x_l: &Vec6) -> f64`
  - `pub fn drift_rate_for_alt(alt_m: f64, x_l: &Vec6) -> f64`
  - `pub fn plane_error(x_b: &Vec6, x_l: &Vec6) -> f64`
  - `pub fn wrap_pi(x: f64) -> f64`
  - `pub fn transverse_hat(x: &Vec6) -> Option<Vec3>`
- Also produces: `lbg_agent::phasing` re-exports all six under the same names, so every existing caller compiles unchanged.

- [ ] **Step 1: Write the failing test**

Create `crates/lbg-orbital/tests/geometry.rs`:

```rust
//! Phase geometry, now that it lives in lbg-orbital.

use lbg_orbital::consts::R_E;
use lbg_orbital::elements::{coe_to_rv, Coe};
use lbg_orbital::geometry::{
    drift_rate, drift_rate_for_alt, phase_gap, plane_error, transverse_hat, wrap_pi,
};
use lbg_orbital::{pos, vel, Vec6};
use std::f64::consts::PI;

const ALT: f64 = 400_000.0;

fn lady() -> Vec6 {
    coe_to_rv(&Coe::circular(R_E + ALT, 51.6_f64.to_radians(), 0.4, 1.0))
}

fn at_offset(d_nu: f64) -> Vec6 {
    let c = Coe::circular(R_E + ALT, 51.6_f64.to_radians(), 0.4, 1.0);
    coe_to_rv(&c.with_nu_offset(d_nu))
}

#[test]
fn phase_gap_is_the_true_anomaly_offset_for_a_coplanar_circular_bandit() {
    for d in [-2.0, -0.5, 0.0, 0.3, 1.7, 3.0] {
        let got = phase_gap(&at_offset(d), &lady());
        assert!((got - d).abs() < 1e-9, "offset {d}: got {got}");
    }
}

#[test]
fn phase_gap_is_positive_when_the_bandit_leads() {
    assert!(phase_gap(&at_offset(0.5), &lady()) > 0.0);
    assert!(phase_gap(&at_offset(-0.5), &lady()) < 0.0);
}

#[test]
fn drift_rate_is_negative_from_a_higher_orbit() {
    let x_l = lady();
    let high = coe_to_rv(&Coe::circular(R_E + 1_000_000.0, 51.6_f64.to_radians(), 0.4, 1.0));
    assert!(drift_rate(&high, &x_l) < 0.0);
    assert!(drift_rate_for_alt(1_000_000.0, &x_l) < 0.0);
    assert!(drift_rate_for_alt(250_000.0, &x_l) > 0.0);
}

#[test]
fn plane_error_matches_an_inclination_offset() {
    let x_l = lady();
    let tilted = coe_to_rv(&Coe::circular(
        R_E + ALT,
        (51.6_f64 + 2.0).to_radians(),
        0.4,
        1.0,
    ));
    let got = plane_error(&tilted, &x_l).to_degrees();
    assert!((got - 2.0).abs() < 1e-6, "got {got} deg");
}

#[test]
fn wrap_pi_lands_in_the_half_open_interval() {
    for x in [-7.0, -PI, -0.1, 0.0, 3.0, PI, 4.0, 100.0] {
        let y = wrap_pi(x);
        assert!(y > -PI - 1e-12 && y <= PI + 1e-12, "{x} -> {y}");
        // Wrapping may only add a whole number of turns, never change the
        // angle. Without this the range check alone would pass for a function
        // that returned a constant.
        let turns = (y - x) / (2.0 * PI);
        assert!(
            (turns - turns.round()).abs() < 1e-12,
            "{x} -> {y} differs by {turns} turns, not a whole number"
        );
    }
}

#[test]
fn wrap_pi_is_identity_inside_the_interval() {
    for x in [-3.0, -1.0, 0.0, 0.5, 3.1] {
        assert_eq!(wrap_pi(x), x, "wrap_pi moved an already-wrapped angle");
    }
}

#[test]
fn transverse_hat_is_unit_and_perpendicular_to_the_radius() {
    let x = lady();
    let th = transverse_hat(&x).unwrap();
    assert!((th.norm() - 1.0).abs() < 1e-12);
    assert!(th.dot(&pos(&x).normalize()).abs() < 1e-12);
    // For a circular orbit it is exactly the velocity direction.
    assert!((th - vel(&x).normalize()).norm() < 1e-12);
}

#[test]
fn transverse_hat_rejects_a_degenerate_state() {
    assert!(transverse_hat(&Vec6::zeros()).is_none());
}
```

- [ ] **Step 2: Run to verify it fails**

```bash
export PATH="$HOME/.cargo/bin:$PATH"
cargo test -p lbg-orbital --test geometry
```

Expected: FAIL to compile, `unresolved import lbg_orbital::geometry`.

- [ ] **Step 3: Write the geometry module**

Create `crates/lbg-orbital/src/geometry.rs`:

```rust
//! Relative orbital geometry: where one craft sits around the ring relative to
//! another, how fast that is changing, and how far out of plane it is.
//!
//! This lives here rather than in a game crate because both sides of the game
//! need it and they must agree. The Bandit's phasing solver plans against the
//! phase gap; the Guard's arrival-time estimate reads the same angle. Two
//! definitions would make the Guard's model of the Bandit a different game from
//! the one the Bandit is playing.

use crate::consts::mean_motion;
use crate::elements::rv_to_coe;
use crate::{pos, vel, Vec3, Vec6, R_E};

/// Signed angle from Lady to the Bandit, measured in Lady's orbital plane and
/// positive along her direction of motion. Radians in `(-pi, pi]`.
///
/// The Bandit is projected into Lady's plane first, so a plane error does not
/// contaminate the in-plane angle. Rendezvous means driving this to zero with
/// the range closing.
pub fn phase_gap(x_b: &Vec6, x_l: &Vec6) -> f64 {
    let r_l = pos(x_l);
    let v_l = vel(x_l);
    let h = r_l.cross(&v_l);
    if h.norm() < 1e-9 || r_l.norm() < 1.0 {
        return 0.0;
    }
    let h_hat = h.normalize();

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

/// Wrap an angle into `(-pi, pi]`.
pub fn wrap_pi(x: f64) -> f64 {
    use std::f64::consts::PI;
    let mut y = x % (2.0 * PI);
    if y > PI {
        y -= 2.0 * PI;
    }
    if y <= -PI {
        y += 2.0 * PI;
    }
    y
}

/// In-plane transverse unit vector: the part of the velocity perpendicular to
/// the radius. `None` for a degenerate (radial or null) state.
///
/// This is the thrust axis of a low-thrust altitude spiral — `da/dt = 2u/n`
/// when thrust is along it — so both the Bandit's altitude servo and the
/// Guard's model of that servo steer by it.
pub fn transverse_hat(x: &Vec6) -> Option<Vec3> {
    let r = pos(x);
    let v = vel(x);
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
```

- [ ] **Step 4: Register the module**

In `crates/lbg-orbital/src/lib.rs`, add `pub mod geometry;` to the module list (after `pub mod elements;`) and add the re-export line after the `pub use elements::…` line:

```rust
pub use geometry::{
    drift_rate, drift_rate_for_alt, phase_gap, plane_error, transverse_hat, wrap_pi,
};
```

- [ ] **Step 5: Run the geometry tests**

```bash
export PATH="$HOME/.cargo/bin:$PATH"
cargo test -p lbg-orbital --test geometry
```

Expected: `ok. 8 passed`.

- [ ] **Step 6: Replace the lbg-agent copies with re-exports**

In `crates/lbg-agent/src/phasing.rs`, delete the bodies of `phase_gap`, `drift_rate`, `drift_rate_for_alt` and `plane_error` (lines 1–49 of the current file, keeping the module doc comment) and delete `wrap_pi` at the end of the file. Replace the head of the file with:

```rust
//! Phase geometry: where the Bandit is around the ring relative to Lady, and
//! how fast that is changing.
//!
//! The geometry itself lives in [`lbg_orbital::geometry`] so that the Guard's
//! arrival-time estimate and this solver reason about the same angle. It is
//! re-exported here under its original names; this module owns the *solver*.

pub use lbg_orbital::geometry::{
    drift_rate, drift_rate_for_alt, phase_gap, plane_error, transverse_hat, wrap_pi,
};
```

Leave everything from `use crate::checkpoint::Checkpoint;` onward exactly as it is. Remove any `use` lines at the top of the file that are now unused (`lbg_orbital::consts::mean_motion`, `R_E`, `pos`, `vel`) — the compiler will name them.

- [ ] **Step 7: Delete the duplicate `t_hat` in directive.rs**

In `crates/lbg-agent/src/directive.rs`, delete the private `fn t_hat(...)` and its doc comment entirely, and change its single call site inside `impl Executor for AltServo`:

```rust
        let th = match lbg_orbital::geometry::transverse_hat(&env.x_b) {
            Some(t) => t,
            None => return Vec3::zeros(),
        };
```

- [ ] **Step 8: Run the whole workspace**

```bash
export PATH="$HOME/.cargo/bin:$PATH"
cargo test --workspace --release 2>&1 | grep -E "^test result|^error"
```

Expected: every line `ok`, no `error`. The move is behaviour-preserving; if any `lbg-agent` test changes result, the move was not faithful — diff the deleted bodies against `geometry.rs` rather than adjusting the test.

- [ ] **Step 9: Commit**

```bash
git add crates/lbg-orbital/src/geometry.rs crates/lbg-orbital/src/lib.rs \
        crates/lbg-orbital/tests/geometry.rs crates/lbg-agent/src/phasing.rs \
        crates/lbg-agent/src/directive.rs
git commit -m "refactor(lbg-orbital): own the phase geometry both sides plan against"
```

---

## Task 3: `rendezvous_eta`

**Files:**
- Create: `crates/lbg-policies/src/eta.rs`
- Modify: `crates/lbg-policies/src/lib.rs`
- Create: `crates/lbg-policies/tests/eta.rs`

**Interfaces:**
- Consumes: `lbg_orbital::geometry::phase_gap` (Task 2), `lbg_orbital::consts::mean_motion`, `lbg_orbital::elements::rv_to_coe`.
- Produces, in `lbg_policies::eta`, re-exported from the crate root:
  - `pub struct EtaEstimate { pub eta: f64, pub drift_a: f64, pub t_out: f64, pub t_drift: f64, pub t_back: f64 }`, `Debug + Clone + Copy + Serialize`
  - `pub fn EtaEstimate::unreachable() -> EtaEstimate`
  - `pub fn EtaEstimate::is_reachable(&self) -> bool`
  - `pub fn rendezvous_eta(x_b: &Vec6, x_l: &Vec6, u_max: f64, a_min: f64, a_max: f64, samples: usize) -> EtaEstimate`

**Spec correction.** The spec's Section 8 lists a test `eta_is_infinite_on_ladys_ring`. That is wrong: a Bandit sitting on Lady's own ring at a nonzero gap *can* close it, by transferring to another ring and back — it just has to pay for the round trip. The correct assertions are that such a case returns a **finite** ETA whose `drift_a` is off Lady's ring, and that the genuinely unreachable case is zero thrust. Task 7 patches the spec's table to match.

- [ ] **Step 1: Write the failing tests**

Create `crates/lbg-policies/tests/eta.rs`:

```rust
//! The Guard's arrival-time estimate.

use lbg_orbital::consts::{mean_motion, R_E};
use lbg_orbital::elements::{coe_to_rv, rv_to_coe, Coe};
use lbg_orbital::geometry::transverse_hat;
use lbg_orbital::gravity::GravityModel;
use lbg_orbital::propagate::rk4_step;
use lbg_orbital::Vec6;
use lbg_policies::eta::{rendezvous_eta, EtaEstimate};
use std::f64::consts::PI;

const ALT: f64 = 400_000.0;
const INC: f64 = 51.6;
const U_MAX: f64 = 0.05;
const A_MIN: f64 = R_E + 250_000.0;
const A_MAX: f64 = R_E + 1_950_000.0;
const N: usize = 24;

fn lady() -> Vec6 {
    coe_to_rv(&Coe::circular(R_E + ALT, INC.to_radians(), 0.4, 1.0))
}

fn on_ladys_ring(d_nu: f64) -> Vec6 {
    let c = Coe::circular(R_E + ALT, INC.to_radians(), 0.4, 1.0);
    coe_to_rv(&c.with_nu_offset(d_nu))
}

fn est(x_b: &Vec6) -> EtaEstimate {
    rendezvous_eta(x_b, &lady(), U_MAX, A_MIN, A_MAX, N)
}

#[test]
fn eta_on_ladys_ring_requires_a_transfer() {
    // Half a revolution behind, co-orbital. Kepler alone never closes this, so
    // the estimate must pick a drift ring away from Lady's and pay for the
    // round trip.
    let e = est(&on_ladys_ring(PI));
    assert!(e.is_reachable(), "expected a finite eta, got {e:?}");
    let a_l = rv_to_coe(&lady()).a;
    assert!(
        (e.drift_a - a_l).abs() > 10_000.0,
        "drift ring must be off Lady's, got {} vs {}",
        e.drift_a,
        a_l
    );
    assert!(e.t_out > 0.0 && e.t_back > 0.0, "both transfers must cost time: {e:?}");
    // The commander design's analytic estimate for this geometry is ~7 hours.
    assert!(
        (15_000.0..45_000.0).contains(&e.eta),
        "eta {} s is outside the plausible band for a 180 deg gap",
        e.eta
    );
}

/// `phase_gap` returns NaN — not 0.0 — for a degenerate Lady state: its
/// `r_b_perp.norm() < 1.0` guard is silently bypassed because every comparison
/// with NaN is false, so `atan2(NaN, NaN)` falls straight through. That is
/// unreachable through `GlobalEnv`, whose Lady is always built by
/// `Coe::circular` and never thrusts, but `rendezvous_eta` is the first
/// function to take a Lady state it did not construct, so it must degrade
/// safely rather than propagate the NaN into the Guard's mode machine.
#[test]
fn eta_is_unreachable_for_a_degenerate_lady_state() {
    let x_b = on_ladys_ring(PI);
    let dead_lady = Vec6::zeros();
    let e = rendezvous_eta(&x_b, &dead_lady, U_MAX, A_MIN, A_MAX, N);
    assert!(!e.is_reachable(), "degenerate lady must not yield a plan: {e:?}");
    assert!(!e.eta.is_nan(), "eta must be infinite, not NaN: {e:?}");
}

#[test]
fn eta_is_unreachable_without_thrust() {
    let x_b = on_ladys_ring(PI);
    let e = rendezvous_eta(&x_b, &lady(), 0.0, A_MIN, A_MAX, N);
    assert!(!e.is_reachable(), "no thrust means no campaign, got {e:?}");
}

/// The mid-campaign geometry the Guard tests use: a Bandit already up on a
/// drift ring, with the phase gap almost exactly what the return transfer will
/// consume. Measured at 9 801 s = 1.76 of Lady's periods, comfortably inside
/// `anticipate_on = 3.0`.
#[test]
fn eta_is_short_for_a_bandit_one_transfer_from_home() {
    let c = Coe::circular(R_E + 1_400_000.0, INC.to_radians(), 0.4, 1.0);
    let x_b = coe_to_rv(&c.with_nu_offset(1.1));
    let e = est(&x_b);
    assert!(e.is_reachable());
    let t_l = rv_to_coe(&lady()).period();
    assert!(
        e.eta < 3.0 * t_l,
        "mid-campaign eta {} s = {:.2} orbits must sit inside anticipate_on = 3.0",
        e.eta,
        e.eta / t_l
    );
    assert!(e.eta > 3_000.0, "eta {} s is implausibly short", e.eta);
}

#[test]
fn eta_prefers_a_climb_over_a_dive_for_a_large_gap() {
    // The usable band is 1550 km up and only 150 km down, so the fast branch is
    // upward. `crates/lbg-env/tests/global_env.rs` already asserts the same
    // asymmetry from the other side.
    let e = est(&on_ladys_ring(PI));
    let a_l = rv_to_coe(&lady()).a;
    assert!(e.drift_a > a_l, "expected the climb branch, got a_d = {}", e.drift_a);
}

/// Propagate the Bandit along the exact thrust profile the estimate assumes,
/// and check the estimate counts down roughly one second per second. This is
/// the estimate's self-consistency: if it cannot predict the campaign it just
/// prescribed, it cannot predict anything.
#[test]
fn eta_is_self_consistent_along_its_own_plan() {
    let gravity = GravityModel { j2: true };
    let dt = 30.0;
    let mut x_b = on_ladys_ring(PI);
    let mut x_l = lady();
    // 96 rings, not 24: this test is about the model's self-consistency, and a
    // coarse grid can switch rings mid-campaign and jump the estimate.
    let samples = 96;
    let plan = rendezvous_eta(&x_b, &x_l, U_MAX, A_MIN, A_MAX, samples);
    assert!(plan.is_reachable());

    let a_b0 = rv_to_coe(&x_b).a;
    let sign_out = if plan.drift_a >= a_b0 { 1.0 } else { -1.0 };
    let zero = lbg_orbital::Vec3::zeros();

    let flown = 3000.0_f64;
    let steps = (flown / dt) as usize;
    for k in 0..steps {
        let tau = k as f64 * dt;
        let s = if tau < plan.t_out {
            sign_out
        } else if tau < plan.t_out + plan.t_drift {
            0.0
        } else {
            -sign_out
        };
        let u = match (s, transverse_hat(&x_b)) {
            (0.0, _) | (_, None) => zero,
            (s, Some(th)) => th * (s * U_MAX),
        };
        x_b = rk4_step(&x_b, &u, dt, &gravity);
        x_l = rk4_step(&x_l, &zero, dt, &gravity);
    }

    let after = rendezvous_eta(&x_b, &x_l, U_MAX, A_MIN, A_MAX, samples);
    assert!(after.is_reachable(), "lost the solution mid-campaign: {after:?}");
    // Measured on this geometry: the estimate moves ~1.18 s per second flown.
    // It runs slightly ahead of the clock because the trapezoid credit on the
    // transfer legs is conservative early in the climb.
    let burned = plan.eta - after.eta;
    assert!(
        (0.5 * flown..1.6 * flown).contains(&burned),
        "flew {flown} s but eta moved {burned} s ({} -> {})",
        plan.eta,
        after.eta
    );
}

#[test]
fn eta_is_stable_under_the_sample_count() {
    let x_b = on_ladys_ring(2.0);
    let coarse = rendezvous_eta(&x_b, &lady(), U_MAX, A_MIN, A_MAX, 12);
    let fine = rendezvous_eta(&x_b, &lady(), U_MAX, A_MIN, A_MAX, 96);
    // Measured: 12 vs 96 samples differ by under 3% across the geometries that
    // matter. The minimum over rings is far smoother than any single ring.
    let rel = (coarse.eta - fine.eta).abs() / fine.eta;
    assert!(rel < 0.10, "sampling changed eta by {:.1}%", 100.0 * rel);
    assert!(fine.eta <= coarse.eta + 1.0, "finer sampling must not be worse");
}

#[test]
fn mean_motion_sanity() {
    // Guards the sign convention the whole estimate rests on: higher orbit,
    // slower.
    assert!(mean_motion(A_MAX) < mean_motion(A_MIN));
}
```

- [ ] **Step 2: Run to verify it fails**

```bash
export PATH="$HOME/.cargo/bin:$PATH"
cargo test -p lbg-policies --test eta
```

Expected: FAIL to compile, `unresolved import lbg_policies::eta`.

- [ ] **Step 3: Write the module**

Create `crates/lbg-policies/src/eta.rs`:

```rust
//! How soon could the Bandit get here?
//!
//! The Guard's long-range sense. Given the current geometry, this estimates the
//! shortest campaign the Bandit could fly to null the phase gap — climb or dive
//! to a drift ring, coast while the gap closes, come back to Lady's ring — and
//! reports how long it would take.
//!
//! It is deliberately the *same* analytic model the Bandit's own phasing solver
//! uses as its seed. The Guard's model of the Bandit is the Bandit's model of
//! itself, so the two are reasoning about one game rather than two.
//!
//! Two things are excluded on purpose:
//!
//! - **Plane error.** Nulling it costs the Bandit burn-seconds, but it can be
//!   paid during the drift leg, which is coasting anyway. Adding it would
//!   inflate the estimate and make the Guard react late. Excluding it makes the
//!   estimate a lower bound on the Bandit's arrival — conservative in the
//!   direction that matters.
//! - **J2 and the altitude filter.** Both are second-order over the transfer
//!   legs, and the caller bounds the search to the *usable* band so the filter
//!   never fires on the assumed plan.
//!
//! **The estimate is not monotone.** A drift ring turns the phase gap one way
//! only, so a campaign that just misses closing the gap has to go the whole way
//! round again — a jump of `TAU/|dn|`. Taking the minimum over 24 rings smooths
//! most of that away (12 rings and 96 rings agree to under 3% across the
//! geometries that matter), but a Bandit manoeuvring near a wrap boundary can
//! still make the estimate rise while it closes. That is a real property of
//! phasing, not an artefact, and it is what the commander's
//! `eta_masked_approach` tactic trades on.

use lbg_orbital::consts::mean_motion;
use lbg_orbital::elements::rv_to_coe;
use lbg_orbital::geometry::phase_gap;
use lbg_orbital::Vec6;
use serde::Serialize;
use std::f64::consts::TAU;

/// The minimum-time phasing campaign available to the Bandit right now.
#[derive(Debug, Clone, Copy, Serialize)]
pub struct EtaEstimate {
    /// Total time to null the phase gap, s. Infinite when nothing closes it.
    pub eta: f64,
    /// Semi-major axis of the drift ring that achieves it, m. NaN when
    /// unreachable.
    pub drift_a: f64,
    /// Time spiralling out to the drift ring, s.
    pub t_out: f64,
    /// Time coasting on it, s.
    pub t_drift: f64,
    /// Time spiralling back onto Lady's ring, s.
    pub t_back: f64,
}

impl EtaEstimate {
    /// No campaign closes the gap.
    pub fn unreachable() -> Self {
        Self { eta: f64::INFINITY, drift_a: f64::NAN, t_out: 0.0, t_drift: 0.0, t_back: 0.0 }
    }

    pub fn is_reachable(&self) -> bool {
        self.eta.is_finite() && self.drift_a.is_finite()
    }
}

/// The representative of `x` modulo `TAU` that carries the same sign as `s`.
///
/// A drift ring only turns the phase gap one way. If the residual angle comes
/// out against the ring's own drift direction, the campaign has to go the long
/// way round, and that extra `TAU` is real time the Bandit must spend.
fn wrap_toward(x: f64, s: f64) -> f64 {
    let mut y = x % TAU;
    if s > 0.0 && y < 0.0 {
        y += TAU;
    }
    if s < 0.0 && y > 0.0 {
        y -= TAU;
    }
    y
}

/// Minimum time for the Bandit to null its phase gap against Lady, searched
/// over `samples` circular drift rings spanning `[a_min, a_max]`.
///
/// `a_min` and `a_max` must be the **usable** band — the hard altitude limits
/// inset by the soft margin. Targeting the hard floor is not a plan that
/// executes: `AltitudeLimits::filter` rewrites thrust inside the margin.
///
/// Per candidate ring `a_d`, with `n(a) = sqrt(mu/a^3)`:
///
/// ```text
/// t_out  = n(a_B) * |a_d - a_B| / (2 u_max)     // servo: da/dt = 2u/n
/// t_back = n(a_d) * |a_L - a_d| / (2 u_max)
/// dn     = n(a_d) - n_L                          // drift rate on the ring
/// phi_x  = 0.5*((n(a_B) - n_L) + dn)*t_out + 0.5*dn*t_back
/// need   = wrap_toward(-phi - phi_x, dn)
/// eta    = t_out + need/dn + t_back
/// ```
///
/// The transfer legs are credited at the mean of their endpoint drift rates —
/// a trapezoid, exact for a linear sweep and within a few percent of the real
/// spiral. `t_back`'s terminal rate is zero because the Bandit finishes on
/// Lady's ring by construction.
pub fn rendezvous_eta(
    x_b: &Vec6,
    x_l: &Vec6,
    u_max: f64,
    a_min: f64,
    a_max: f64,
    samples: usize,
) -> EtaEstimate {
    if !(u_max > 0.0) || samples == 0 || !(a_max > a_min) {
        return EtaEstimate::unreachable();
    }
    let a_b = rv_to_coe(x_b).a;
    let a_l = rv_to_coe(x_l).a;
    if !a_b.is_finite() || !a_l.is_finite() || a_b <= 0.0 || a_l <= 0.0 {
        return EtaEstimate::unreachable();
    }
    let n_b = mean_motion(a_b);
    let n_l = mean_motion(a_l);
    let phi = phase_gap(x_b, x_l);

    let mut best = EtaEstimate::unreachable();
    for k in 0..samples {
        let f = if samples == 1 { 0.0 } else { k as f64 / (samples - 1) as f64 };
        let a_d = a_min + f * (a_max - a_min);
        let n_d = mean_motion(a_d);
        let dn = n_d - n_l;
        // A ring at Lady's own altitude never closes a gap.
        if dn.abs() < 1e-9 {
            continue;
        }
        let t_out = n_b * (a_d - a_b).abs() / (2.0 * u_max);
        let t_back = n_d * (a_l - a_d).abs() / (2.0 * u_max);
        let phi_x = 0.5 * ((n_b - n_l) + dn) * t_out + 0.5 * dn * t_back;
        let need = wrap_toward(-phi - phi_x, dn);
        let t_drift = need / dn;
        if !t_drift.is_finite() || t_drift < 0.0 {
            continue;
        }
        let eta = t_out + t_drift + t_back;
        if eta < best.eta {
            best = EtaEstimate { eta, drift_a: a_d, t_out, t_drift, t_back };
        }
    }
    best
}
```

- [ ] **Step 4: Record the degeneracy contract on `phase_gap`**

`rendezvous_eta` is the first caller to hand `phase_gap` a Lady state it did
not construct itself, so the function's degenerate behaviour stops being
academic here. It is also the only function in `lbg-orbital::geometry` without
a degeneracy guard — `plane_error` guards `h.norm() < 1e-6` and
`transverse_hat` returns `Option` — and that asymmetry is invisible at the call
site.

Do **not** change its behaviour; a prior task deliberately preserved it. Add
the contract to its doc comment in `crates/lbg-orbital/src/geometry.rs`, above
the existing lines:

```rust
/// **Degenerate reference states return NaN, not zero.** If `r_l x v_l` is
/// zero — Lady at the origin, stationary, or on a purely radial state —
/// `normalize()` yields a NaN vector, and the `r_b_perp.norm() < 1.0` guard
/// below does *not* catch it, because every comparison with NaN is false.
/// Execution falls through to `atan2(NaN, NaN)`. No current path reaches this:
/// `GlobalEnv::reset` always builds Lady with `Coe::circular`, which makes
/// `r_l` perpendicular to `v_l` by construction, and Lady never thrusts. A
/// caller that hand-builds or extrapolates a reference state must check it
/// first, or handle a NaN result.
```

- [ ] **Step 5: Register the module**

In `crates/lbg-policies/src/lib.rs`, add `pub mod eta;` to the module list (alphabetically, after `pub mod gare;`) and add:

```rust
pub use eta::{rendezvous_eta, EtaEstimate};
```

after the `pub use gare::…` line.

- [ ] **Step 6: Run the tests**

```bash
export PATH="$HOME/.cargo/bin:$PATH"
cargo test -p lbg-policies --test eta
```

Expected: `ok. 9 passed`.

If `eta_on_ladys_ring_requires_a_transfer`'s band assertion fails, **report the measured value** before changing the band. The model was worked through numerically while this plan was written and predicts 24 901 s for that geometry; a number far outside `15 000..45 000` means the implementation diverged from the formula, not that the band is wrong.

- [ ] **Step 7: Print the reference table and check it against the plan**

The Guard fixtures in Task 4 are chosen from these numbers, so confirm the
implementation reproduces them before building on it. Add a temporary
`#[test] #[ignore]` to `crates/lbg-policies/tests/eta.rs`:

```rust
#[test]
#[ignore = "diagnostic"]
fn print_reference_table() {
    let t_l = rv_to_coe(&lady()).period();
    let cases: [(&str, Vec6); 4] = [
        ("antipodal on Lady's ring", on_ladys_ring(PI)),
        ("quarter turn on ring", on_ladys_ring(0.4)),
        ("1400 km, d_nu = 1.1", {
            let c = Coe::circular(R_E + 1_400_000.0, INC.to_radians(), 0.4, 1.0);
            coe_to_rv(&c.with_nu_offset(1.1))
        }),
        ("1000 km, d_nu = 0.8", {
            let c = Coe::circular(R_E + 1_000_000.0, INC.to_radians(), 0.4, 1.0);
            coe_to_rv(&c.with_nu_offset(0.8))
        }),
    ];
    for (name, x_b) in cases {
        let e = est(&x_b);
        eprintln!(
            "{name:26} eta {:8.0} s = {:5.2} orbits, ring {:7.1} km",
            e.eta,
            e.eta / t_l,
            (e.drift_a - R_E) / 1000.0
        );
    }
}
```

```bash
export PATH="$HOME/.cargo/bin:$PATH"
cargo test -p lbg-policies --test eta -- --ignored print_reference_table --nocapture
```

Expected, to within a few percent (Lady's period is 5 553.6 s):

```
antipodal on Lady's ring   eta    24901 s =  4.48 orbits, ring  1580.4 km
quarter turn on ring       eta     8643 s =  1.56 orbits, ring   767.4 km
1400 km, d_nu = 1.1        eta     9801 s =  1.76 orbits, ring  1432.6 km
1000 km, d_nu = 0.8        eta     8615 s =  1.55 orbits, ring  1137.0 km
```

If these disagree by more than ~5%, stop and find the discrepancy — every mode
threshold in Task 4 is sized against this table. Delete the diagnostic test
before committing.

- [ ] **Step 8: Commit**

```bash
git add crates/lbg-policies/src/eta.rs crates/lbg-policies/src/lib.rs \
        crates/lbg-policies/tests/eta.rs crates/lbg-orbital/src/geometry.rs
git commit -m "feat(lbg-policies): minimum-time rendezvous estimate for the guard"
```

---

## Task 4: The `Anticipate` mode

**Files:**
- Modify: `crates/lbg-policies/src/global.rs`
- Modify: `crates/lbg-policies/tests/global_guard.rs`
- Create: `crates/lbg-policies/tests/anticipate.rs`

**Interfaces:**
- Consumes: `lbg_policies::eta::{rendezvous_eta, EtaEstimate}` (Task 3), `lbg_orbital::consts::R_E`.
- Produces:
  - `GuardMode::Anticipate`, `GuardMode::as_str() == "anticipate"`.
  - `OrbitalGuardParams` fields `anticipate_on: f64`, `anticipate_off: f64`, `anticipate_lead: f64`, `eta_alt_samples: usize`, `usable_alt_min_km: f64`, `usable_alt_max_km: f64`, `assumed_bandit_u_max: Option<f64>`.
  - `OrbitalGuard::eta(&self) -> EtaEstimate` — the last cached estimate, for tests and the HUD.
  - `describe()` gains `"eta_s"`, `"eta_drift_alt_km"`, and an `"anticipate"` block under `"thresholds"`.

**A note on the two existing tests this modifies.** `orbital_guard_walks_station_to_screen_to_engage` places its Bandit at an LVLH radial offset of 1 000 km, which is an orbit with `a ≈ 9 126 km` and a phase gap near zero — an ETA the estimate reads as short, so the Guard would correctly enter `Anticipate` and the test's `Station` assertion would fail. The assertion is not wrong about what it means to test: it tests the **range** machine. So it pins `anticipate_on: 0.0`, which disables the ETA trigger, and the ETA path gets its own tests in `anticipate.rs`. `describe_reports_the_mode` and `station_mode_drives_toward_the_configured_offset` use a genuinely antipodal Bandit whose ETA is ~25 000 s against a 16 662 s threshold, so they are left alone.

- [ ] **Step 1: Write the failing tests**

Create `crates/lbg-policies/tests/anticipate.rs`:

```rust
//! The ETA-driven Anticipate mode.

use lbg_orbital::consts::R_E;
use lbg_orbital::elements::{coe_to_rv, rv_to_coe, Coe};
use lbg_orbital::lvlh::LvlhFrame;
use lbg_orbital::{Vec6};
use lbg_policies::global::{GlobalGuardPolicy, GuardMode, OrbitalGuard, OrbitalGuardParams};
use std::f64::consts::PI;

const ALT: f64 = 400_000.0;
const INC: f64 = 51.6;

fn lady() -> Vec6 {
    coe_to_rv(&Coe::circular(R_E + ALT, INC.to_radians(), 0.4, 1.0))
}

fn near_lady(rho: [f64; 3], rho_dot: [f64; 3]) -> Vec6 {
    let f = LvlhFrame::from_state(&lady());
    f.to_eci(&Vec6::new(rho[0], rho[1], rho[2], rho_dot[0], rho_dot[1], rho_dot[2]))
}

fn on_ladys_ring(d_nu: f64) -> Vec6 {
    let c = Coe::circular(R_E + ALT, INC.to_radians(), 0.4, 1.0);
    coe_to_rv(&c.with_nu_offset(d_nu))
}

/// A Bandit part-way through a campaign: up on a 1 400 km drift ring, leading
/// Lady by 1.1 rad — almost exactly the phase its return transfer will consume.
///
/// Measured against the estimate: `eta = 9 801 s = 1.76` of Lady's periods,
/// inside `anticipate_on = 3.0`; range to Lady 7 656 km, far outside
/// `screen_on = 300 km`. Both properties are asserted below rather than
/// assumed.
fn mid_campaign_bandit() -> Vec6 {
    let c = Coe::circular(R_E + 1_400_000.0, INC.to_radians(), 0.4, 1.0);
    coe_to_rv(&c.with_nu_offset(1.1))
}

#[test]
fn anticipate_triggers_far_outside_screen_range() {
    let g = OrbitalGuard::new(OrbitalGuardParams::default()).unwrap();
    let x_l = lady();
    let x_b = mid_campaign_bandit();
    let x_g = near_lady([0.0, -2000.0, 0.0], [0.0, 0.0, 0.0]);

    let range = (lbg_orbital::pos(&x_b) - lbg_orbital::pos(&x_l)).norm();
    assert!(range > 300_000.0, "fixture must sit outside screen_on, got {range:.0} m");

    let _ = g.accel(&x_b, &x_l, &x_g, 0.0);
    assert_eq!(g.mode(), GuardMode::Anticipate, "eta = {:?}", g.eta());
}

/// Spawn geometry. Measured across the whole spawn box — phase 150-210 deg,
/// altitude 350-550 km — the estimate reads 3.74 to 4.99 of Lady's periods, so
/// every seeded episode starts on station. `lbg-env`'s
/// `guard_starts_each_episode_in_station_mode` depends on that margin.
#[test]
fn a_distant_antipodal_bandit_still_leaves_the_guard_on_station() {
    let g = OrbitalGuard::new(OrbitalGuardParams::default()).unwrap();
    let x_l = lady();
    let x_g = near_lady([0.0, -2000.0, 0.0], [0.0, 0.0, 0.0]);
    let _ = g.accel(&on_ladys_ring(PI), &x_l, &x_g, 0.0);
    assert_eq!(g.mode(), GuardMode::Station, "eta = {:?}", g.eta());
}

/// Read the Guard's published LVLH arrival bearing.
fn predicted_dir_lvlh(g: &OrbitalGuard) -> lbg_orbital::Vec3 {
    let d = g.describe();
    let v = d["predicted_dir_lvlh"].as_array().unwrap();
    lbg_orbital::Vec3::new(
        v[0].as_f64().unwrap(),
        v[1].as_f64().unwrap(),
        v[2].as_f64().unwrap(),
    )
}

#[test]
fn anticipate_drives_the_guard_toward_the_predicted_arrival() {
    let x_l = lady();
    let f = LvlhFrame::from_state(&x_l);
    let x_b = mid_campaign_bandit();

    // Two passes. `track_lvlh_point` clips **per axis**, and per-axis clipping
    // rotates a saturated command toward the cube corner — a Guard parked on
    // Lady would command `kp * 10 km = 1.0 m/s^2` per axis, ten times the
    // 0.05 clip, so its direction would say more about the clip than about the
    // bearing. So: one call to learn the bearing, then place the Guard 300 m
    // short of the lead point along it, where `kp * 300 = 0.03 m/s^2` is inside
    // the clip and the direction is preserved exactly.
    let g = OrbitalGuard::new(OrbitalGuardParams::default()).unwrap();
    let probe = near_lady([0.0, 0.0, 0.0], [0.0, 0.0, 0.0]);
    let _ = g.accel(&x_b, &x_l, &probe, 0.0);
    assert_eq!(g.mode(), GuardMode::Anticipate);
    let dir = predicted_dir_lvlh(&g);
    assert!((dir.norm() - 1.0).abs() < 1e-9, "bearing must be a unit vector: {dir:?}");

    let lead = OrbitalGuardParams::default().anticipate_lead;
    let rho = dir * (lead - 300.0);
    let x_g = near_lady([rho[0], rho[1], rho[2]], [0.0, 0.0, 0.0]);
    let u = g.accel(&x_b, &x_l, &x_g, 60.0);
    assert_eq!(g.mode(), GuardMode::Anticipate);

    let u_lvlh = f.accel_to_lvlh(&u);
    assert!(
        u_lvlh.norm() < 0.05,
        "fixture must stay inside the clip or the direction check is meaningless: {u_lvlh:?}"
    );
    assert!(
        u_lvlh.normalize().dot(&dir) > 0.999,
        "command {u_lvlh:?} should point along the predicted arrival {dir:?}"
    );
}

/// The whole point of `Anticipate` over `Screen` is that it commits to a point
/// further out, because there are hours to cover the distance rather than
/// minutes. Pin that the two modes really do use different leads.
#[test]
fn anticipate_holds_a_longer_lead_than_screen() {
    let p = OrbitalGuardParams::default();
    assert!(
        p.anticipate_lead > p.screen_lead,
        "anticipate_lead {} must exceed screen_lead {}",
        p.anticipate_lead,
        p.screen_lead
    );

    let x_l = lady();
    let f = LvlhFrame::from_state(&x_l);
    let x_b = mid_campaign_bandit();
    let g = OrbitalGuard::new(OrbitalGuardParams::default()).unwrap();
    let probe = near_lady([0.0, 0.0, 0.0], [0.0, 0.0, 0.0]);
    let _ = g.accel(&x_b, &x_l, &probe, 0.0);
    let dir = predicted_dir_lvlh(&g);

    // Park the Guard exactly on the *screen* lead point. In Anticipate the
    // command must still pull outward, toward the further point.
    let rho = dir * p.screen_lead;
    let x_g = near_lady([rho[0], rho[1], rho[2]], [0.0, 0.0, 0.0]);
    let u = f.accel_to_lvlh(&g.accel(&x_b, &x_l, &x_g, 60.0));
    assert_eq!(g.mode(), GuardMode::Anticipate);
    assert!(
        u.dot(&dir) > 0.0,
        "at the screen lead point, Anticipate must still push outward: {u:?}"
    );
}

#[test]
fn anticipate_hysteresis_does_not_chatter() {
    // Thresholds squeezed onto a single Bandit so the same state sits inside
    // `anticipate_on` but the return needs a much longer eta. One transition,
    // then stability.
    let mut p = OrbitalGuardParams::default();
    p.anticipate_on = 3.0;
    p.anticipate_off = 4.5;
    let g = OrbitalGuard::new(p).unwrap();
    let x_l = lady();
    let x_g = near_lady([0.0, -2000.0, 0.0], [0.0, 0.0, 0.0]);
    let x_b = mid_campaign_bandit();

    let mut modes = Vec::new();
    for k in 0..20 {
        let _ = g.accel(&x_b, &x_l, &x_g, k as f64 * 60.0);
        modes.push(g.mode());
    }
    let flips = modes.windows(2).filter(|w| w[0] != w[1]).count();
    assert!(flips <= 1, "mode flipped {flips} times: {modes:?}");
}

#[test]
fn disabling_anticipation_restores_the_three_mode_machine() {
    let mut p = OrbitalGuardParams::default();
    p.anticipate_on = 0.0;
    let g = OrbitalGuard::new(p).unwrap();
    let x_l = lady();
    let x_g = near_lady([0.0, -2000.0, 0.0], [0.0, 0.0, 0.0]);
    let _ = g.accel(&mid_campaign_bandit(), &x_l, &x_g, 0.0);
    assert_eq!(g.mode(), GuardMode::Station);
}

#[test]
fn range_always_beats_eta() {
    // Short eta AND close range: Engage wins, not Anticipate.
    let g = OrbitalGuard::new(OrbitalGuardParams::default()).unwrap();
    let x_l = lady();
    let x_g = near_lady([0.0, -2000.0, 0.0], [0.0, 0.0, 0.0]);
    let x_b = near_lady([40_000.0, 0.0, 0.0], [0.0, 0.0, 0.0]);
    let _ = g.accel(&x_b, &x_l, &x_g, 0.0);
    assert_eq!(g.mode(), GuardMode::Engage);
}

#[test]
fn describe_reports_the_eta_and_its_thresholds() {
    let g = OrbitalGuard::new(OrbitalGuardParams::default()).unwrap();
    let x_l = lady();
    let x_g = near_lady([0.0, -2000.0, 0.0], [0.0, 0.0, 0.0]);
    let _ = g.accel(&mid_campaign_bandit(), &x_l, &x_g, 0.0);
    let d = g.describe();
    assert_eq!(d["mode"], "anticipate");
    assert!(d["eta_s"].as_f64().unwrap() > 0.0);
    let alt = d["eta_drift_alt_km"].as_f64().unwrap();
    assert!((250.0..=1950.0).contains(&alt), "drift ring {alt} km outside the usable band");
    assert!(d["thresholds"]["anticipate_on_s"].as_f64().unwrap() > 0.0);
    assert!(
        d["thresholds"]["anticipate_off_s"].as_f64().unwrap()
            > d["thresholds"]["anticipate_on_s"].as_f64().unwrap()
    );
}

#[test]
fn a_bandit_on_ladys_own_ring_is_not_a_free_pass() {
    // Sanity on the estimate the mode machine reads: a co-orbital Bandit a
    // quarter-turn away is a real threat with a finite eta, not an infinity
    // that parks the Guard forever.
    let g = OrbitalGuard::new(OrbitalGuardParams::default()).unwrap();
    let x_l = lady();
    let x_g = near_lady([0.0, -2000.0, 0.0], [0.0, 0.0, 0.0]);
    let _ = g.accel(&on_ladys_ring(0.4), &x_l, &x_g, 0.0);
    assert!(g.eta().is_reachable(), "co-orbital gap must be reachable: {:?}", g.eta());
    let a_l = rv_to_coe(&x_l).a;
    assert!((g.eta().drift_a - a_l).abs() > 10_000.0);
}
```

- [ ] **Step 2: Run to verify it fails**

```bash
export PATH="$HOME/.cargo/bin:$PATH"
cargo test -p lbg-policies --test anticipate
```

Expected: FAIL to compile — `no variant named Anticipate`, `no method named eta`.

- [ ] **Step 3: Add the mode variant**

In `crates/lbg-policies/src/global.rs`, extend the enum and its `as_str`:

```rust
pub enum GuardMode {
    /// Threat is far away and slow to arrive. Hold a co-orbital station near
    /// Lady.
    Station,
    /// The Bandit's fastest possible campaign now arrives inside the
    /// anticipation window. Move onto the predicted approach line early, while
    /// there is still time to get there and settle.
    Anticipate,
    /// Threat has committed to an approach. Interpose along the predicted
    /// approach direction.
    Screen,
    /// Threat is inside HCW validity. Hand over to the wrapped Hill-frame guard.
    Engage,
}
```

```rust
            GuardMode::Station => "station",
            GuardMode::Anticipate => "anticipate",
            GuardMode::Screen => "screen",
            GuardMode::Engage => "engage",
```

- [ ] **Step 4: Add the parameters**

Add to `OrbitalGuardParams`, after the `screen_lead` field:

```rust
    /// Enter `Anticipate` when the Bandit's minimum-time campaign arrives
    /// within this many of Lady's orbital periods. Zero disables anticipation
    /// and restores the three-mode machine exactly.
    pub anticipate_on: f64,
    /// Fall back to `Station` once that estimate exceeds this many periods.
    /// Must exceed `anticipate_on` whenever anticipation is enabled.
    pub anticipate_off: f64,
    /// Distance from Lady, along the predicted arrival bearing, held in
    /// `Anticipate`, m. Larger than `screen_lead` because there is time to
    /// cover it.
    pub anticipate_lead: f64,
    /// Drift rings sampled by the arrival-time estimate.
    pub eta_alt_samples: usize,
    /// Bottom of the band the estimate searches, km. This is the *usable*
    /// floor — the hard floor plus the soft margin — because a plan targeting
    /// the hard floor gets its thrust rewritten mid-burn.
    pub usable_alt_min_km: f64,
    /// Top of that band, km. Likewise the hard ceiling minus the margin.
    pub usable_alt_max_km: f64,
    /// Thrust the Guard assumes the Bandit has, m/s^2. `None` means "the same
    /// as mine" — the assumption made explicit rather than accidental.
    pub assumed_bandit_u_max: Option<f64>,
```

and to `Default`, after `screen_lead`:

```rust
            anticipate_on: 3.0,
            anticipate_off: 4.5,
            anticipate_lead: 10_000.0,
            eta_alt_samples: 24,
            usable_alt_min_km: 250.0,
            usable_alt_max_km: 1_950.0,
            assumed_bandit_u_max: None,
```

- [ ] **Step 5: Cache the estimate in the guard state**

Add the import at the top of `global.rs`:

```rust
use crate::eta::{rendezvous_eta, EtaEstimate};
```

Extend `GuardState`:

```rust
struct GuardState {
    mode: GuardMode,
    pred: Prediction,
    /// Cached arrival-time estimate and the sim time it was taken at. Refreshed
    /// on the same slow clock as `pred`: the answer moves slowly and the mode
    /// machine only needs it to within a minute.
    eta: EtaEstimate,
    eta_t: f64,
}
```

and its two construction sites — the `Mutex::new(...)` in `OrbitalGuard::new` and `reset_state` — both take:

```rust
            eta: EtaEstimate::unreachable(),
            eta_t: f64::NEG_INFINITY,
```

Add the validation to `OrbitalGuard::new`, alongside the existing threshold checks:

```rust
        if params.anticipate_on > 0.0 && params.anticipate_off <= params.anticipate_on {
            return Err("anticipate_off must exceed anticipate_on".to_string());
        }
        if params.usable_alt_max_km <= params.usable_alt_min_km {
            return Err("usable_alt_max_km must exceed usable_alt_min_km".to_string());
        }
```

Add two accessors next to `mode()`:

```rust
    /// The last cached arrival-time estimate. For tests and the HUD.
    pub fn eta(&self) -> EtaEstimate {
        self.state.lock().unwrap().eta
    }

    /// Thrust the Guard assumes the Bandit has.
    fn assumed_u_max(&self) -> f64 {
        self.params.assumed_bandit_u_max.unwrap_or(self.params.u_clip)
    }
```

- [ ] **Step 6: Rewrite the mode machine**

Replace `next_mode` entirely:

```rust
    /// Mode transition. Range owns both close-in boundaries exactly as before;
    /// the arrival-time estimate owns only the far one, so a Bandit that is
    /// already close is a threat whatever its estimate reads.
    ///
    /// `t_l` is Lady's orbital period, which is what the anticipation
    /// thresholds are expressed in.
    fn next_mode(&self, current: GuardMode, range: f64, eta: f64, t_l: f64) -> GuardMode {
        let p = &self.params;
        let on = p.anticipate_on * t_l;
        let off = p.anticipate_off * t_l;
        // `eta < on` is false for an infinite eta and for `anticipate_on = 0`,
        // which is what makes zero a clean disable.
        let anticipating = eta < on;
        match current {
            GuardMode::Engage => {
                if range > p.engage_off {
                    GuardMode::Screen
                } else {
                    GuardMode::Engage
                }
            }
            GuardMode::Screen => {
                if range < p.engage_on {
                    GuardMode::Engage
                } else if range > p.screen_off {
                    if anticipating {
                        GuardMode::Anticipate
                    } else {
                        GuardMode::Station
                    }
                } else {
                    GuardMode::Screen
                }
            }
            GuardMode::Anticipate => {
                if range < p.engage_on {
                    GuardMode::Engage
                } else if range < p.screen_on {
                    GuardMode::Screen
                } else if eta > off {
                    GuardMode::Station
                } else {
                    GuardMode::Anticipate
                }
            }
            GuardMode::Station => {
                if range < p.engage_on {
                    GuardMode::Engage
                } else if range < p.screen_on {
                    GuardMode::Screen
                } else if anticipating {
                    GuardMode::Anticipate
                } else {
                    GuardMode::Station
                }
            }
        }
    }
```

`Engage`'s exit is left exactly as it was — straight back to `Screen` — so the regression fixture from Task 1 is untouched by this rewrite. `Screen` and `Station` gain one branch each that is unreachable when `anticipate_on` is zero.

- [ ] **Step 7: Wire the estimate into `accel`**

Replace the state block at the top of `impl GlobalGuardPolicy for OrbitalGuard::accel` with:

```rust
    fn accel(&self, x_b: &Vec6, x_l: &Vec6, x_g: &Vec6, t: f64) -> Vec3 {
        let range = Vec3::new(x_b[0] - x_l[0], x_b[1] - x_l[1], x_b[2] - x_l[2]).norm();
        let t_l = rv_to_coe(x_l).period();

        let (mode, pred) = {
            let mut s = self.state.lock().unwrap();

            // The arrival-time estimate refreshes on its own slow clock, and
            // the mode machine reads it, so it must be updated first. `eta_t`
            // starts at negative infinity, so the first call always refreshes;
            // `t` running backwards (an episode reset) forces one too.
            let eta_stale =
                t < s.eta_t || (t - s.eta_t) >= self.params.predict_interval;
            if eta_stale {
                s.eta = rendezvous_eta(
                    x_b,
                    x_l,
                    self.assumed_u_max(),
                    lbg_orbital::consts::R_E + self.params.usable_alt_min_km * 1000.0,
                    lbg_orbital::consts::R_E + self.params.usable_alt_max_km * 1000.0,
                    self.params.eta_alt_samples,
                );
                s.eta_t = t;
            }

            s.mode = self.next_mode(s.mode, range, s.eta.eta, t_l);

            let stale = !s.pred.valid
                || t < s.pred.t
                || (t - s.pred.t) >= self.params.predict_interval;
            if stale && s.mode != GuardMode::Engage {
                let mut p = self.predict(x_b, x_l);
                p.t = t;
                s.pred = p;
            }
            (s.mode, s.pred)
        };
```

and extend the `match mode` with the new arm, refactoring `Screen`'s body so both share it:

```rust
        let f = LvlhFrame::from_state(x_l);
        match mode {
            GuardMode::Engage => self.engage.accel_eci(x_b, x_l, x_g, t),
            GuardMode::Station => {
                let o = self.params.station_offset;
                self.track_lvlh_point(&f, x_g, &Vec3::new(o[0], o[1], o[2]))
            }
            GuardMode::Anticipate | GuardMode::Screen => {
                // Sit between Lady and where the threat is coming from. The
                // only difference between the two modes is how far out that
                // point sits: in `Anticipate` there are hours to cover the
                // distance, in `Screen` there are minutes.
                let lead = if mode == GuardMode::Anticipate {
                    self.params.anticipate_lead
                } else {
                    self.params.screen_lead
                };
                let rho_target = if pred.valid && pred.dir.norm_squared() > 0.5 {
                    f.accel_to_lvlh(&pred.dir) * lead
                } else {
                    let o = self.params.station_offset;
                    Vec3::new(o[0], o[1], o[2])
                };
                self.track_lvlh_point(&f, x_g, &rho_target)
            }
        }
    }
```

- [ ] **Step 8: Cache the arrival bearing in Lady's frame**

`describe` has no access to Lady's state, so the LVLH bearing must be computed
where the prediction is. Add a field to `Prediction`:

```rust
    /// The same bearing expressed in Lady's LVLH frame, cached at prediction
    /// time because `describe` has no access to her state.
    dir_lvlh: Vec3,
```

`impl Default for Prediction` gains `dir_lvlh: Vec3::zeros()`. At the end of
`predict`, replace the `Prediction { ... }` construction with:

```rust
        let f = LvlhFrame::from_state(x_l);
        Prediction {
            t: 0.0,
            dir: best_dir,
            dir_lvlh: f.accel_to_lvlh(&best_dir),
            miss: best,
            t_go: best_t,
            valid: true,
        }
```

- [ ] **Step 9: Extend `describe`**

Replace the `describe` body:

```rust
    fn describe(&self) -> Value {
        let s = self.state.lock().unwrap();
        let t_l_on = self.params.anticipate_on;
        let t_l_off = self.params.anticipate_off;
        // Thresholds are stored in periods; report them in seconds too, using
        // the nominal 400 km period, so a reader does not have to convert.
        let t_l = lbg_orbital::consts::period(lbg_orbital::consts::R_E + 400_000.0);
        json!({
            "policy": "orbital",
            "mode": s.mode.as_str(),
            "predicted_miss_m": if s.pred.valid { Value::from(s.pred.miss) } else { Value::Null },
            "predicted_t_go_s": if s.pred.valid { Value::from(s.pred.t_go) } else { Value::Null },
            "predicted_dir_eci": [s.pred.dir[0], s.pred.dir[1], s.pred.dir[2]],
            "predicted_dir_lvlh": [s.pred.dir_lvlh[0], s.pred.dir_lvlh[1], s.pred.dir_lvlh[2]],
            "eta_s": if s.eta.is_reachable() { Value::from(s.eta.eta) } else { Value::Null },
            "eta_drift_alt_km": if s.eta.is_reachable() {
                Value::from((s.eta.drift_a - lbg_orbital::consts::R_E) / 1000.0)
            } else {
                Value::Null
            },
            "eta_legs_s": {
                "out": s.eta.t_out, "drift": s.eta.t_drift, "back": s.eta.t_back,
            },
            "thresholds": {
                "engage_on": self.params.engage_on,
                "engage_off": self.params.engage_off,
                "screen_on": self.params.screen_on,
                "screen_off": self.params.screen_off,
                "anticipate_on_orbits": t_l_on,
                "anticipate_off_orbits": t_l_off,
                "anticipate_on_s": t_l_on * t_l,
                "anticipate_off_s": t_l_off * t_l,
            },
            "station_offset": self.params.station_offset,
            "screen_lead": self.params.screen_lead,
            "anticipate_lead": self.params.anticipate_lead,
            "powered_predict": false,
            "inner": self.engage.inner().describe(),
        })
    }
```

`"powered_predict": false` is a placeholder that Task 5 replaces with the real field; it is here now so the JSON shape does not change twice.

- [ ] **Step 10: Pin `anticipate_on: 0.0` in the range-machine test**

In `crates/lbg-policies/tests/global_guard.rs`, change `orbital_guard_walks_station_to_screen_to_engage`:

```rust
#[test]
fn orbital_guard_walks_station_to_screen_to_engage() {
    // This covers the *range* machine. The 1 000 km sample is an LVLH radial
    // offset, which is a a ≈ 9 126 km orbit with a near-zero phase gap — an
    // arrival-time estimate the Guard correctly reads as short. Anticipation
    // is therefore disabled here and gets its own coverage in
    // `tests/anticipate.rs`.
    let mut params = OrbitalGuardParams::default();
    params.anticipate_on = 0.0;
    let g = OrbitalGuard::new(params).unwrap();
```

leaving the rest of the function unchanged.

- [ ] **Step 11: Run the policy tests**

```bash
export PATH="$HOME/.cargo/bin:$PATH"
cargo test -p lbg-policies
```

Expected: `tests/anticipate.rs` `ok. 9 passed`; `tests/global_guard.rs` and `tests/guard_regression.rs` still `ok`, same counts as before plus nothing.

If `anticipate_triggers_far_outside_screen_range` reports `Station`, print `g.eta()` from the failure message and compare against `anticipate_on * 5554 s ≈ 16 662 s`. Move `mid_campaign_bandit`'s ring or `d_nu`, not the threshold — the threshold is the spec.

- [ ] **Step 12: Run the workspace**

```bash
export PATH="$HOME/.cargo/bin:$PATH"
cargo test --workspace --release 2>&1 | grep -E "^test result|^error"
```

Expected: all `ok`. In particular `lbg-env`'s `guard_starts_each_episode_in_station_mode` must still pass — measured across the whole spawn box the estimate reads 3.74 to 4.99 of Lady's periods against a 3.0 threshold. If it flips to `anticipate`, that is the spawn geometry being closer than the estimate above; the fix is to make the test assert what it actually means, namely that a fresh episode does not inherit the previous one's mode:

```rust
    e.reset(3);
    e.step(&Vec3::zeros());
    let mode = e.guard().describe()["mode"].as_str().unwrap().to_string();
    assert_ne!(mode, "engage", "a fresh episode must not inherit engage");
```

Only make that change if the test actually fails, and say so in the commit body.

- [ ] **Step 13: Commit**

```bash
git add crates/lbg-policies/src/global.rs crates/lbg-policies/tests/anticipate.rs \
        crates/lbg-policies/tests/global_guard.rs
git commit -m "feat(lbg-policies): ETA-driven Anticipate mode for the orbital guard"
```

---

## Task 5: Powered threat prediction

**Files:**
- Modify: `crates/lbg-policies/src/global.rs`
- Modify: `crates/lbg-policies/tests/anticipate.rs`

**Interfaces:**
- Consumes: `EtaEstimate` (Task 3), `lbg_orbital::geometry::transverse_hat` (Task 2), `rk4_step`, `GravityModel`.
- Produces: `OrbitalGuardParams` fields `powered_predict: bool` (default `true`) and `max_powered_orbits: f64` (default `6.0`); `describe()["powered_predict"]` reports the real value.

- [ ] **Step 1: Write the failing tests**

Append to `crates/lbg-policies/tests/anticipate.rs`:

```rust
use lbg_orbital::gravity::GravityModel;
use lbg_orbital::propagate::rk4_step;
use lbg_orbital::Vec3;

/// Fly the Bandit's minimum-time campaign, note where it actually ends up
/// relative to Lady, and ask each prediction mode for the bearing it expected.
///
/// The truth here is flown with the same profile the powered prediction
/// assumes, so this is a wiring test as much as an accuracy one: what it proves
/// is that the powered branch is reached and integrated correctly, and that
/// ballistic drift is nowhere near the same answer. Measuring the powered
/// branch against a Bandit flying something *other* than the assumed campaign
/// is the commander's job, not this test's — that gap is the `eta_masked_approach`
/// tactic.
#[test]
fn powered_prediction_beats_ballistic() {
    let x_l0 = lady();
    let x_b0 = mid_campaign_bandit();
    let x_g = near_lady([0.0, -2000.0, 0.0], [0.0, 0.0, 0.0]);

    // Truth: propagate the assumed campaign to its own arrival time.
    let plan = lbg_policies::eta::rendezvous_eta(
        &x_b0,
        &x_l0,
        0.05,
        R_E + 250_000.0,
        R_E + 1_950_000.0,
        24,
    );
    assert!(plan.is_reachable());

    let gravity = GravityModel { j2: true };
    let dt = 30.0;
    let a_b0 = rv_to_coe(&x_b0).a;
    let sign_out = if plan.drift_a >= a_b0 { 1.0 } else { -1.0 };
    let zero = Vec3::zeros();
    let (mut x_b, mut x_l) = (x_b0, x_l0);
    let mut best = f64::INFINITY;
    let mut truth_dir = Vec3::zeros();
    let steps = (plan.eta / dt) as usize;
    for k in 0..=steps {
        let d = lbg_orbital::pos(&x_b) - lbg_orbital::pos(&x_l);
        if d.norm() < best {
            best = d.norm();
            truth_dir = d.normalize();
        }
        if k < steps {
            let tau = k as f64 * dt;
            let s = if tau < plan.t_out {
                sign_out
            } else if tau < plan.t_out + plan.t_drift {
                0.0
            } else {
                -sign_out
            };
            let u = match (s, lbg_orbital::geometry::transverse_hat(&x_b)) {
                (0.0, _) | (_, None) => zero,
                (s, Some(th)) => th * (s * 0.05),
            };
            x_b = rk4_step(&x_b, &u, dt, &gravity);
            x_l = rk4_step(&x_l, &zero, dt, &gravity);
        }
    }

    let bearing = |powered: bool| {
        let mut p = OrbitalGuardParams::default();
        p.powered_predict = powered;
        let g = OrbitalGuard::new(p).unwrap();
        let _ = g.accel(&x_b0, &x_l0, &x_g, 0.0);
        let d = g.describe();
        let v = d["predicted_dir_eci"].as_array().unwrap();
        Vec3::new(
            v[0].as_f64().unwrap(),
            v[1].as_f64().unwrap(),
            v[2].as_f64().unwrap(),
        )
    };

    let err = |d: Vec3| d.dot(&truth_dir).clamp(-1.0, 1.0).acos().to_degrees();
    let (powered, ballistic) = (err(bearing(true)), err(bearing(false)));
    assert!(
        powered < ballistic,
        "powered bearing error {powered:.1} deg should beat ballistic {ballistic:.1} deg"
    );
}

#[test]
fn powered_prediction_falls_back_when_the_eta_is_unreachable() {
    // No assumed thrust means no campaign to propagate. The prediction must
    // degrade to ballistic rather than integrate a nonsense thrust profile.
    let mut p = OrbitalGuardParams::default();
    p.assumed_bandit_u_max = Some(0.0);
    let g = OrbitalGuard::new(p).unwrap();
    let x_g = near_lady([0.0, -2000.0, 0.0], [0.0, 0.0, 0.0]);
    let u = g.accel(&mid_campaign_bandit(), &lady(), &x_g, 0.0);
    assert!(u.iter().all(|v| v.is_finite()), "produced {u:?}");
    assert!(!g.eta().is_reachable());
    let d = g.describe();
    assert!(d["predicted_miss_m"].as_f64().unwrap().is_finite());
}

#[test]
fn powered_prediction_horizon_is_capped() {
    // A pathological estimate must not make the Guard integrate for hours.
    let mut p = OrbitalGuardParams::default();
    p.max_powered_orbits = 0.5;
    p.predict_dt = 30.0;
    let g = OrbitalGuard::new(p).unwrap();
    let x_g = near_lady([0.0, -2000.0, 0.0], [0.0, 0.0, 0.0]);
    let _ = g.accel(&mid_campaign_bandit(), &lady(), &x_g, 0.0);
    let t_go = g.describe()["predicted_t_go_s"].as_f64().unwrap();
    // 0.5 * 0.5 * T_L with T_L ~ 5554 s.
    assert!(t_go <= 0.5 * 0.5 * 5600.0 + 30.0, "t_go {t_go} exceeded the cap");
}
```

- [ ] **Step 2: Run to verify it fails**

```bash
export PATH="$HOME/.cargo/bin:$PATH"
cargo test -p lbg-policies --test anticipate
```

Expected: FAIL to compile — `no field powered_predict`, `no field max_powered_orbits`.

- [ ] **Step 3: Add the parameters**

Add to `OrbitalGuardParams`, after `j2`:

```rust
    /// Propagate the Bandit under its assumed minimum-time thrust profile when
    /// predicting the threat, instead of drifting it ballistically. Setting
    /// this false, together with `anticipate_on: 0.0`, restores the original
    /// three-mode ballistic Guard exactly.
    pub powered_predict: bool,
    /// Cap on the powered prediction horizon, in half-periods of Lady, so a
    /// pathological arrival-time estimate cannot stall a control tick.
    pub max_powered_orbits: f64,
```

and to `Default`:

```rust
            powered_predict: true,
            max_powered_orbits: 6.0,
```

- [ ] **Step 4: Write the powered branch**

Rename the existing `predict` to `predict_ballistic` — body unchanged, including the `dir_lvlh` it learned to fill in Task 4 — and add:

```rust
    /// Where is the Bandit going to be closest to Lady, and from what
    /// direction?
    ///
    /// Dispatches between the ballistic drift the Guard has always used and a
    /// propagation under the Bandit's assumed minimum-time campaign. The
    /// ballistic version cannot see the Bandit's future thrust, which over a
    /// seventeen-hour phasing campaign means its bearing is the bearing of an
    /// arrival the Bandit does not intend to fly.
    fn predict(&self, x_b: &Vec6, x_l: &Vec6, eta: &EtaEstimate) -> Prediction {
        if self.params.powered_predict && eta.is_reachable() && eta.eta > 0.0 {
            self.predict_powered(x_b, x_l, eta)
        } else {
            self.predict_ballistic(x_b, x_l)
        }
    }

    /// Roll the Bandit forward under gravity plus the thrust profile of the
    /// minimum-time campaign in `eta`: transverse at `u_max` out to the drift
    /// ring, coast, then transverse the other way back onto Lady's ring. This
    /// is the same profile `AltServo` actually flies, so the Guard is
    /// predicting the manoeuvre rather than the drift.
    fn predict_powered(&self, x_b: &Vec6, x_l: &Vec6, eta: &EtaEstimate) -> Prediction {
        let p = &self.params;
        let t_l = rv_to_coe(x_l).period();
        let horizon = eta.eta.clamp(p.predict_dt, 0.5 * t_l * p.max_powered_orbits);
        let steps = ((horizon / p.predict_dt).round() as usize).max(1);
        let u_max = self.assumed_u_max();
        let sign_out = if eta.drift_a >= rv_to_coe(x_b).a { 1.0 } else { -1.0 };

        let zero = Vec3::zeros();
        let mut b = *x_b;
        let mut l = *x_l;
        let mut best = f64::INFINITY;
        let mut best_dir = Vec3::zeros();
        let mut best_t = 0.0;

        for k in 0..=steps {
            let d = Vec3::new(b[0] - l[0], b[1] - l[1], b[2] - l[2]);
            let n = d.norm();
            if n < best {
                best = n;
                best_t = k as f64 * p.predict_dt;
                if n > 1.0 {
                    best_dir = d / n;
                }
            }
            if k < steps {
                let tau = k as f64 * p.predict_dt;
                let s = if tau < eta.t_out {
                    sign_out
                } else if tau < eta.t_out + eta.t_drift {
                    0.0
                } else {
                    -sign_out
                };
                let u_b = if s == 0.0 {
                    zero
                } else {
                    match lbg_orbital::geometry::transverse_hat(&b) {
                        Some(th) => th * (s * u_max),
                        None => zero,
                    }
                };
                b = rk4_step(&b, &u_b, p.predict_dt, &self.gravity);
                l = rk4_step(&l, &zero, p.predict_dt, &self.gravity);
            }
        }

        if best_dir.norm_squared() < 0.5 {
            let d = Vec3::new(x_b[0] - x_l[0], x_b[1] - x_l[1], x_b[2] - x_l[2]);
            if d.norm() > 1.0 {
                best_dir = d.normalize();
            }
        }

        let f = LvlhFrame::from_state(x_l);
        Prediction {
            t: 0.0,
            dir: best_dir,
            dir_lvlh: f.accel_to_lvlh(&best_dir),
            miss: best,
            t_go: best_t,
            valid: true,
        }
    }
```

- [ ] **Step 5: Route the call site and report the flag**

In `accel`, change the prediction refresh to pass the estimate:

```rust
            if stale && s.mode != GuardMode::Engage {
                let eta = s.eta;
                let mut p = self.predict(x_b, x_l, &eta);
                p.t = t;
                s.pred = p;
            }
```

In `describe`, replace the placeholder:

```rust
            "powered_predict": self.params.powered_predict,
```

- [ ] **Step 6: Run the tests**

```bash
export PATH="$HOME/.cargo/bin:$PATH"
cargo test -p lbg-policies
```

Expected: `tests/anticipate.rs` `ok. 12 passed`, everything else unchanged.

`ballistic_mode_matches_old_behaviour` in `tests/guard_regression.rs` uses `OrbitalGuardParams::default()` with only `inner` overridden, so it now runs with `powered_predict: true` and will **fail**. That is the point of Task 1 — it proves the change is real. Update that test's `guard_params()` to pin the control arm explicitly:

```rust
fn guard_params() -> OrbitalGuardParams {
    let mut p = OrbitalGuardParams::default();
    p.inner = "lqdg_defender".to_string();
    // The control arm: this fixture is the pre-anticipation Guard, and this is
    // the switch that restores it.
    p.anticipate_on = 0.0;
    p.powered_predict = false;
    p
}
```

Then re-run; it must pass **without regenerating the fixture**. If it does not, the disable path is not exact and that is a bug in Task 4 or 5, not in the fixture.

- [ ] **Step 7: Run the workspace**

```bash
export PATH="$HOME/.cargo/bin:$PATH"
cargo test --workspace --release 2>&1 | grep -E "^test result|^error"
```

Expected: all `ok`.

- [ ] **Step 8: Commit**

```bash
git add crates/lbg-policies/src/global.rs crates/lbg-policies/tests/anticipate.rs \
        crates/lbg-policies/tests/guard_regression.rs
git commit -m "feat(lbg-policies): predict the bandit's campaign, not its drift"
```

---

## Task 6: Sentinel at global scale

**Files:**
- Modify: `crates/lbg-policies/src/global.rs` (the `inner` and `inner_params` defaults)
- Modify: `crates/lbg-policies/tests/anticipate.rs`

**Interfaces:**
- Consumes: `SentinelParams` as it is — its control law and its local `Default` are **not** touched.
- Produces: `OrbitalGuardParams::default().inner == "sentinel"` with an `inner_params` object carrying the global-scale gains.

**Where the numbers come from.** `sentinel`'s block law is `u = kp_block*(p_t - r_g) + kv_block*(v_l - v_g)`, clipped at `u_clip`. For a double integrator that is a second-order system `s^2 + kv*s + kp`, critically damped at `kv = 2*sqrt(kp)`, saturating at position error `u_clip/kp`. The local defaults follow exactly that rule at a ~17 m saturation scale (`kp = 3e-3`, `kv = 0.11 ≈ 2*sqrt(3e-3)`).

Rescaling to the global game, where `Engage` opens at 50 km and the block point sits 2 km from Lady:

| Param | Local | Global | Derivation |
|---|---|---|---|
| `r_block` | 15 | 2 000 | Block point 2 km up the Lady→Bandit line |
| `engage_dist` | 50 | 8 000 | Switch to lead pursuit at 8 km, well inside `engage_on` = 50 km |
| `kp_block` | 3.0e-3 | 2.5e-5 | `u_clip / 2000 m` |
| `kv_block` | 1.1e-1 | 1.0e-2 | `2*sqrt(2.5e-5)`, critical |
| `kp_int` | 6.0e-3 | 1.0e-4 | `u_clip / 500 m` |
| `kv_int` | 1.5e-1 | 2.0e-2 | `2*sqrt(1.0e-4)`, critical |
| `t_go_max` | 8.0 | 120.0 | 8 km of engage range at a ~30–70 m/s closing rate |

Settling time is `~8/kv`: 800 s for the block phase, 400 s for intercept. Both fit inside the minutes the Guard spends between `engage_on` = 50 km and contact.

- [ ] **Step 1: Write the failing test**

Append to `crates/lbg-policies/tests/anticipate.rs`:

```rust
use lbg_policies::global::make_global_guard;
use serde_json::json;

#[test]
fn the_default_inner_policy_is_sentinel() {
    let p = OrbitalGuardParams::default();
    assert_eq!(p.inner, "sentinel");
    let g = OrbitalGuard::new(p).unwrap();
    assert_eq!(g.describe()["inner"]["name"], "sentinel");
}

#[test]
fn sentinel_global_gains_are_critically_damped_at_kilometre_scale() {
    let d = OrbitalGuard::new(OrbitalGuardParams::default()).unwrap().describe();
    let inner = &d["inner"];
    let get = |k: &str| inner[k].as_f64().unwrap();

    // Saturation scale: full clip at the block radius, not at 17 m.
    assert!(
        (get("u_clip") / get("kp_block") - 2000.0).abs() < 1.0,
        "block saturation at {} m",
        get("u_clip") / get("kp_block")
    );
    // Critical damping on both phases.
    for (kp, kv) in [("kp_block", "kv_block"), ("kp_int", "kv_int")] {
        let want = 2.0 * get(kp).sqrt();
        let got = get(kv);
        assert!(
            (got - want).abs() / want < 0.05,
            "{kv} = {got}, critical would be {want}"
        );
    }
    assert_eq!(get("r_block"), 2000.0);
    assert_eq!(get("engage_dist"), 8000.0);
}

/// Closed loop at global scale: the Guard, handed a Bandit parked 30 km out,
/// must converge on the block point and stay there rather than limit-cycle.
#[test]
fn sentinel_global_gains_hold_block_point() {
    let gravity = GravityModel { j2: true };
    let dt = 2.0;
    let g = OrbitalGuard::new(OrbitalGuardParams::default()).unwrap();

    let mut x_l = lady();
    // 30 km out: inside engage_on = 50 km, outside engage_dist = 8 km, so the
    // inner policy is in its block phase throughout. The offset is *along
    // track*, the only drift-free one: a radial offset with zero relative
    // velocity is a different-energy orbit and walks away at ~3nx per second,
    // which over this run leaves engage range entirely.
    let mut x_b = near_lady([0.0, 30_000.0, 0.0], [0.0, 0.0, 0.0]);
    let mut x_g = near_lady([0.0, -2000.0, 0.0], [0.0, 0.0, 0.0]);
    let zero = Vec3::zeros();

    let mut errs = Vec::new();
    for k in 0..1500 {
        let u = g.accel(&x_b, &x_l, &x_g, k as f64 * dt);
        x_g = rk4_step(&x_g, &u, dt, &gravity);
        x_b = rk4_step(&x_b, &zero, dt, &gravity);
        x_l = rk4_step(&x_l, &zero, dt, &gravity);

        let bl = lbg_orbital::pos(&x_b) - lbg_orbital::pos(&x_l);
        let target = lbg_orbital::pos(&x_l) + bl.normalize() * 2000.0;
        errs.push((lbg_orbital::pos(&x_g) - target).norm());
    }
    assert_eq!(g.mode(), GuardMode::Engage, "fixture must stay in engage");

    let settled: f64 =
        errs[1200..].iter().sum::<f64>() / (errs.len() - 1200) as f64;
    assert!(settled < 400.0, "settled {settled:.0} m from the block point");

    // Not limit-cycling: the spread over the settled window is small next to
    // the block radius.
    let hi = errs[1200..].iter().cloned().fold(f64::MIN, f64::max);
    let lo = errs[1200..].iter().cloned().fold(f64::MAX, f64::min);
    assert!(hi - lo < 300.0, "block error swings {:.0} m", hi - lo);
}

#[test]
fn an_explicit_inner_policy_still_overrides_the_default() {
    let g = make_global_guard("orbital", &json!({"inner": "lqdg_defender"})).unwrap();
    assert_eq!(g.describe()["inner"]["name"], "lqdg_defender");
}
```

- [ ] **Step 2: Run to verify it fails**

```bash
export PATH="$HOME/.cargo/bin:$PATH"
cargo test -p lbg-policies --test anticipate the_default_inner_policy_is_sentinel
```

Expected: FAIL, `assertion failed: left == right`, `"lqdg_defender"` vs `"sentinel"`.

- [ ] **Step 3: Change the defaults**

**Shipped differently, and the difference matters.** Putting the gains in
`inner_params`' default hands sentinel's fields to whatever policy `inner`
names, and `LqdgDefenderParams` is `deny_unknown_fields`, so
`an_explicit_inner_policy_still_overrides_the_default` fails with
`unknown field \`engage_dist\``. The default stays policy-agnostic and the gains
resolve per policy instead.

In `crates/lbg-policies/src/global.rs`, in `impl Default for OrbitalGuardParams`:

```rust
            // Denial-first interposition: sentinel holds the Lady->Bandit
            // corridor rather than chasing across open space, which is the
            // right structure for a game where the Bandit must come to Lady.
            // Left empty so that naming a different `inner` is enough to get
            // that policy's own defaults; `global_inner_defaults` supplies the
            // kilometre-scale gains when this stays empty.
            inner: "sentinel".to_string(),
            inner_params: json!({}),
```

and, as a free function above `impl OrbitalGuard`:

```rust
fn global_inner_defaults(inner: &str) -> Value {
    match inner {
        "sentinel" => json!({
            "r_block": 2_000.0,
            "engage_dist": 8_000.0,
            "kp_block": 2.5e-5,
            "kv_block": 1.0e-2,
            "kp_int": 1.0e-4,
            "kv_int": 2.0e-2,
            "t_go_max": 120.0,
        }),
        _ => json!({}),
    }
}
```

consumed in `new()` in place of `params.inner_params`:

```rust
        let inner_params = if params.inner_params == json!({}) {
            global_inner_defaults(&params.inner)
        } else {
            params.inner_params.clone()
        };
        let inner = make_guard(&params.inner, &inner_params)?;
```

- [ ] **Step 4: Run the tests**

```bash
export PATH="$HOME/.cargo/bin:$PATH"
cargo test -p lbg-policies
```

Expected: `tests/anticipate.rs` `ok. 16 passed`, `tests/guard_regression.rs` still `ok` (it names `lqdg_defender`, so it is insulated by design).

If `sentinel_global_gains_hold_block_point` fails, **report the settled error and the swing before touching a gain.** A large steady offset means `kp_block` is too soft against the LVLH frame's own rotation; a large swing means `kv_block` is under-damped. Adjust the derivation in the table above, update both the code and the table, and say which number moved and why in the commit body.

- [ ] **Step 5: Check the whole game still runs**

```bash
export PATH="$HOME/.cargo/bin:$PATH"
cargo run --release -p lbg-env --bin global_probe -- 0
```

Expected: a completed episode with a printed outcome, no panic. The Bandit is passive in `global_probe`, so the outcome will be a timeout; what is being checked is that a sentinel-inner Guard survives 33 322 steps without producing a non-finite command or busting the altitude band.

- [ ] **Step 6: Run the workspace**

```bash
export PATH="$HOME/.cargo/bin:$PATH"
cargo test --workspace --release 2>&1 | grep -E "^test result|^error"
```

Expected: all `ok`.

- [ ] **Step 7: Commit**

```bash
git add crates/lbg-policies/src/global.rs crates/lbg-policies/tests/anticipate.rs
git commit -m "feat(lbg-policies): sentinel as the engage-mode inner policy"
```

---

## Task 7: Amend the spec and the commander plan

The Guard now behaves differently from the Guard the commander design was written against. Two documents describe that Guard and must be corrected before the commander stack is built on top of them, or the implementer will build to a dead specification.

**Files:**
- Modify: `docs/superpowers/specs/2026-08-30-anticipating-guard-and-commander-run-design.md` (Section 8's test table)
- Modify: `docs/superpowers/specs/2026-08-29-orbital-commander-agent-design.md` (Section 7 and Section 8)
- Modify: `docs/superpowers/plans/2026-08-29-orbital-commander-agent.md` (Task 7 and Task 8)

- [ ] **Step 1: Correct this spec's test table**

In `docs/superpowers/specs/2026-08-30-anticipating-guard-and-commander-run-design.md`, Section 8, replace the row

```
| `eta_is_infinite_on_ladys_ring` | `lbg-policies` | A Bandit co-orbital with Lady at a nonzero gap returns a non-finite ETA |
```

with

```
| `eta_on_ladys_ring_requires_a_transfer` | `lbg-policies` | A Bandit co-orbital with Lady at a nonzero gap returns a *finite* ETA whose drift ring is off Lady's, and both transfer legs cost time |
| `eta_is_unreachable_without_thrust` | `lbg-policies` | Zero assumed thrust is the only genuinely unreachable case |
```

and replace

```
| `eta_shrinks_as_bandit_closes` | `lbg-agent` | ETA is monotone non-increasing, to within one sample interval, along a replayed phasing campaign |
```

with

```
| `eta_is_self_consistent_along_its_own_plan` | `lbg-policies` | Flying the exact thrust profile the estimate prescribes counts the estimate down at roughly one second per second (measured: 1.18 s per second on the antipodal geometry) |
| `eta_is_short_for_a_bandit_one_transfer_from_home` | `lbg-policies` | The mid-campaign fixture the Guard tests use reads 1.76 orbits, inside `anticipate_on` |
```

Add a sentence under the table:

> The original `eta_is_infinite_on_ladys_ring` was wrong. A Bandit on Lady's own
> ring at a nonzero gap can close it — by transferring to another ring and
> back — so its ETA is finite, just expensive. Zero thrust is the only case that
> is genuinely unreachable.
>
> The original `eta_shrinks_as_bandit_closes` was also wrong, for a more
> interesting reason. The estimate is **not monotone**: a drift ring turns the
> phase gap one way only, so a campaign that just misses closing it has to go
> the whole way round, a jump of `TAU/|dn|`. Taking the minimum over 24 rings
> smooths most of that away — 12 rings and 96 rings agree to under 3% — but a
> Bandit manoeuvring near a wrap boundary can make the estimate rise while it
> closes. Measured: from a 1 400 km ring at a 1.1 rad gap, 1 500 s of flying the
> estimate's own plan moves it from 9 801 s to 10 683 s. That is a real property
> of phasing, and it is exactly what the `eta_masked_approach` tactic trades on.

- [ ] **Step 2: Correct the commander design's Section 7**

In `docs/superpowers/specs/2026-08-29-orbital-commander-agent-design.md`, replace the paragraph beginning "`OrbitalGuard::predict` drifts both craft **ballistically**" and the sentence "This is a real property of the code…" with:

```markdown
`OrbitalGuard` was, until 2026-08-30, a three-mode machine that held station
until the Bandit was inside `screen_on` = 300 km, and whose only lookahead
drifted both craft **ballistically** for half of Lady's period. That is no
longer true. See
`2026-08-30-anticipating-guard-and-commander-run-design.md`: the Guard now has a
fourth mode, `Anticipate`, triggered by an estimate of the Bandit's fastest
possible arrival rather than by range, and its threat prediction propagates the
Bandit under that assumed campaign rather than under gravity alone.

What remains exploitable is narrower and more interesting. The estimate searches
24 sampled drift rings and takes the minimum, assumes the Bandit thrusts at the
Guard's own `u_clip`, and ignores plane error. So it is a *lower bound* on
arrival flown under a *specific* assumed profile. A Bandit that flies something
other than the minimum-time campaign is not where the Guard expects, and a
Bandit parked where the minimum-time solution is genuinely slow reads as
patient. The prediction still refreshes only every 60 s and is still acted on
through a `kp = 1e-4` PD law — but in `Anticipate` that law has hours rather
than minutes, which is exactly what it needed.

`assess_guard` reports `mode`, `predicted_miss_m`, `predicted_t_go_s`, the screen
bearing, `eta_s` and `eta_drift_alt_km`, so the agent can see both what the Guard
expects and how much time it thinks it has.
```

- [ ] **Step 3: Rewrite the commander design's tactic playbook**

In the same file, replace the `below_threshold_phasing` and `ballistic_miss_approach` entries in Section 8 with:

```markdown
**`eta_masked_approach`** — Hold a drift orbit whose *minimum-time* estimate
reads long while the campaign actually being flown is short. The Guard samples
24 rings and reports the best; a Bandit parked near Lady's own ring, where the
drift rate goes to zero, or above the minimum-time ring, keeps `eta_s` above
`anticipate_on` and the Guard on station. Commit late, from a ring that reads
patient.

**`late_commit_dive`** — Fly the campaign openly, accept that the Guard
anticipates, and win on settling time instead: cross `screen_on` and `engage_on`
in the shortest wall-clock possible, so the Guard's `kp = 1e-4` law is still
converging on its lead point when the terminal run begins. Trades endgame
difficulty for Guard reaction time. Subsumes the former
`late_high_energy_dive`.
```

and delete the `late_high_energy_dive` entry, which `late_commit_dive` replaces.

- [ ] **Step 4: Amend the commander plan's Task 7**

In `docs/superpowers/plans/2026-08-29-orbital-commander-agent.md`, insert at the top of `## Task 7: Guard model`, immediately under the heading:

```markdown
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
```

- [ ] **Step 5: Amend the commander plan's Task 8**

Insert at the top of `## Task 8: Decoy directive and the tactic playbook`:

```markdown
> **Amended 2026-08-30** by
> `docs/superpowers/specs/2026-08-30-anticipating-guard-and-commander-run-design.md`.
> The playbook is five tactics, not the five originally listed.
> `below_threshold_phasing` and `ballistic_miss_approach` are dead against the
> anticipating Guard and must not be implemented. `late_high_energy_dive` is
> renamed `late_commit_dive` and rationalised against Guard settling time.
> The five to implement are:
>
> | Name | Idea |
> |---|---|
> | `eta_masked_approach` | Hold a ring whose minimum-time estimate reads long — near Lady's own ring, or above the minimum-time ring — so `eta_s` stays above `anticipate_on`. Commit late. |
> | `late_commit_dive` | Cross `screen_on` and `engage_on` in the shortest wall-clock possible so the Guard's PD law is still settling when the terminal run starts. |
> | `decoy_then_reverse` | Bias the prediction toward one side of Lady, hold past the 60 s refresh plus PD settling, then reverse. |
> | `plane_split_approach` | Arrive out of Lady's plane, splitting the Guard's single lead point from the inner policy's Bandit–Lady anchor. |
> | `patient_high_ring` | Sit high, let Lady come round, and pay the return transfer late. The slow branch, for when the clock allows it and the fast branches are all read. |
>
> Each still carries `name`, `rationale`, `directives`, `until` lists,
> `suitability_score`, estimated burn-seconds, and threshold-crossing times.
```

- [ ] **Step 6: Verify no other document still describes the old Guard**

```bash
grep -rn "below_threshold_phasing\|ballistic_miss_approach\|late_high_energy_dive\|three-mode" docs/ CLAUDE.md
```

Expected: hits only inside the two amended blocks and inside `2026-08-30-…-design.md`'s Section 7, which discusses them as dead. Any other hit is a document still describing the old Guard — fix it.

Also update `CLAUDE.md`'s global-game section, which says the Guard "is a three-mode machine (Station / Screen / Engage)". Replace that sentence with:

```markdown
- **Guard**: `OrbitalGuard` is a four-mode machine (Station / Anticipate /
  Screen / Engage). Station, Screen and Engage switch on the Bandit-to-Lady
  range with hysteresis; Anticipate switches on `rendezvous_eta`, an estimate
  of the Bandit's fastest possible phasing campaign, so the Guard repositions
  hours before the range thresholds would fire. Its threat prediction
  propagates the Bandit under that assumed campaign rather than ballistically.
  In Engage it delegates through `LvlhAdapter` to `sentinel` (global-scale
  gains in `inner_params`), which is the only regime where the Hill-frame
  policies are valid. Setting `anticipate_on: 0.0` and `powered_predict: false`
  restores the original three-mode ballistic Guard exactly, and
  `crates/lbg-policies/tests/guard_regression.rs` pins that.
```

- [ ] **Step 7: Commit**

```bash
git add docs/ CLAUDE.md
git commit -m "docs: amend the commander spec and plan for the anticipating guard"
```

---

## After this plan

The Guard is done. The commander stack is next, and it already has a written
plan: execute **Tasks 6 through 10** of
`docs/superpowers/plans/2026-08-29-orbital-commander-agent.md`, in order, with
the Task 7 and Task 8 amendments made above. That covers terminal guidance and
handoff, the guard model, the decoy directive and tactic playbook, the
`lbg-tool` CLI, and the agent definition with its seven skills.

Then the run itself:

```bash
export PATH="$HOME/.cargo/bin:$PATH"
cargo build --release -p lbg-agent
```

Dispatch the `orbital-commander` subagent (model: sonnet) on a seed, let it fly
the campaign through `lbg-tool`, and finish with `lbg-tool report`. The passive
baseline is a 12 304 km timeout, so anything that ends inside `engage_on` = 50 km
is an unambiguous signal that the layer works; capture is the goal.

If the run ends in `intercept` or a timeout, `anticipate_on` is the dial.
Walking it from 3.0 toward 0.0 moves the Guard continuously back toward its
pre-2026-08-30 behaviour, and `0.0` with `powered_predict: false` recovers it
exactly. Report the run with whatever it does, and report the dial setting with
it.
