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
    // The control arm: this fixture is the pre-anticipation Guard, and this is
    // the switch that restores it.
    p.anticipate_on = 0.0;
    p.powered_predict = false;
    p
}

/// Scenario A: a fresh Guard, one call, at each of six separations. Fresh each
/// time, so the mode is a pure function of the range and the prediction is
/// computed from scratch.
fn scenario_a() -> Vec<Value> {
    // Chosen against the *current* default thresholds (engage_on = 50_000,
    // screen_on = 300_000, screen_off = 500_000; see `OrbitalGuardParams`):
    // each fresh Guard starts in `Station`, so the third sample must fall
    // strictly inside the screen band (engage_on..screen_on) to walk out of
    // `Station`. 4.0e5 m (400 km) sits just outside `screen_on` (300 km) and
    // stays `Station`; 2.5e5 m (250 km) does not.
    let ranges = [1.30e7_f64, 1.0e6, 2.5e5, 2.0e5, 6.0e4, 4.0e4];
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
            let d = g.describe();
            json!({
                "range_request": r,
                "mode": d["mode"],
                "u": [u[0], u[1], u[2]],
                "predicted_miss_m": d["predicted_miss_m"],
                "predicted_t_go_s": d["predicted_t_go_s"],
            })
        })
        .collect()
}

/// Scenario B: one Guard, 600 steps of closed loop, sampled every 20. The
/// Bandit starts 60 km out along-track from Lady with a -40 m/s closing rate
/// and flies a ballistic (uncontrolled) pass by Lady; the Guard integrates
/// its own commands throughout. This is what catches cache-timing and
/// hysteresis regressions that the stateless samples cannot.
///
/// This used to start the Bandit 400 km out at -5000 m/s. That is not a state
/// the real game can produce: `rv_to_coe` on that initial state gives
/// `a = 3.62e6 m`, `e = 0.877`, perigee altitude **-5932 km** — a conic that
/// passes through the Earth. `GlobalEnv`'s 200-2000 km altitude band would
/// reject or clamp long before a craft got there; this standalone test just
/// never applied that guardrail, so the fixture "flew" anyway. Real relative
/// velocities between craft in this game are single-digit to tens of m/s
/// against a ~7.7 km/s orbital speed, so -40 m/s is the physically ordinary
/// choice, and it is verified below rather than assumed.
///
/// The separation is what compensates for the now-gentle closing rate: 600
/// steps at dt = 2 s is only ~1200 s, far too short a window for -40 m/s to
/// cross a large gap. From the original 400 km, -40 m/s only ever reaches a
/// minimum range of ~330 km — comfortably outside `screen_on` (300 km), let
/// alone `engage_on` (50 km) — so the loop would sit in `Station` for all 600
/// steps and the scenario would exercise nothing. Starting 60 km out instead
/// begins the run already inside the `screen` band and lets the same gentle
/// -40 m/s closing rate carry the range down to a minimum of ~45 km around
/// k=265 (comfortably inside `engage_on`) before the Bandit recedes again, so
/// the Guard walks screen -> engage -> screen across the run, which is what
/// this scenario exists to capture.
fn scenario_b() -> Vec<Value> {
    let dt = 2.0;
    let gravity = GravityModel { j2: true };
    let g = OrbitalGuard::new(guard_params()).unwrap();

    let mut x_l = lady();
    let mut x_b = near_lady([0.0, 60_000.0, 0.0], [0.0, -40.0, 0.0]);
    let mut x_g = near_lady([0.0, -2000.0, 0.0], [0.0, 0.0, 0.0]);

    // Part of the fix, not a formality: verify the Bandit actually starts on
    // a sane orbit rather than assuming a small-looking LVLH offset implies
    // one (see the -5932 km counterexample above). `perigee_altitude` runs
    // `rv_to_coe` under the hood; the band matches `GlobalEnv`'s.
    let pa = lbg_orbital::perigee_altitude(&x_b);
    assert!(
        (200_000.0..=2_000_000.0).contains(&pa),
        "scenario B bandit perigee altitude {pa} m is outside the 200-2000 km band"
    );

    let zero = Vec3::zeros();

    let mut out = Vec::new();
    for k in 0..600 {
        let t = k as f64 * dt;
        let u = g.accel(&x_b, &x_l, &x_g, t);
        if k % 20 == 0 {
            let d = g.describe();
            out.push(json!({
                "k": k,
                "mode": d["mode"],
                "u": [u[0], u[1], u[2]],
                "x_g": [x_g[0], x_g[1], x_g[2], x_g[3], x_g[4], x_g[5]],
                "predicted_miss_m": d["predicted_miss_m"],
                "predicted_t_go_s": d["predicted_t_go_s"],
            }));
        }
        x_g = rk4_step(&x_g, &u, dt, &gravity);
        x_b = rk4_step(&x_b, &zero, dt, &gravity);
        x_l = rk4_step(&x_l, &zero, dt, &gravity);
    }
    out
}

/// Scenario C: one Guard, 600 steps of closed loop, sampled every 20, Bandit
/// left at the antipode throughout (~13 400 km away, far outside `screen_off`)
/// so the range never leaves the `Station` band and the mode machine never
/// moves off `Station`.
///
/// This is the scenario that pins the cache-timing behaviour identified in
/// the fix rationale: in `Station`, `accel` computes and caches a
/// `Prediction` on its own `predict_interval` (60 s) clock, but the returned
/// command tracks `station_offset` and never reads that prediction — so
/// scenario A (stateless, one call each) and scenario B (which spends most of
/// its time in `Screen`/`Engage`) do not, between them, pin what the
/// background prediction refresh does on the Station path over a long run. A
/// 1200 s run (600 steps at dt = 2 s) refreshes the cache about twenty times;
/// recording `predicted_miss_m` / `predicted_t_go_s` on every sampled row
/// captures those refresh boundaries.
fn scenario_c() -> Vec<Value> {
    let dt = 2.0;
    let gravity = GravityModel { j2: true };
    let g = OrbitalGuard::new(guard_params()).unwrap();

    let mut x_l = lady();
    let c = Coe::circular(R_E + ALT, INC_DEG.to_radians(), 0.4, 1.0);
    let mut x_b = coe_to_rv(&c.with_nu_offset(std::f64::consts::PI));
    let mut x_g = near_lady([0.0, -2_000.0, 0.0], [0.0, 0.0, 0.0]);

    // Same guardrail as scenario B: verify the Bandit's initial state sits on
    // a physically sane orbit rather than assuming it from the construction.
    let pa = lbg_orbital::perigee_altitude(&x_b);
    assert!(
        (200_000.0..=2_000_000.0).contains(&pa),
        "scenario C bandit perigee altitude {pa} m is outside the 200-2000 km band"
    );

    let zero = Vec3::zeros();

    let mut out = Vec::new();
    for k in 0..600 {
        let t = k as f64 * dt;
        let u = g.accel(&x_b, &x_l, &x_g, t);
        if k % 20 == 0 {
            let d = g.describe();
            assert_eq!(
                d["mode"],
                json!("station"),
                "scenario C row k={k} left the Station band (mode={:?})",
                d["mode"]
            );
            out.push(json!({
                "k": k,
                "mode": d["mode"],
                "u": [u[0], u[1], u[2]],
                "x_g": [x_g[0], x_g[1], x_g[2], x_g[3], x_g[4], x_g[5]],
                "predicted_miss_m": d["predicted_miss_m"],
                "predicted_t_go_s": d["predicted_t_go_s"],
            }));
        }
        x_g = rk4_step(&x_g, &u, dt, &gravity);
        x_b = rk4_step(&x_b, &zero, dt, &gravity);
        x_l = rk4_step(&x_l, &zero, dt, &gravity);
    }
    out
}

fn build() -> Value {
    json!({ "scenario_a": scenario_a(), "scenario_b": scenario_b(), "scenario_c": scenario_c() })
}

/// Key holding the exact bit pattern in a leaf produced by [`encode`]. This
/// field is authoritative: it is what [`assert_close`] actually compares.
const BITS_KEY: &str = "bits";
/// Key holding the informational decimal rendering in a leaf produced by
/// [`encode`]. Never compared — decimals are for a human reading a diff, not
/// for the assertion. Present so the fixture stays readable without decoding
/// hex by hand.
const DEC_KEY: &str = "dec";

/// Recursively rewrite every JSON number leaf into
/// `{"bits": "<16 lowercase hex chars of f64::to_bits()>", "dec": <the same
/// value, decimal>}`. Strings (`mode`), arrays, and object structure are left
/// alone.
///
/// This only runs on the way *into* the fixture file (see `dump`). Freshly
/// computed values (`build()`, compared in `ballistic_mode_matches_old_behaviour`)
/// stay as plain `serde_json` numbers, which are constructed directly from a
/// live `f64` and therefore never pass through a decimal parser at all.
fn encode(v: &Value) -> Value {
    match v {
        Value::Number(n) => {
            let f = n.as_f64().expect("fixture number must be representable as f64");
            json!({ BITS_KEY: format!("{:016x}", f.to_bits()), DEC_KEY: f })
        }
        Value::Array(a) => Value::Array(a.iter().map(encode).collect()),
        Value::Object(o) => Value::Object(o.iter().map(|(k, x)| (k.clone(), encode(x))).collect()),
        other => other.clone(),
    }
}

#[test]
#[ignore = "generator; run explicitly to create the fixture"]
fn dump() {
    let text = serde_json::to_string_pretty(&encode(&build())).unwrap();
    std::fs::write(FIXTURE, text).unwrap();
    eprintln!("wrote {FIXTURE}");
}

/// Compare a freshly built JSON tree (plain numbers, from `build()`) against
/// a fixture tree that has been through [`encode`] (numbers as
/// `{"bits", "dec"}`), requiring every leaf to match bit-for-bit.
///
/// Why bit-exact rather than a tolerance: the tree mixes ~1e6 m positions
/// with ~1e-16 m/s^2 accelerations, so no single absolute tolerance means
/// anything at both scales, and a relative one has the same problem at the
/// values that round to exactly zero. Worse, `serde_json` 1.0.151's float
/// parser is not always correctly rounded — round-tripping
/// `1715590.2569907855` through `to_string`/`from_str` comes back as
/// `1715590.2569907857`, a 1-ULP difference, even though the value never
/// left this process; that noise floor alone rules out ever using a flat
/// `1e-12` *absolute* tolerance; the value is below one ULP at these
/// magnitudes regardless of the parser bug. Comparing `u64::from_str_radix`
/// output instead removes the float parser from the trust path entirely:
/// hex-to-integer parsing has no rounding step to get wrong.
fn assert_close(got: &Value, want: &Value, path: &str) {
    // A `want` leaf produced by `encode`: decide the comparison here, before
    // the general array/object recursion below, since `got` at this point is
    // a plain `Value::Number`, not the wrapper shape.
    if let Value::Object(wo) = want {
        if wo.len() == 2 && wo.contains_key(BITS_KEY) && wo.contains_key(DEC_KEY) {
            let got_f = got
                .as_f64()
                .unwrap_or_else(|| panic!("{path}: expected a number, got {got}"));
            let want_bits_hex = wo[BITS_KEY]
                .as_str()
                .unwrap_or_else(|| panic!("{path}: fixture '{BITS_KEY}' must be a string"));
            let want_bits = u64::from_str_radix(want_bits_hex, 16)
                .unwrap_or_else(|e| panic!("{path}: fixture '{BITS_KEY}' {want_bits_hex:?} is not 16 hex chars: {e}"));
            let want_f = f64::from_bits(want_bits);
            let got_bits = got_f.to_bits();
            assert!(
                got_bits == want_bits,
                "{path}: {got_f} vs {want_f} (bits {got_bits:016x} vs {want_bits_hex})"
            );
            return;
        }
    }
    match (got, want) {
        (Value::Array(a), Value::Array(b)) => {
            assert_eq!(a.len(), b.len(), "{path}: length {} vs {}", a.len(), b.len());
            for (i, (x, y)) in a.iter().zip(b).enumerate() {
                assert_close(x, y, &format!("{path}[{i}]"));
            }
        }
        (Value::Object(a), Value::Object(b)) => {
            assert_eq!(a.len(), b.len(), "{path}: key count differs");
            for (k, x) in a {
                let y = b.get(k).unwrap_or_else(|| panic!("{path}: missing key {k}"));
                assert_close(x, y, &format!("{path}.{k}"));
            }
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
    assert_close(&build(), &want, "$");
}
