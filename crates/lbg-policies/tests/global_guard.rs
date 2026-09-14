//! Tests for the planet-scale guard layer.

use lbg_dynamics::Vec6 as DVec6;
use lbg_orbital::consts::R_E;
use lbg_orbital::elements::{coe_to_rv, Coe};
use lbg_orbital::lvlh::LvlhFrame;
use lbg_orbital::{Vec3, Vec6};
use lbg_policies::global::{
    make_global_guard, GlobalGuardPolicy, GuardMode, LvlhAdapter, OrbitalGuard, OrbitalGuardParams,
};
use lbg_policies::make_guard;
use serde_json::json;

const ALT: f64 = 400_000.0;
const INC: f64 = 51.6;

fn lady() -> Vec6 {
    coe_to_rv(&Coe::circular(R_E + ALT, INC.to_radians(), 0.4, 1.0))
}

/// Place a craft at an LVLH offset from Lady, at rest relative to her.
fn near_lady(rho: [f64; 3], rho_dot: [f64; 3]) -> Vec6 {
    let f = LvlhFrame::from_state(&lady());
    f.to_eci(&Vec6::new(rho[0], rho[1], rho[2], rho_dot[0], rho_dot[1], rho_dot[2]))
}

/// Lady's antipode: same orbit, 180 degrees of true anomaly away.
fn antipodal_bandit() -> Vec6 {
    let c = Coe::circular(R_E + ALT, INC.to_radians(), 0.4, 1.0);
    coe_to_rv(&c.with_nu_offset(std::f64::consts::PI))
}

#[test]
fn lvlh_adapter_reproduces_the_hill_frame_policy() {
    // Inside the box, the adapter must be exactly the wrapped policy with its
    // output rotated into ECI — nothing more.
    let x_l = lady();
    let x_b = near_lady([600.0, -300.0, 120.0], [0.2, -0.1, 0.05]);
    let x_g = near_lady([100.0, 50.0, -20.0], [0.0, 0.01, 0.0]);

    let adapter = LvlhAdapter::new(make_guard("pd", &json!({})).unwrap());
    let got = adapter.accel_eci(&x_b, &x_l, &x_g, 0.0);

    let f = LvlhFrame::from_state(&x_l);
    let raw = make_guard("pd", &json!({})).unwrap();
    let expect_lvlh = raw.compute_acceleration(
        &to_d(&f.to_lvlh(&x_b)),
        &to_d(&f.to_lvlh(&x_l)),
        &to_d(&f.to_lvlh(&x_g)),
        0.0,
    );
    let expect = f.accel_to_eci(&Vec3::new(expect_lvlh[0], expect_lvlh[1], expect_lvlh[2]));
    assert!((got - expect).norm() < 1e-15);
}

fn to_d(v: &Vec6) -> DVec6 {
    DVec6::new(v[0], v[1], v[2], v[3], v[4], v[5])
}

#[test]
fn adapter_output_magnitude_is_preserved_by_the_rotation() {
    let x_l = lady();
    let x_b = near_lady([600.0, -300.0, 120.0], [0.2, -0.1, 0.05]);
    let x_g = near_lady([100.0, 50.0, -20.0], [0.0, 0.01, 0.0]);
    let f = LvlhFrame::from_state(&x_l);

    let raw = make_guard("lqdg_defender", &json!({})).unwrap();
    let u_lvlh = raw.compute_acceleration(
        &to_d(&f.to_lvlh(&x_b)),
        &to_d(&f.to_lvlh(&x_l)),
        &to_d(&f.to_lvlh(&x_g)),
        0.0,
    );
    let adapter = LvlhAdapter::new(make_guard("lqdg_defender", &json!({})).unwrap());
    let u_eci = adapter.accel_eci(&x_b, &x_l, &x_g, 0.0);
    assert!((u_eci.norm() - u_lvlh.norm()).abs() < 1e-15);
}

#[test]
fn orbital_guard_starts_in_station_against_an_antipodal_bandit() {
    let g = OrbitalGuard::new(OrbitalGuardParams::default()).unwrap();
    let x_l = lady();
    let x_b = antipodal_bandit();
    let x_g = near_lady([0.0, -2000.0, 0.0], [0.0, 0.0, 0.0]);

    let range = (lbg_orbital::pos(&x_b) - lbg_orbital::pos(&x_l)).norm();
    assert!(range > 1.2e7, "antipodal separation should be ~13000 km, got {range}");

    let _ = g.accel(&x_b, &x_l, &x_g, 0.0);
    assert_eq!(g.mode(), GuardMode::Station);
}

#[test]
fn orbital_guard_walks_station_to_screen_to_engage() {
    // This covers the *range* machine, so anticipation is disabled: the mode
    // must follow the Bandit-to-Lady range and nothing else.
    //
    // It passes either way today -- the 1 000 km sample is an LVLH radial
    // offset, which is an a = 15 910 km orbit with a near-zero phase gap, and
    // the arrival-time estimate reads 5.91 of Lady's periods for it, safely
    // above the 3.0 trigger. But that margin is incidental to what this test
    // is about, and a future change to the fixture geometry could silently
    // turn it into an anticipation test. The ETA path has its own coverage in
    // `tests/anticipate.rs`.
    let mut params = OrbitalGuardParams::default();
    params.anticipate_on = 0.0;
    let g = OrbitalGuard::new(params).unwrap();
    let x_l = lady();
    let x_g = near_lady([0.0, -2000.0, 0.0], [0.0, 0.0, 0.0]);
    let mut t = 0.0;

    let mode_at = |range: f64, t: &mut f64| {
        let x_b = near_lady([range, 0.0, 0.0], [0.0, 0.0, 0.0]);
        let _ = g.accel(&x_b, &x_l, &x_g, *t);
        *t += 1.0;
        g.mode()
    };

    assert_eq!(mode_at(1_000_000.0, &mut t), GuardMode::Station);
    assert_eq!(mode_at(200_000.0, &mut t), GuardMode::Screen);
    assert_eq!(mode_at(40_000.0, &mut t), GuardMode::Engage);
}

#[test]
fn mode_boundaries_do_not_chatter() {
    // Dither the range across the engage boundary. Hysteresis means once we are
    // in Engage at 45 km we stay there at 60 km (below engage_off = 80 km).
    let g = OrbitalGuard::new(OrbitalGuardParams::default()).unwrap();
    let x_l = lady();
    let x_g = near_lady([0.0, -2000.0, 0.0], [0.0, 0.0, 0.0]);

    let step = |range: f64, t: f64| {
        let x_b = near_lady([range, 0.0, 0.0], [0.0, 0.0, 0.0]);
        let _ = g.accel(&x_b, &x_l, &x_g, t);
        g.mode()
    };

    assert_eq!(step(45_000.0, 0.0), GuardMode::Engage);
    for k in 1..10 {
        let r = if k % 2 == 0 { 45_000.0 } else { 60_000.0 };
        assert_eq!(step(r, k as f64), GuardMode::Engage, "chattered at k={k}");
    }
    // Only past engage_off does it drop back.
    assert_eq!(step(90_000.0, 20.0), GuardMode::Screen);
}

#[test]
fn screen_mode_interposes_between_lady_and_the_threat() {
    let g = OrbitalGuard::new(OrbitalGuardParams::default()).unwrap();
    let x_l = lady();
    let f = LvlhFrame::from_state(&x_l);

    // Threat 200 km out along +radial. Guard sitting right on Lady.
    let x_b = near_lady([200_000.0, 0.0, 0.0], [0.0, 0.0, 0.0]);
    let x_g = near_lady([0.0, 0.0, 0.0], [0.0, 0.0, 0.0]);
    let u = g.accel(&x_b, &x_l, &x_g, 0.0);
    assert_eq!(g.mode(), GuardMode::Screen);

    // The command should push the Guard toward the threat side, not away.
    let u_lvlh = f.accel_to_lvlh(&u);
    assert!(u_lvlh[0] > 0.0, "screen should drive toward the threat, got {u_lvlh:?}");
}

#[test]
fn station_mode_drives_toward_the_configured_offset() {
    let g = OrbitalGuard::new(OrbitalGuardParams::default()).unwrap();
    let x_l = lady();
    let f = LvlhFrame::from_state(&x_l);
    let x_b = antipodal_bandit();

    // Guard 5 km ahead of Lady; station is 2 km behind. Command must be -y.
    let x_g = near_lady([0.0, 5_000.0, 0.0], [0.0, 0.0, 0.0]);
    let u = g.accel(&x_b, &x_l, &x_g, 0.0);
    assert_eq!(g.mode(), GuardMode::Station);
    let u_lvlh = f.accel_to_lvlh(&u);
    assert!(u_lvlh[1] < 0.0, "should pull back toward the trailing station, got {u_lvlh:?}");
}

#[test]
fn station_and_screen_commands_respect_the_clip() {
    let g = OrbitalGuard::new(OrbitalGuardParams::default()).unwrap();
    let x_l = lady();
    let f = LvlhFrame::from_state(&x_l);
    let x_b = antipodal_bandit();
    // Absurdly far off station, so the raw PD term saturates.
    let x_g = near_lady([500_000.0, 0.0, 0.0], [0.0, 0.0, 0.0]);
    let u = f.accel_to_lvlh(&g.accel(&x_b, &x_l, &x_g, 0.0));
    for k in 0..3 {
        assert!(u[k].abs() <= 0.05 + 1e-12, "axis {k} exceeded clip: {}", u[k]);
    }
}

#[test]
fn reset_returns_the_mode_machine_to_station() {
    let g = OrbitalGuard::new(OrbitalGuardParams::default()).unwrap();
    let x_l = lady();
    let x_g = near_lady([0.0, -2000.0, 0.0], [0.0, 0.0, 0.0]);
    let x_b = near_lady([40_000.0, 0.0, 0.0], [0.0, 0.0, 0.0]);
    let _ = g.accel(&x_b, &x_l, &x_g, 0.0);
    assert_eq!(g.mode(), GuardMode::Engage);
    g.reset_state();
    assert_eq!(g.mode(), GuardMode::Station);
    // The trait-level hook must do the same thing, since that is what the
    // environment calls through a boxed policy.
    let _ = g.accel(&x_b, &x_l, &x_g, 1.0);
    GlobalGuardPolicy::reset(&g);
    assert_eq!(g.mode(), GuardMode::Station);
}

#[test]
fn registry_builds_both_families() {
    assert!(make_global_guard("orbital", &json!({})).is_ok());
    assert!(make_global_guard("orbital", &json!({"inner": "sentinel"})).is_ok());
    assert!(make_global_guard("lvlh:pd", &json!({})).is_ok());
    assert!(make_global_guard("nope", &json!({})).is_err());
    // Inconsistent hysteresis must be rejected at construction.
    assert!(make_global_guard("orbital", &json!({"engage_on": 100.0, "engage_off": 50.0})).is_err());
}

#[test]
fn describe_reports_the_mode() {
    let g = OrbitalGuard::new(OrbitalGuardParams::default()).unwrap();
    let x_l = lady();
    let x_g = near_lady([0.0, -2000.0, 0.0], [0.0, 0.0, 0.0]);
    let _ = g.accel(&antipodal_bandit(), &x_l, &x_g, 0.0);
    let d = g.describe();
    assert_eq!(d["policy"], "orbital");
    assert_eq!(d["mode"], "station");
    assert!(d["predicted_miss_m"].is_number());
}
