//! Validation for the global orbital dynamics.
//!
//! The load-bearing test here is `lvlh_matches_hcw`: it is what proves the LVLH
//! frame convention and the sign of the transport term agree with the HCW model
//! the existing guard policies were built and fixture-tested against.

use lbg_orbital::consts::{circular_speed, mean_motion, MU, R_E};
use lbg_orbital::elements::{coe_to_rv, rv_to_coe, Coe};
use lbg_orbital::gravity::{raan_drift_rate, GravityModel};
use lbg_orbital::lvlh::LvlhFrame;
use lbg_orbital::propagate::{propagate, propagate_trail, rk4_step, specific_energy};
use lbg_orbital::safety::AltitudeLimits;
use lbg_orbital::{pos, Vec3, Vec6};
use std::f64::consts::{PI, TAU};

const ALT_400: f64 = 400_000.0;

/// A circular orbit state at 400 km, inclination 51.6 deg, at the ascending node.
fn iss_like() -> Vec6 {
    let r = R_E + ALT_400;
    coe_to_rv(&Coe::circular(r, 51.6_f64.to_radians(), 0.3, 0.0))
}

#[test]
fn circular_orbit_closes_on_itself() {
    let x0 = iss_like();
    let a = R_E + ALT_400;
    let period = TAU / mean_motion(a);
    let dt = 0.5;
    let steps = (period / dt).round() as usize;
    // Use exactly the residual so the final partial step lands on the period.
    let g = GravityModel::TWO_BODY;
    let mut x = propagate(&x0, &Vec3::zeros(), dt, steps, &g);
    let residual = period - dt * steps as f64;
    if residual.abs() > 1e-12 {
        x = rk4_step(&x, &Vec3::zeros(), residual, &g);
    }
    let err = (pos(&x) - pos(&x0)).norm();
    assert!(err < 1.0, "closure error {err} m over one period");
}

#[test]
fn two_body_conserves_energy() {
    let x0 = iss_like();
    let g = GravityModel::TWO_BODY;
    let e0 = specific_energy(&x0);
    let a = R_E + ALT_400;
    let steps = (3.0 * TAU / mean_motion(a) / 1.0).round() as usize;
    let x = propagate(&x0, &Vec3::zeros(), 1.0, steps, &g);
    let rel = ((specific_energy(&x) - e0) / e0).abs();
    assert!(rel < 1e-9, "energy drift {rel} over 3 orbits");
}

#[test]
fn two_body_conserves_angular_momentum() {
    let x0 = iss_like();
    let g = GravityModel::TWO_BODY;
    let h0 = pos(&x0).cross(&lbg_orbital::vel(&x0));
    let x = propagate(&x0, &Vec3::zeros(), 1.0, 6000, &g);
    let h = pos(&x).cross(&lbg_orbital::vel(&x));
    let rel = (h - h0).norm() / h0.norm();
    assert!(rel < 1e-11, "angular momentum drift {rel}");
}

#[test]
fn coe_roundtrip_general() {
    let c = Coe {
        a: R_E + 700_000.0,
        e: 0.012,
        i: 0.9,
        raan: 2.1,
        argp: 1.3,
        nu: 4.4,
    };
    let back = rv_to_coe(&coe_to_rv(&c));
    assert!((back.a - c.a).abs() / c.a < 1e-12, "a: {} vs {}", back.a, c.a);
    assert!((back.e - c.e).abs() < 1e-12);
    assert!((back.i - c.i).abs() < 1e-12);
    assert!((back.raan - c.raan).abs() < 1e-11);
    assert!((back.argp - c.argp).abs() < 1e-10);
    assert!((back.nu - c.nu).abs() < 1e-10);
}

#[test]
fn coe_roundtrip_circular_inclined() {
    // The case the whole game runs in: e == 0 exactly. argp is undefined and
    // must fold into nu as the argument of latitude rather than producing NaN.
    let c = Coe::circular(R_E + ALT_400, 51.6_f64.to_radians(), 1.7, 2.9);
    let x = coe_to_rv(&c);
    let back = rv_to_coe(&x);
    assert!(back.a.is_finite() && back.e.is_finite() && back.nu.is_finite());
    assert!(back.e < 1e-10, "e = {}", back.e);
    assert!((back.i - c.i).abs() < 1e-12);
    assert!((back.raan - c.raan).abs() < 1e-11);
    // Round-tripping through the degenerate convention must still reproduce the
    // state vector, which is what actually matters.
    let x2 = coe_to_rv(&back);
    assert!((x2 - x).norm() < 1e-6, "state roundtrip err {}", (x2 - x).norm());
}

#[test]
fn coe_roundtrip_circular_equatorial() {
    let c = Coe::circular(R_E + ALT_400, 0.0, 0.0, 1.1);
    let x = coe_to_rv(&c);
    let back = rv_to_coe(&x);
    assert!(back.nu.is_finite());
    let x2 = coe_to_rv(&back);
    assert!((x2 - x).norm() < 1e-6);
}

#[test]
fn j2_produces_expected_raan_regression() {
    // An ISS-like orbit regresses about -5 deg/day. Compare the propagated
    // RAAN change over one day against the analytic secular rate.
    let inc = 51.6_f64.to_radians();
    let a = R_E + ALT_400;
    let x0 = coe_to_rv(&Coe::circular(a, inc, 0.0, 0.0));
    let g = GravityModel::J2;
    let day = 86400.0;
    let dt = 2.0;
    let x = propagate(&x0, &Vec3::zeros(), dt, (day / dt) as usize, &g);

    let raan0 = rv_to_coe(&x0).raan;
    let raan1 = rv_to_coe(&x).raan;
    let mut d = raan1 - raan0;
    while d > PI {
        d -= TAU;
    }
    while d < -PI {
        d += TAU;
    }

    let expected = raan_drift_rate(a, 0.0, inc) * day;
    assert!(expected.to_degrees() < -4.5 && expected.to_degrees() > -5.5, "analytic rate sanity: {} deg/day", expected.to_degrees());
    let rel = ((d - expected) / expected).abs();
    assert!(rel < 0.01, "RAAN drift {} deg vs analytic {} deg", d.to_degrees(), expected.to_degrees());
}

#[test]
fn lvlh_roundtrip_is_exact() {
    let x_ref = iss_like();
    let f = LvlhFrame::from_state(&x_ref);
    let other = Vec6::new(
        x_ref[0] + 120.0,
        x_ref[1] - 340.0,
        x_ref[2] + 55.0,
        x_ref[3] + 0.4,
        x_ref[4] + 0.1,
        x_ref[5] - 0.2,
    );
    let rel = f.to_lvlh(&other);
    let back = f.to_eci(&rel);
    assert!((back - other).norm() < 1e-9, "roundtrip err {}", (back - other).norm());
}

#[test]
fn lvlh_basis_is_radial_alongtrack_crosstrack() {
    let x_ref = iss_like();
    let f = LvlhFrame::from_state(&x_ref);
    let e_x = f.rot.column(0);
    let e_y = f.rot.column(1);
    let e_z = f.rot.column(2);

    let r = pos(&x_ref).normalize();
    let v = lbg_orbital::vel(&x_ref).normalize();
    assert!((e_x - r).norm() < 1e-12, "e_x must be radial");
    // Circular orbit: along-track is the velocity direction.
    assert!((e_y - v).norm() < 1e-12, "e_y must be along-track");
    let h = pos(&x_ref).cross(&lbg_orbital::vel(&x_ref)).normalize();
    assert!((e_z - h).norm() < 1e-12, "e_z must be the orbit normal");
}

#[test]
fn co_orbital_craft_has_zero_relative_velocity() {
    // A craft displaced purely cross-track on the same orbit, at the same
    // angular rate, must read as (nearly) stationary in LVLH.
    let x_ref = iss_like();
    let f = LvlhFrame::from_state(&x_ref);
    let rel_in = Vec6::new(0.0, 0.0, 500.0, 0.0, 0.0, 0.0);
    let x_other = f.to_eci(&rel_in);
    let rel_out = f.to_lvlh(&x_other);
    assert!((rel_out - rel_in).norm() < 1e-9);
}

#[test]
fn lvlh_matches_hcw_for_small_separations() {
    // The proof that the global frame and the local HCW model agree.
    //
    // Two craft ~500 m apart on a 400 km circular orbit, propagated in full ECI
    // two-body for 500 s. Converting the relative state into LVLH at each step
    // must track what `hcw_discretized` predicts from the same initial relative
    // state, to well under a percent of the separation.
    let a = R_E + ALT_400;
    let x_ref = coe_to_rv(&Coe::circular(a, 51.6_f64.to_radians(), 0.4, 1.2));
    let f0 = LvlhFrame::from_state(&x_ref);

    let rel0 = Vec6::new(200.0, -400.0, 150.0, 0.05, 0.1, -0.03);
    let x_tgt = f0.to_eci(&rel0);

    let dt = 0.2;
    let n = mean_motion(a);
    let (a_d, b_d) = lbg_dynamics::hcw_discretized(n, dt);
    let zero = lbg_dynamics::Vec3::zeros();

    let g = GravityModel::TWO_BODY;
    let mut eci_ref = x_ref;
    let mut eci_tgt = x_tgt;
    let mut hcw = lbg_dynamics::Vec6::new(rel0[0], rel0[1], rel0[2], rel0[3], rel0[4], rel0[5]);

    let steps = (500.0 / dt) as usize;
    let mut worst = 0.0_f64;
    for _ in 0..steps {
        eci_ref = rk4_step(&eci_ref, &Vec3::zeros(), dt, &g);
        eci_tgt = rk4_step(&eci_tgt, &Vec3::zeros(), dt, &g);
        hcw = lbg_dynamics::step(&hcw, &zero, &a_d, &b_d);

        let f = LvlhFrame::from_state(&eci_ref);
        let rel = f.to_lvlh(&eci_tgt);
        let d = ((rel[0] - hcw[0]).powi(2) + (rel[1] - hcw[1]).powi(2) + (rel[2] - hcw[2]).powi(2)).sqrt();
        worst = worst.max(d);
    }
    let sep = 500.0;
    assert!(
        worst < 0.01 * sep,
        "LVLH vs HCW position divergence {worst} m over 500 s (separation ~{sep} m)"
    );
}

#[test]
fn altitude_filter_is_identity_outside_the_bands() {
    let lim = AltitudeLimits::default();
    let x = iss_like();
    let u = Vec3::new(0.01, -0.02, 0.03);
    assert_eq!(lim.filter(&x, &u), u);
}

#[test]
fn altitude_filter_is_idempotent_and_pushes_out() {
    let lim = AltitudeLimits::default();
    // 210 km: inside the 200-250 km margin band.
    let x = coe_to_rv(&Coe::circular(R_E + 210_000.0, 0.5, 0.0, 0.0));
    let r_hat = pos(&x).normalize();
    // A command digging straight down.
    let u = -0.04 * r_hat;

    let f1 = lim.filter(&x, &u);
    assert!(f1.dot(&r_hat) > 0.0, "filtered command must point outward");
    let f2 = lim.filter(&x, &f1);
    assert!((f2 - f1).norm() < 1e-15, "filter must be idempotent");
}

#[test]
fn altitude_filter_leaves_the_out_of_plane_component_alone() {
    // The filter clamps the radial and in-plane transverse axes. The orbit
    // normal is none of its business.
    let lim = AltitudeLimits::default();
    let x = coe_to_rv(&Coe::circular(R_E + 210_000.0, 0.5, 0.0, 0.0));
    let h_hat = pos(&x).cross(&lbg_orbital::vel(&x)).normalize();
    let u = Vec3::new(0.03, 0.01, -0.02);
    let f = lim.filter(&x, &u);
    assert!((f.dot(&h_hat) - u.dot(&h_hat)).abs() < 1e-15);
}

#[test]
fn perigee_filter_blocks_a_deorbit_burn() {
    // A retrograde burn is purely transverse. A radius-only guardrail would let
    // it walk the perigee down untouched; the perigee clamp is what stops it.
    let lim = AltitudeLimits::default();
    let x = coe_to_rv(&Coe::circular(R_E + 220_000.0, 0.5, 0.0, 0.0));
    let v_hat = lbg_orbital::vel(&x).normalize();
    let retro = -0.05 * v_hat;

    let f = lim.filter(&x, &retro);
    assert!(
        f.dot(&v_hat) > 0.0,
        "inside the perigee band a retrograde command must be turned prograde, got {}",
        f.dot(&v_hat)
    );
    // And it stays idempotent with both clamps active.
    let f2 = lim.filter(&x, &f);
    assert!((f2 - f).norm() < 1e-15, "filter must be idempotent with both clamps engaged");
}

#[test]
fn perigee_filter_ignores_a_healthy_orbit() {
    // 400 km circular is nowhere near the 200-250 km band; a retrograde burn
    // there is a legitimate manoeuvre and must pass through untouched.
    let lim = AltitudeLimits::default();
    let x = iss_like();
    let retro = -0.05 * lbg_orbital::vel(&x).normalize();
    assert_eq!(lim.filter(&x, &retro), retro);
}

#[test]
fn perigee_depth_tracks_an_eccentric_orbit() {
    // Apogee high, perigee inside the band: the craft is at a perfectly healthy
    // altitude right now but is on a doomed orbit, and the filter must know it.
    let lim = AltitudeLimits::default();
    let c = Coe { a: R_E + 500_000.0, e: 0.04, i: 0.9, raan: 0.0, argp: 0.0, nu: PI };
    let x = coe_to_rv(&c);
    assert!(lbg_orbital::altitude(&x) > 700_000.0, "should be near apogee");
    assert!(lim.perigee_depth(&x) > 0.0, "perigee is inside the band");
    assert_eq!(lim.low_depth(&x), 0.0, "instantaneous altitude is fine");
}

#[test]
fn perigee_altitude_matches_a_lowered_orbit() {
    let c = Coe {
        a: R_E + 400_000.0,
        e: 0.02,
        i: 0.9,
        raan: 0.0,
        argp: 0.0,
        nu: 0.0,
    };
    let x = coe_to_rv(&c);
    let expected = c.a * (1.0 - c.e) - R_E;
    let got = lbg_orbital::perigee_altitude(&x);
    assert!((got - expected).abs() < 1.0, "{got} vs {expected}");
}

#[test]
fn circular_speed_matches_state_vector() {
    let r = R_E + ALT_400;
    let x = coe_to_rv(&Coe::circular(r, 0.7, 0.0, 0.0));
    assert!((lbg_orbital::vel(&x).norm() - circular_speed(r)).abs() < 1e-6);
    assert!((MU / (r * r) - GravityModel::TWO_BODY.accel(&pos(&x)).norm()).abs() < 1e-9);
}

#[test]
fn drift_trail_has_expected_length() {
    let x = iss_like();
    let trail = propagate_trail(&x, 10.0, 100, &GravityModel::J2);
    assert_eq!(trail.len(), 101);
    assert_eq!(trail[0], x);
}
