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
