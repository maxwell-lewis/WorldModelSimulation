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
