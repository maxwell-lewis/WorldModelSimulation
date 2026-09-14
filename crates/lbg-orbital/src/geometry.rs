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
///
/// **Degenerate reference states return NaN, not zero.** If `r_l x v_l` is
/// zero — Lady at the origin, stationary, or on a purely radial state —
/// `normalize()` yields a NaN vector, and the `r_b_perp.norm() < 1.0` guard
/// below does *not* catch it, because every comparison with NaN is false.
/// Execution falls through to `atan2(NaN, NaN)`. No current path reaches this:
/// `GlobalEnv::reset` always builds Lady with `Coe::circular`, which makes
/// `r_l` perpendicular to `v_l` by construction, and Lady never thrusts. A
/// caller that hand-builds or extrapolates a reference state must check it
/// first, or handle a NaN result.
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

/// Wrap an angle into `(-pi, pi]`, radians.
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

/// In-plane transverse unit vector: the part of the velocity perpendicular to
/// the radius. `None` for a degenerate (radial) state.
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
