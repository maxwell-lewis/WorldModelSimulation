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
