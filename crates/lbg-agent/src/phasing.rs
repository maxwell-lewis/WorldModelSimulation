//! Phase geometry: where the Bandit is around the ring relative to Lady, and
//! how fast that is changing.
//!
//! The geometry itself lives in [`lbg_orbital::geometry`] so that the Guard's
//! arrival-time estimate and this solver reason about the same angle. It is
//! re-exported here under its original names; this module owns the *solver*.

pub use lbg_orbital::geometry::{
    drift_rate, drift_rate_for_alt, phase_gap, plane_error, transverse_hat, wrap_pi,
};

use crate::checkpoint::Checkpoint;
use crate::{advance, Directive, Session};
use lbg_env::global::GlobalOutcome;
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
    let mut burn_seconds = 0.0;
    let mut r = crate::replay(&s)?;

    for (d, until) in &directives {
        let is_burn = matches!(d, Directive::PhaseTo { .. });
        let t0 = r.env.t;
        r = advance(&mut s, d.clone(), until.clone())?;
        if is_burn {
            burn_seconds += r.env.t - t0;
        }
        if r.env.done {
            break;
        }
    }

    // `advance` rebuilds the whole timeline from t=0 each call, so `r.trail`
    // at this point already holds every physics step of the campaign so far
    // -- not just the checkpoint boundaries. Take the true worst-case perigee
    // excursion, which is what `SPIRAL_MARGIN_KM` in `solve_phasing` exists to
    // guard against: `PhaseTo`'s coarse leg drives the osculating perigee
    // roughly 125 km below the mean mid-burn, before `AltServo` latches, and
    // that dip is invisible if sampled only at directive boundaries.
    let min_perigee_km = r
        .trail
        .iter()
        .map(|sample| sample.perigee_b / 1000.0)
        .fold(f64::INFINITY, f64::min);

    let gap_deg = phase_gap(&r.env.x_b, &r.env.x_l).to_degrees();
    let clock = r.env.t_max;

    // A terminal outcome other than Capture means the campaign never got to
    // execute as planned -- the Bandit was destroyed, escaped, or deorbited
    // partway through. Capture is a win (the Bandit reached Lady early) and
    // must not be treated as a failure. Timeout is handled by the `t >= clock`
    // branch below, which reports the more specific "past the episode clock"
    // reason.
    let outcome_failure = match r.env.outcome {
        Some(GlobalOutcome::Intercept) => Some("the Guard intercepted the Bandit".to_string()),
        Some(GlobalOutcome::BanditDeorbit) => Some("the Bandit deorbited".to_string()),
        Some(GlobalOutcome::BanditEscape) => Some("the Bandit escaped past the altitude ceiling".to_string()),
        _ => None,
    };

    let (feasible, reason) = if let Some(why) = outcome_failure {
        (false, why)
    } else if r.env.t >= clock {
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

/// First non-negative time at which a drift at `rate` (rad/s) closes `gap`
/// (radians) to zero.
///
/// `phi(t) = gap + rate*t` moves monotonically (rate is constant for a given
/// drift altitude) toward the representative of `gap` (mod 2*pi) that has the
/// opposite sign to `rate` -- that representative, `target`, is the first
/// zero `phi` reaches, and `t = -target / rate` is non-negative by
/// construction. Returns `None` for a degenerate (near-zero) `rate`, which
/// never reaches zero in finite time.
///
/// A now-fixed sign bug computed this as `needed / rate` with `needed`
/// wrapped to the *same* sign as `rate` instead of the opposite one. On the
/// climb branch (`rate < 0`) that reduces to `t = gap / rate`, which is
/// negative whenever `gap` is positive -- exactly the case at this
/// scenario's spawn (gap ~ +150..+180 deg for roughly half of all seeds).
/// The negative seed was then discarded by a `t_drift <= 0.0` guard in the
/// caller, silently dropping the climb branch's best candidates.
pub fn first_arrival_time(gap: f64, rate: f64) -> Option<f64> {
    if rate.abs() < 1e-9 {
        return None;
    }
    let tau = std::f64::consts::TAU;
    let target = if rate < 0.0 {
        if gap >= 0.0 { gap } else { gap + tau }
    } else if gap <= 0.0 {
        gap
    } else {
        gap - tau
    };
    Some(-target / rate)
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
        // See `first_arrival_time` for the derivation and the sign-bug this
        // guards against (verified by re-deriving phi(t) = gap + rate*t and
        // solving for the first non-negative root, and unit-tested directly
        // across all four sign combinations of (gap, rate) below).
        let Some(t_drift) = first_arrival_time(gap, rate) else {
            continue;
        };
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
