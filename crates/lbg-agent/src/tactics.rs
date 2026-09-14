//! Curated tactics for the global game.
//!
//! Every entry trades on a documented property of `OrbitalGuard`, not on
//! invented behaviour: the mode thresholds and their hysteresis, the fixed
//! Station offset, the lead distances, the 60 s prediction refresh, the slow PD
//! law that acts on it — and, since 2026-08-30, the fact that the Guard wakes on
//! an *estimate* of the Bandit's fastest campaign rather than on range.
//!
//! Two tactics that used to live here are gone. `below_threshold_phasing`
//! assumed the Guard sleeps until 300 km; `ballistic_miss_approach` assumed it
//! cannot see thrust. Both are false now, and offering them would be advising
//! the agent to plan against a Guard that no longer exists.

use crate::checkpoint::{guard_mode, Checkpoint};
use crate::guardmodel::assess_guard;
use crate::phasing::{phase_gap, plane_error, solve_phasing, PhasingPlan};
use crate::{replay, Directive, Session};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Tactic {
    pub name: String,
    pub rationale: String,
    /// 0..1. Higher is a better fit for the current geometry and Guard mode.
    pub suitability: f64,
    pub burn_seconds_est: f64,
    pub directives: Vec<(Directive, Vec<Checkpoint>)>,
}

/// When, if ever, a candidate plan trips the Guard's anticipation boundary.
/// `None` means it never does within the plan — which is the whole objective of
/// `eta_masked_approach`, so it is reported as such rather than as a failure.
fn anticipate_trip_s(s: &Session, plan: &[(Directive, Vec<Checkpoint>)]) -> Option<f64> {
    let v = assess_guard(s, Some(plan.to_vec())).ok()?;
    v["candidate_boundaries"]
        .as_array()?
        .iter()
        .find(|b| b["boundary"].as_str() == Some("anticipate_on"))
        .and_then(|b| b["t"].as_f64())
}

pub fn propose_tactics(s: &Session, n: usize) -> Result<Vec<Tactic>, String> {
    let r = replay(s)?;
    let range_bl = r.env.range_bl();
    let mode = guard_mode(&r.env).unwrap_or_default();
    let gap_deg = phase_gap(&r.env.x_b, &r.env.x_l).to_degrees();
    let plane_deg = plane_error(&r.env.x_b, &r.env.x_l).to_degrees();
    let lady_alt_km = lbg_orbital::altitude(&r.env.x_l) / 1000.0;
    let far = range_bl > 300_000.0;

    let plans = solve_phasing(s, 4, 3000.0)?;
    let feasible: Vec<&PhasingPlan> = plans.iter().filter(|p| p.feasible).collect();

    let mut out: Vec<Tactic> = Vec::new();

    // 1. Fly the campaign that keeps the Guard's own arrival estimate reading
    //    long for as long as possible. The estimate is a minimum over sampled
    //    drift rings and it is *not* monotone in range, so this is measured on
    //    each candidate rather than argued from geometry.
    if !feasible.is_empty() {
        let scored: Vec<(f64, &&PhasingPlan)> = feasible
            .iter()
            .map(|p| {
                let trip = anticipate_trip_s(s, &p.directives).unwrap_or(f64::INFINITY);
                (trip, p)
            })
            .collect();
        let (trip, p) = scored
            .iter()
            .max_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal))
            .map(|(t, p)| (*t, **p))
            .unwrap();
        let when = if trip.is_finite() {
            format!("the guard first reads it as a threat at t={trip:.0} s")
        } else {
            "the guard never reads it as a threat before arrival".to_string()
        };
        out.push(Tactic {
            name: "eta_masked_approach".to_string(),
            rationale: format!(
                "phase at {:.0} km, arriving t={:.0} s. Of the candidate rings this one \
                 keeps the guard's minimum-time estimate above anticipate_on longest: \
                 {when}. Range is no longer what wakes the guard, so the ring is chosen \
                 for how patient it reads, not for how far away it is.",
                p.drift_alt_km, p.t_arrive_s
            ),
            suitability: if far { 0.95 } else { 0.30 },
            burn_seconds_est: p.burn_seconds,
            directives: p.directives.clone(),
        });
    }

    // 2. Null the plane error DURING the drift leg, not before it.
    //
    //    Measured on seed 0 (Task 5): correcting 1.52 deg took 14 276 s of wall
    //    clock, because the node gate only fires over ~29% of each orbit. The
    //    phasing campaign itself arrives at 55 910 s. Sequenced, that is
    //    70 186 s against a 66 643 s clock — it does not fit.
    //
    //    It fits when overlapped, and overlapping is nearly free: the drift leg
    //    is tens of thousands of seconds of idle coasting, and a cross-track
    //    burn barely touches the semi-major axis, so the drift rate the solver
    //    planned against survives. It is also marginally cheaper up there,
    //    since delta-v goes as 2 v sin(theta/2) and v is lower at altitude.
    if plane_deg > 0.2 {
        let burn = 2.0 * 7700.0 * (plane_deg.to_radians() / 2.0).sin() / 0.05;
        out.push(Tactic {
            name: "plane_correction_during_drift".to_string(),
            rationale: format!(
                "{plane_deg:.2} deg of plane error is the single most expensive item in \
                 the game — roughly {burn:.0} s of thrust at u_max, and closer to 3x that \
                 in wall clock because the node gate only fires over about 29% of each \
                 orbit. Issue it AFTER the outbound phase_to completes and BEFORE the \
                 return transfer, so it overlaps the drift leg. Paying it as a separate \
                 step does not fit inside the episode clock. THEN RE-RUN plan_phasing: \
                 the drift-end time and return altitude from the earlier solve are a \
                 bundle computed against the uncorrected orbit, and reusing them after \
                 a plane change lands the arrival hundreds of kilometres off."
            ),
            suitability: if far { 0.85 } else { 0.45 },
            burn_seconds_est: burn,
            directives: vec![(
                Directive::PlaneCorrect { max_dv: None },
                vec![Checkpoint::BurnComplete],
            )],
        });
    }

    // 3. Sit high, let Lady come round, pay the return transfer late. The slow
    //    branch: a high ring drifts backwards slowly, so the estimate reads
    //    patient for a long time, and the whole campaign is one late burn.
    let high_alt_km = (lady_alt_km + 700.0).min(1600.0);
    let patient = feasible
        .iter()
        .find(|p| p.branch == "climb")
        .map(|p| (p.directives.clone(), p.burn_seconds, p.drift_alt_km));
    let (patient_dirs, patient_burn, patient_alt) = patient.unwrap_or_else(|| {
        (
            vec![
                (Directive::PhaseTo { alt_km: high_alt_km }, vec![Checkpoint::BurnComplete]),
                (Directive::Drift, vec![Checkpoint::PhaseGapBelowDeg { deg: 8.0 }]),
                (Directive::PhaseTo { alt_km: lady_alt_km }, vec![Checkpoint::BurnComplete]),
                (Directive::Coast, vec![Checkpoint::RangeBlBelow { m: 25_000.0 }]),
            ],
            2400.0,
            high_alt_km,
        )
    });
    out.push(Tactic {
        name: "patient_high_ring".to_string(),
        rationale: format!(
            "drift at {patient_alt:.0} km and let Lady come round, paying the return \
             transfer late. Climbing costs more delta-v than diving but is about 6x more \
             time-efficient per degree of phase, and a high ring keeps the arrival \
             estimate long. Use when the clock allows it and the fast branches are all \
             read."
        ),
        suitability: if far { 0.60 } else { 0.20 },
        burn_seconds_est: patient_burn,
        directives: patient_dirs,
    });

    // 4. Bias the guard's prediction, let it commit, then reverse.
    out.push(Tactic {
        name: "decoy_then_reverse".to_string(),
        rationale:
            "burn cross-track for 600 s. The guard's prediction refreshes only every 60 s \
             and is acted on through a PD law (kp=1e-4) that needs minutes to walk its \
             lead point back, so it screens the biased bearing well after the burn ends. \
             Reverse and close from the opposite side."
                .to_string(),
        suitability: if mode == "screen" { 0.90 } else { 0.35 },
        burn_seconds_est: 1200.0,
        directives: vec![
            (
                Directive::Decoy { dir_lvlh: [0.0, 0.0, 1.0], duration_s: 600.0 },
                vec![Checkpoint::BurnComplete],
            ),
            (
                Directive::Decoy { dir_lvlh: [0.0, 0.0, -1.0], duration_s: 600.0 },
                vec![Checkpoint::BurnComplete],
            ),
        ],
    });

    // 5. Arrive out of Lady's plane: the lead point is a single point on the
    //    predicted approach bearing, and sentinel anchors its block point on
    //    the Lady-Bandit line.
    out.push(Tactic {
        name: "plane_split_approach".to_string(),
        rationale:
            "hold residual cross-track into the close-in leg. The guard's lead point is \
             one point on the predicted approach bearing, and the inner sentinel blocks on \
             the Lady-bandit line; an out-of-plane arrival splits the two."
                .to_string(),
        suitability: if range_bl < 500_000.0 { 0.70 } else { 0.40 },
        burn_seconds_est: 900.0,
        directives: vec![
            (
                Directive::Decoy { dir_lvlh: [0.0, 0.0, 1.0], duration_s: 900.0 },
                vec![Checkpoint::BurnComplete],
            ),
            (Directive::Coast, vec![Checkpoint::RangeBlBelow { m: 60_000.0 }]),
        ],
    });

    // 6. Accept that the guard anticipates, and win on its settling time
    //    instead: cross screen_on and engage_on in the shortest wall clock
    //    available, so its PD law is still converging when the terminal run
    //    starts.
    out.push(Tactic {
        name: "late_commit_dive".to_string(),
        rationale: format!(
            "phase gap is {gap_deg:.1} deg. Return straight to Lady's ring at \
             {lady_alt_km:.0} km and cross screen_on and engage_on in the shortest \
             possible wall clock. The guard may already be anticipating; what this trades \
             on is that its lead point takes minutes to settle, not that it is asleep."
        ),
        suitability: if range_bl < 300_000.0 { 0.65 } else { 0.25 },
        burn_seconds_est: 2000.0,
        directives: vec![
            (
                Directive::PhaseTo { alt_km: lady_alt_km },
                vec![Checkpoint::BurnComplete],
            ),
            (Directive::Coast, vec![Checkpoint::RangeBlBelow { m: 25_000.0 }]),
        ],
    });

    // Total order: suitability is always a finite literal computed above.
    out.sort_by(|a, b| b.suitability.partial_cmp(&a.suitability).unwrap());
    out.truncate(n.max(1));
    Ok(out)
}
