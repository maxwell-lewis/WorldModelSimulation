use lbg_agent::phasing::{drift_rate, drift_rate_for_alt, phase_gap};
use lbg_orbital::consts::mean_motion;
use lbg_orbital::{coe_to_rv, rv_to_coe, Coe, R_E};

fn lady() -> lbg_orbital::Vec6 {
    coe_to_rv(&Coe::circular(R_E + 400_000.0, 51.6_f64.to_radians(), 0.3, 1.0))
}

#[test]
fn phase_gap_matches_true_anomaly_difference() {
    let l = lady();
    for deg in [-170.0_f64, -90.0, -1.0, 0.5, 45.0, 179.0] {
        let cl = rv_to_coe(&l);
        let b = coe_to_rv(&cl.with_nu_offset(deg.to_radians()));
        let got = phase_gap(&b, &l).to_degrees();
        assert!(
            (got - deg).abs() < 1e-6,
            "coplanar offset {deg} deg reported as {got} deg"
        );
    }
}

#[test]
fn phase_gap_is_signed_along_lady_motion() {
    let l = lady();
    let cl = rv_to_coe(&l);
    let ahead = coe_to_rv(&cl.with_nu_offset(30.0_f64.to_radians()));
    assert!(phase_gap(&ahead, &l) > 0.0, "a craft further along the orbit leads");
}

#[test]
fn phase_gap_ignores_plane_error() {
    // A 2 degree inclination offset must not contaminate the in-plane angle.
    let l = lady();
    let cl = rv_to_coe(&l);
    let flat = coe_to_rv(&cl.with_nu_offset(40.0_f64.to_radians()));
    let tilted = coe_to_rv(&Coe {
        i: cl.i + 2.0_f64.to_radians(),
        ..cl.with_nu_offset(40.0_f64.to_radians())
    });
    let a = phase_gap(&flat, &l).to_degrees();
    let b = phase_gap(&tilted, &l).to_degrees();
    assert!((a - b).abs() < 0.6, "plane error moved the phase gap: {a} vs {b}");
}

#[test]
fn drift_rate_matches_analytic() {
    let l = lady();
    let a_l = rv_to_coe(&l).a;
    let n_l = mean_motion(a_l);
    for da in [-150_000.0_f64, 200_000.0, 600_000.0] {
        let b = coe_to_rv(&Coe::circular(a_l + da, 51.6_f64.to_radians(), 0.3, 1.0));
        let got = drift_rate(&b, &l);
        let analytic = -1.5 * n_l / a_l * da;
        let rel = (got - analytic).abs() / analytic.abs();
        // `analytic` is the first-order term of n(a) = sqrt(mu/a^3), so it
        // carries a second-order truncation error of about 1.25*|da/a_l| —
        // 10% at da = 600 km. A flat bound would be asserting that Taylor
        // series do not have remainders. The tolerance tracks the known term.
        let bound = 0.02 + 1.4 * (da / a_l).abs();
        assert!(rel < bound, "da={da}: exact {got}, first-order {analytic}, rel {rel}, bound {bound}");
    }
}

#[test]
fn climbing_is_the_faster_way_round() {
    // The usable band is 1950 km up against 150 km down. Guards the finding
    // that the descent branch cannot close a 180 degree gap inside the clock.
    let l = lady();
    let down = drift_rate_for_alt(250_000.0, &l).abs();
    let up = drift_rate_for_alt(1_950_000.0, &l).abs();
    assert!(up > down, "ceiling {up} should beat floor {down}");

    let clock = rv_to_coe(&l).period() * 12.0;
    let t_down = std::f64::consts::PI / down;
    assert!(
        t_down > clock,
        "descending should NOT close 180 deg in {clock:.0} s, but takes {t_down:.0} s"
    );
}

use lbg_agent::phasing::solve_phasing;
use lbg_agent::Session;
use lbg_env::global::GlobalEnvConfig;

fn fresh(seed: u64) -> Session {
    Session {
        run_id: "test".to_string(),
        seed,
        cfg: GlobalEnvConfig::default(),
        timeline: vec![],
        cursor_t: 0.0,
    }
}

#[test]
fn phasing_plan_arrives_within_one_degree() {
    let s = fresh(0);
    let plans = solve_phasing(&s, 4, 3000.0).unwrap();
    let best = plans
        .iter()
        .find(|p| p.feasible)
        .expect("seed 0 must have at least one feasible plan");
    assert!(
        best.arrival_phase_gap_deg.abs() < 1.0,
        "{} branch arrived {} deg off",
        best.branch,
        best.arrival_phase_gap_deg
    );
}

#[test]
fn phasing_prefers_the_climb_branch_for_a_wide_gap() {
    // Spawn is 150-210 degrees. The usable band is 1950 km up against 150 km
    // down, so the climb branch should win on arrival margin.
    let s = fresh(0);
    let plans = solve_phasing(&s, 4, 3000.0).unwrap();
    let best = plans.iter().find(|p| p.feasible).unwrap();
    assert_eq!(best.branch, "climb", "descent cannot close a wide gap in time");
}

#[test]
fn phasing_respects_altitude_floor() {
    let s = fresh(0);
    let plans = solve_phasing(&s, 4, 3000.0).unwrap();
    let mut checked_any = false;
    for p in &plans {
        if !p.feasible {
            continue;
        }
        checked_any = true;
        assert!(
            p.min_perigee_km >= 250.0,
            "{} plan dips to {} km, inside the soft band",
            p.branch,
            p.min_perigee_km
        );
    }
    assert!(checked_any, "seed 0 must produce at least one feasible plan");

    // Independently re-derive the trajectory minimum for the best plan by
    // replaying its own directives and scanning every physics-step sample,
    // rather than trusting `PhasingPlan::min_perigee_km`. Also compare
    // against a boundary-only sample (perigee right after each directive
    // completes, which is what the pre-fix code checked) to confirm the true
    // minimum is the mid-burn dip and not the same number in disguise:
    // `PhaseTo`'s coarse leg drives perigee well below what either endpoint
    // shows before `AltServo` latches.
    let best = plans.iter().find(|p| p.feasible).unwrap();
    let mut probe = fresh(0);
    let mut boundary_min_km = f64::INFINITY;
    let mut r = None;
    for (d, until) in &best.directives {
        let step = lbg_agent::advance(&mut probe, d.clone(), until.clone()).unwrap();
        boundary_min_km =
            boundary_min_km.min(lbg_orbital::perigee_altitude(&step.env.x_b) / 1000.0);
        let done = step.env.done;
        r = Some(step);
        if done {
            break;
        }
    }
    let r = r.expect("best plan must have at least one directive");
    let trail_min_km = r
        .trail
        .iter()
        .map(|sample| sample.perigee_b / 1000.0)
        .fold(f64::INFINITY, f64::min);

    assert!(
        (trail_min_km - best.min_perigee_km).abs() < 1e-6,
        "PhasingPlan::min_perigee_km ({}) does not match the independently \
         recomputed trajectory minimum ({trail_min_km})",
        best.min_perigee_km
    );
    assert!(
        trail_min_km < boundary_min_km - 30.0,
        "trajectory minimum ({trail_min_km} km) should be well below the \
         boundary-only sample ({boundary_min_km} km) -- PhaseTo's coarse leg \
         dips mid-burn, before AltServo latches, and a boundary-only check \
         cannot see that"
    );
}

#[test]
fn phasing_reports_infeasible_when_the_clock_is_too_short() {
    let mut s = fresh(0);
    s.cfg.t_max_orbits = 2.0;
    let plans = solve_phasing(&s, 4, 3000.0).unwrap();
    assert!(
        plans.iter().all(|p| !p.feasible),
        "two orbits cannot work off a 180 degree gap"
    );
    assert!(
        plans.iter().any(|p| p.reason.contains("clock")),
        "the reason must name the clock"
    );
}

#[test]
fn first_arrival_time_is_nonnegative_and_congruent_for_all_sign_combos() {
    use lbg_agent::phasing::{first_arrival_time, wrap_pi};
    use std::f64::consts::PI;

    // All four sign combinations of (gap, rate), plus the gap=0 and
    // gap=+-pi boundaries. The old buggy `needed/rate` formula (unnegated,
    // with `needed` wrapped to the *same* sign as `rate`) goes negative on
    // the climb branch (rate<0) whenever gap>0 -- exactly the
    // (positive_gap, negative_rate) case below -- so a non-negativity
    // assertion alone is enough to catch a regression to it.
    let cases: Vec<(f64, f64)> = vec![
        (30.0_f64.to_radians(), 5e-5),    // (+gap, +rate)
        (30.0_f64.to_radians(), -5e-5),   // (+gap, -rate)  <- the bug's failure mode
        (-30.0_f64.to_radians(), 5e-5),   // (-gap, +rate)
        (-30.0_f64.to_radians(), -5e-5),  // (-gap, -rate)
        (0.0, 5e-5),
        (0.0, -5e-5),
        (PI, 5e-5),
        (PI, -5e-5),
        (-PI, 5e-5),
        (-PI, -5e-5),
    ];

    for (gap, rate) in cases {
        let t = first_arrival_time(gap, rate)
            .unwrap_or_else(|| panic!("gap={gap}, rate={rate}: expected Some, got None"));
        assert!(
            t >= 0.0,
            "gap={gap}, rate={rate}: first_arrival_time returned negative {t}"
        );
        // phi(t) = gap + rate*t must land on a multiple of 2*pi -- i.e. wrap
        // to (approximately) zero.
        let phi = wrap_pi(gap + rate * t);
        assert!(
            phi.abs() < 1e-9,
            "gap={gap}, rate={rate}, t={t}: gap + rate*t wraps to {phi}, not 0"
        );
    }
}

#[test]
fn first_arrival_time_rejects_degenerate_rate() {
    use lbg_agent::phasing::first_arrival_time;
    assert_eq!(first_arrival_time(0.5, 0.0), None);
    assert_eq!(first_arrival_time(0.5, 1e-12), None);
}

#[test]
fn wrap_pi_maps_into_the_half_open_interval() {
    use lbg_agent::phasing::wrap_pi;
    use std::f64::consts::{PI, TAU};

    assert!((wrap_pi(0.0) - 0.0).abs() < 1e-12);
    assert!((wrap_pi(PI) - PI).abs() < 1e-12, "+pi stays put, the interval is (-pi, pi]");
    assert!((wrap_pi(-PI) - PI).abs() < 1e-12, "-pi folds up to +pi");
    assert!((wrap_pi(1.5 * PI) - (-0.5 * PI)).abs() < 1e-12);
    // Multi-revolution inputs reduce to the same shortest rotation.
    for k in [-3.0_f64, -1.0, 1.0, 4.0] {
        let got = wrap_pi(0.7 + k * TAU);
        assert!((got - 0.7).abs() < 1e-9, "k={k} gave {got}");
    }
}
