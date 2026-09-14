use lbg_agent::guardmodel::assess_guard;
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
fn guard_mode_inference_matches_env() {
    let s = fresh(0);
    let v = assess_guard(&s, None).unwrap();
    let r = lbg_agent::replay(&s).unwrap();
    let truth = r.env.guard().describe();
    assert_eq!(
        v["mode"].as_str().unwrap(),
        truth["mode"].as_str().unwrap(),
        "reported mode must be the Guard's own"
    );
}

#[test]
fn assess_guard_reports_the_thresholds_and_the_range_to_each() {
    let s = fresh(0);
    let v = assess_guard(&s, None).unwrap();
    assert_eq!(v["thresholds"]["engage_on"].as_f64().unwrap(), 50_000.0);
    assert_eq!(v["thresholds"]["screen_on"].as_f64().unwrap(), 300_000.0);
    assert!(v["range_to_screen_on_m"].as_f64().unwrap() > 0.0);
    // Seed 0 starts 13 443 km out, so the Guard is in Station.
    assert_eq!(v["mode"].as_str().unwrap(), "station");
}

#[test]
fn assess_guard_reports_the_prediction_the_guard_is_acting_on() {
    // The Guard's bearing is a prediction, not a measurement, and since
    // 2026-08-30 it is a prediction of the *campaign* it assumes rather than of
    // drift. Surfacing it — with `powered_predict` saying which kind it is — is
    // what lets the agent see the gap between what the Guard expects and what
    // is planned.
    let s = fresh(0);
    let v = assess_guard(&s, None).unwrap();
    assert!(v.get("predicted_miss_m").is_some());
    assert!(v.get("predicted_t_go_s").is_some());
    assert_eq!(v["powered_predict"].as_bool().unwrap(), true);
}

/// The anticipation slack is the whole point of the fourth mode: range alone no
/// longer says when the Guard wakes up.
#[test]
fn assess_guard_reports_the_arrival_estimate_and_its_slack() {
    let s = fresh(0);
    let v = assess_guard(&s, None).unwrap();
    let eta = v["eta_s"].as_f64().expect("eta_s must be reported");
    let on = v["thresholds"]["anticipate_on_s"].as_f64().unwrap();
    assert!(eta > 0.0, "eta_s was {eta}");
    // Seed 0 is antipodal, so the estimate must read longer than the
    // anticipation threshold — that is why the Guard is still on station.
    assert!(eta > on, "eta {eta:.0} s should exceed anticipate_on {on:.0} s");
    assert!((v["time_to_anticipate_on_s"].as_f64().unwrap() - (eta - on)).abs() < 1e-6);
    assert!(v["eta_drift_alt_km"].as_f64().unwrap() > 0.0);
    assert!(v["eta_legs_s"]["out"].as_f64().unwrap() >= 0.0);
}

/// A candidate plan must report *when* each range boundary trips, not only
/// that the mode changed.
///
/// Note which boundary is absent here. At 24 km the arrival estimate reads
/// 36 116 s — *longer* than it reads antipodally — because it is a phasing
/// estimate: nulling a 0.2 deg gap needs a drift ring so close to Lady's that
/// the two transfer legs dominate. That is why the mode machine keeps range
/// ownership of the two close-in boundaries, and why `anticipate_on` is not
/// simply "the first boundary you cross".
#[test]
fn a_candidate_plan_reports_when_each_range_boundary_trips() {
    use lbg_agent::{Checkpoint, Directive};
    let mut s = fresh(0);
    s.cfg.init.bandit_phase_deg = (0.2, 0.2);
    s.cfg.init.bandit_alt_km = (400.0, 400.0);
    s.cfg.init.bandit_inc_offset_deg = 0.0;
    s.cfg.init.bandit_raan_offset_deg = 0.0;

    let plan = vec![(Directive::Coast, vec![Checkpoint::TElapsed { s: 600.0 }])];
    let v = assess_guard(&s, Some(plan)).unwrap();
    let bounds = v["candidate_boundaries"].as_array().unwrap();
    let named: Vec<&str> = bounds
        .iter()
        .map(|b| b["boundary"].as_str().unwrap())
        .collect();
    for want in ["screen_on", "engage_on"] {
        assert!(named.contains(&want), "{want} missing from {named:?}");
    }
    for b in bounds {
        assert!(b["t"].as_f64().unwrap() > 0.0, "boundary {b} has no time");
    }
    // Mode crossings are still reported alongside.
    assert!(v["candidate_mode_crossings"].is_array());
}

/// The anticipation boundary, on the geometry where it actually fires: a Bandit
/// one transfer from home — 1 400 km ring, 63 deg of phase — reads 9 799 s,
/// inside `anticipate_on` = 16 661 s, while still 7 653 km away. Range would
/// have said "station"; the estimate says "reposition now".
#[test]
fn a_candidate_plan_reports_the_anticipation_boundary() {
    use lbg_agent::{Checkpoint, Directive};
    let mut s = fresh(0);
    s.cfg.init.bandit_phase_deg = (63.0, 63.0);
    s.cfg.init.bandit_alt_km = (1400.0, 1400.0);
    s.cfg.init.bandit_inc_offset_deg = 0.0;
    s.cfg.init.bandit_raan_offset_deg = 0.0;

    let plan = vec![(Directive::Coast, vec![Checkpoint::TElapsed { s: 600.0 }])];
    let v = assess_guard(&s, Some(plan)).unwrap();
    let named: Vec<&str> = v["candidate_boundaries"]
        .as_array()
        .unwrap()
        .iter()
        .map(|b| b["boundary"].as_str().unwrap())
        .collect();
    assert!(named.contains(&"anticipate_on"), "got {named:?}");
    assert!(!named.contains(&"screen_on"), "still 7 653 km out, got {named:?}");
}

/// The premise of `eta_masked_approach`, pinned as a test: diving to the usable
/// floor and holding it does **not** wake the Guard. Measured on seed 0, the
/// estimate goes *up* over 45 000 s of dive — 26 319 s to 29 717 s — because a
/// drift ring turns the phase gap one way only and the minimum over rings is
/// not monotone. Range is no help either: the Bandit is still 12 000 km out.
#[test]
fn a_long_dive_does_not_trip_any_boundary() {
    use lbg_agent::{Checkpoint, Directive};
    let s = fresh(0);
    let plan = vec![(
        Directive::PhaseTo { alt_km: 250.0 },
        vec![Checkpoint::TElapsed { s: 45_000.0 }],
    )];
    let v = assess_guard(&s, Some(plan)).unwrap();
    assert!(
        v["candidate_boundaries"].as_array().unwrap().is_empty(),
        "dive tripped {}",
        v["candidate_boundaries"]
    );
}

#[test]
fn anticipate_is_a_mode_the_model_knows_about() {
    // Every mode string the Guard can publish must round-trip through the
    // model's own vocabulary, or a fourth mode reads as "unknown" to the agent.
    let known = lbg_agent::guardmodel::GUARD_MODES;
    for m in ["station", "anticipate", "screen", "engage"] {
        assert!(known.contains(&m), "{m} missing from GUARD_MODES");
    }
    assert_eq!(known.len(), 4);
}

use lbg_agent::checkpoint::Checkpoint as Cp;
use lbg_agent::tactics::propose_tactics;
use lbg_agent::{advance, Directive as Dir};

#[test]
fn propose_tactics_returns_submittable_directives() {
    let s = fresh(0);
    let ts = propose_tactics(&s, 3).unwrap();
    assert!(!ts.is_empty(), "must return at least one tactic");
    assert!(ts.len() <= 3);
    for t in &ts {
        assert!(!t.directives.is_empty(), "{} has no directives", t.name);
        assert!(!t.rationale.is_empty());
        assert!((0.0..=1.0).contains(&t.suitability));
    }
    // Ranked best first.
    for w in ts.windows(2) {
        assert!(w[0].suitability >= w[1].suitability, "tactics must be ranked");
    }
}

#[test]
fn tactics_are_ranked_for_a_distant_bandit() {
    // Seed 0 starts 13 443 km out with the Guard in Station. Range alone no
    // longer keeps it there, so the tactic that keeps the *estimate* reading
    // long should lead.
    let s = fresh(0);
    let ts = propose_tactics(&s, 6).unwrap();
    assert_eq!(ts[0].name, "eta_masked_approach");
}

/// The dead tactics must not come back. `below_threshold_phasing` assumed the
/// Guard sleeps until 300 km, and `ballistic_miss_approach` assumed it cannot
/// see thrust; both stopped being true on 2026-08-30.
#[test]
fn the_playbook_carries_no_dead_tactics() {
    let s = fresh(0);
    let names: Vec<String> = propose_tactics(&s, 20)
        .unwrap()
        .into_iter()
        .map(|t| t.name)
        .collect();
    for dead in ["below_threshold_phasing", "ballistic_miss_approach", "late_high_energy_dive"] {
        assert!(!names.iter().any(|n| n == dead), "{dead} is still offered");
    }
    assert!(names.iter().any(|n| n == "late_commit_dive"));
    assert!(names.iter().any(|n| n == "patient_high_ring"));
}

#[test]
fn decoy_biases_the_guard_prediction() {
    // Bring the Bandit inside screen_on so the Guard is actually screening,
    // then compare the prediction with and without a decoy burn.
    let mut base = fresh(0);
    base.cfg.init.bandit_phase_deg = (1.5, 1.5);
    base.cfg.init.bandit_alt_km = (400.0, 400.0);

    let mut no_decoy = base.clone();
    let a = advance(&mut no_decoy, Dir::Coast, vec![Cp::TElapsed { s: 600.0 }]).unwrap();

    let mut with_decoy = base.clone();
    let b = advance(
        &mut with_decoy,
        Dir::Decoy { dir_lvlh: [0.0, 0.0, 1.0], duration_s: 600.0 },
        vec![Cp::TElapsed { s: 600.0 }],
    )
    .unwrap();

    assert!(b.env.dv[0] > 0.0, "decoy burnt no delta-v");
    let miss_a = a.env.guard().describe()["predicted_miss_m"].as_f64().unwrap();
    let miss_b = b.env.guard().describe()["predicted_miss_m"].as_f64().unwrap();
    assert!(
        (miss_a - miss_b).abs() > 1000.0,
        "decoy should move the guard's prediction: {miss_a} vs {miss_b}"
    );
}
