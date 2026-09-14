use lbg_agent::checkpoint::Checkpoint;
use lbg_agent::phasing::plane_error;
use lbg_agent::{advance, replay, Directive, Entry, Session};
use lbg_env::global::GlobalEnvConfig;
use lbg_orbital::rv_to_coe;

fn session_with(d: Directive, t_end: f64) -> Session {
    Session {
        run_id: "test".to_string(),
        seed: 0,
        cfg: GlobalEnvConfig::default(),
        timeline: vec![Entry {
            index: 0,
            t_start: 0.0,
            t_end,
            directive: d,
            until: vec![],
            tripped: None,
            note: None,
        }],
        cursor_t: t_end,
    }
}

/// Same, but with the Bandit's starting altitude pinned, so a descent test has
/// somewhere to descend from.
fn session_from_alt(start_alt_km: f64, d: Directive, t_end: f64) -> Session {
    let mut cfg = GlobalEnvConfig::default();
    cfg.init.bandit_alt_km = (start_alt_km, start_alt_km);
    Session {
        run_id: "test".to_string(),
        seed: 0,
        cfg,
        timeline: vec![Entry {
            index: 0,
            t_start: 0.0,
            t_end,
            directive: d,
            until: vec![],
            tripped: None,
            note: None,
        }],
        cursor_t: t_end,
    }
}

/// Assert the servo delivered a circular orbit of the requested size.
///
/// Checks the semi-major axis and eccentricity — the two quantities the control
/// law actually drives — rather than the osculating apsides. After the burn
/// latches, J2 short-period terms swing the osculating perigee and apogee by
/// about +/- 15 km around mean elements that are on target; asserting tightly
/// on those would be testing J2, not the controller. The apsis bound is kept as
/// a loose sanity check that the orbit really is round.
fn assert_circular_at(env: &lbg_env::global::GlobalEnv, want_km: f64) {
    let c = rv_to_coe(&env.x_b);
    let a_km = (c.a - lbg_orbital::R_E) / 1000.0;
    assert!((a_km - want_km).abs() < 12.0, "semi-major axis at {a_km:.1} km, wanted {want_km}");
    assert!(c.e < 3.0e-3, "orbit is still eccentric: e = {}", c.e);

    let peri_km = (c.perigee_radius() - lbg_orbital::R_E) / 1000.0;
    let apo_km = (c.apogee_radius() - lbg_orbital::R_E) / 1000.0;
    assert!((peri_km - want_km).abs() < 40.0, "perigee at {peri_km:.1} km, wanted {want_km}");
    assert!((apo_km - want_km).abs() < 40.0, "apogee at {apo_km:.1} km, wanted {want_km}");
}

#[test]
fn alt_servo_climbs_to_a_circular_target() {
    // Seed 0 starts the Bandit at 362 km. Climbing 638 km at da/dt = 2u/n =
    // 88 m/s is about 7 250 s at full thrust, plus the throttled tail as the
    // spiral term rolls off and the circularization term takes over.
    let s = session_with(Directive::PhaseTo { alt_km: 1000.0 }, 25_000.0);
    let r = replay(&s).unwrap();
    assert_circular_at(&r.env, 1000.0);
}

#[test]
fn alt_servo_descends_to_target_without_entering_the_soft_band() {
    // Start high and drop 200 km. Descending toward the 250 km soft band from
    // just above it cannot work: the coarse leg's transient eccentricity drives
    // the osculating perigee ~125 km below the mean, `AltitudeLimits::filter`
    // pins it, and the servo never converges. 550 -> 350 km keeps the transient
    // clear of the band. Task 4's solver carries the same margin.
    let s = session_from_alt(550.0, Directive::PhaseTo { alt_km: 350.0 }, 25_000.0);
    let r = replay(&s).unwrap();
    assert_circular_at(&r.env, 350.0);
    assert!(r.env.outcome.is_none(), "must not terminate: {:?}", r.env.outcome);

    // The soft band was never entered on the way down.
    let floor_km = (r.env.limits().min_alt + r.env.limits().margin) / 1000.0;
    let min_alt_km = r.trail.iter().map(|s| s.alt_b).fold(f64::INFINITY, f64::min) / 1000.0;
    assert!(min_alt_km > floor_km, "dipped to {min_alt_km:.1} km, band starts at {floor_km:.1}");
}

#[test]
fn drift_spends_no_fuel() {
    let s = session_with(Directive::Drift, 4000.0);
    let r = replay(&s).unwrap();
    assert_eq!(r.env.dv[0], 0.0);
}

#[test]
fn directives_round_trip_through_the_wire_format() {
    // The timeline is persisted as JSON and is the interface the solver and the
    // CLI write, so the tag/rename shape is load-bearing, not incidental.
    let cases = [
        (Directive::Coast, r#"{"kind":"coast"}"#),
        (Directive::Drift, r#"{"kind":"drift"}"#),
        (Directive::PhaseTo { alt_km: 1000.0 }, r#"{"kind":"phase_to","alt_km":1000.0}"#),
    ];
    for (d, want) in cases {
        let text = serde_json::to_string(&d).unwrap();
        assert_eq!(text, want, "serialized shape changed for {d:?}");
        let back: Directive = serde_json::from_str(&text).unwrap();
        assert_eq!(back, d, "round trip lost information");
    }
}

fn empty_session() -> Session {
    Session {
        run_id: "test".to_string(),
        seed: 0,
        cfg: GlobalEnvConfig::default(),
        timeline: vec![],
        cursor_t: 0.0,
    }
}

#[test]
fn checkpoint_trips_on_exact_tick() {
    let mut s = empty_session();
    let r = advance(&mut s, Directive::Coast, vec![Checkpoint::TElapsed { s: 100.0 }]).unwrap();
    assert_eq!(r.env.t, 100.0, "TElapsed must stop at exactly 100 s, not past it");
    assert_eq!(s.timeline.len(), 1);
    assert_eq!(s.timeline[0].tripped.as_deref(), Some("t_elapsed"));
    assert_eq!(s.cursor_t, 100.0);
}

#[test]
fn burn_complete_trips_when_the_servo_arrives() {
    let mut s = empty_session();
    let r = advance(
        &mut s,
        Directive::PhaseTo { alt_km: 500.0 },
        vec![Checkpoint::BurnComplete, Checkpoint::TElapsed { s: 30_000.0 }],
    )
    .unwrap();
    assert_eq!(s.timeline[0].tripped.as_deref(), Some("burn_complete"));
    assert!(r.env.t < 30_000.0, "should have arrived long before the fallback");
}

#[test]
fn advance_always_stops_at_the_clock() {
    // An empty `until` must not run forever: the implicit episode-done and
    // clock checks are always active.
    let mut s = empty_session();
    let r = advance(&mut s, Directive::Coast, vec![]).unwrap();
    assert!(r.env.done, "must terminate");
    assert_eq!(s.timeline[0].tripped.as_deref(), Some("episode_done"));
}

#[test]
fn advance_appends_and_replays_previous_entries() {
    let mut s = empty_session();
    advance(&mut s, Directive::Coast, vec![Checkpoint::TElapsed { s: 100.0 }]).unwrap();
    let r = advance(&mut s, Directive::Coast, vec![Checkpoint::TElapsed { s: 100.0 }]).unwrap();
    assert_eq!(s.timeline.len(), 2);
    assert_eq!(r.env.t, 200.0, "second advance continues from the first");
}

/// Seed 0 spawns the Bandit ~13 443 km from Lady (the far side, per the spawn
/// spec). A threshold safely above that must trip on the very first tick, not
/// stay slack for the rest of the episode.
#[test]
fn range_bl_below_trips_immediately_from_the_far_spawn() {
    let mut s = empty_session();
    let r = advance(
        &mut s,
        Directive::Coast,
        vec![Checkpoint::RangeBlBelow { m: 20_000_000.0 }],
    )
    .unwrap();
    assert_eq!(s.timeline[0].tripped.as_deref(), Some("range_bl_below"));
    assert_eq!(r.env.t, 2.0, "should trip on the first 2 s tick, not linger");
}

/// `TAbsolute` stops at an absolute episode time, not a time relative to when
/// `advance` started — unlike `TElapsed`. Bank 40 s with one advance, then
/// confirm a second advance targeting `TAbsolute { s: 100.0 }` stops at
/// exactly t=100, i.e. 60 s later, not 100 s later.
#[test]
fn t_absolute_stops_at_the_exact_absolute_time() {
    let mut s = empty_session();
    advance(&mut s, Directive::Coast, vec![Checkpoint::TElapsed { s: 40.0 }]).unwrap();
    assert_eq!(s.cursor_t, 40.0);

    let r = advance(&mut s, Directive::Coast, vec![Checkpoint::TAbsolute { s: 100.0 }]).unwrap();
    assert_eq!(r.env.t, 100.0, "TAbsolute must land on t=100 exactly, not 100 s after the cursor");
    assert_eq!(s.timeline[1].tripped.as_deref(), Some("t_absolute"));
}

/// A `PhaseTo` descent that starts above the perigee threshold and ends below
/// it: the checkpoint must catch the crossing mid-burn, not just at the final
/// state.
#[test]
fn perigee_below_km_trips_during_a_descent() {
    let mut s = empty_session();
    s.cfg.init.bandit_alt_km = (550.0, 550.0);
    let r = advance(
        &mut s,
        Directive::PhaseTo { alt_km: 350.0 },
        vec![Checkpoint::PerigeeBelowKm { km: 450.0 }, Checkpoint::TElapsed { s: 30_000.0 }],
    )
    .unwrap();
    assert_eq!(
        s.timeline[0].tripped.as_deref(),
        Some("perigee_below_km"),
        "must trip on the descent, not fall through to the 30 000 s fallback"
    );
    let peri_km = lbg_orbital::perigee_altitude(&r.env.x_b) / 1000.0;
    assert!(peri_km < 450.0, "perigee at {peri_km:.1} km, expected below 450");
    assert!(r.env.t < 30_000.0, "tripped too late: t={}", r.env.t);
}

/// Under the default `"orbital"` guard, a real Station -> Screen transition:
/// spawn the Bandit close enough in-plane (~59 km, between `engage_on` and
/// `screen_on`) that the mode machine — which is evaluated fresh on every
/// `accel()` call, starting from the constructor's `Station` default — flips
/// on the very first tick. This exercises the actual mode read, not just the
/// bookkeeping.
#[test]
fn guard_mode_change_trips_on_a_real_transition() {
    let mut s = empty_session();
    s.cfg.init.bandit_alt_km = (400.0, 400.0);
    s.cfg.init.bandit_phase_deg = (0.5, 0.5);
    s.cfg.init.bandit_inc_offset_deg = 0.0;
    s.cfg.init.bandit_raan_offset_deg = 0.0;

    // Sanity: the geometry actually starts in the Station/Screen band, not
    // already inside Engage or still out in Station territory by luck.
    let before = replay(&s).unwrap();
    assert_eq!(before.env.guard().describe()["mode"], "station");
    assert!(
        before.env.range_bl() > 50_000.0 && before.env.range_bl() < 300_000.0,
        "range_bl={} not between engage_on and screen_on",
        before.env.range_bl()
    );

    let r = advance(&mut s, Directive::Coast, vec![Checkpoint::GuardModeChange]).unwrap();
    assert_eq!(s.timeline[0].tripped.as_deref(), Some("guard_mode_change"));
    assert_eq!(r.env.guard().describe()["mode"], "screen");
}

/// Regression for Finding 1: `LvlhAdapter::describe()` publishes no `"mode"`
/// key, so `GuardModeChange` could never trip under any `"lvlh:*"` guard
/// policy. `advance` must now reject that combination up front with an error
/// naming the offending policy, rather than silently running the checkpoint
/// as dead weight.
#[test]
fn guard_mode_change_is_rejected_for_a_guard_with_no_mode() {
    let mut s = empty_session();
    s.cfg.guard_policy = "lvlh:pd".to_string();

    let err = match advance(&mut s, Directive::Coast, vec![Checkpoint::GuardModeChange]) {
        Ok(_) => panic!(
            "lvlh:pd publishes no mode; guard_mode_change must be rejected, not silently dead"
        ),
        Err(e) => e,
    };
    assert!(
        err.contains("lvlh:pd"),
        "error should name the configured guard policy, got: {err}"
    );
    assert!(s.timeline.is_empty(), "a rejected advance must not append a timeline entry");
}

#[test]
fn plane_correct_nulls_plane_error() {
    let mut s = empty_session();
    let before = {
        let r = lbg_agent::replay(&s).unwrap();
        plane_error(&r.env.x_b, &r.env.x_l).to_degrees()
    };
    assert!(before > 0.1, "seed 0 should spawn with real plane error, got {before}");

    let r = lbg_agent::advance(
        &mut s,
        Directive::PlaneCorrect { max_dv: None },
        vec![Checkpoint::BurnComplete, Checkpoint::TElapsed { s: 40_000.0 }],
    )
    .unwrap();

    let after = plane_error(&r.env.x_b, &r.env.x_l).to_degrees();
    assert!(after < 0.05, "plane error {before} deg -> {after} deg, wanted under 0.05");
}
