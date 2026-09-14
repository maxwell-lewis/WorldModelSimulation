use lbg_agent::bandit::LvlhEndgame;
use lbg_agent::{handoff, replay, Session};
use lbg_env::global::{GlobalEnvConfig, GlobalOutcome};
use lbg_orbital::lvlh::LvlhFrame;
use lbg_orbital::Vec6;

/// Bandit ~24 km from Lady, Guard parked 300 km away.
///
/// The Guard is not disabled — at 24 km the range is already under
/// `engage_on`, so it goes straight to Engage and starts closing. It just
/// cannot arrive in time: covering 300 km at `u_max = 0.05 m/s²` takes
/// `sqrt(2 · 3e5 / 0.05)` = 3 464 s, while terminal guidance closes 24 km at a
/// glide slope peaking near `sqrt(2 · 0.03 · 24000)` = 38 m/s, docking inside
/// ~2 000 s. That margin is what isolates terminal guidance here.
///
/// If this test ever goes flaky, widen `guard_range_km` rather than weakening
/// the capture assertion.
fn close_in_session() -> Session {
    let mut cfg = GlobalEnvConfig::default();
    cfg.init.guard_range_km = (300.0, 300.0);
    // 0.2 deg of true anomaly at a 6 778 km radius is about 23.7 km.
    cfg.init.bandit_phase_deg = (0.2, 0.2);
    cfg.init.bandit_alt_km = (400.0, 400.0);
    cfg.init.bandit_inc_offset_deg = 0.0;
    cfg.init.bandit_raan_offset_deg = 0.0;
    Session {
        run_id: "endgame-test".to_string(),
        seed: 7,
        cfg,
        timeline: vec![],
        cursor_t: 0.0,
    }
}

#[test]
fn endgame_captures_from_close_range() {
    let mut s = close_in_session();
    let start = replay(&s).unwrap();
    let d0 = start.env.range_bl();
    assert!(d0 < 60_000.0, "fixture should start close, got {d0:.0} m");

    let r = handoff(&mut s, Some(LvlhEndgame::default())).unwrap();
    assert_eq!(
        r.env.outcome,
        Some(GlobalOutcome::Capture),
        "expected capture, got {:?} at range {:.1} m",
        r.env.outcome,
        r.env.range_bl()
    );
}

#[test]
fn endgame_nulls_relative_velocity_rather_than_flying_by() {
    // Capture needs 5 s of dwell inside 25 m, so a fly-by cannot score.
    let mut s = close_in_session();
    let r = handoff(&mut s, Some(LvlhEndgame::default())).unwrap();
    let f = LvlhFrame::from_state(&r.env.x_l);
    let rel: Vec6 = f.to_lvlh(&r.env.x_b);
    let v = (rel[3] * rel[3] + rel[4] * rel[4] + rel[5] * rel[5]).sqrt();
    assert!(v < 2.0, "relative speed at capture was {v:.2} m/s");
}

#[test]
fn advance_refuses_the_endgame_directive() {
    use lbg_agent::{advance, Directive};
    let mut s = close_in_session();
    let err = advance(
        &mut s,
        Directive::Endgame { params: LvlhEndgame::default() },
        vec![],
    )
    .unwrap_err();
    assert!(err.contains("handoff"), "error should point at handoff, got {err:?}");
}

/// The Coriolis cap, as an envelope test.
///
/// Without it the glide slope asks for a closing speed the thrust cannot hold —
/// holding a line of sight at speed `v` in the rotating frame costs `2nv` of
/// transverse acceleration — so the Bandit accumulated tangential velocity and
/// settled into a relative orbit it could not shed. Measured before the cap:
/// capture from 23.7 km and 35.5 km, then timeout from 47.3 km upward, each
/// failure stalling about 22 km short of Lady after burning ~3 300 m/s. With
/// the cap, 100 km closes in 7 848 s for 295 m/s.
#[test]
fn endgame_captures_from_a_hundred_kilometres() {
    let mut s = close_in_session();
    // 0.85 deg of true anomaly at a 6 778 km radius is about 100 km.
    s.cfg.init.bandit_phase_deg = (0.85, 0.85);
    let start = replay(&s).unwrap().env.range_bl();
    assert!(start > 90_000.0, "fixture should start near 100 km, got {start:.0} m");

    let r = handoff(&mut s, Some(LvlhEndgame::default())).unwrap();
    assert_eq!(
        r.env.outcome,
        Some(GlobalOutcome::Capture),
        "expected capture from {start:.0} m, got {:?} at {:.1} m",
        r.env.outcome,
        r.env.range_bl()
    );
}

/// The cap must not slow down the short approach it was not meant to touch: at
/// 24 km the glide slope is already below `a_brake / 2n`, so the profile is
/// unchanged there apart from the cheaper, slower arrival the cap buys.
#[test]
fn the_coriolis_cap_does_not_make_the_close_approach_expensive() {
    let mut s = close_in_session();
    let r = handoff(&mut s, Some(LvlhEndgame::default())).unwrap();
    assert_eq!(r.env.outcome, Some(GlobalOutcome::Capture));
    assert!(
        r.env.dv[0] < 150.0,
        "24 km dock cost {:.1} m/s; it was 105 m/s before the cap and should not rise",
        r.env.dv[0]
    );
}
