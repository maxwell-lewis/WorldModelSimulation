//! Tests for the whole-planet game loop.

use lbg_dynamics::Vec3;
use lbg_env::global::{GlobalEnv, GlobalEnvConfig, GlobalOutcome};
use lbg_orbital::consts::R_E;
use lbg_orbital::elements::rv_to_coe;
use lbg_orbital::{altitude, pos, Vec6};

fn env() -> GlobalEnv {
    GlobalEnv::new(GlobalEnvConfig::default()).unwrap()
}

/// A short-clock env, so timeout tests do not run three full orbits.
fn short_env(t_max: f64) -> GlobalEnv {
    GlobalEnv::new(GlobalEnvConfig { t_max: Some(t_max), ..Default::default() }).unwrap()
}

#[test]
fn bandit_spawns_on_the_far_side_of_the_planet() {
    let mut e = env();
    for seed in 0..25 {
        let (x_b, x_l, _) = e.reset(seed);
        let sep = (pos(&x_b) - pos(&x_l)).norm();
        assert!(
            sep > 1.0e7,
            "seed {seed}: bandit only {sep:.0} m from Lady; expected the far side of the planet"
        );
        // The straight-line chord through the planet for a 400 km orbit is
        // about 13 550 km; the phase spread keeps us near that.
        assert!(sep < 1.4e7, "seed {seed}: separation {sep:.0} m is impossibly large");
    }
}

#[test]
fn spawns_are_inside_the_altitude_band() {
    let mut e = env();
    let lim = e.limits();
    for seed in 0..25 {
        let (x_b, x_l, x_g) = e.reset(seed);
        for (name, x) in [("bandit", x_b), ("lady", x_l), ("guard", x_g)] {
            let a = altitude(&x);
            assert!(
                a > lim.min_alt && a < lim.max_alt,
                "seed {seed}: {name} altitude {a:.0} m outside the band"
            );
        }
        assert!(
            lbg_orbital::perigee_altitude(&x_b) > lim.min_alt,
            "seed {seed}: bandit starts on an orbit that dips below the floor"
        );
    }
}

#[test]
fn guard_spawns_near_lady() {
    let mut e = env();
    for seed in 0..25 {
        let (_, x_l, x_g) = e.reset(seed);
        let d = (pos(&x_g) - pos(&x_l)).norm();
        assert!((900.0..=21_000.0).contains(&d), "seed {seed}: guard {d:.0} m from Lady");
    }
}

#[test]
fn reset_is_deterministic_for_a_seed() {
    let mut a = env();
    let mut b = env();
    let sa = a.reset(1234);
    let sb = b.reset(1234);
    assert_eq!(sa.0, sb.0);
    assert_eq!(sa.1, sb.1);
    assert_eq!(sa.2, sb.2);
    assert_ne!(a.reset(1235).0, sa.0, "different seeds must give different starts");
}

#[test]
fn rollouts_are_bit_identical_for_a_seed() {
    let run = || {
        let mut e = short_env(400.0);
        e.reset(77);
        let mut last = Vec6::zeros();
        let mut k = 0;
        while !e.done {
            let u = Vec3::new(0.01, -0.005, 0.002);
            last = e.step(&u).x_b;
            k += 1;
        }
        (last, k, e.dv)
    };
    assert_eq!(run(), run());
}

#[test]
fn lady_holds_her_circular_orbit() {
    let mut e = short_env(2000.0);
    e.reset(5);
    let alt0 = altitude(&e.x_l);
    while !e.done {
        e.step(&Vec3::zeros());
    }
    let alt1 = altitude(&e.x_l);
    // J2 makes the osculating altitude breathe by a few km; it must not drift
    // away entirely.
    assert!((alt1 - alt0).abs() < 20_000.0, "Lady drifted {:.0} m in altitude", alt1 - alt0);
    assert_eq!(e.dv[1], 0.0, "Lady must never thrust");
}

#[test]
fn a_passive_bandit_times_out() {
    let mut e = short_env(600.0);
    e.reset(9);
    while !e.done {
        e.step(&Vec3::zeros());
    }
    assert_eq!(e.outcome, Some(GlobalOutcome::Timeout));
}

#[test]
fn dropping_below_the_floor_ends_the_episode() {
    let mut e = short_env(600.0);
    e.reset(3);
    // Teleport the bandit onto a sub-floor orbit. The hard bound is the
    // backstop for a craft that arrives too low to be saved.
    let mut c = rv_to_coe(&e.x_b);
    c.a = R_E + 150_000.0;
    c.e = 0.0;
    e.x_b = lbg_orbital::coe_to_rv(&c);
    let r = e.step(&Vec3::zeros());
    assert_eq!(r.outcome, Some(GlobalOutcome::BanditDeorbit));
}

#[test]
fn climbing_above_the_ceiling_ends_the_episode() {
    let mut e = short_env(600.0);
    e.reset(3);
    let mut c = rv_to_coe(&e.x_b);
    c.a = R_E + 2_500_000.0;
    c.e = 0.0;
    e.x_b = lbg_orbital::coe_to_rv(&c);
    let r = e.step(&Vec3::zeros());
    assert_eq!(r.outcome, Some(GlobalOutcome::BanditEscape));
}

#[test]
fn the_altitude_filter_stops_a_bandit_thrusting_straight_down() {
    let mut e = short_env(600.0);
    e.reset(3);
    // Put the bandit inside the soft band and command maximum inward thrust.
    let mut c = rv_to_coe(&e.x_b);
    c.a = R_E + 220_000.0;
    c.e = 0.0;
    e.x_b = lbg_orbital::coe_to_rv(&c);

    let r_hat = pos(&e.x_b).normalize();
    let r = e.step(&(-1.0 * r_hat));
    assert!(
        r.u_b.dot(&r_hat) > 0.0,
        "inside the band the applied command must point outward, got {:?}",
        r.u_b
    );
    assert_ne!(r.outcome, Some(GlobalOutcome::BanditDeorbit));
}

#[test]
fn guard_contact_is_an_intercept() {
    let mut e = short_env(600.0);
    e.reset(11);
    // Park the guard exactly on the bandit.
    e.x_g = e.x_b;
    let r = e.step(&Vec3::zeros());
    assert_eq!(r.outcome, Some(GlobalOutcome::Intercept));
}

#[test]
fn dwelling_at_lady_is_a_capture() {
    let cfg = GlobalEnvConfig { t_max: Some(600.0), ..Default::default() };
    let dock_time = cfg.dock_time;
    let dt = cfg.dt;
    let mut e = GlobalEnv::new(cfg).unwrap();
    e.reset(13);
    // Co-locate the bandit with Lady and push the guard far away so it cannot
    // interfere.
    e.x_b = e.x_l;
    let mut far = rv_to_coe(&e.x_g);
    far.a = R_E + 1_500_000.0;
    far.e = 0.0;
    e.x_g = lbg_orbital::coe_to_rv(&far);

    let mut outcome = None;
    for _ in 0..((dock_time / dt) as usize + 5) {
        if e.done {
            break;
        }
        outcome = e.step(&Vec3::zeros()).outcome;
    }
    assert_eq!(outcome, Some(GlobalOutcome::Capture), "dwell was {:.1} s", e.dwell);
}

#[test]
fn a_fly_by_does_not_dock() {
    // Dwell rules mean touching the sphere is not enough. Give the bandit a
    // large relative velocity through Lady's position and confirm no capture.
    let mut e = short_env(300.0);
    e.reset(17);
    e.x_b = e.x_l;
    e.x_b[3] += 50.0; // 50 m/s straight through
    let mut far = rv_to_coe(&e.x_g);
    far.a = R_E + 1_500_000.0;
    far.e = 0.0;
    e.x_g = lbg_orbital::coe_to_rv(&far);

    for _ in 0..30 {
        if e.done {
            break;
        }
        e.step(&Vec3::zeros());
    }
    assert_ne!(e.outcome, Some(GlobalOutcome::Capture));
}

#[test]
fn delta_v_is_billed_for_the_command_actually_applied() {
    let mut e = short_env(20.0);
    e.reset(21);
    let steps = 10;
    for _ in 0..steps {
        // Requested well past the clip; only u_max per axis should be billed.
        e.step(&Vec3::new(10.0, 0.0, 0.0));
    }
    let expected = e.cfg.u_max * e.cfg.dt * steps as f64;
    assert!((e.dv[0] - expected).abs() < 1e-9, "billed {} vs {}", e.dv[0], expected);
}

#[test]
fn guard_starts_each_episode_in_station_mode() {
    let mut e = short_env(60.0);
    e.reset(2);
    // Drive it into engage on the first episode.
    e.x_b = e.x_l;
    e.step(&Vec3::zeros());
    assert_eq!(e.guard().describe()["mode"], "engage");
    // A fresh episode must not inherit that.
    e.reset(3);
    e.step(&Vec3::zeros());
    assert_eq!(e.guard().describe()["mode"], "station");
}

/// Signed in-plane phase of the Bandit relative to Lady, radians in (-pi, pi],
/// measured about Lady's orbit normal.
fn signed_phase(e: &GlobalEnv) -> f64 {
    let l = pos(&e.x_l);
    let b = pos(&e.x_b);
    let h = l.cross(&lbg_orbital::vel(&e.x_l)).normalize();
    let lh = l.normalize();
    let bh = b.normalize();
    lh.cross(&bh).dot(&h).atan2(lh.dot(&bh))
}

#[test]
fn retrograde_thrust_lowers_the_orbit_and_speeds_the_bandit_up() {
    // The mechanism the whole scenario rests on: burning retrograde drops the
    // Bandit into a lower, faster orbit, which is how it works off a 180-degree
    // phase gap. Asserted as a change in the *relative drift rate*, because the
    // unsigned angular gap near 180 degrees first widens before it closes,
    // depending on which way round the Bandit started.
    let mut e = GlobalEnv::new(GlobalEnvConfig {
        t_max: Some(2000.0),
        j2: false,
        ..Default::default()
    })
    .unwrap();
    e.reset(31);

    let n_l = lbg_orbital::consts::mean_motion(rv_to_coe(&e.x_l).a);
    let a0 = rv_to_coe(&e.x_b).a;
    let drift0 = lbg_orbital::consts::mean_motion(a0) - n_l;

    while !e.done {
        let v_hat = lbg_orbital::vel(&e.x_b).normalize();
        e.step(&(-1.0 * e.cfg.u_max * v_hat));
    }

    let a1 = rv_to_coe(&e.x_b).a;
    let drift1 = lbg_orbital::consts::mean_motion(a1) - n_l;

    assert!(a1 < a0 - 10_000.0, "retrograde burn must lower the orbit: {a0:.0} -> {a1:.0} m");
    assert!(
        drift1 > drift0 + 1e-6,
        "lower orbit must drift faster relative to Lady: {drift0:.3e} -> {drift1:.3e} rad/s"
    );
    assert!(signed_phase(&e).is_finite());
}

#[test]
fn phasing_is_feasible_within_the_default_clock() {
    // Guards the balance of the scenario. Working off a 180 degree gap means
    // sitting in a different orbit and waiting for the drift; the fastest
    // *downward* option is the altitude floor itself. If the default clock is
    // ever shortened below that, the game becomes unwinnable by phasing and
    // this test says so instead of leaving it to be discovered by a planner
    // that never captures.
    let mut e = GlobalEnv::new(GlobalEnvConfig::default()).unwrap();
    e.reset(1);
    let lim = e.limits();

    let n_lady = lbg_orbital::consts::mean_motion(rv_to_coe(&e.x_l).a);
    let n_floor = lbg_orbital::consts::mean_motion(R_E + lim.min_alt);
    let n_ceil = lbg_orbital::consts::mean_motion(R_E + lim.max_alt);

    let t_low = std::f64::consts::PI / (n_floor - n_lady);
    let t_high = std::f64::consts::PI / (n_lady - n_ceil);

    assert!(
        t_low < e.t_max,
        "floor-limited phasing needs {t_low:.0} s but the clock is only {:.0} s",
        e.t_max
    );
    // Climbing is the faster half of the band, which is the interesting
    // consequence of putting the floor much closer to Lady than the ceiling.
    assert!(t_high < t_low, "the ceiling should be the faster way round: {t_high:.0} vs {t_low:.0} s");
}

#[test]
fn a_sustained_deorbit_burn_is_arrested_above_the_floor() {
    // Hold maximum retrograde thrust for the whole episode. The perigee clamp
    // must catch it: the Bandit ends up parked just above the band rather than
    // deorbiting, and the hard termination never has to fire.
    let mut e = GlobalEnv::new(GlobalEnvConfig {
        t_max: Some(6000.0),
        j2: false,
        ..Default::default()
    })
    .unwrap();
    e.reset(31);
    let lim = e.limits();

    while !e.done {
        let v_hat = lbg_orbital::vel(&e.x_b).normalize();
        e.step(&(-1.0 * e.cfg.u_max * v_hat));
    }

    assert_eq!(
        e.outcome,
        Some(GlobalOutcome::Timeout),
        "the floor should arrest the burn, not terminate the episode"
    );
    let peri = lbg_orbital::perigee_altitude(&e.x_b);
    assert!(
        peri > lim.min_alt,
        "perigee fell to {peri:.0} m, below the {:.0} m floor",
        lim.min_alt
    );
    assert!(
        altitude(&e.x_b) > lim.min_alt,
        "altitude {:.0} m fell below the floor",
        altitude(&e.x_b)
    );
}

#[test]
fn config_validation_rejects_a_broken_altitude_band() {
    let bad = GlobalEnvConfig { min_altitude_km: 900.0, max_altitude_km: 400.0, ..Default::default() };
    assert!(GlobalEnv::new(bad).is_err());
    let bad_dt = GlobalEnvConfig { dt: 0.0, ..Default::default() };
    assert!(GlobalEnv::new(bad_dt).is_err());
}
