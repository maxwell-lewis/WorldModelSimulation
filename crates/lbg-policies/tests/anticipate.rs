//! The ETA-driven Anticipate mode.

use lbg_orbital::consts::R_E;
use lbg_orbital::elements::{coe_to_rv, rv_to_coe, Coe};
use lbg_orbital::lvlh::LvlhFrame;
use lbg_orbital::{Vec6};
use lbg_policies::global::{GlobalGuardPolicy, GuardMode, OrbitalGuard, OrbitalGuardParams};
use std::f64::consts::PI;

const ALT: f64 = 400_000.0;
const INC: f64 = 51.6;

fn lady() -> Vec6 {
    coe_to_rv(&Coe::circular(R_E + ALT, INC.to_radians(), 0.4, 1.0))
}

fn near_lady(rho: [f64; 3], rho_dot: [f64; 3]) -> Vec6 {
    let f = LvlhFrame::from_state(&lady());
    f.to_eci(&Vec6::new(rho[0], rho[1], rho[2], rho_dot[0], rho_dot[1], rho_dot[2]))
}

fn on_ladys_ring(d_nu: f64) -> Vec6 {
    let c = Coe::circular(R_E + ALT, INC.to_radians(), 0.4, 1.0);
    coe_to_rv(&c.with_nu_offset(d_nu))
}

/// A Bandit part-way through a campaign: up on a 1 400 km drift ring, leading
/// Lady by 1.1 rad — almost exactly the phase its return transfer will consume.
///
/// Measured against the estimate: `eta = 9 801 s = 1.76` of Lady's periods,
/// inside `anticipate_on = 3.0`; range to Lady 7 656 km, far outside
/// `screen_on = 300 km`. Both properties are asserted below rather than
/// assumed.
fn mid_campaign_bandit() -> Vec6 {
    let c = Coe::circular(R_E + 1_400_000.0, INC.to_radians(), 0.4, 1.0);
    coe_to_rv(&c.with_nu_offset(1.1))
}

#[test]
fn anticipate_triggers_far_outside_screen_range() {
    let g = OrbitalGuard::new(OrbitalGuardParams::default()).unwrap();
    let x_l = lady();
    let x_b = mid_campaign_bandit();
    let x_g = near_lady([0.0, -2000.0, 0.0], [0.0, 0.0, 0.0]);

    let range = (lbg_orbital::pos(&x_b) - lbg_orbital::pos(&x_l)).norm();
    assert!(range > 300_000.0, "fixture must sit outside screen_on, got {range:.0} m");

    let _ = g.accel(&x_b, &x_l, &x_g, 0.0);
    assert_eq!(g.mode(), GuardMode::Anticipate, "eta = {:?}", g.eta());
}

/// Spawn geometry. Measured across the whole spawn box — phase 150-210 deg,
/// altitude 350-550 km — the estimate reads 3.74 to 4.99 of Lady's periods, so
/// every seeded episode starts on station. `lbg-env`'s
/// `guard_starts_each_episode_in_station_mode` depends on that margin.
#[test]
fn a_distant_antipodal_bandit_still_leaves_the_guard_on_station() {
    let g = OrbitalGuard::new(OrbitalGuardParams::default()).unwrap();
    let x_l = lady();
    let x_g = near_lady([0.0, -2000.0, 0.0], [0.0, 0.0, 0.0]);
    let _ = g.accel(&on_ladys_ring(PI), &x_l, &x_g, 0.0);
    assert_eq!(g.mode(), GuardMode::Station, "eta = {:?}", g.eta());
}

/// Read the Guard's published LVLH arrival bearing.
fn predicted_dir_lvlh(g: &OrbitalGuard) -> lbg_orbital::Vec3 {
    let d = g.describe();
    let v = d["predicted_dir_lvlh"].as_array().unwrap();
    lbg_orbital::Vec3::new(
        v[0].as_f64().unwrap(),
        v[1].as_f64().unwrap(),
        v[2].as_f64().unwrap(),
    )
}

#[test]
fn anticipate_drives_the_guard_toward_the_predicted_arrival() {
    let x_l = lady();
    let f = LvlhFrame::from_state(&x_l);
    let x_b = mid_campaign_bandit();

    // Two passes. `track_lvlh_point` clips **per axis**, and per-axis clipping
    // rotates a saturated command toward the cube corner — a Guard parked on
    // Lady would command `kp * 10 km = 1.0 m/s^2` per axis, ten times the
    // 0.05 clip, so its direction would say more about the clip than about the
    // bearing. So: one call to learn the bearing, then place the Guard 300 m
    // short of the lead point along it, where `kp * 300 = 0.03 m/s^2` is inside
    // the clip and the direction is preserved exactly.
    let g = OrbitalGuard::new(OrbitalGuardParams::default()).unwrap();
    let probe = near_lady([0.0, 0.0, 0.0], [0.0, 0.0, 0.0]);
    let _ = g.accel(&x_b, &x_l, &probe, 0.0);
    assert_eq!(g.mode(), GuardMode::Anticipate);
    let dir = predicted_dir_lvlh(&g);
    assert!((dir.norm() - 1.0).abs() < 1e-9, "bearing must be a unit vector: {dir:?}");

    let lead = OrbitalGuardParams::default().anticipate_lead;
    let rho = dir * (lead - 300.0);
    let x_g = near_lady([rho[0], rho[1], rho[2]], [0.0, 0.0, 0.0]);
    let u = g.accel(&x_b, &x_l, &x_g, 60.0);
    assert_eq!(g.mode(), GuardMode::Anticipate);

    let u_lvlh = f.accel_to_lvlh(&u);
    assert!(
        u_lvlh.norm() < 0.05,
        "fixture must stay inside the clip or the direction check is meaningless: {u_lvlh:?}"
    );
    assert!(
        u_lvlh.normalize().dot(&dir) > 0.999,
        "command {u_lvlh:?} should point along the predicted arrival {dir:?}"
    );
}

/// The whole point of `Anticipate` over `Screen` is that it commits to a point
/// further out, because there are hours to cover the distance rather than
/// minutes. Pin that the two modes really do use different leads.
#[test]
fn anticipate_holds_a_longer_lead_than_screen() {
    let p = OrbitalGuardParams::default();
    assert!(
        p.anticipate_lead > p.screen_lead,
        "anticipate_lead {} must exceed screen_lead {}",
        p.anticipate_lead,
        p.screen_lead
    );

    let x_l = lady();
    let f = LvlhFrame::from_state(&x_l);
    let x_b = mid_campaign_bandit();
    let g = OrbitalGuard::new(OrbitalGuardParams::default()).unwrap();
    let probe = near_lady([0.0, 0.0, 0.0], [0.0, 0.0, 0.0]);
    let _ = g.accel(&x_b, &x_l, &probe, 0.0);
    let dir = predicted_dir_lvlh(&g);

    // Park the Guard exactly on the *screen* lead point. In Anticipate the
    // command must still pull outward, toward the further point.
    let rho = dir * p.screen_lead;
    let x_g = near_lady([rho[0], rho[1], rho[2]], [0.0, 0.0, 0.0]);
    let u = f.accel_to_lvlh(&g.accel(&x_b, &x_l, &x_g, 60.0));
    assert_eq!(g.mode(), GuardMode::Anticipate);
    assert!(
        u.dot(&dir) > 0.0,
        "at the screen lead point, Anticipate must still push outward: {u:?}"
    );
}

#[test]
fn anticipate_hysteresis_does_not_chatter() {
    // Thresholds squeezed onto a single Bandit so the same state sits inside
    // `anticipate_on` but the return needs a much longer eta. One transition,
    // then stability.
    let mut p = OrbitalGuardParams::default();
    p.anticipate_on = 3.0;
    p.anticipate_off = 4.5;
    let g = OrbitalGuard::new(p).unwrap();
    let x_l = lady();
    let x_g = near_lady([0.0, -2000.0, 0.0], [0.0, 0.0, 0.0]);
    let x_b = mid_campaign_bandit();

    let mut modes = Vec::new();
    for k in 0..20 {
        let _ = g.accel(&x_b, &x_l, &x_g, k as f64 * 60.0);
        modes.push(g.mode());
    }
    let flips = modes.windows(2).filter(|w| w[0] != w[1]).count();
    assert!(flips <= 1, "mode flipped {flips} times: {modes:?}");
}

#[test]
fn disabling_anticipation_restores_the_three_mode_machine() {
    let mut p = OrbitalGuardParams::default();
    p.anticipate_on = 0.0;
    let g = OrbitalGuard::new(p).unwrap();
    let x_l = lady();
    let x_g = near_lady([0.0, -2000.0, 0.0], [0.0, 0.0, 0.0]);
    let _ = g.accel(&mid_campaign_bandit(), &x_l, &x_g, 0.0);
    assert_eq!(g.mode(), GuardMode::Station);
}

#[test]
fn range_always_beats_eta() {
    // Short eta AND close range: Engage wins, not Anticipate.
    let g = OrbitalGuard::new(OrbitalGuardParams::default()).unwrap();
    let x_l = lady();
    let x_g = near_lady([0.0, -2000.0, 0.0], [0.0, 0.0, 0.0]);
    let x_b = near_lady([40_000.0, 0.0, 0.0], [0.0, 0.0, 0.0]);
    let _ = g.accel(&x_b, &x_l, &x_g, 0.0);
    assert_eq!(g.mode(), GuardMode::Engage);
}

#[test]
fn describe_reports_the_eta_and_its_thresholds() {
    let g = OrbitalGuard::new(OrbitalGuardParams::default()).unwrap();
    let x_l = lady();
    let x_g = near_lady([0.0, -2000.0, 0.0], [0.0, 0.0, 0.0]);
    let _ = g.accel(&mid_campaign_bandit(), &x_l, &x_g, 0.0);
    let d = g.describe();
    assert_eq!(d["mode"], "anticipate");
    assert!(d["eta_s"].as_f64().unwrap() > 0.0);
    let alt = d["eta_drift_alt_km"].as_f64().unwrap();
    assert!((250.0..=1950.0).contains(&alt), "drift ring {alt} km outside the usable band");
    assert!(d["thresholds"]["anticipate_on_s"].as_f64().unwrap() > 0.0);
    assert!(
        d["thresholds"]["anticipate_off_s"].as_f64().unwrap()
            > d["thresholds"]["anticipate_on_s"].as_f64().unwrap()
    );
}

#[test]
fn a_bandit_on_ladys_own_ring_is_not_a_free_pass() {
    // Sanity on the estimate the mode machine reads: a co-orbital Bandit a
    // quarter-turn away is a real threat with a finite eta, not an infinity
    // that parks the Guard forever.
    let g = OrbitalGuard::new(OrbitalGuardParams::default()).unwrap();
    let x_l = lady();
    let x_g = near_lady([0.0, -2000.0, 0.0], [0.0, 0.0, 0.0]);
    let _ = g.accel(&on_ladys_ring(0.4), &x_l, &x_g, 0.0);
    assert!(g.eta().is_reachable(), "co-orbital gap must be reachable: {:?}", g.eta());
    let a_l = rv_to_coe(&x_l).a;
    assert!((g.eta().drift_a - a_l).abs() > 10_000.0);
}


use lbg_orbital::gravity::GravityModel;
use lbg_orbital::propagate::rk4_step;
use lbg_orbital::Vec3;

/// Fly the Bandit's minimum-time campaign, note where it actually ends up
/// relative to Lady, and ask each prediction mode for the bearing it expected.
///
/// The truth here is flown with the same profile the powered prediction
/// assumes, so this is a wiring test as much as an accuracy one: what it proves
/// is that the powered branch is reached and integrated correctly, and that
/// ballistic drift is nowhere near the same answer. Measuring the powered
/// branch against a Bandit flying something *other* than the assumed campaign
/// is the commander's job, not this test's — that gap is the `eta_masked_approach`
/// tactic.
#[test]
fn powered_prediction_beats_ballistic() {
    let x_l0 = lady();
    let x_b0 = mid_campaign_bandit();
    let x_g = near_lady([0.0, -2000.0, 0.0], [0.0, 0.0, 0.0]);

    // Truth: propagate the assumed campaign to its own arrival time.
    let plan = lbg_policies::eta::rendezvous_eta(
        &x_b0,
        &x_l0,
        0.05,
        R_E + 250_000.0,
        R_E + 1_950_000.0,
        24,
    );
    assert!(plan.is_reachable());

    let gravity = GravityModel { j2: true };
    let dt = 30.0;
    let a_b0 = rv_to_coe(&x_b0).a;
    let sign_out = if plan.drift_a >= a_b0 { 1.0 } else { -1.0 };
    let zero = Vec3::zeros();
    let (mut x_b, mut x_l) = (x_b0, x_l0);
    let mut best = f64::INFINITY;
    let mut truth_dir = Vec3::zeros();
    let steps = (plan.eta / dt) as usize;
    for k in 0..=steps {
        let d = lbg_orbital::pos(&x_b) - lbg_orbital::pos(&x_l);
        if d.norm() < best {
            best = d.norm();
            truth_dir = d.normalize();
        }
        if k < steps {
            let tau = k as f64 * dt;
            let s = if tau < plan.t_out {
                sign_out
            } else if tau < plan.t_out + plan.t_drift {
                0.0
            } else {
                -sign_out
            };
            let u = match (s, lbg_orbital::geometry::transverse_hat(&x_b)) {
                (0.0, _) | (_, None) => zero,
                (s, Some(th)) => th * (s * 0.05),
            };
            x_b = rk4_step(&x_b, &u, dt, &gravity);
            x_l = rk4_step(&x_l, &zero, dt, &gravity);
        }
    }

    let bearing = |powered: bool| {
        let mut p = OrbitalGuardParams::default();
        p.powered_predict = powered;
        let g = OrbitalGuard::new(p).unwrap();
        let _ = g.accel(&x_b0, &x_l0, &x_g, 0.0);
        let d = g.describe();
        let v = d["predicted_dir_eci"].as_array().unwrap();
        Vec3::new(
            v[0].as_f64().unwrap(),
            v[1].as_f64().unwrap(),
            v[2].as_f64().unwrap(),
        )
    };

    let err = |d: Vec3| d.dot(&truth_dir).clamp(-1.0, 1.0).acos().to_degrees();
    let (powered, ballistic) = (err(bearing(true)), err(bearing(false)));
    assert!(
        powered < ballistic,
        "powered bearing error {powered:.1} deg should beat ballistic {ballistic:.1} deg"
    );
}

#[test]
fn powered_prediction_falls_back_when_the_eta_is_unreachable() {
    // No assumed thrust means no campaign to propagate. The prediction must
    // degrade to ballistic rather than integrate a nonsense thrust profile.
    let mut p = OrbitalGuardParams::default();
    p.assumed_bandit_u_max = Some(0.0);
    let g = OrbitalGuard::new(p).unwrap();
    let x_g = near_lady([0.0, -2000.0, 0.0], [0.0, 0.0, 0.0]);
    let u = g.accel(&mid_campaign_bandit(), &lady(), &x_g, 0.0);
    assert!(u.iter().all(|v| v.is_finite()), "produced {u:?}");
    assert!(!g.eta().is_reachable());
    let d = g.describe();
    assert!(d["predicted_miss_m"].as_f64().unwrap().is_finite());
}

#[test]
fn powered_prediction_horizon_is_capped() {
    // A pathological estimate must not make the Guard integrate for hours.
    let mut p = OrbitalGuardParams::default();
    p.max_powered_orbits = 0.5;
    p.predict_dt = 30.0;
    let g = OrbitalGuard::new(p).unwrap();
    let x_g = near_lady([0.0, -2000.0, 0.0], [0.0, 0.0, 0.0]);
    let _ = g.accel(&mid_campaign_bandit(), &lady(), &x_g, 0.0);
    let t_go = g.describe()["predicted_t_go_s"].as_f64().unwrap();
    // 0.5 * 0.5 * T_L with T_L ~ 5554 s.
    assert!(t_go <= 0.5 * 0.5 * 5600.0 + 30.0, "t_go {t_go} exceeded the cap");
}

use lbg_policies::global::make_global_guard;
use serde_json::json;

#[test]
fn the_default_inner_policy_is_sentinel() {
    let p = OrbitalGuardParams::default();
    assert_eq!(p.inner, "sentinel");
    let g = OrbitalGuard::new(p).unwrap();
    assert_eq!(g.describe()["inner"]["name"], "sentinel");
}

#[test]
fn sentinel_global_gains_are_critically_damped_at_kilometre_scale() {
    let d = OrbitalGuard::new(OrbitalGuardParams::default()).unwrap().describe();
    let inner = &d["inner"];
    let get = |k: &str| inner[k].as_f64().unwrap();

    // Saturation scale: full clip at the block radius, not at 17 m.
    assert!(
        (get("u_clip") / get("kp_block") - 2000.0).abs() < 1.0,
        "block saturation at {} m",
        get("u_clip") / get("kp_block")
    );
    // Critical damping on both phases.
    for (kp, kv) in [("kp_block", "kv_block"), ("kp_int", "kv_int")] {
        let want = 2.0 * get(kp).sqrt();
        let got = get(kv);
        assert!(
            (got - want).abs() / want < 0.05,
            "{kv} = {got}, critical would be {want}"
        );
    }
    assert_eq!(get("r_block"), 2000.0);
    assert_eq!(get("engage_dist"), 8000.0);
}

/// Closed loop at global scale: the Guard, handed a Bandit parked 30 km out,
/// must converge on the block point and stay there rather than limit-cycle.
#[test]
fn sentinel_global_gains_hold_block_point() {
    let gravity = GravityModel { j2: true };
    let dt = 2.0;
    let g = OrbitalGuard::new(OrbitalGuardParams::default()).unwrap();

    let mut x_l = lady();
    // 30 km out: inside engage_on = 50 km, outside engage_dist = 8 km, so the
    // inner policy is in its block phase throughout. The offset is *along
    // track*, the only drift-free one: a radial offset with zero relative
    // velocity is a different-energy orbit and walks away at ~3nx per second,
    // which over this run leaves engage range entirely.
    let mut x_b = near_lady([0.0, 30_000.0, 0.0], [0.0, 0.0, 0.0]);
    let mut x_g = near_lady([0.0, -2000.0, 0.0], [0.0, 0.0, 0.0]);
    let zero = Vec3::zeros();

    let mut errs = Vec::new();
    for k in 0..1500 {
        let u = g.accel(&x_b, &x_l, &x_g, k as f64 * dt);
        x_g = rk4_step(&x_g, &u, dt, &gravity);
        x_b = rk4_step(&x_b, &zero, dt, &gravity);
        x_l = rk4_step(&x_l, &zero, dt, &gravity);

        let bl = lbg_orbital::pos(&x_b) - lbg_orbital::pos(&x_l);
        let target = lbg_orbital::pos(&x_l) + bl.normalize() * 2000.0;
        errs.push((lbg_orbital::pos(&x_g) - target).norm());
    }
    assert_eq!(g.mode(), GuardMode::Engage, "fixture must stay in engage");

    let settled: f64 =
        errs[1200..].iter().sum::<f64>() / (errs.len() - 1200) as f64;
    assert!(settled < 400.0, "settled {settled:.0} m from the block point");

    // Not limit-cycling: the spread over the settled window is small next to
    // the block radius.
    let hi = errs[1200..].iter().cloned().fold(f64::MIN, f64::max);
    let lo = errs[1200..].iter().cloned().fold(f64::MAX, f64::min);
    assert!(hi - lo < 300.0, "block error swings {:.0} m", hi - lo);
}

#[test]
fn an_explicit_inner_policy_still_overrides_the_default() {
    let g = make_global_guard("orbital", &json!({"inner": "lqdg_defender"})).unwrap();
    assert_eq!(g.describe()["inner"]["name"], "lqdg_defender");
}
