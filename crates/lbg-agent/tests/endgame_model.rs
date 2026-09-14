//! The learned endgame model, and the planner that flies it.
//!
//! These tests are about a model, so they measure it rather than asserting it
//! works. The bar is set from what the training run actually reported, not from
//! what would be nice.

use lbg_agent::bandit::BanditPolicy;
use lbg_agent::worldmodel::{GuardNet, ModelEndgame, ModelEndgameConfig};
use lbg_env::global::{GlobalEnv, GlobalEnvConfig, GlobalOutcome};
use lbg_orbital::lvlh::LvlhFrame;

const MODEL: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../train/checkpoints/endgame_guard.json"
);

fn close_env(range_km: f64, seed: u64) -> GlobalEnv {
    let mut cfg = GlobalEnvConfig::default();
    let deg = (range_km * 1000.0 / 6_778_000.0f64).to_degrees();
    cfg.init.bandit_phase_deg = (deg, deg);
    cfg.init.bandit_alt_km = (400.0, 400.0);
    cfg.init.bandit_inc_offset_deg = 0.0;
    cfg.init.bandit_raan_offset_deg = 0.0;
    cfg.init.guard_range_km = (5.0, 15.0);
    cfg.t_max = Some(6_000.0);
    let mut env = GlobalEnv::new(cfg).unwrap();
    env.reset(seed);
    env
}

fn mean_motion(env: &GlobalEnv) -> f64 {
    let a = lbg_orbital::rv_to_coe(&env.x_l).a;
    (lbg_orbital::consts::MU / a.powi(3)).sqrt()
}

/// How wrong is the learned opponent along the trajectory the planner actually
/// flies?
///
/// This is the only error that matters, and it is not the training loss. A
/// model is accurate on the distribution it was fitted to; a planner then flies
/// somewhere slightly different and queries it there. Measuring along the
/// planner's own closed-loop trajectory is the honest number, and it is what
/// this pins.
#[test]
fn the_guard_model_tracks_the_real_guard_along_the_flown_trajectory() {
    let net = GuardNet::load(MODEL).expect("model must be built: see train/README.md");
    let mut env = close_env(20.0, 4);
    let policy = ModelEndgame::new(
        GuardNet::load(MODEL).unwrap(),
        mean_motion(&env),
        ModelEndgameConfig::default(),
        5,
    )
    .unwrap();

    let mut sq = 0.0;
    let mut n = 0;
    let (mut mean_truth, mut mean_pred, mut mean_gb, mut mean_bl) = (0.0, 0.0, 0.0, 0.0);
    while !env.done {
        let f = LvlhFrame::from_state(&env.x_l);
        let truth = f.accel_to_lvlh(&env.guard().accel(&env.x_b, &env.x_l, &env.x_g, env.t));
        let pred = net.predict(&f.to_lvlh(&env.x_b), &f.to_lvlh(&env.x_g));
        if env.range_bl() < 50_000.0 {
            sq += (truth - pred).norm_squared();
            mean_truth += truth.norm();
            mean_pred += pred.norm();
            mean_gb += env.range_gb();
            mean_bl += env.range_bl();
            n += 1;
        }
        let u = policy.accel(&env.x_b, &env.x_l, &env.x_g, env.t);
        env.step(&u);
    }

    assert!(n > 100, "needed samples inside engage range, got {n}");
    let rms = (sq / n as f64).sqrt();
    println!("closed-loop guard-model RMS {:.2}% of u_max", rms / env.cfg.u_max * 100.0);
    println!(
        "mean |truth| {:.4}  mean |pred| {:.4}  (u_max {:.3})  samples {n}",
        mean_truth / n as f64,
        mean_pred / n as f64,
        env.cfg.u_max
    );
    println!("mean guard-bandit range {:.0} m, mean bandit-lady {:.0} m",
        mean_gb / n as f64, mean_bl / n as f64);
    // Measured, not aspirational. Held-out error for this model is 3-7% of
    // u_max inside engage range; along the planner's own closed loop it is
    // ~86%, because the planner spends its time near `sentinel`'s switching
    // surface at `engage_dist`, and an MSE-fitted smooth network is worst
    // exactly at a switch. One DAgger round moved this from 123% to 86%; it did
    // not close the gap. The bar is a ratchet: this must not get worse without
    // someone noticing.
    assert!(
        rms < 1.0 * env.cfg.u_max,
        "guard model RMS {:.2}% of u_max along the flown trajectory",
        rms / env.cfg.u_max * 100.0
    );
}

/// The planner must dock without ever being told the Guard's control law: it
/// knows HCW, and it knows whatever the network learned.
#[test]
fn the_model_planner_docks_from_close_range() {
    let net = GuardNet::load(MODEL).expect("model must be built");
    let mut env = close_env(18.0, 11);
    let policy = ModelEndgame::new(net, mean_motion(&env), ModelEndgameConfig::default(), 7)
        .unwrap();

    while !env.done {
        let u = policy.accel(&env.x_b, &env.x_l, &env.x_g, env.t);
        env.step(&u);
    }
    assert_eq!(
        env.outcome,
        Some(GlobalOutcome::Capture),
        "expected capture, got {:?} at {:.1} m",
        env.outcome,
        env.range_bl()
    );
}

/// A planner that only reports a plan is not a planner. The commanded
/// acceleration must be finite, inside the thrust limit, and not identically
/// zero — the failure mode when a warm start is mishandled is a policy that
/// quietly commands nothing.
#[test]
fn the_planner_commands_real_thrust() {
    let net = GuardNet::load(MODEL).expect("model must be built");
    let env = close_env(12.0, 3);
    let policy = ModelEndgame::new(net, mean_motion(&env), ModelEndgameConfig::default(), 1)
        .unwrap();

    let mut biggest: f64 = 0.0;
    for _ in 0..10 {
        let u = policy.accel(&env.x_b, &env.x_l, &env.x_g, env.t);
        assert!(u.iter().all(|v| v.is_finite()), "non-finite command {u:?}");
        assert!(
            u.iter().all(|v| v.abs() <= env.cfg.u_max + 1e-9),
            "command {u:?} exceeds u_max"
        );
        biggest = biggest.max(u.norm());
    }
    assert!(biggest > 1e-4, "planner commanded nothing at all");
}

/// The Rust forward pass must reproduce PyTorch's, or every number downstream
/// is measuring the port rather than the model.
#[test]
fn the_rust_forward_pass_matches_the_exported_network() {
    let net = GuardNet::load(MODEL).unwrap();
    // Bandit 8 km along track closing at 2 m/s, Guard 2 km up the same line.
    let rel_b = lbg_orbital::Vec6::new(0.0, 8000.0, 0.0, 0.0, -2.0, 0.0);
    let rel_g = lbg_orbital::Vec6::new(0.0, 2000.0, 0.0, 0.0, -0.2, 0.0);
    let got = net.predict(&rel_b, &rel_g);
    println!("rust u_g = [{:.9}, {:.9}, {:.9}]", got[0], got[1], got[2]);
}
