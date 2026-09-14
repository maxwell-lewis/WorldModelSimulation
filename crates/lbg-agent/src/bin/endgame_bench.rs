//! Head-to-head for the two terminal controllers, against Guards of different
//! strength.
//!
//! The question this exists to answer is not "does the model planner dock" —
//! both controllers dock against the shipped Guard. It is whether docking
//! against *that* Guard means anything. A Guard that never gets in the way
//! cannot distinguish a planner that models it from one that ignores it, so the
//! bench runs a stronger Guard alongside the default one and reports both.
//!
//! ```text
//! cargo run --release -p lbg-agent --bin endgame-bench -- --episodes 5
//! ```

use lbg_agent::bandit::{BanditPolicy, LvlhEndgame};
use lbg_agent::worldmodel::{GuardNet, ModelEndgame, ModelEndgameConfig};
use lbg_env::global::{GlobalEnv, GlobalEnvConfig, GlobalOutcome};
use serde_json::json;

/// Start ranges, m. Spread across the analytic controller's measured envelope.
const RANGES_KM: [f64; 3] = [5.0, 15.0, 30.0];

struct GuardSetup {
    name: &'static str,
    params: serde_json::Value,
    /// Guard thrust limit, m/s^2. `None` = the Bandit's.
    guard_u_max: Option<f64>,
    /// Contact radius that counts as an intercept, m.
    r_intercept: f64,
}

fn guards() -> Vec<GuardSetup> {
    vec![
        GuardSetup {
            name: "default",
            params: json!({}),
            guard_u_max: None,
            r_intercept: 1.0,
        },
        // A Guard that actually contests the corridor: engages three times
        // further out, blocks four times closer to Lady, and switches to
        // pursuit at a quarter of the range. Same law, same thrust — only the
        // gains and thresholds say it should be taken seriously.
        GuardSetup {
            name: "strong",
            guard_u_max: None,
            r_intercept: 1.0,
            params: json!({
                "engage_on": 150_000.0,
                "engage_off": 200_000.0,
                "screen_on": 300_000.0,
                "screen_off": 500_000.0,
                "inner": "sentinel",
                "inner_params": {
                    "r_block": 500.0,
                    "engage_dist": 2_000.0,
                    "kp_block": 1.0e-4,
                    "kv_block": 2.0e-2,
                    "kp_int": 4.0e-4,
                    "kv_int": 4.0e-2,
                    "t_go_max": 120.0,
                },
            }),
        },
        // A Guard that can actually win. Two changes of kind, not of degree:
        // twice the Bandit's thrust, and a 25 m contact radius instead of 1 m —
        // the same radius the Bandit needs for a dock. With symmetric thrust and
        // a metre of contact required, no gain setting makes interception
        // reachable, which is what the first two rows of this bench measure.
        GuardSetup {
            name: "lethal",
            guard_u_max: Some(0.10),
            r_intercept: 25.0,
            params: json!({
                "engage_on": 150_000.0,
                "engage_off": 200_000.0,
                "screen_on": 300_000.0,
                "screen_off": 500_000.0,
                "inner": "sentinel",
                "inner_params": {
                    "r_block": 500.0,
                    "engage_dist": 20_000.0,
                    "kp_block": 1.0e-4,
                    "kv_block": 2.0e-2,
                    "kp_int": 4.0e-4,
                    "kv_int": 4.0e-2,
                    "t_go_max": 300.0,
                },
            }),
        },
    ]
}

struct Row {
    captures: usize,
    intercepts: usize,
    others: usize,
    closest: Vec<f64>,
    /// Closest the Guard ever got to the Bandit. The column that decides
    /// whether any of the others mean anything: a Guard that never closes
    /// cannot be modelled well or badly, only ignored.
    closest_gb: Vec<f64>,
    dv: Vec<f64>,
    guard_dv: Vec<f64>,
    secs: Vec<f64>,
}

impl Row {
    fn new() -> Self {
        Self {
            captures: 0,
            intercepts: 0,
            others: 0,
            closest: vec![],
            closest_gb: vec![],
            dv: vec![],
            guard_dv: vec![],
            secs: vec![],
        }
    }
    fn mean(v: &[f64]) -> f64 {
        if v.is_empty() {
            f64::NAN
        } else {
            v.iter().sum::<f64>() / v.len() as f64
        }
    }
}

fn env_for(range_km: f64, seed: u64, g: &GuardSetup) -> GlobalEnv {
    let mut cfg = GlobalEnvConfig::default();
    let deg = (range_km * 1000.0 / 6_778_000.0f64).to_degrees();
    cfg.init.bandit_phase_deg = (deg, deg);
    cfg.init.bandit_alt_km = (400.0, 400.0);
    cfg.init.bandit_inc_offset_deg = 0.0;
    cfg.init.bandit_raan_offset_deg = 0.0;
    cfg.init.guard_range_km = (2.0, 12.0);
    cfg.t_max = Some(8_000.0);
    cfg.guard_params = g.params.clone();
    cfg.guard_u_max = g.guard_u_max;
    cfg.r_intercept = g.r_intercept;
    let mut env = GlobalEnv::new(cfg).expect("guard config must be valid");
    env.reset(seed);
    env
}

fn fly(env: &mut GlobalEnv, policy: &dyn BanditPolicy) {
    while !env.done {
        let u = policy.accel(&env.x_b, &env.x_l, &env.x_g, env.t);
        env.step(&u);
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let episodes: u64 = args
        .iter()
        .position(|a| a == "--episodes")
        .and_then(|i| args.get(i + 1))
        .and_then(|v| v.parse().ok())
        .unwrap_or(5);
    let model_path = args
        .iter()
        .position(|a| a == "--model")
        .and_then(|i| args.get(i + 1).cloned())
        .unwrap_or_else(|| "train/checkpoints/endgame_guard.json".to_string());

    let net = GuardNet::load(&model_path).expect("model must be built");
    println!(
        "model {model_path}  (held-out RMS {:.1}% of u_max)\n",
        net.val_rms_frac_umax() * 100.0
    );

    println!(
        "{:<8} {:<9} {:<7} {:>8} {:>10} {:>11} {:>9} {:>9} {:>7}",
        "guard", "policy", "start", "capture", "closest_m", "guard_gap_m", "dv_m/s",
        "guard_dv", "t_s"
    );

    for g in guards() {
        for range_km in RANGES_KM {
            for policy_name in ["analytic", "model"] {
                let mut row = Row::new();
                for seed in 0..episodes {
                    let mut env = env_for(range_km, 1000 + seed, &g);
                    let mm = {
                        let a = lbg_orbital::rv_to_coe(&env.x_l).a;
                        (lbg_orbital::consts::MU / a.powi(3)).sqrt()
                    };
                    let analytic = LvlhEndgame::default();
                    let planner = ModelEndgame::new(
                        net.clone(),
                        mm,
                        ModelEndgameConfig::default(),
                        seed,
                    )
                    .unwrap();
                    let policy: &dyn BanditPolicy = if policy_name == "model" {
                        &planner
                    } else {
                        &analytic
                    };

                    let mut closest = f64::INFINITY;
                    let mut closest_gb = f64::INFINITY;
                    while !env.done {
                        closest = closest.min(env.range_bl());
                        closest_gb = closest_gb.min(env.range_gb());
                        let u = policy.accel(&env.x_b, &env.x_l, &env.x_g, env.t);
                        env.step(&u);
                    }
                    closest = closest.min(env.range_bl());
                    closest_gb = closest_gb.min(env.range_gb());

                    match env.outcome {
                        Some(GlobalOutcome::Capture) => row.captures += 1,
                        Some(GlobalOutcome::Intercept) => row.intercepts += 1,
                        _ => row.others += 1,
                    }
                    row.closest.push(closest);
                    row.closest_gb.push(closest_gb);
                    row.dv.push(env.dv[0]);
                    row.guard_dv.push(env.dv[2]);
                    row.secs.push(env.t);
                }
                println!(
                    "{:<8} {:<9} {:<7} {:>4}/{:<3} {:>10.1} {:>11.0} {:>9.1} {:>9.1} \
                     {:>7.0}  intercepted {}, other {}",
                    g.name,
                    policy_name,
                    format!("{range_km:.0} km"),
                    row.captures,
                    episodes,
                    Row::mean(&row.closest),
                    Row::mean(&row.closest_gb),
                    Row::mean(&row.dv),
                    Row::mean(&row.guard_dv),
                    Row::mean(&row.secs),
                    row.intercepts,
                    row.others,
                );
            }
        }
    }
    let _ = fly;
}
