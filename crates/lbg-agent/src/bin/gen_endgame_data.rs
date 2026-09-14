//! Training data for the endgame world model.
//!
//! The model to be learned is `û_g(state)`: the Guard's commanded acceleration
//! as a function of the relative state, in **Lady's LVLH frame**. That frame is
//! the whole point — it is the frame the Guard's own `LvlhAdapter` hands its
//! inner policy, the frame the planner propagates in, and the frame the local
//! game's HCW dynamics are written in. Learning in it means the model is
//! directly usable by a planner that knows the physics but not the opponent.
//!
//! What is *not* learned is the physics. Bandit and Lady move under HCW, which
//! is exact and free; the only unknown is the opponent. That is the v2
//! "physics-informed" split from the local game, carried over.
//!
//! Sampling matters more than volume here. The states that decide an episode
//! are the ones on an approach corridor, not uniform noise in a box, so this
//! flies real approaches: a glide slope toward Lady from a randomised start,
//! with the thrust perturbed every few steps so the trajectory bundle covers
//! the neighbourhood a planner would actually search over.
//!
//! That is only the first round. A model fitted to the analytic controller's
//! trajectories is accurate where that controller flies, and the *planner*
//! flies somewhere else — measured, the error along the planner's own closed
//! loop was 108% of `u_max` against 6-11% in training. So `--policy model`
//! re-generates the data with the planner itself at the controls, which is the
//! DAgger step: aggregate on the distribution the model will actually be
//! queried on, and retrain on the union.
//!
//! ```text
//! cargo run --release -p lbg-agent --bin gen-endgame-data -- \
//!     --episodes 400 --out train/data_endgame/endgame.jsonl
//! ```

use lbg_agent::bandit::{BanditPolicy, LvlhEndgame};
use lbg_agent::worldmodel::{GuardNet, ModelEndgame, ModelEndgameConfig};
use lbg_env::global::{GlobalEnv, GlobalEnvConfig};
use lbg_orbital::lvlh::LvlhFrame;
use lbg_orbital::{Vec3, Vec6};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use std::io::Write;

/// Widest Bandit-Lady range a sample is taken at, m. The handoff envelope
/// measured for the analytic controller is about 200 km; the model has to cover
/// the same ground or it cannot replace it.
const MAX_RANGE_M: f64 = 220_000.0;

/// One recorded pair: the relative state, and what the Guard did about it.
#[derive(serde::Serialize)]
struct Sample {
    /// 18 values: Bandit, Lady, Guard, each `[rx, ry, rz, vx, vy, vz]` in
    /// Lady's LVLH frame. Lady's own six are exactly zero by construction and
    /// are kept anyway, so the vector matches the local game's state layout.
    s: Vec<f64>,
    /// Guard acceleration in the same frame, m/s^2.
    u_g: [f64; 3],
    /// Bandit-Lady range, m. Diagnostics only.
    range: f64,
}

fn lvlh_state(f: &LvlhFrame, x: &Vec6) -> [f64; 6] {
    let r = f.to_lvlh(x);
    [r[0], r[1], r[2], r[3], r[4], r[5]]
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let get = |name: &str, default: &str| -> String {
        args.iter()
            .position(|a| a == name)
            .and_then(|i| args.get(i + 1))
            .cloned()
            .unwrap_or_else(|| default.to_string())
    };
    let episodes: u64 = get("--episodes", "400").parse().expect("--episodes");
    let seed: u64 = get("--seed", "90000").parse().expect("--seed");
    let out = get("--out", "train/data_endgame/endgame.jsonl");
    // "glide" flies the analytic controller; "model" flies the CEM planner over
    // an existing model, which is what makes the second round on-distribution.
    let policy_kind = get("--policy", "glide");
    let model_path = get("--model", "train/checkpoints/endgame_guard.json");
    let net = if policy_kind == "model" {
        Some(GuardNet::load(&model_path).expect("--model must point at a trained model"))
    } else {
        None
    };

    if let Some(dir) = std::path::Path::new(&out).parent() {
        std::fs::create_dir_all(dir).expect("cannot create output directory");
    }
    let mut file = std::io::BufWriter::new(std::fs::File::create(&out).expect("cannot open output"));

    let mut written = 0usize;
    for ep in 0..episodes {
        let mut rng = ChaCha8Rng::seed_from_u64(seed + ep);

        // Start the Bandit somewhere on the approach, not at the spawn box: the
        // endgame model never sees a 13 000 km geometry, and training on one
        // would spend the network's capacity on states it will not be asked
        // about.
        let range_km = rng.gen_range(0.5..MAX_RANGE_M / 1000.0);
        let mut cfg = GlobalEnvConfig::default();
        cfg.init.bandit_phase_deg = {
            // Range along track, converted to true anomaly at Lady's radius.
            let deg = (range_km * 1000.0 / 6_778_000.0).to_degrees();
            (deg, deg)
        };
        cfg.init.bandit_alt_km = (400.0, 400.0);
        cfg.init.bandit_inc_offset_deg = rng.gen_range(0.0..0.05);
        cfg.init.bandit_raan_offset_deg = rng.gen_range(0.0..0.05);
        cfg.init.guard_range_km = (rng.gen_range(1.0..25.0), rng.gen_range(25.0..60.0));
        cfg.t_max = Some(6_000.0);

        let mut env = match GlobalEnv::new(cfg) {
            Ok(e) => e,
            Err(_) => continue,
        };
        env.reset(seed + ep);

        let glide = LvlhEndgame::default();
        let planner = net.as_ref().map(|n| {
            let a = lbg_orbital::rv_to_coe(&env.x_l).a;
            let mm = (lbg_orbital::consts::MU / a.powi(3)).sqrt();
            ModelEndgame::new(n.clone(), mm, ModelEndgameConfig::default(), seed + ep)
                .expect("planner")
        });
        // Perturbation held across several steps: a fresh random push every
        // tick averages out to no push at all, and the trajectory bundle stays
        // a single line.
        let mut jitter = Vec3::zeros();
        let mut steps_left = 0i32;

        while !env.done {
            let f = LvlhFrame::from_state(&env.x_l);
            let u_g_eci = env.guard().accel(&env.x_b, &env.x_l, &env.x_g, env.t);
            let u_g = f.accel_to_lvlh(&u_g_eci);
            let range = env.range_bl();

            if range < MAX_RANGE_M {
                let mut s = Vec::with_capacity(18);
                s.extend_from_slice(&lvlh_state(&f, &env.x_b));
                s.extend_from_slice(&lvlh_state(&f, &env.x_l));
                s.extend_from_slice(&lvlh_state(&f, &env.x_g));
                let sample = Sample { s, u_g: [u_g[0], u_g[1], u_g[2]], range };
                writeln!(file, "{}", serde_json::to_string(&sample).unwrap())
                    .expect("write failed");
                written += 1;
            }

            if steps_left <= 0 {
                let m = env.cfg.u_max * 0.6;
                jitter = Vec3::new(
                    rng.gen_range(-m..m),
                    rng.gen_range(-m..m),
                    rng.gen_range(-m..m),
                );
                steps_left = rng.gen_range(5..40);
            }
            steps_left -= 1;

            let u = match &planner {
                Some(p) => p.accel(&env.x_b, &env.x_l, &env.x_g, env.t) + jitter,
                None => glide.accel(&env.x_b, &env.x_l, &env.x_g, env.t) + jitter,
            };
            env.step(&u);
        }

        if ep % 50 == 0 {
            eprintln!("episode {ep}/{episodes}, {written} samples");
        }
    }

    file.flush().expect("flush failed");
    println!("{written} samples -> {out}");
}
