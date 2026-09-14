//! The learned endgame world model, and the planner that flies it.
//!
//! This is the model-based half of the Bandit. `LvlhEndgame` is a control law
//! that knows the answer analytically; `ModelEndgame` knows only physics it can
//! derive and an opponent it has learned, and searches for a plan.
//!
//! **What is learned and what is not.** Bandit and Lady move under HCW, which
//! is exact and costs nothing to propagate, so nothing is learned there — a
//! network fitted to known linear dynamics would only add error. The single
//! learned object is `û_g(state)`: the Guard's commanded acceleration as a
//! function of the relative state, in Lady's LVLH frame. That is the v2
//! physics-informed split from the local game, and it is the split that made
//! the local planner match its oracle exactly.
//!
//! **Where the model is valid, and why that is a hard boundary.** Inside
//! `engage_on` = 50 km the Guard delegates to `sentinel`, which is a pure
//! function of the relative state — exactly the object a memoryless network can
//! represent. Outside it the Guard is in Station, Anticipate or Screen, and
//! those track a *cached* predicted bearing that is refreshed every 60 s and
//! carries hysteresis: the same relative state can produce different commands
//! depending on history. Measured, that shows up as ~13% RMS error beyond
//! 50 km against ~6-11% inside it, and no amount of training will close it,
//! because the target is not a function of the input. So the planner uses the
//! model where the model is defined and treats the Guard as ballistic beyond
//! it, which is honest: at that range the Guard cannot reach the Bandit inside
//! the planning horizon anyway.

use std::path::Path;

use lbg_orbital::lvlh::LvlhFrame;
use lbg_orbital::{Vec3, Vec6};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde::Deserialize;
use serde_json::{json, Value};

use crate::bandit::BanditPolicy;

/// Range beyond which the learned guard action is not trusted, m. The Guard's
/// own `engage_on`.
const MODEL_VALID_RANGE_M: f64 = 50_000.0;

/// One dense layer of the exported network.
#[derive(Debug, Clone, Deserialize)]
struct Layer {
    w: Vec<Vec<f64>>,
    b: Vec<f64>,
}

impl Layer {
    fn forward(&self, x: &[f64], out: &mut Vec<f64>) {
        out.clear();
        for (row, bias) in self.w.iter().zip(&self.b) {
            let mut acc = *bias;
            for (wi, xi) in row.iter().zip(x) {
                acc += wi * xi;
            }
            out.push(acc);
        }
    }
}

/// The trained guard model, as exported by `train/train_endgame_guard.py`.
#[derive(Debug, Clone, Deserialize)]
pub struct GuardNet {
    pos_scale: f64,
    vel_scale: f64,
    u_scale: f64,
    layers: Vec<Layer>,
    #[serde(default)]
    val_rms_frac_umax: f64,
}

fn silu(v: &mut [f64]) {
    for x in v.iter_mut() {
        *x /= 1.0 + (-*x).exp();
    }
}

impl GuardNet {
    pub fn load(path: impl AsRef<Path>) -> Result<Self, String> {
        let text = std::fs::read_to_string(path.as_ref())
            .map_err(|e| format!("cannot read {}: {e}", path.as_ref().display()))?;
        let net: GuardNet = serde_json::from_str(&text).map_err(|e| e.to_string())?;
        if net.layers.is_empty() {
            return Err("guard model has no layers".to_string());
        }
        Ok(net)
    }

    /// Predicted Guard acceleration, m/s^2, in Lady's LVLH frame.
    ///
    /// `rel_*` are LVLH states about Lady; Lady's own six are zero by
    /// construction, matching how the training data was recorded.
    pub fn predict(&self, rel_b: &Vec6, rel_g: &Vec6) -> Vec3 {
        let mut x = Vec::with_capacity(18);
        for r in [rel_b, &Vec6::zeros(), rel_g] {
            for k in 0..3 {
                x.push(r[k] / self.pos_scale);
            }
            for k in 3..6 {
                x.push(r[k] / self.vel_scale);
            }
        }
        let mut buf = Vec::new();
        for (i, layer) in self.layers.iter().enumerate() {
            layer.forward(&x, &mut buf);
            std::mem::swap(&mut x, &mut buf);
            if i + 1 < self.layers.len() {
                silu(&mut x);
            }
        }
        Vec3::new(x[0], x[1], x[2]) * self.u_scale
    }

    pub fn val_rms_frac_umax(&self) -> f64 {
        self.val_rms_frac_umax
    }
}

/// CEM/MPC terminal guidance over the learned model.
#[derive(Debug)]
pub struct ModelEndgame {
    net: GuardNet,
    a_d: nalgebra::SMatrix<f64, 6, 6>,
    b_d: nalgebra::SMatrix<f64, 6, 3>,
    pub cfg: ModelEndgameConfig,
    /// Lady's mean motion, s^-1. Kept because the Coriolis cap on the glide
    /// slope depends on it.
    n: f64,
    /// Mutable planning state behind one lock. `BanditPolicy::accel` takes
    /// `&self` and the trait is `Send + Sync`, so this cannot be a `RefCell`;
    /// it is uncontended in practice, since an episode steps on one thread.
    state: std::sync::Mutex<PlannerState>,
}

#[derive(Debug)]
struct PlannerState {
    /// Warm start: the tail of the last accepted plan.
    plan: Vec<Vec3>,
    /// Steps flown since the last replan.
    since_replan: usize,
    rng: ChaCha8Rng,
}

#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, Deserialize)]
#[serde(default)]
pub struct ModelEndgameConfig {
    /// Planning horizon, steps.
    pub horizon: usize,
    /// Steps flown before replanning.
    pub replan: usize,
    /// CEM population.
    pub pop: usize,
    /// Elites kept per iteration.
    pub elites: usize,
    /// CEM iterations per replan.
    pub iters: usize,
    /// Control step the plan is built on, s. Matches the environment.
    pub dt: f64,
    /// Thrust limit, m/s^2.
    pub u_max: f64,
    /// Docking radius, m.
    pub r_capture: f64,
    /// Guard keep-out used in scoring, m.
    pub keepout_m: f64,
    /// Braking authority assumed by the glide-slope shaping, m/s^2.
    pub a_brake: f64,
}

impl Default for ModelEndgameConfig {
    fn default() -> Self {
        Self {
            horizon: 40,
            replan: 5,
            pop: 96,
            elites: 12,
            iters: 4,
            dt: 2.0,
            u_max: 0.05,
            r_capture: 25.0,
            keepout_m: 150.0,
            a_brake: 0.03,
        }
    }
}

/// Summary of one candidate rollout, scored below.
struct Outcome {
    min_bl: f64,
    min_gb: f64,
    final_rel_r: Vec3,
    final_rel_v: Vec3,
    inside_steps: usize,
    intercepted: bool,
}

impl ModelEndgame {
    pub fn new(
        net: GuardNet,
        mean_motion: f64,
        cfg: ModelEndgameConfig,
        seed: u64,
    ) -> Result<Self, String> {
        if !(mean_motion > 0.0) {
            return Err(format!("mean motion must be positive, got {mean_motion}"));
        }
        // The HCW matrices are built from Lady's *actual* mean motion rather
        // than a 400 km constant: the whole point of planning in her frame is
        // that it is her orbit, not a nominal one. `hcw_discretized` takes `n`
        // as a parameter, so this uses `lbg-dynamics`' math without importing
        // its Earth radius — the two constant sets stay unmixed.
        let (a_d, b_d) = lbg_dynamics::hcw_discretized(mean_motion, cfg.dt);
        Ok(Self {
            net,
            a_d,
            b_d,
            cfg,
            n: mean_motion,
            state: std::sync::Mutex::new(PlannerState {
                plan: Vec::new(),
                since_replan: usize::MAX,
                rng: ChaCha8Rng::seed_from_u64(seed),
            }),
        })
    }

    /// Roll one control sequence forward through known physics and the learned
    /// opponent, and summarise what happened.
    fn rollout(&self, rel_b0: &Vec6, rel_g0: &Vec6, seq: &[Vec3]) -> Outcome {
        let mut b = *rel_b0;
        let mut g = *rel_g0;
        let mut out = Outcome {
            min_bl: f64::INFINITY,
            min_gb: f64::INFINITY,
            final_rel_r: Vec3::zeros(),
            final_rel_v: Vec3::zeros(),
            inside_steps: 0,
            intercepted: false,
        };
        for u in seq {
            // Lady is the origin of this frame and never thrusts, so the
            // Bandit's LVLH state *is* the relative state, and HCW propagates
            // it exactly.
            let u_g = if b.fixed_rows::<3>(0).norm() < MODEL_VALID_RANGE_M {
                self.net.predict(&b, &g)
            } else {
                Vec3::zeros()
            };
            b = self.a_d * b + self.b_d * u;
            g = self.a_d * g + self.b_d * u_g;

            let r_b = Vec3::new(b[0], b[1], b[2]);
            let r_g = Vec3::new(g[0], g[1], g[2]);
            let d_bl = r_b.norm();
            let d_gb = (r_g - r_b).norm();
            out.min_bl = out.min_bl.min(d_bl);
            out.min_gb = out.min_gb.min(d_gb);
            if d_bl < self.cfg.r_capture {
                out.inside_steps += 1;
            }
            if d_gb < 1.0 {
                out.intercepted = true;
                break;
            }
            out.final_rel_r = r_b;
            out.final_rel_v = Vec3::new(b[3], b[4], b[5]);
        }
        out
    }

    /// Higher is better for the Bandit.
    ///
    /// The shaping is the local game's, and it is there for a reason found the
    /// hard way there: a score that only rewards closing distance produces a
    /// planner that accumulates tangential velocity and stalls. Reward closing
    /// speed only up to what braking can still shed, punish the excess, punish
    /// perpendicular drift, and keep clear of the Guard.
    fn score(&self, o: &Outcome) -> f64 {
        if o.intercepted {
            return -1.0e6;
        }
        let d = o.final_rel_r.norm();
        let v_close = -o.final_rel_v.dot(&o.final_rel_r) / d.max(1e-9);
        let v_perp = (o.final_rel_v.norm_squared() - v_close * v_close).max(0.0).sqrt();
        let v_ok = (2.0 * self.cfg.a_brake * (d - self.cfg.r_capture).max(0.0)).sqrt();

        let mut val = -d - 0.2 * o.min_bl;
        val += 20.0 * v_close.min(v_ok);
        val -= 300.0 * (v_close - v_ok).max(0.0);
        val -= 100.0 * (v_perp - 0.1 * v_ok - 0.2).max(0.0);
        val += 50.0 * o.inside_steps as f64;
        val -= 50.0 * (self.cfg.keepout_m - o.min_gb).max(0.0);
        val
    }

    /// The analytic glide slope, rolled through the same model, as a seed.
    ///
    /// CEM around a zero mean does not capture — that is the single most
    /// expensive lesson from the local game. An expert seed in the population
    /// gives the search something to improve on rather than something to find.
    fn expert_seed(&self, rel_b0: &Vec6, rel_g0: &Vec6) -> Vec<Vec3> {
        let mut b = *rel_b0;
        let mut g = *rel_g0;
        let mut seq = Vec::with_capacity(self.cfg.horizon);
        for _ in 0..self.cfg.horizon {
            let rho = Vec3::new(b[0], b[1], b[2]);
            let rho_dot = Vec3::new(b[3], b[4], b[5]);
            let d = rho.norm().max(1e-9);
            // Same Coriolis cap the analytic controller carries: holding a line
            // of sight while closing at v costs 2nv of transverse thrust, so a
            // seed that ignores it seeds the search with a plan the Bandit
            // cannot fly.
            let v_ref = (2.0 * self.cfg.a_brake * (d - self.cfg.r_capture).max(0.0))
                .sqrt()
                .min(self.cfg.a_brake / (2.0 * self.n));
            let v_want = -rho.normalize() * v_ref;
            let u = clip((v_want - rho_dot) * 0.05, self.cfg.u_max);
            seq.push(u);

            let u_g = if d < MODEL_VALID_RANGE_M {
                self.net.predict(&b, &g)
            } else {
                Vec3::zeros()
            };
            b = self.a_d * b + self.b_d * u;
            g = self.a_d * g + self.b_d * u_g;
        }
        seq
    }

    /// Cross-entropy search for the best control sequence from here.
    fn plan(&self, rel_b: &Vec6, rel_g: &Vec6, st: &mut PlannerState) -> Vec<Vec3> {
        let h = self.cfg.horizon;
        let mut mean: Vec<Vec3> =
            (0..h).map(|k| st.plan.get(k).copied().unwrap_or_else(Vec3::zeros)).collect();
        let mut std = vec![0.5 * self.cfg.u_max; h];

        let expert = self.expert_seed(rel_b, rel_g);
        let mut best = expert.clone();
        let mut best_score = f64::NEG_INFINITY;

        let rng = &mut st.rng;
        for _ in 0..self.cfg.iters {
            let mut cand: Vec<Vec<Vec3>> = Vec::with_capacity(self.cfg.pop);
            cand.push(mean.clone());
            cand.push(expert.clone());
            while cand.len() < self.cfg.pop {
                let seq = (0..h)
                    .map(|k| {
                        let s = std[k];
                        clip(
                            mean[k]
                                + Vec3::new(
                                    rng.gen_range(-1.0..1.0) * s,
                                    rng.gen_range(-1.0..1.0) * s,
                                    rng.gen_range(-1.0..1.0) * s,
                                ),
                            self.cfg.u_max,
                        )
                    })
                    .collect();
                cand.push(seq);
            }

            let mut scored: Vec<(f64, usize)> = cand
                .iter()
                .enumerate()
                .map(|(i, seq)| (self.score(&self.rollout(rel_b, rel_g, seq)), i))
                .collect();
            scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));

            if scored[0].0 > best_score {
                best_score = scored[0].0;
                best = cand[scored[0].1].clone();
            }

            let elites: Vec<&Vec<Vec3>> =
                scored.iter().take(self.cfg.elites).map(|(_, i)| &cand[*i]).collect();
            for k in 0..h {
                let mut m = Vec3::zeros();
                for e in &elites {
                    m += e[k];
                }
                m /= elites.len() as f64;
                let mut var = Vec3::zeros();
                for e in &elites {
                    let d = e[k] - m;
                    var += d.component_mul(&d);
                }
                var /= elites.len() as f64;
                mean[k] = m;
                std[k] = (var.norm() / 3.0).sqrt().max(1e-4);
            }
        }
        best
    }
}

fn clip(u: Vec3, limit: f64) -> Vec3 {
    Vec3::new(
        u[0].clamp(-limit, limit),
        u[1].clamp(-limit, limit),
        u[2].clamp(-limit, limit),
    )
}

impl BanditPolicy for ModelEndgame {
    fn name(&self) -> &'static str {
        "model_endgame"
    }

    fn accel(&self, x_b: &Vec6, x_l: &Vec6, x_g: &Vec6, _t: f64) -> Vec3 {
        let f = LvlhFrame::from_state(x_l);
        let rel_b = f.to_lvlh(x_b);
        let rel_g = f.to_lvlh(x_g);

        let mut st = self.state.lock().expect("planner state poisoned");
        if st.since_replan >= self.cfg.replan || st.plan.is_empty() {
            let fresh = self.plan(&rel_b, &rel_g, &mut st);
            st.plan = fresh;
            st.since_replan = 0;
        }
        let u = if st.plan.is_empty() { Vec3::zeros() } else { st.plan.remove(0) };
        // The step just flown is consumed, so the warm start is the tail of the
        // plan rather than the plan itself.
        st.since_replan += 1;

        f.accel_to_eci(&u)
    }

    fn describe(&self) -> Value {
        json!({
            "policy": "model_endgame",
            "horizon": self.cfg.horizon,
            "replan": self.cfg.replan,
            "pop": self.cfg.pop,
            "iters": self.cfg.iters,
            "guard_model_rms_frac_umax": self.net.val_rms_frac_umax(),
            "model_valid_range_m": MODEL_VALID_RANGE_M,
        })
    }
}
