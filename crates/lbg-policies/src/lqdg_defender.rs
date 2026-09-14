//! Lady-aware LQDG defender: plays the game on the defender point
//! `x_def = α·x_B + (1−α)·x_L`, z = x_G − x_def.
//!
//! The u_G coupling sign is flipped vs. standard LQDG, so the raw Riccati
//! gain is NEGATED and stored (`K_G := -K_G_raw`) so the runtime formula
//! stays `u_G = -K_G z` with clip — matching the Python reference exactly.

use lbg_dynamics::{clip3, hcw_discretized, mean_motion, Mat3, Mat3x6, Mat6, Mat6x3, Vec3, Vec6};
use serde::Deserialize;

use crate::lqdg::solve_with_gamma_bump;
use crate::GuardPolicy;

#[derive(Debug, Clone, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct LqdgDefenderParams {
    pub q_pos: f64,
    pub q_vel: f64,
    pub rg_diag: f64,
    pub rb_diag: f64,
    pub gamma: f64,
    pub alpha: f64,
    pub n_mean_motion: Option<f64>,
    pub dt: f64,
    pub altitude_km: f64,
    pub u_clip: f64,
    pub gamma_max: f64,
}

impl Default for LqdgDefenderParams {
    fn default() -> Self {
        Self {
            q_pos: 1.0,
            q_vel: 100.0,
            rg_diag: 1.0e8,
            rb_diag: 1.0e8, // NB: differs from plain lqdg's 1e7 — not a typo.
            gamma: 3.0,
            alpha: 0.4,
            n_mean_motion: None,
            dt: 0.2,
            altitude_km: 400.0,
            u_clip: 0.05,
            gamma_max: 100.0,
        }
    }
}

pub struct LqdgDefenderGuard {
    pub p: Mat6,
    /// Negated raw gain: u_G = -K_G z is stabilizing for the flipped dynamics.
    pub k_g: Mat3x6,
    pub k_b: Mat3x6,
    pub gamma_used: f64,
    pub a_d: Mat6,
    pub b_d: Mat6x3,
    alpha: f64,
    u_clip: f64,
    n: f64,
    params: LqdgDefenderParams,
}

impl LqdgDefenderGuard {
    pub fn new(params: LqdgDefenderParams) -> Result<Self, String> {
        if !(params.alpha > 0.0 && params.alpha < 1.0) {
            return Err(format!("alpha must be in (0, 1), got {}", params.alpha));
        }
        let n = params
            .n_mean_motion
            .unwrap_or_else(|| mean_motion(params.altitude_km));
        let q = Mat6::from_diagonal(&Vec6::new(
            params.q_pos, params.q_pos, params.q_pos,
            params.q_vel, params.q_vel, params.q_vel,
        ));
        let r_g = Mat3::identity() * params.rg_diag;
        let r_b = Mat3::identity() * params.rb_diag;
        let (a_d, b_d) = hcw_discretized(n, params.dt);

        let (sol, gamma_used) =
            solve_with_gamma_bump(&a_d, &b_d, &q, &r_g, &r_b, params.gamma, params.gamma_max)
                .ok_or_else(|| {
                    format!(
                        "LQDGDefender Riccati did not converge even at gamma_max={}. \
                         Try increasing rg_diag or rb_diag, or decreasing q_pos.",
                        params.gamma_max
                    )
                })?;

        Ok(Self {
            p: sol.p,
            k_g: -sol.k_g, // sign flip for the defender coordinates
            k_b: sol.k_b,
            gamma_used,
            a_d,
            b_d,
            alpha: params.alpha,
            u_clip: params.u_clip,
            n,
            params,
        })
    }

    fn defender_point(&self, x_b: &Vec6, x_l: &Vec6) -> Vec6 {
        self.alpha * x_b + (1.0 - self.alpha) * x_l
    }

    fn compute_u_g(&self, x_b: &Vec6, x_l: &Vec6, x_g: &Vec6) -> Vec3 {
        let x_def = self.defender_point(x_b, x_l);
        let z = x_g - x_def;
        let u = -(self.k_g * z);
        clip3(&u, self.u_clip)
    }
}

impl GuardPolicy for LqdgDefenderGuard {
    fn name(&self) -> &'static str {
        "lqdg_defender"
    }

    fn compute_acceleration(&self, x_b: &Vec6, x_l: &Vec6, x_g: &Vec6, _t: f64) -> Vec3 {
        self.compute_u_g(x_b, x_l, x_g)
    }

    fn predict_horizon(
        &self,
        x_b: &Vec6,
        x_l: &Vec6,
        x_g: &Vec6,
        a_d: &Mat6,
        b_d: &Mat6x3,
        hp: usize,
    ) -> Vec<Vec6> {
        // Bandit frozen, Lady drifts, defender point recomputed each step.
        let mut xl_pred = Vec::with_capacity(hp);
        let mut xl = *x_l;
        for _ in 0..hp {
            xl = a_d * xl;
            xl_pred.push(xl);
        }

        let x_b_frozen = *x_b;
        let mut out = Vec::with_capacity(hp);
        let mut xg = *x_g;
        for xl_i in &xl_pred {
            let x_def = self.alpha * x_b_frozen + (1.0 - self.alpha) * xl_i;
            let z = xg - x_def;
            let u = clip3(&(-(self.k_g * z)), self.u_clip);
            xg = a_d * xg + b_d * u;
            out.push(xg);
        }
        out
    }

    fn describe(&self) -> serde_json::Value {
        serde_json::json!({
            "name": "lqdg_defender",
            "alpha": self.alpha,
            "q_pos": self.params.q_pos,
            "q_vel": self.params.q_vel,
            "rG_diag": self.params.rg_diag,
            "rB_diag": self.params.rb_diag,
            "gamma_requested": self.params.gamma,
            "gamma_used": self.gamma_used,
            "u_clip": self.u_clip,
            "n_mean_motion": self.n,
            "K_G_norm": self.k_g.norm(),
            "P_norm": self.p.norm(),
        })
    }
}
