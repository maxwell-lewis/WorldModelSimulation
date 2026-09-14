//! Zero-sum LQ differential game Guard (1-v-1, Lady-blind).
//!
//! Plays the saddle-point game on z = x_B - x_G. Gains computed once at
//! construction via the GARE fixed-point iteration; runtime policy is
//! `u_G = -K_G (x_B - x_G)`, per-axis clipped at `u_clip`.
//!
//! Lady is intentionally ignored — this is a 1-v-1 game model.

use lbg_dynamics::{clip3, hcw_discretized, mean_motion, Mat3, Mat3x6, Mat6, Mat6x3, Vec3, Vec6};
use serde::Deserialize;

use crate::gare::solve_lqdg_riccati;
use crate::GuardPolicy;

#[derive(Debug, Clone, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct LqdgParams {
    pub q_pos: f64,
    pub q_vel: f64,
    pub rg_diag: f64,
    pub rb_diag: f64,
    pub gamma: f64,
    pub n_mean_motion: Option<f64>,
    pub dt: f64,
    pub altitude_km: f64,
    pub u_clip: f64,
    pub gamma_max: f64,
}

impl Default for LqdgParams {
    fn default() -> Self {
        Self {
            q_pos: 1.0,
            q_vel: 100.0,
            rg_diag: 1.0e8,
            rb_diag: 1.0e7, // NB: lqdg_defender uses 1e8 — not a typo.
            gamma: 3.0,
            n_mean_motion: None,
            dt: 0.2,
            altitude_km: 400.0,
            u_clip: 0.05,
            gamma_max: 100.0,
        }
    }
}

/// γ auto-bump loop shared by lqdg and lqdg_defender: retry at γ*1.5 (capped
/// at γ_max) up to 20 times, matching the Python control flow exactly.
pub(crate) fn solve_with_gamma_bump(
    a_d: &Mat6,
    b_d: &Mat6x3,
    q: &Mat6,
    r_g: &Mat3,
    r_b: &Mat3,
    gamma: f64,
    gamma_max: f64,
) -> Option<(crate::gare::GareSolution, f64)> {
    let mut gamma_used = gamma;
    for _ in 0..20 {
        if let Some(sol) = solve_lqdg_riccati(a_d, b_d, q, r_g, r_b, gamma_used) {
            return Some((sol, gamma_used));
        }
        gamma_used = (gamma_used * 1.5).min(gamma_max);
        if gamma_used >= gamma_max {
            return solve_lqdg_riccati(a_d, b_d, q, r_g, r_b, gamma_used)
                .map(|sol| (sol, gamma_used));
        }
    }
    None
}

pub struct LqdgGuard {
    pub p: Mat6,
    pub k_g: Mat3x6,
    pub k_b: Mat3x6,
    pub gamma_used: f64,
    pub a_d: Mat6,
    pub b_d: Mat6x3,
    params: LqdgParams,
    u_clip: f64,
    n: f64,
}

impl LqdgGuard {
    pub fn new(params: LqdgParams) -> Result<Self, String> {
        let n = params
            .n_mean_motion
            .unwrap_or_else(|| mean_motion(params.altitude_km));
        let q = Mat6::from_diagonal(&Vec6::new(
            params.q_pos, params.q_pos, params.q_pos,
            params.q_vel, params.q_vel, params.q_vel,
        ));
        let r_g = Mat3::identity() * params.rg_diag;
        let r_b = Mat3::identity() * params.rb_diag;
        // Builds its own (A_d, B_d) at construction — mirrors the Python
        // interface even though predict_horizon takes them as inputs.
        let (a_d, b_d) = hcw_discretized(n, params.dt);

        let (sol, gamma_used) =
            solve_with_gamma_bump(&a_d, &b_d, &q, &r_g, &r_b, params.gamma, params.gamma_max)
                .ok_or_else(|| {
                    format!(
                        "LQDG Riccati did not converge even at gamma_max={}. \
                         Try increasing rg_diag or rb_diag, or decreasing q_pos.",
                        params.gamma_max
                    )
                })?;

        Ok(Self {
            p: sol.p,
            k_g: sol.k_g,
            k_b: sol.k_b,
            gamma_used,
            a_d,
            b_d,
            u_clip: params.u_clip,
            n,
            params,
        })
    }

    fn compute_u_g(&self, x_b: &Vec6, x_g: &Vec6) -> Vec3 {
        let z = x_b - x_g;
        let u = -(self.k_g * z);
        clip3(&u, self.u_clip)
    }
}

impl GuardPolicy for LqdgGuard {
    fn name(&self) -> &'static str {
        "lqdg"
    }

    fn compute_acceleration(&self, x_b: &Vec6, _x_l: &Vec6, x_g: &Vec6, _t: f64) -> Vec3 {
        self.compute_u_g(x_b, x_g)
    }

    fn predict_horizon(
        &self,
        x_b: &Vec6,
        _x_l: &Vec6,
        x_g: &Vec6,
        a_d: &Mat6,
        b_d: &Mat6x3,
        hp: usize,
    ) -> Vec<Vec6> {
        // Bandit frozen; Guard rolls u_G(z) with clip. Lady ignored (1-v-1).
        let x_b_frozen = *x_b;
        let mut out = Vec::with_capacity(hp);
        let mut xg = *x_g;
        for _ in 0..hp {
            let u = self.compute_u_g(&x_b_frozen, &xg);
            xg = a_d * xg + b_d * u;
            out.push(xg);
        }
        out
    }

    fn describe(&self) -> serde_json::Value {
        serde_json::json!({
            "name": "lqdg",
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
