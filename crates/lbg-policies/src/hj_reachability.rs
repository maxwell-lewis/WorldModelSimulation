//! `hj_reachability` Guard — port of the Mixture-of-Claws experimental HJ
//! guard (`MetaAgentTest/lbg_core/guard_hj_reachability.py`) in its mock mode,
//! the only mode any MoC scenario runs (`value_function_path` is always None).
//!
//! The Guard plays on z = x_G - x_def, x_def = alpha x_B + (1 - alpha) x_L,
//! and thrusts at full `u_clip` along -B_d^T grad V with the quadratic mock
//! value V(z) = z^T P z, P = diag(1e-4 I3, 1e-2 I3). A precomputed 6-D value
//! grid is not supported; asking for one is an error rather than a silent
//! fallback.

use lbg_dynamics::{hcw_discretized, mean_motion, Mat6, Mat6x3, Vec3, Vec6};
use serde::Deserialize;

use crate::GuardPolicy;

#[derive(Debug, Clone, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct HjReachabilityParams {
    pub value_function_path: Option<String>,
    pub alpha: f64,
    pub n_mean_motion: Option<f64>,
    pub dt: f64,
    pub altitude_km: f64,
    pub u_clip: f64,
}

impl Default for HjReachabilityParams {
    fn default() -> Self {
        Self {
            value_function_path: None,
            alpha: 0.4,
            n_mean_motion: None,
            dt: 0.2,
            altitude_km: 400.0,
            u_clip: 0.05,
        }
    }
}

pub struct HjReachabilityGuard {
    p: HjReachabilityParams,
    b_d: Mat6x3,
    n: f64,
}

impl HjReachabilityGuard {
    pub fn new(params: HjReachabilityParams) -> Result<Self, String> {
        if !(params.alpha > 0.0 && params.alpha < 1.0) {
            return Err(format!("alpha must be in (0, 1), got {}", params.alpha));
        }
        if params.value_function_path.is_some() {
            return Err("hj_reachability: only the mock value function is ported; \
                        value_function_path must be null"
                .into());
        }
        let n = params
            .n_mean_motion
            .unwrap_or_else(|| mean_motion(params.altitude_km));
        let (_, b_d) = hcw_discretized(n, params.dt);
        Ok(Self { p: params, b_d, n })
    }

    fn law(&self, x_b: &Vec6, x_l: &Vec6, x_g: &Vec6) -> Vec3 {
        let x_def = self.p.alpha * x_b + (1.0 - self.p.alpha) * x_l;
        let z = x_g - x_def;
        let p_diag = Vec6::new(1e-4, 1e-4, 1e-4, 1e-2, 1e-2, 1e-2);
        let grad = 2.0 * p_diag.component_mul(&z);
        let dir = -(self.b_d.transpose() * grad);
        let norm = dir.norm();
        if norm > 1e-9 {
            self.p.u_clip * (dir / norm)
        } else {
            Vec3::zeros()
        }
    }
}

impl GuardPolicy for HjReachabilityGuard {
    fn name(&self) -> &'static str {
        "hj_reachability"
    }

    fn compute_acceleration(&self, x_b: &Vec6, x_l: &Vec6, x_g: &Vec6, _t: f64) -> Vec3 {
        self.law(x_b, x_l, x_g)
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
        let mut xl = *x_l;
        let mut xg = *x_g;
        let mut out = Vec::with_capacity(hp);
        for _ in 0..hp {
            xl = a_d * xl;
            let u = self.law(x_b, &xl, &xg);
            xg = a_d * xg + b_d * u;
            out.push(xg);
        }
        out
    }

    fn describe(&self) -> serde_json::Value {
        serde_json::json!({
            "name": "hj_reachability",
            "alpha": self.p.alpha,
            "u_clip": self.p.u_clip,
            "vf_loaded": false,
            "n_mean_motion": self.n,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn full_thrust_along_the_mock_gradient() {
        let g = HjReachabilityGuard::new(HjReachabilityParams::default()).unwrap();
        let u = g.compute_acceleration(
            &Vec6::new(1000.0, 0.0, 0.0, 0.0, 0.0, 0.0),
            &Vec6::zeros(),
            &Vec6::new(-300.0, 50.0, 0.0, 0.0, 0.0, 0.0),
            0.0,
        );
        assert!((u.norm() - 0.05).abs() < 1e-12);
        // x_def = (400, 0, 0); z points from x_def to the Guard (-x side),
        // so the Guard thrusts toward +x.
        assert!(u[0] > 0.0);
    }

    #[test]
    fn rejects_a_value_grid() {
        assert!(HjReachabilityGuard::new(HjReachabilityParams {
            value_function_path: Some("v.npy".into()),
            ..Default::default()
        })
        .is_err());
    }
}
