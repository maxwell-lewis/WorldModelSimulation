//! PD-toward-midpoint Guard policy (baseline; the original `luca_1`).
//!
//! Guard tracks the midpoint of (Bandit, Lady) positions:
//! `u_G = kp * (r_mid - r_G) - kv * v_G`. No clip in the original — preserved.

use lbg_dynamics::{Mat6, Mat6x3, Vec3, Vec6};
use serde::Deserialize;

use crate::GuardPolicy;

#[derive(Debug, Clone, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct PdParams {
    pub kp: f64,
    pub kv: f64,
}

impl Default for PdParams {
    fn default() -> Self {
        Self { kp: 2.0e-4, kv: 2.0e-3 }
    }
}

pub struct PdGuard {
    kp: f64,
    kv: f64,
}

impl PdGuard {
    pub fn new(params: PdParams) -> Self {
        Self { kp: params.kp, kv: params.kv }
    }

    fn law(&self, r_b: &Vec3, r_l: &Vec3, x_g: &Vec6) -> Vec3 {
        let r_g = x_g.fixed_rows::<3>(0).into_owned();
        let v_g = x_g.fixed_rows::<3>(3).into_owned();
        let r_mid = 0.5 * (r_b + r_l);
        self.kp * (r_mid - r_g) - self.kv * v_g
    }
}

impl GuardPolicy for PdGuard {
    fn name(&self) -> &'static str {
        "pd"
    }

    fn compute_acceleration(&self, x_b: &Vec6, x_l: &Vec6, x_g: &Vec6, _t: f64) -> Vec3 {
        let r_b = x_b.fixed_rows::<3>(0).into_owned();
        let r_l = x_l.fixed_rows::<3>(0).into_owned();
        self.law(&r_b, &r_l, x_g)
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
        // Lady drifts freely; Bandit frozen; Guard rolls the PD law.
        let mut xl_pred = Vec::with_capacity(hp);
        let mut xl = *x_l;
        for _ in 0..hp {
            xl = a_d * xl;
            xl_pred.push(xl);
        }

        let r_b_frozen = x_b.fixed_rows::<3>(0).into_owned();
        let mut out = Vec::with_capacity(hp);
        let mut xg = *x_g;
        for xl_i in &xl_pred {
            let r_l = xl_i.fixed_rows::<3>(0).into_owned();
            let a_g = self.law(&r_b_frozen, &r_l, &xg);
            xg = a_d * xg + b_d * a_g;
            out.push(xg);
        }
        out
    }

    fn describe(&self) -> serde_json::Value {
        serde_json::json!({ "name": "pd", "kp": self.kp, "kv": self.kv })
    }
}
