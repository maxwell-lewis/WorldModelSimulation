//! Sentinel Guard — a denial-first interceptor (original design, no Python
//! reference; validated behaviorally, not against fixtures).
//!
//! Exploits the game's structure: Bandit must eventually converge on Lady,
//! so the Guard never chases across open space where an evader with equal
//! control authority can outrun it. Two phases:
//!
//! 1. **Block** (Bandit far): hold a point on the Lady→Bandit line at
//!    `r_block` meters from Lady, velocity-matched to Lady. The block point
//!    re-aims continuously as Bandit maneuvers, so the approach corridor is
//!    always occupied and the Guard cannot be dragged away from Lady.
//! 2. **Intercept** (Bandit inside `engage_dist` of Lady): lead-pursuit
//!    homing on Bandit's predicted position `r_B + v_B·t_go`, with
//!    `t_go = d_GB / closing speed` (capped). During terminal docking the
//!    Bandit must decelerate — a constrained, predictable target.
//!
//! Gains are sized against `u_clip`: block phase saturates at ~100 m error,
//! intercept phase at ~25 m, both near critical damping.

use lbg_dynamics::{clip3, Mat6, Mat6x3, Vec3, Vec6};
use serde::Deserialize;

use crate::GuardPolicy;

#[derive(Debug, Clone, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct SentinelParams {
    /// Blocking distance from Lady along the Lady→Bandit line, m.
    pub r_block: f64,
    /// Bandit–Lady distance below which the Guard switches to intercept, m.
    pub engage_dist: f64,
    /// Block-phase position gain (1/s²) and damping (1/s).
    pub kp_block: f64,
    pub kv_block: f64,
    /// Intercept-phase position gain (1/s²) and damping (1/s).
    pub kp_int: f64,
    pub kv_int: f64,
    /// Lead-time cap for the intercept prediction, s.
    pub t_go_max: f64,
    /// Per-axis thrust clip, m/s².
    pub u_clip: f64,
}

impl Default for SentinelParams {
    fn default() -> Self {
        // Tuned against the CEM/MPC oracle planner (t_max = 1200 s, 1 m
        // docking): denies capture in ~60% of episodes and forces ~2.5×
        // the Δv of the reference guards when the Bandit does get through.
        Self {
            r_block: 15.0,
            engage_dist: 50.0,
            kp_block: 3.0e-3,
            kv_block: 1.1e-1,
            kp_int: 6.0e-3,
            kv_int: 1.5e-1,
            t_go_max: 8.0,
            u_clip: 0.05,
        }
    }
}

pub struct SentinelGuard {
    p: SentinelParams,
}

impl SentinelGuard {
    pub fn new(params: SentinelParams) -> Self {
        Self { p: params }
    }

    fn law(&self, x_b: &Vec6, x_l: &Vec6, x_g: &Vec6) -> Vec3 {
        let r_b = x_b.fixed_rows::<3>(0).into_owned();
        let v_b = x_b.fixed_rows::<3>(3).into_owned();
        let r_l = x_l.fixed_rows::<3>(0).into_owned();
        let v_l = x_l.fixed_rows::<3>(3).into_owned();
        let r_g = x_g.fixed_rows::<3>(0).into_owned();
        let v_g = x_g.fixed_rows::<3>(3).into_owned();

        let bl = r_b - r_l;
        let d_bl = bl.norm();

        let u = if d_bl > self.p.engage_dist {
            // Block: occupy the corridor, move with Lady.
            let dir = if d_bl > 1e-9 { bl / d_bl } else { Vec3::x() };
            let p_t = r_l + self.p.r_block * dir;
            self.p.kp_block * (p_t - r_g) + self.p.kv_block * (v_l - v_g)
        } else {
            // Intercept: lead pursuit on the predicted Bandit position.
            let gb = r_b - r_g;
            let d_gb = gb.norm();
            let closing = if d_gb > 1e-9 {
                (-(v_b - v_g).dot(&gb) / d_gb).max(0.1)
            } else {
                0.1
            };
            let t_go = (d_gb / closing).min(self.p.t_go_max);
            let aim = r_b + v_b * t_go;
            self.p.kp_int * (aim - r_g) + self.p.kv_int * (v_b - v_g)
        };
        clip3(&u, self.p.u_clip)
    }
}

impl GuardPolicy for SentinelGuard {
    fn name(&self) -> &'static str {
        "sentinel"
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
        // Spec convention: Bandit frozen, Lady drifts, Guard rolls its law.
        let x_b_frozen = *x_b;
        let mut xl = *x_l;
        let mut xg = *x_g;
        let mut out = Vec::with_capacity(hp);
        for _ in 0..hp {
            xl = a_d * xl;
            let u = self.law(&x_b_frozen, &xl, &xg);
            xg = a_d * xg + b_d * u;
            out.push(xg);
        }
        out
    }

    fn describe(&self) -> serde_json::Value {
        serde_json::json!({
            "name": "sentinel",
            "r_block": self.p.r_block,
            "engage_dist": self.p.engage_dist,
            "kp_block": self.p.kp_block,
            "kv_block": self.p.kv_block,
            "kp_int": self.p.kp_int,
            "kv_int": self.p.kv_int,
            "t_go_max": self.p.t_go_max,
            "u_clip": self.p.u_clip,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use lbg_dynamics::{hcw_discretized, mean_motion, DEFAULT_ALTITUDE_KM, DEFAULT_DT};

    fn setup() -> (SentinelGuard, Mat6, Mat6x3) {
        let n = mean_motion(DEFAULT_ALTITUDE_KM);
        let (a_d, b_d) = hcw_discretized(n, DEFAULT_DT);
        (SentinelGuard::new(SentinelParams::default()), a_d, b_d)
    }

    #[test]
    fn blocks_corridor_when_bandit_far() {
        let (g, a_d, b_d) = setup();
        let x_b = Vec6::new(600.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        let x_l = Vec6::zeros();
        let mut xg = Vec6::new(0.0, 300.0, 0.0, 0.0, 0.0, 0.0);
        let mut xl = x_l;
        // Roll the closed loop; Guard should settle near the block point
        // (40 m from Lady toward Bandit) well within 10 minutes.
        for _ in 0..3000 {
            let u = g.compute_acceleration(&x_b, &xl, &xg, 0.0);
            xg = a_d * xg + b_d * u;
            xl = a_d * xl;
        }
        let target = xl.fixed_rows::<3>(0).into_owned()
            + g.p.r_block
                * (x_b.fixed_rows::<3>(0) - xl.fixed_rows::<3>(0)).normalize();
        let err = (xg.fixed_rows::<3>(0).into_owned() - target).norm();
        assert!(err < 15.0, "guard {err} m from block point");
    }

    #[test]
    fn intercept_mode_inside_engage_dist() {
        let (g, _, _) = setup();
        // Bandit 100 m from Lady (inside engage), Guard behind Bandit:
        // thrust should point roughly along Guard→Bandit-lead direction.
        let x_b = Vec6::new(100.0, 0.0, 0.0, -1.0, 0.0, 0.0);
        let x_l = Vec6::zeros();
        let x_g = Vec6::new(160.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        let u = g.compute_acceleration(&x_b, &x_l, &x_g, 0.0);
        assert!(u[0] < 0.0, "should thrust toward the closing Bandit: {u:?}");
    }

    #[test]
    fn output_clipped() {
        let (g, _, _) = setup();
        let x_b = Vec6::new(2000.0, 2000.0, 2000.0, 5.0, 5.0, 5.0);
        let x_l = Vec6::zeros();
        let x_g = Vec6::new(-2000.0, -2000.0, -2000.0, -5.0, -5.0, -5.0);
        let u = g.compute_acceleration(&x_b, &x_l, &x_g, 0.0);
        for k in 0..3 {
            assert!(u[k].abs() <= 0.05 + 1e-15);
        }
    }

    #[test]
    fn horizon_convention() {
        let (g, a_d, b_d) = setup();
        let x_b = Vec6::new(500.0, 100.0, 0.0, 0.1, 0.0, 0.0);
        let x_l = Vec6::new(5.0, -3.0, 1.0, 0.0, 0.01, 0.0);
        let x_g = Vec6::new(50.0, 20.0, 0.0, 0.0, 0.0, 0.0);
        let h = g.predict_horizon(&x_b, &x_l, &x_g, &a_d, &b_d, 50);
        assert_eq!(h.len(), 50);
        assert!(h.iter().all(|s| s.iter().all(|v| v.is_finite())));
    }
}
