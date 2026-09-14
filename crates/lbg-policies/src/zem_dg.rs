//! ZEM-DG Guard — zero-effort-miss differential-game pursuit (original design,
//! no Python reference; validated behaviourally, not against fixtures).
//!
//! The Guard plays a pursuit differential game against the Bandit alone; Lady
//! is not consulted. Let `dr = r_B - r_G`, `dv = v_B - v_G`. The zero-effort
//! miss is the relative position that would obtain at `t_go` if neither craft
//! thrusted again — under Clohessy-Wiltshire drift that is
//! `ZEM = Φ_rr(t_go) dr + Φ_rv(t_go) dv`, where `Φ_rr` and `Φ_rv` are the
//! position-position and position-velocity blocks of the CW state transition
//! matrix. The terminal miss is driven by the Guard's acceleration through
//! `Φ_rv`, so `∂|ZEM|²/∂u ∝ Φ_rvᵀ ZEM` and the maximum-principle solution is
//! bang-bang at full authority along that gradient.
//!
//! `t_go` is a closed-form estimate: range over closing speed while closing,
//! otherwise the bang-bang time `sqrt(2 d / ρ)` needed to null the range at
//! full thrust.
//!
//! **`cap_t_go`** (default `true`, a deliberate deviation from the reference
//! snippet) also caps the closing-branch estimate at that bang-bang time. A
//! barely-closing 10 km geometry otherwise yields `t_go ~ 1e7 s`, hence
//! `n·t_go ~ 1e4 rad`, and the CW STM returns a meaningless oscillation. The
//! cap is a no-op in the fallback branch, where the two are equal by
//! construction. Set it to `false` for the literal reference behaviour.

use lbg_dynamics::{cw_stm, mean_motion, Mat6, Mat6x3, Vec3, Vec6};
use serde::Deserialize;

use crate::GuardPolicy;

#[derive(Debug, Clone, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ZemDgParams {
    /// Commanded acceleration magnitude, m/s². The command norm is exactly
    /// this, so every axis is bounded by it and an elementwise clip at the
    /// same value would be a no-op.
    pub rho: f64,
    pub altitude_km: f64,
    /// Explicit mean motion; overrides `altitude_km` when set.
    pub n_mean_motion: Option<f64>,
    /// Cap `t_go` at the bang-bang time. See the module docs.
    pub cap_t_go: bool,
    /// Closing-speed threshold, m/s, below which the bang-bang estimate is
    /// used instead of range-over-closing-rate.
    pub closing_eps: f64,
}

impl Default for ZemDgParams {
    fn default() -> Self {
        Self {
            rho: 0.05,
            altitude_km: 400.0,
            n_mean_motion: None,
            cap_t_go: true,
            closing_eps: 1.0e-3,
        }
    }
}

pub struct ZemDgGuard {
    p: ZemDgParams,
    n: f64,
}

impl ZemDgGuard {
    pub fn new(params: ZemDgParams) -> Result<Self, String> {
        if !(params.rho > 0.0) {
            return Err(format!("zem_dg: rho must be > 0, got {}", params.rho));
        }
        if !(params.closing_eps > 0.0) {
            return Err(format!(
                "zem_dg: closing_eps must be > 0, got {}",
                params.closing_eps
            ));
        }
        let n = params
            .n_mean_motion
            .unwrap_or_else(|| mean_motion(params.altitude_km));
        if !(n > 0.0) {
            return Err(format!("zem_dg: mean motion must be > 0, got {n}"));
        }
        Ok(Self { p: params, n })
    }

    /// Time-to-go estimate, factored out so the branch and the cap are
    /// directly testable.
    fn t_go(&self, d: f64, closing: f64) -> f64 {
        let t_bang = (2.0 * d / self.p.rho).sqrt();
        let t = if closing > self.p.closing_eps {
            d / closing
        } else {
            t_bang
        };
        if self.p.cap_t_go {
            t.min(t_bang)
        } else {
            t
        }
    }

    fn law(&self, x_b: &Vec6, x_g: &Vec6) -> Vec3 {
        let dr = x_b.fixed_rows::<3>(0).into_owned() - x_g.fixed_rows::<3>(0).into_owned();
        let dv = x_b.fixed_rows::<3>(3).into_owned() - x_g.fixed_rows::<3>(3).into_owned();
        let d = dr.norm();
        let closing = -dr.dot(&dv) / (d + 1.0e-6);
        let t_go = self.t_go(d, closing);

        let phi = cw_stm(self.n, t_go);
        let phi_rr = phi.fixed_view::<3, 3>(0, 0).into_owned();
        let phi_rv = phi.fixed_view::<3, 3>(0, 3).into_owned();

        let zem = phi_rr * dr + phi_rv * dv;
        let gv = phi_rv.transpose() * zem;
        let ng = gv.norm();
        if ng < 1.0e-6 {
            Vec3::zeros()
        } else {
            self.p.rho * (gv / ng)
        }
    }
}

impl GuardPolicy for ZemDgGuard {
    fn name(&self) -> &'static str {
        "zem_dg"
    }

    fn compute_acceleration(&self, x_b: &Vec6, _x_l: &Vec6, x_g: &Vec6, _t: f64) -> Vec3 {
        self.law(x_b, x_g)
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
        // Spec convention: Bandit frozen, Lady drifts (and is ignored by this
        // law), Guard rolls its own feedback forward.
        let x_b_frozen = *x_b;
        let mut xl = *x_l;
        let mut xg = *x_g;
        let mut out = Vec::with_capacity(hp);
        for _ in 0..hp {
            xl = a_d * xl;
            let u = self.law(&x_b_frozen, &xg);
            xg = a_d * xg + b_d * u;
            out.push(xg);
        }
        out
    }

    fn describe(&self) -> serde_json::Value {
        serde_json::json!({
            "name": "zem_dg",
            "rho": self.p.rho,
            "altitude_km": self.p.altitude_km,
            "n": self.n,
            "cap_t_go": self.p.cap_t_go,
            "closing_eps": self.p.closing_eps,
            "lady_aware": false,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use lbg_dynamics::{hcw_discretized, DEFAULT_ALTITUDE_KM, DEFAULT_DT};

    fn setup() -> (ZemDgGuard, Mat6, Mat6x3) {
        let n = mean_motion(DEFAULT_ALTITUDE_KM);
        let (a_d, b_d) = hcw_discretized(n, DEFAULT_DT);
        (ZemDgGuard::new(ZemDgParams::default()).unwrap(), a_d, b_d)
    }

    #[test]
    fn command_is_bang_bang_at_rho() {
        let (g, _, _) = setup();
        let x_b = Vec6::new(400.0, -250.0, 90.0, 1.5, -0.7, 0.2);
        let x_g = Vec6::new(-100.0, 60.0, -30.0, -0.3, 0.4, 0.05);
        let u = g.compute_acceleration(&x_b, &Vec6::zeros(), &x_g, 0.0);
        assert!((u.norm() - 0.05).abs() < 1e-12, "norm {} != rho", u.norm());
        for k in 0..3 {
            assert!(u[k].abs() <= 0.05 + 1e-15);
        }
    }

    #[test]
    fn thrusts_toward_a_closing_bandit() {
        // Bandit 200 m out along +x closing at 2 m/s; Guard at rest.
        // The ZEM is dominated by the range term, so the command points +x.
        let (g, _, _) = setup();
        let x_b = Vec6::new(200.0, 0.0, 0.0, -2.0, 0.0, 0.0);
        let x_g = Vec6::zeros();
        let u = g.compute_acceleration(&x_b, &Vec6::zeros(), &x_g, 0.0);
        assert!(u[0] > 0.0, "should thrust toward the Bandit: {u:?}");
    }

    #[test]
    fn receding_bandit_takes_the_bang_bang_branch() {
        let (g, _, _) = setup();
        // d = 100 m, opening at 3 m/s → closing = -3 < closing_eps.
        let t = g.t_go(100.0, -3.0);
        assert!((t - (2.0f64 * 100.0 / 0.05).sqrt()).abs() < 1e-12);
    }

    #[test]
    fn t_go_capped_at_ten_km_with_a_crawling_closing_rate() {
        let (g, _, _) = setup();
        // Uncapped this would be 1e4 / 2e-3 = 5e6 s, i.e. n·t_go ≈ 5.5e3 rad.
        let t = g.t_go(10_000.0, 2.0e-3);
        let n = mean_motion(DEFAULT_ALTITUDE_KM);
        assert!(t <= (2.0f64 * 10_000.0 / 0.05).sqrt() + 1e-9);
        assert!(n * t < 1.0, "n·t_go = {} must stay small", n * t);
    }

    #[test]
    fn uncapped_flag_restores_the_reference_estimate() {
        let g = ZemDgGuard::new(ZemDgParams { cap_t_go: false, ..Default::default() }).unwrap();
        let t = g.t_go(10_000.0, 2.0e-3);
        assert!((t - 10_000.0 / 2.0e-3).abs() < 1e-6);
    }

    #[test]
    fn coincident_states_command_zero() {
        let (g, _, _) = setup();
        let x = Vec6::new(10.0, 20.0, 30.0, 0.1, 0.2, 0.3);
        let u = g.compute_acceleration(&x, &Vec6::zeros(), &x, 0.0);
        assert_eq!(u, Vec3::zeros());
    }

    #[test]
    fn closes_on_a_ballistic_bandit() {
        let (g, a_d, b_d) = setup();
        let mut x_b = Vec6::new(1500.0, 400.0, -200.0, 0.0, 0.0, 0.0);
        let mut x_g = Vec6::new(0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        let d0 = (x_b.fixed_rows::<3>(0) - x_g.fixed_rows::<3>(0)).norm();
        for _ in 0..1000 {
            // 200 s at dt = 0.2
            let u = g.compute_acceleration(&x_b, &Vec6::zeros(), &x_g, 0.0);
            x_g = a_d * x_g + b_d * u;
            x_b = a_d * x_b;
        }
        let d1 = (x_b.fixed_rows::<3>(0) - x_g.fixed_rows::<3>(0)).norm();
        assert!(d1 < d0 - 500.0, "range {d0} → {d1} m in 200 s");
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

    #[test]
    fn lady_is_ignored() {
        let (g, _, _) = setup();
        let x_b = Vec6::new(400.0, -250.0, 90.0, 1.5, -0.7, 0.2);
        let x_g = Vec6::new(-100.0, 60.0, -30.0, -0.3, 0.4, 0.05);
        let u1 = g.compute_acceleration(&x_b, &Vec6::zeros(), &x_g, 0.0);
        let u2 = g.compute_acceleration(
            &x_b,
            &Vec6::new(900.0, 900.0, 900.0, 3.0, 3.0, 3.0),
            &x_g,
            0.0,
        );
        assert_eq!(u1, u2);
    }

    #[test]
    fn rejects_bad_params() {
        assert!(ZemDgGuard::new(ZemDgParams { rho: 0.0, ..Default::default() }).is_err());
        assert!(ZemDgGuard::new(ZemDgParams { closing_eps: 0.0, ..Default::default() }).is_err());
    }
}
