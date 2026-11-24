//! LQDG-hybrid Guard — the fourth adversary of the Mixture-of-Claws paper
//! (Lewis & Wu): defaults to the Lady-anchored defender objective, but
//! transitions opportunistically to direct interception when geometric
//! triggers are met, with hysteresis on the return condition.
//!
//! Both feedback gains are computed once at construction from the same GARE
//! machinery as `lqdg` / `lqdg_defender`, each with its sub-policy's own
//! default weights (defender rB = 1e8 with the gain negated for the flipped
//! defender coordinates; direct rB = 1e7 on z = x_B − x_G).
//!
//! Trigger geometry (configurable; manuscript values can drop in later):
//! Guard–Bandit range < `engage_on` → direct interception; range >
//! `engage_off` (> engage_on) → back to defender. The band between the two
//! thresholds is the hysteresis region where the current mode persists.
//!
//! Two opt-in fields reproduce the Mixture-of-Claws Python reference
//! (`MetaAgentTest/lbg_core/guard_lqdg_hybrid.py`): `closing_threshold`
//! gates defender -> intercept on the Bandit closing on Lady
//! (`unit(r_L - r_B) . v_B > threshold`), and `freeze_predict_mode` holds the
//! current mode across `predict_horizon` instead of re-running hysteresis in
//! the rollout. Both default off, so the world-model guard bank is unchanged.
//! The MoC simulator passes engage_on 200, engage_off 300, threshold 0.5 and
//! a frozen prediction mode.

use std::sync::atomic::{AtomicBool, Ordering};

use lbg_dynamics::{clip3, hcw_discretized, mean_motion, Mat3, Mat3x6, Mat6, Mat6x3, Vec3, Vec6};
use serde::Deserialize;

use crate::lqdg::solve_with_gamma_bump;
use crate::GuardPolicy;

#[derive(Debug, Clone, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct LqdgHybridParams {
    pub q_pos: f64,
    pub q_vel: f64,
    pub rg_diag: f64,
    /// Bandit control penalty for the defender-mode game (matches lqdg_defender).
    pub rb_diag_defender: f64,
    /// Bandit control penalty for the direct-interception game (matches lqdg).
    pub rb_diag_direct: f64,
    pub gamma: f64,
    pub alpha: f64,
    /// Guard–Bandit range below which direct interception engages, m.
    pub engage_on: f64,
    /// Guard–Bandit range above which the Guard returns to the defender
    /// objective, m. Must exceed `engage_on` (hysteresis band).
    pub engage_off: f64,
    /// Bandit-toward-Lady closing speed (m/s) that must also be exceeded to
    /// enter interception. `None` disables the gate.
    pub closing_threshold: Option<f64>,
    /// Hold the current mode for the whole prediction horizon.
    pub freeze_predict_mode: bool,
    pub n_mean_motion: Option<f64>,
    pub dt: f64,
    pub altitude_km: f64,
    pub u_clip: f64,
    pub gamma_max: f64,
}

impl Default for LqdgHybridParams {
    fn default() -> Self {
        Self {
            q_pos: 1.0,
            q_vel: 100.0,
            rg_diag: 1.0e8,
            rb_diag_defender: 1.0e8,
            rb_diag_direct: 1.0e7,
            gamma: 3.0,
            alpha: 0.4,
            engage_on: 250.0,
            engage_off: 350.0,
            closing_threshold: None,
            freeze_predict_mode: false,
            n_mean_motion: None,
            dt: 0.2,
            altitude_km: 400.0,
            u_clip: 0.05,
            gamma_max: 100.0,
        }
    }
}

pub struct LqdgHybridGuard {
    /// Defender-mode gain, already negated: u_G = -k_def (x_G - x_def).
    k_def: Mat3x6,
    /// Direct-interception gain: u_G = -k_dir (x_B - x_G).
    k_dir: Mat3x6,
    pub gamma_used_defender: f64,
    pub gamma_used_direct: f64,
    /// Current mode: true = direct interception. Interior mutability so the
    /// stateless trait methods can carry hysteresis across ticks.
    intercepting: AtomicBool,
    p: LqdgHybridParams,
    n: f64,
}

impl LqdgHybridGuard {
    pub fn new(params: LqdgHybridParams) -> Result<Self, String> {
        if !(params.alpha > 0.0 && params.alpha < 1.0) {
            return Err(format!("alpha must be in (0, 1), got {}", params.alpha));
        }
        if params.engage_off <= params.engage_on {
            return Err(format!(
                "engage_off ({}) must exceed engage_on ({}) for hysteresis",
                params.engage_off, params.engage_on
            ));
        }
        let n = params
            .n_mean_motion
            .unwrap_or_else(|| mean_motion(params.altitude_km));
        let q = Mat6::from_diagonal(&Vec6::new(
            params.q_pos, params.q_pos, params.q_pos,
            params.q_vel, params.q_vel, params.q_vel,
        ));
        let r_g = Mat3::identity() * params.rg_diag;
        let (a_d, b_d) = hcw_discretized(n, params.dt);

        let (def_sol, gamma_def) = solve_with_gamma_bump(
            &a_d, &b_d, &q, &r_g,
            &(Mat3::identity() * params.rb_diag_defender),
            params.gamma, params.gamma_max,
        )
        .ok_or("LQDG-hybrid defender Riccati did not converge")?;
        let (dir_sol, gamma_dir) = solve_with_gamma_bump(
            &a_d, &b_d, &q, &r_g,
            &(Mat3::identity() * params.rb_diag_direct),
            params.gamma, params.gamma_max,
        )
        .ok_or("LQDG-hybrid direct Riccati did not converge")?;

        Ok(Self {
            k_def: -def_sol.k_g, // defender-coordinate sign flip
            k_dir: dir_sol.k_g,
            gamma_used_defender: gamma_def,
            gamma_used_direct: gamma_dir,
            intercepting: AtomicBool::new(false),
            p: params,
            n,
        })
    }

    /// Hysteresis update given the current Guard–Bandit range and the
    /// Bandit's closing speed on Lady.
    fn next_mode(&self, current: bool, d_gb: f64, closing: f64) -> bool {
        if current {
            d_gb <= self.p.engage_off
        } else {
            d_gb < self.p.engage_on && self.p.closing_threshold.map_or(true, |c| closing > c)
        }
    }

    /// `unit(r_L - r_B) . v_B`, zero when Bandit sits on Lady.
    fn closing(x_b: &Vec6, x_l: &Vec6) -> f64 {
        let bl = x_l.fixed_rows::<3>(0) - x_b.fixed_rows::<3>(0);
        let norm = bl.norm();
        if norm < 1e-9 {
            0.0
        } else {
            (bl / norm).dot(&x_b.fixed_rows::<3>(3))
        }
    }

    fn law(&self, mode_direct: bool, x_b: &Vec6, x_l: &Vec6, x_g: &Vec6) -> Vec3 {
        let u = if mode_direct {
            -(self.k_dir * (x_b - x_g))
        } else {
            let x_def = self.p.alpha * x_b + (1.0 - self.p.alpha) * x_l;
            -(self.k_def * (x_g - x_def))
        };
        clip3(&u, self.p.u_clip)
    }

    pub fn is_intercepting(&self) -> bool {
        self.intercepting.load(Ordering::Relaxed)
    }
}

impl GuardPolicy for LqdgHybridGuard {
    fn name(&self) -> &'static str {
        "lqdg_hybrid"
    }

    fn compute_acceleration(&self, x_b: &Vec6, x_l: &Vec6, x_g: &Vec6, _t: f64) -> Vec3 {
        let d_gb = (x_b.fixed_rows::<3>(0) - x_g.fixed_rows::<3>(0)).norm();
        let mode = self.next_mode(
            self.intercepting.load(Ordering::Relaxed),
            d_gb,
            Self::closing(x_b, x_l),
        );
        self.intercepting.store(mode, Ordering::Relaxed);
        self.law(mode, x_b, x_l, x_g)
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
        // Mode evolves on a LOCAL copy; the live hysteresis state is untouched.
        let x_b_frozen = *x_b;
        let mut mode = self.intercepting.load(Ordering::Relaxed);
        let mut xl = *x_l;
        let mut xg = *x_g;
        let mut out = Vec::with_capacity(hp);
        for _ in 0..hp {
            xl = a_d * xl;
            if !self.p.freeze_predict_mode {
                let d_gb = (x_b_frozen.fixed_rows::<3>(0) - xg.fixed_rows::<3>(0)).norm();
                mode = self.next_mode(mode, d_gb, Self::closing(&x_b_frozen, &xl));
            }
            let u = self.law(mode, &x_b_frozen, &xl, &xg);
            xg = a_d * xg + b_d * u;
            out.push(xg);
        }
        out
    }

    fn describe(&self) -> serde_json::Value {
        serde_json::json!({
            "name": "lqdg_hybrid",
            "alpha": self.p.alpha,
            "engage_on": self.p.engage_on,
            "engage_off": self.p.engage_off,
            "closing_threshold": self.p.closing_threshold,
            "freeze_predict_mode": self.p.freeze_predict_mode,
            "rG_diag": self.p.rg_diag,
            "rB_diag_defender": self.p.rb_diag_defender,
            "rB_diag_direct": self.p.rb_diag_direct,
            "gamma_requested": self.p.gamma,
            "gamma_used_defender": self.gamma_used_defender,
            "gamma_used_direct": self.gamma_used_direct,
            "u_clip": self.p.u_clip,
            "n_mean_motion": self.n,
            "intercepting": self.is_intercepting(),
            "K_def_norm": self.k_def.norm(),
            "K_dir_norm": self.k_dir.norm(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn guard() -> LqdgHybridGuard {
        LqdgHybridGuard::new(LqdgHybridParams::default()).unwrap()
    }

    #[test]
    fn defaults_to_defender_mode() {
        let g = guard();
        // Bandit far: defender mode; action matches the defender law.
        let x_b = Vec6::new(1000.0, 500.0, 0.0, 0.0, 0.0, 0.0);
        let x_l = Vec6::zeros();
        let x_g = Vec6::new(200.0, 100.0, 0.0, 0.0, 0.0, 0.0);
        let u = g.compute_acceleration(&x_b, &x_l, &x_g, 0.0);
        assert!(!g.is_intercepting());
        assert_eq!(u, g.law(false, &x_b, &x_l, &x_g));
    }

    #[test]
    fn engages_and_holds_through_hysteresis_band() {
        let g = guard();
        let x_l = Vec6::zeros();
        let close = Vec6::new(200.0, 0.0, 0.0, 0.0, 0.0, 0.0); // d_GB = 200 < 250
        let x_g = Vec6::zeros();
        g.compute_acceleration(&close, &x_l, &x_g, 0.0);
        assert!(g.is_intercepting(), "should engage below engage_on");
        // Inside the hysteresis band (250 < d < 350): mode persists.
        let band = Vec6::new(300.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        g.compute_acceleration(&band, &x_l, &x_g, 0.0);
        assert!(g.is_intercepting(), "hysteresis should hold in the band");
        // Beyond engage_off: returns to defender.
        let far = Vec6::new(400.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        g.compute_acceleration(&far, &x_l, &x_g, 0.0);
        assert!(!g.is_intercepting(), "should disengage above engage_off");
    }

    #[test]
    fn modes_differ() {
        let g = guard();
        let x_b = Vec6::new(300.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        let x_l = Vec6::zeros();
        let x_g = Vec6::new(100.0, 50.0, 0.0, 0.0, 0.0, 0.0);
        let u_def = g.law(false, &x_b, &x_l, &x_g);
        let u_dir = g.law(true, &x_b, &x_l, &x_g);
        assert!((u_def - u_dir).norm() > 1e-6, "modes should command differently");
    }

    #[test]
    fn clip_and_horizon() {
        let g = guard();
        let x_b = Vec6::new(2000.0, 2000.0, 2000.0, 0.0, 0.0, 0.0);
        let x_l = Vec6::zeros();
        let x_g = Vec6::new(-2000.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        let u = g.compute_acceleration(&x_b, &x_l, &x_g, 0.0);
        assert!(u.iter().all(|v| v.abs() <= 0.05 + 1e-15));

        let n = mean_motion(400.0);
        let (a_d, b_d) = hcw_discretized(n, 0.2);
        let h = g.predict_horizon(&x_b, &x_l, &x_g, &a_d, &b_d, 50);
        assert_eq!(h.len(), 50);
        assert!(h.iter().all(|s| s.iter().all(|v| v.is_finite())));
    }

    fn moc_guard() -> LqdgHybridGuard {
        LqdgHybridGuard::new(LqdgHybridParams {
            engage_on: 200.0,
            engage_off: 300.0,
            closing_threshold: Some(0.5),
            freeze_predict_mode: true,
            ..Default::default()
        })
        .unwrap()
    }

    #[test]
    fn closing_gate_blocks_a_loitering_bandit() {
        let g = moc_guard();
        let x_l = Vec6::new(500.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        let x_g = Vec6::zeros();
        // In range (d_GB = 100) but moving away from Lady: stays defender.
        let away = Vec6::new(100.0, 0.0, 0.0, -1.0, 0.0, 0.0);
        g.compute_acceleration(&away, &x_l, &x_g, 0.0);
        assert!(!g.is_intercepting());
        // Same range, closing on Lady at 1 m/s > 0.5: engages.
        let closing = Vec6::new(100.0, 0.0, 0.0, 1.0, 0.0, 0.0);
        g.compute_acceleration(&closing, &x_l, &x_g, 0.0);
        assert!(g.is_intercepting());
        // Once engaged, the gate does not apply to staying engaged.
        g.compute_acceleration(&away, &x_l, &x_g, 0.0);
        assert!(g.is_intercepting());
    }

    #[test]
    fn frozen_prediction_holds_the_current_mode() {
        let g = moc_guard();
        let n = mean_motion(400.0);
        let (a_d, b_d) = hcw_discretized(n, 0.2);
        // Defender mode, Guard starting well inside engage_on of a frozen
        // Bandit: an unfrozen rollout would switch, a frozen one must not.
        let x_b = Vec6::new(150.0, 0.0, 0.0, 1.0, 0.0, 0.0);
        let x_l = Vec6::new(800.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        let x_g = Vec6::zeros();
        let h = g.predict_horizon(&x_b, &x_l, &x_g, &a_d, &b_d, 20);
        let mut xg = x_g;
        let mut xl = x_l;
        for s in &h {
            xl = a_d * xl;
            xg = a_d * xg + b_d * g.law(false, &x_b, &xl, &xg);
            assert_eq!(*s, xg);
        }
    }

    #[test]
    fn validates_params() {
        assert!(LqdgHybridGuard::new(LqdgHybridParams {
            engage_on: 300.0,
            engage_off: 250.0,
            ..Default::default()
        })
        .is_err());
        assert!(LqdgHybridGuard::new(LqdgHybridParams {
            alpha: 1.5,
            ..Default::default()
        })
        .is_err());
    }
}
