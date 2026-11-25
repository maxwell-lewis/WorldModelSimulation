//! Mixture-of-Claws LBG simulator, ported from
//! `MetaAgentTest/lbg_core/simulate.py`.
//!
//! The Bandit runs the lifted-prediction MPC with a soft predictive keep-out
//! (`mpc`) and a hard relative-degree-2 ECBF projection (`cbf`); the Guard is
//! any `lbg-policies` guard selected by MoC name (`guards`); the Lady is
//! passive (HCW drift, no thrust). The step order, the fallback paths and
//! the score are the Python ones:
//!
//!   score = d_BL_min^2 + 1e6 / (d_BG_min + 0.1)

pub mod cbf;
pub mod guards;
pub mod mpc;
pub mod params;
pub mod session;

use lbg_dynamics::{hcw_discretized, Vec3, Vec6};
use nalgebra::DVector;

pub use cbf::cbf_project;
pub use guards::build_guard;
pub use mpc::{solve_qp, KozInputs, MpcBuilder};
pub use params::MocParams;
pub use session::{Session, StopReport, Triggers, TUNABLE_KEYS};

/// Default initial conditions (LVLH), the MoC off-axis geometry.
pub const B0: [f64; 6] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
pub const L0: [f64; 6] = [800.0, 200.0, -50.0, 0.0, 0.0, 0.0];
pub const G0: [f64; 6] = [-500.0, -200.0, 100.0, 0.0, 0.0, 0.0];

#[derive(Debug, Clone, Default)]
pub struct Logs {
    /// N + 1 states each (fewer when Lady is reached early).
    pub x_b: Vec<[f64; 6]>,
    pub x_l: Vec<[f64; 6]>,
    pub x_g: Vec<[f64; 6]>,
    /// N controls.
    pub u_b: Vec<[f64; 3]>,
    pub d_bl: Vec<f64>,
    pub d_bg: Vec<f64>,
    pub cbf_active: Vec<bool>,
    /// Steps where the MPC QP failed and the fallback law flew.
    pub qp_failures: usize,
}

impl Logs {
    pub fn d_bl_min(&self) -> f64 {
        self.d_bl.iter().copied().fold(f64::INFINITY, f64::min)
    }
    pub fn d_bg_min(&self) -> f64 {
        self.d_bg.iter().copied().fold(f64::INFINITY, f64::min)
    }
}

pub fn composite_score(d_bl_min: f64, d_bg_min: f64) -> f64 {
    d_bl_min * d_bl_min + 1.0e6 / (d_bg_min + 0.1)
}

fn arr(v: &Vec6) -> [f64; 6] {
    [v[0], v[1], v[2], v[3], v[4], v[5]]
}

fn pos(v: &Vec6) -> Vec3 {
    v.fixed_rows::<3>(0).into_owned()
}

/// Run the closed loop. Returns (logs, score).
pub fn simulate(p: &MocParams, b0: &Vec6, l0: &Vec6, g0: &Vec6) -> Result<(Logs, f64), String> {
    let mut s = Session::new(p, b0, l0, g0)?;
    s.run_to_end();
    let score = s.score();
    Ok((s.into_logs(), score))
}

/// One MPC solve with caller-supplied Lady target stack and Guard
/// prediction (the `mpc_solve` skill). Returns (z, ok, dim_u, dim_s,
/// predicted Bandit stack).
pub fn mpc_step(
    p: &MocParams,
    x_b: &Vec6,
    target: &DVector<f64>,
    xg_pred: &[Vec6],
    u_prev: &Vec3,
    kkoz: usize,
) -> Result<(DVector<f64>, bool, usize, usize, DVector<f64>), String> {
    p.validate()?;
    if target.len() != 6 * p.Hp || xg_pred.len() < kkoz {
        return Err("target stack must be 6*Hp long and xg_pred cover Kkoz".into());
    }
    let (a_d, b_d) = hcw_discretized(p.n_mean_motion(), p.dt);
    let qbar = MpcBuilder::qbar_diag(p.Hp, p.wL_pos, p.wL_vel, p.terminal_factor);
    let builder = MpcBuilder::new(&a_d, &b_d, p.Hp, p.Hu, &qbar, p.wU);
    let qp = builder.build_qp(
        x_b,
        target,
        p.u_max,
        p.du_max,
        u_prev,
        &KozInputs { xg_pred, kkoz, dmin: p.d_min, gamma_k: p.gammaK, w_koz: p.wKOZ },
    );
    let (z, ok) = solve_qp(&qp);
    let x_pred = builder.predict(x_b, &z.rows(0, qp.dim_u).into_owned());
    Ok((z, ok, qp.dim_u, qp.dim_s, x_pred))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_scenario_runs_and_scores() {
        let p = MocParams { T_sim: 60.0, ..Default::default() };
        let (logs, score) = simulate(&p, &Vec6::from(B0), &Vec6::from(L0), &Vec6::from(G0)).unwrap();
        assert_eq!(logs.d_bl.len(), 300);
        assert_eq!(logs.x_b.len(), 301);
        assert_eq!(logs.qp_failures, 0);
        assert!(logs.d_bl.last().unwrap() < logs.d_bl.first().unwrap(), "Bandit closes on Lady");
        assert!((score - composite_score(logs.d_bl_min(), logs.d_bg_min())).abs() < 1e-9);
        assert!(logs.u_b.iter().all(|u| u.iter().all(|v| v.abs() <= p.u_max + 1e-12)));
    }

    #[test]
    fn lady_is_passive_drift() {
        let p = MocParams { T_sim: 20.0, ..Default::default() };
        let (logs, _) = simulate(&p, &Vec6::from(B0), &Vec6::from(L0), &Vec6::from(G0)).unwrap();
        let (a_d, _) = hcw_discretized(p.n_mean_motion(), p.dt);
        let mut x = Vec6::from(L0);
        for s in &logs.x_l {
            assert_eq!(*s, arr(&x));
            x = a_d * x;
        }
    }

    #[test]
    fn every_moc_guard_builds() {
        for g in lbg_policies::moc_policies() {
            let kw = if *g == "pd" || *g == "lqdg" { serde_json::json!({}) } else { serde_json::json!({"alpha": 0.3}) };
            let p = MocParams { guard_policy: g.to_string(), guard_policy_kwargs: kw, ..Default::default() };
            build_guard(&p).unwrap_or_else(|e| panic!("{g}: {e}"));
        }
        let bad = MocParams { guard_policy: "lqdg".into(), guard_policy_kwargs: serde_json::json!({"alpah": 0.3}), ..Default::default() };
        assert!(build_guard(&bad).is_err());
    }
}
