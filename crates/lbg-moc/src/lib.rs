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

use lbg_dynamics::{hcw_discretized, Vec3, Vec6};
use nalgebra::DVector;

pub use cbf::cbf_project;
pub use guards::build_guard;
pub use mpc::{solve_qp, KozInputs, MpcBuilder};
pub use params::MocParams;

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
    p.validate()?;
    let guard = build_guard(p)?;
    let (a_d, b_d) = hcw_discretized(p.n_mean_motion(), p.dt);
    let (hp, hu, n_sim) = (p.Hp, p.Hu, p.n_sim());
    let qbar = MpcBuilder::qbar_diag(hp, p.wL_pos, p.wL_vel, p.terminal_factor);
    let builder = MpcBuilder::new(&a_d, &b_d, hp, hu, &qbar, p.wU);

    let (mut xb, mut xl, mut xg) = (*b0, *l0, *g0);
    let mut logs = Logs::default();
    logs.x_b.push(arr(&xb));
    logs.x_l.push(arr(&xl));
    logs.x_g.push(arr(&xg));
    let mut u_prev = Vec3::zeros();
    let mut wp_idx = 0usize;

    for k in 0..n_sim {
        // Passive Lady: free-drift prediction over the horizon.
        let mut target = DVector::zeros(6 * hp);
        let mut x = xl;
        for i in 0..hp {
            x = a_d * x;
            target.rows_mut(i * 6, 6).copy_from(&x);
        }

        // Relative waypoints: offset the whole Lady prediction.
        if wp_idx < p.waypoints.len() {
            let off = Vec3::from(p.waypoints[wp_idx]);
            if (pos(&xb) - (pos(&xl) + off)).norm() < p.wp_radius {
                wp_idx += 1;
            }
            if wp_idx < p.waypoints.len() {
                let off = Vec3::from(p.waypoints[wp_idx]);
                for i in 0..hp {
                    for d in 0..3 {
                        target[i * 6 + d] += off[d];
                    }
                }
            }
        }

        let xg_pred = guard.predict_horizon(&xb, &xl, &xg, &a_d, &b_d, hp);
        let d_bg_now = (pos(&xb) - pos(&xg)).norm().max(1e-9);
        let kkoz = if d_bg_now > p.d_min + p.buffer_extra { 0 } else { p.Kkoz.min(hp) };

        let qp = builder.build_qp(
            &xb,
            &target,
            p.u_max,
            p.du_max,
            &u_prev,
            &KozInputs { xg_pred: &xg_pred, kkoz, dmin: p.d_min, gamma_k: p.gammaK, w_koz: p.wKOZ },
        );
        let (z, ok) = solve_qp(&qp);
        let mut u_cmd = if ok {
            Vec3::new(z[0], z[1], z[2])
        } else {
            logs.qp_failures += 1;
            (pos(&xl) - pos(&xb)).map(|v| 1e-3 * if v > 0.0 { 1.0 } else if v < 0.0 { -1.0 } else { 0.0 })
        };

        // Belt-and-suspenders rate and magnitude limits.
        let du = (u_cmd - u_prev).map(|v| v.clamp(-p.du_max, p.du_max));
        u_cmd = (u_prev + du).map(|v| v.clamp(-p.u_max, p.u_max));

        // Hard ECBF projection.
        let r_bg = pos(&xb) - pos(&xg);
        let v_bg = xb.fixed_rows::<3>(3) - xg.fixed_rows::<3>(3);
        let d_bg_k = r_bg.norm().max(1e-9);
        let n_hat = r_bg / d_bg_k;
        let h_val = d_bg_k - p.d_min;
        let h_dot = n_hat.dot(&v_bg);
        let a_g = guard.compute_acceleration(&xb, &xl, &xg, k as f64 * p.dt);
        let rhs = -n_hat.dot(&a_g) - p.cbf_k1 * h_dot - p.cbf_k0 * h_val;
        let u_safe = if p.use_CBF { cbf_project(&u_cmd, &n_hat, rhs, p.u_max) } else { u_cmd };
        logs.cbf_active.push((u_safe - u_cmd).norm() > 1e-6);

        let d_bl_k = (pos(&xb) - pos(&xl)).norm();
        logs.d_bl.push(d_bl_k);
        logs.d_bg.push((pos(&xb) - pos(&xg)).norm());
        logs.u_b.push([u_safe[0], u_safe[1], u_safe[2]]);

        xb = a_d * xb + b_d * u_safe;
        xl = a_d * xl;
        xg = a_d * xg + b_d * a_g;
        logs.x_b.push(arr(&xb));
        logs.x_l.push(arr(&xl));
        logs.x_g.push(arr(&xg));
        u_prev = u_safe;

        if d_bl_k < 1.0 {
            break;
        }
    }
    let score = composite_score(logs.d_bl_min(), logs.d_bg_min());
    Ok((logs, score))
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
