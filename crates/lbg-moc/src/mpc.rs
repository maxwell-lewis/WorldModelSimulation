//! Bandit MPC: lifted prediction, move blocking, the dense QP and its solve.
//! Ports `MetaAgentTest/lbg_core/{prediction,mpc_qp}.py` and `_solve_qp`.
//!
//! Decision variable z = [U_block (3 Hu); s (Kkoz)]:
//!
//!   J = ||X - X_L||^2_Qbar + ||U||^2_Rbar + w_KOZ ||s||^2,
//!   X = Phi x0 + Gamma T U
//!
//! subject to |U| <= u_max, the rate limit |Delta U| <= du_max (U_{-1} =
//! u_prev), and the linearized predictive keep-out for i = 1..Kkoz:
//! n_i^T (r_B^(i) - r_G^(i)) + gammaK h_i^0 + s_i >= 0, 0 <= s_i <= s_max.
//!
//! Python solves it with OSQP at default tolerance (1e-3), which is loose
//! enough to move a 900 s trajectory by tens of metres. The QP is strictly
//! convex (Rbar > 0, w_KOZ > 0), so its solution is unique; it is solved
//! here with Clarabel to ~1e-8 and validated against OSQP run at 1e-9.

use clarabel::algebra::CscMatrix;
use clarabel::solver::{
    DefaultSettingsBuilder, DefaultSolver, IPSolver, SolverStatus, SupportedConeT,
};
use lbg_dynamics::{Mat6, Mat6x3, Vec3, Vec6};
use nalgebra::{DMatrix, DVector};

/// Form of the predictive keep-out row. The default is the row of the Python reference,
/// n^T (r_B - r_G) + gammaK h^0 + s >= 0, which `tests/python_parity.rs` pins; it is slack
/// whenever the predicted separation is positive. Setting the environment variable
/// `LBG_MOC_KOZ_ROW=barrier` before the first step selects the first-order barrier
/// condition h_dot + gammaK h + s >= 0 instead, for sensitivity studies only
/// (`moc/live/sign_check.py`).
fn koz_row_is_barrier() -> bool {
    static BARRIER: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *BARRIER.get_or_init(|| std::env::var("LBG_MOC_KOZ_ROW").as_deref() == Ok("barrier"))
}

/// Phi (6Hp x 6) and Gamma (6Hp x 3Hp) with X = Phi x0 + Gamma U.
pub fn prediction_matrices(a: &Mat6, b: &Mat6x3, hp: usize) -> (DMatrix<f64>, DMatrix<f64>) {
    let mut pows = vec![Mat6::identity()];
    for k in 0..hp {
        let next = a * pows[k];
        pows.push(next);
    }
    let mut phi = DMatrix::zeros(6 * hp, 6);
    let mut gamma = DMatrix::zeros(6 * hp, 3 * hp);
    for i in 1..=hp {
        phi.view_mut(((i - 1) * 6, 0), (6, 6)).copy_from(&pows[i]);
        for j in 0..i {
            let blk = pows[i - 1 - j] * b;
            gamma.view_mut(((i - 1) * 6, j * 3), (6, 3)).copy_from(&blk);
        }
    }
    (phi, gamma)
}

/// T (3Hp x 3Hu): u_full[k] = u_block[min(k, Hu - 1)].
pub fn move_blocking_matrix(hp: usize, hu: usize) -> DMatrix<f64> {
    assert!(hu >= 1 && hu <= hp);
    let mut t = DMatrix::zeros(3 * hp, 3 * hu);
    for k in 0..hp {
        let j = k.min(hu - 1);
        for d in 0..3 {
            t[(k * 3 + d, j * 3 + d)] = 1.0;
        }
    }
    t
}

pub struct MpcBuilder {
    pub hp: usize,
    pub hu: usize,
    pub dim_u: usize,
    pub phi: DMatrix<f64>,
    /// Gamma T, 6Hp x 3Hu.
    pub gt: DMatrix<f64>,
    gt_t_qbar: DMatrix<f64>,
    h_uu: DMatrix<f64>,
    d: DMatrix<f64>,
}

pub struct Qp {
    pub h: DMatrix<f64>,
    pub f: DVector<f64>,
    /// A_ineq z <= b_ineq
    pub a: DMatrix<f64>,
    pub b: DVector<f64>,
    pub lb: DVector<f64>,
    pub ub: DVector<f64>,
    pub dim_u: usize,
    pub dim_s: usize,
}

pub struct KozInputs<'a> {
    /// Predicted Guard states, one per horizon step.
    pub xg_pred: &'a [Vec6],
    pub kkoz: usize,
    pub dmin: f64,
    pub gamma_k: f64,
    pub w_koz: f64,
}

impl MpcBuilder {
    /// `qbar_diag` is the diagonal of Qbar (length 6Hp); `w_u` scales Rbar = w_u I.
    pub fn new(a_d: &Mat6, b_d: &Mat6x3, hp: usize, hu: usize, qbar_diag: &DVector<f64>, w_u: f64) -> Self {
        let (phi, gamma) = prediction_matrices(a_d, b_d, hp);
        let t = move_blocking_matrix(hp, hu);
        let gt = &gamma * &t;
        let mut gt_t_qbar = gt.transpose();
        for (c, q) in qbar_diag.iter().enumerate() {
            gt_t_qbar.column_mut(c).scale_mut(*q);
        }
        let dim_u = 3 * hu;
        let h_uu = 2.0 * (&gt_t_qbar * &gt + DMatrix::identity(dim_u, dim_u) * w_u);
        let mut d = DMatrix::zeros(dim_u, dim_u);
        for k in 0..hu {
            for i in 0..3 {
                d[(k * 3 + i, k * 3 + i)] += 1.0;
                if k > 0 {
                    d[(k * 3 + i, (k - 1) * 3 + i)] -= 1.0;
                }
            }
        }
        Self { hp, hu, dim_u, phi, gt, gt_t_qbar, h_uu, d }
    }

    /// Qbar diagonal for weights (w_pos, w_vel) with the last block scaled.
    pub fn qbar_diag(hp: usize, w_pos: f64, w_vel: f64, terminal_factor: f64) -> DVector<f64> {
        let mut q = DVector::zeros(6 * hp);
        for i in 0..hp {
            for k in 0..6 {
                let w = if k < 3 { w_pos } else { w_vel };
                q[i * 6 + k] = if i == hp - 1 { w * terminal_factor } else { w };
            }
        }
        q
    }

    pub fn build_qp(
        &self,
        x0: &Vec6,
        target_stack: &DVector<f64>,
        u_max: f64,
        du_max: f64,
        u_prev: &Vec3,
        koz: &KozInputs,
    ) -> Qp {
        let s_max = 100.0;
        let dim_u = self.dim_u;
        let dim_s = koz.kkoz;
        let dim_z = dim_u + dim_s;
        let x0d = DVector::from_column_slice(x0.as_slice());
        let phi_x0 = &self.phi * &x0d;

        let mut h = DMatrix::zeros(dim_z, dim_z);
        h.view_mut((0, 0), (dim_u, dim_u)).copy_from(&self.h_uu);
        for i in 0..dim_s {
            h[(dim_u + i, dim_u + i)] = 2.0 * koz.w_koz;
        }
        let h = 0.5 * (&h + h.transpose());

        let mut f = DVector::zeros(dim_z);
        f.rows_mut(0, dim_u).copy_from(&(-2.0 * &self.gt_t_qbar * (target_stack - &phi_x0)));

        let mut lb = DVector::zeros(dim_z);
        let mut ub = DVector::zeros(dim_z);
        for i in 0..dim_u {
            lb[i] = -u_max;
            ub[i] = u_max;
        }
        for i in dim_u..dim_z {
            lb[i] = 0.0;
            ub[i] = s_max;
        }

        let n_rows = 2 * dim_u + dim_s;
        let mut a = DMatrix::zeros(n_rows, dim_z);
        let mut b = DVector::zeros(n_rows);
        a.view_mut((0, 0), (dim_u, dim_u)).copy_from(&self.d);
        a.view_mut((dim_u, 0), (dim_u, dim_u)).copy_from(&(-&self.d));
        for i in 0..dim_u {
            let off = if i < 3 { u_prev[i] } else { 0.0 };
            b[i] = du_max + off;
            b[dim_u + i] = du_max - off;
        }
        for i in 1..=dim_s {
            let r = (i - 1) * 6;
            let r_b_off = Vec3::new(phi_x0[r], phi_x0[r + 1], phi_x0[r + 2]);
            let r_g = koz.xg_pred[i - 1].fixed_rows::<3>(0).into_owned();
            let r_bg = r_b_off - r_g;
            let d_nom = r_bg.norm().max(1e-6);
            let n_hat = r_bg / d_nom;
            let h_i0 = d_nom - koz.dmin;
            let row = 2 * dim_u + i - 1;
            if koz_row_is_barrier() {
                // h_dot + gammaK h + s >= 0 with n_hat held at its nominal direction.
                let v_b_off = Vec3::new(phi_x0[r + 3], phi_x0[r + 4], phi_x0[r + 5]);
                let v_g = koz.xg_pred[i - 1].fixed_rows::<3>(3).into_owned();
                for c in 0..dim_u {
                    let mut s = 0.0;
                    for k in 0..3 {
                        s += n_hat[k] * (self.gt[(r + 3 + k, c)] + koz.gamma_k * self.gt[(r + k, c)]);
                    }
                    a[(row, c)] = -s;
                }
                a[(row, dim_u + i - 1)] = -1.0;
                b[row] = n_hat.dot(&(v_b_off - v_g)) + koz.gamma_k * h_i0;
                continue;
            }
            for c in 0..dim_u {
                let mut s = 0.0;
                for k in 0..3 {
                    s += n_hat[k] * self.gt[(r + k, c)];
                }
                a[(row, c)] = -s;
            }
            a[(row, dim_u + i - 1)] = -1.0;
            b[row] = n_hat.dot(&r_bg) + koz.gamma_k * h_i0;
        }
        Qp { h, f, a, b, lb, ub, dim_u, dim_s }
    }

    /// Predicted Bandit state stack X = Phi x0 + Gamma T U.
    pub fn predict(&self, x0: &Vec6, u_block: &DVector<f64>) -> DVector<f64> {
        &self.phi * DVector::from_column_slice(x0.as_slice()) + &self.gt * u_block
    }
}

fn csc_from_dense(m: &DMatrix<f64>, upper_only: bool) -> CscMatrix<f64> {
    let (nr, nc) = m.shape();
    let mut colptr = Vec::with_capacity(nc + 1);
    let mut rowval = Vec::new();
    let mut nzval = Vec::new();
    colptr.push(0);
    for j in 0..nc {
        let last = if upper_only { (j + 1).min(nr) } else { nr };
        for i in 0..last {
            let v = m[(i, j)];
            if v != 0.0 {
                rowval.push(i);
                nzval.push(v);
            }
        }
        colptr.push(rowval.len());
    }
    CscMatrix::new(nr, nc, colptr, rowval, nzval)
}

/// min 0.5 z^T H z + f^T z  s.t.  A z <= b, lb <= z <= ub. Returns
/// (z, ok); `ok` is false unless Clarabel reports Solved / AlmostSolved,
/// matching Python's `status_val in (1, 2)` (solved / solved inaccurate).
pub fn solve_qp(qp: &Qp) -> (DVector<f64>, bool) {
    let n = qp.h.nrows();
    let m_ineq = qp.a.nrows();
    let m = m_ineq + 2 * n;
    let mut a_all = DMatrix::zeros(m, n);
    let mut b_all = DVector::zeros(m);
    a_all.view_mut((0, 0), (m_ineq, n)).copy_from(&qp.a);
    b_all.rows_mut(0, m_ineq).copy_from(&qp.b);
    for i in 0..n {
        a_all[(m_ineq + i, i)] = 1.0;
        b_all[m_ineq + i] = qp.ub[i];
        a_all[(m_ineq + n + i, i)] = -1.0;
        b_all[m_ineq + n + i] = -qp.lb[i];
    }
    let p = csc_from_dense(&qp.h, true);
    let a = csc_from_dense(&a_all, false);
    let q: Vec<f64> = qp.f.iter().copied().collect();
    let b: Vec<f64> = b_all.iter().copied().collect();
    let cones = [SupportedConeT::NonnegativeConeT(m)];
    let settings = DefaultSettingsBuilder::default()
        .verbose(false)
        .build()
        .expect("clarabel settings");
    let mut solver = match DefaultSolver::new(&p, &q, &a, &b, &cones, settings) {
        Ok(s) => s,
        Err(_) => return (DVector::zeros(n), false),
    };
    solver.solve();
    match solver.solution.status {
        SolverStatus::Solved | SolverStatus::AlmostSolved => {
            let x = DVector::from_vec(solver.solution.x.clone());
            let duals = DVector::from_vec(solver.solution.z.clone());
            let x = refine(&qp.h, &qp.f, &a_all, &b_all, &x, &duals).unwrap_or(x);
            (x, true)
        }
        _ => (DVector::zeros(n), false),
    }
}

/// Primal active-set refinement of an interior-point solution.
///
/// The MPC objective is nearly flat along some control directions (tiny
/// Rbar against a large tracking cost), so a 1e-8 interior-point solution can
/// land 1e-2 m/s^2 from the true optimum at a cost 1e-9 (relative) away, and
/// miss constraints whose multipliers are tiny. Starting from Clarabel's
/// point with its strongly active constraints as the working set, run the
/// textbook primal active-set method (Nocedal & Wright, Alg. 16.3) to the
/// exact optimum. Returns None, and the caller keeps Clarabel's point, if the
/// start is infeasible or the method does not settle.
fn refine(
    h: &DMatrix<f64>,
    f: &DVector<f64>,
    a: &DMatrix<f64>,
    b: &DVector<f64>,
    x0: &DVector<f64>,
    duals: &DVector<f64>,
) -> Option<DVector<f64>> {
    let n = h.nrows();
    let m_all = a.nrows();
    // Feasibility tolerance for the result: rounding in a KKT solve at
    // cond(H) ~ 1e11 (wKOZ = 1e10) leaves slacks of order -1e-9.
    let tol_b = |i: usize| 1e-7 * (1.0 + b[i].abs());
    let mut x = x0.clone();
    let slack0 = b - a * &x;
    if (0..m_all).any(|i| slack0[i] < -1e-6 * (1.0 + b[i].abs())) {
        return None;
    }

    // Working set: strongly active constraints, kept linearly independent
    // with an incremental Gram-Schmidt basis of their rows.
    let dmax = duals.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    let mut cand: Vec<usize> = (0..m_all)
        .filter(|&i| duals[i] > 1e-6 * (1.0 + dmax) && slack0[i].abs() < 1e-6 * (1.0 + b[i].abs()))
        .collect();
    cand.sort_by(|&p, &q| duals[q].partial_cmp(&duals[p]).unwrap());
    let mut basis: Vec<DVector<f64>> = Vec::new();
    let mut w: Vec<usize> = Vec::new();
    for i in cand {
        let row = a.row(i).transpose();
        let mut r = row.clone();
        for q in &basis {
            let c = q.dot(&r);
            r -= c * q;
        }
        if r.norm() > 1e-8 * row.norm() && w.len() < n {
            basis.push(&r / r.norm());
            w.push(i);
        }
    }

    // After a full, unblocked step x minimizes the working-set subproblem;
    // the next step is then rounding noise (cond(H) reaches ~1e8), so it is
    // treated as zero rather than compared against an absolute threshold.
    let mut at_sub_min = false;
    for _ in 0..(4 * n + 50) {
        let g = h * &x + f;
        let k = w.len();
        let mut kkt = DMatrix::zeros(n + k, n + k);
        let mut rhs = DVector::zeros(n + k);
        kkt.view_mut((0, 0), (n, n)).copy_from(h);
        rhs.rows_mut(0, n).copy_from(&(-&g));
        for (r, &i) in w.iter().enumerate() {
            for c in 0..n {
                kkt[(n + r, c)] = a[(i, c)];
                kkt[(c, n + r)] = a[(i, c)];
            }
        }
        let sol = kkt.lu().solve(&rhs)?;
        let p = sol.rows(0, n).into_owned();
        let lam = sol.rows(n, k).into_owned();
        if !p.iter().chain(lam.iter()).all(|v| v.is_finite()) {
            return None;
        }
        if at_sub_min || p.amax() <= 1e-12 * (1.0 + x.amax()) {
            at_sub_min = false;
            let lmax = lam.iter().fold(0.0f64, |m, v| m.max(v.abs()));
            match lam.iter().enumerate().min_by(|p, q| p.1.partial_cmp(q.1).unwrap()) {
                Some((j, &l)) if l < -1e-10 * (1.0 + lmax) => {
                    w.remove(j);
                }
                _ => {
                    let viol = b - a * &x;
                    return (0..m_all).all(|i| viol[i] >= -tol_b(i)).then_some(x);
                }
            }
        } else {
            let mut alpha = 1.0;
            let mut block = None;
            let ap = a * &p;
            let slack = b - a * &x;
            for i in 0..m_all {
                if w.contains(&i) || ap[i] <= 1e-14 * (1.0 + p.amax()) {
                    continue;
                }
                let ai = slack[i].max(0.0) / ap[i];
                if ai < alpha {
                    alpha = ai;
                    block = Some(i);
                }
            }
            x += alpha * &p;
            match block {
                Some(i) => w.push(i),
                None => at_sub_min = true,
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use lbg_dynamics::{hcw_discretized, mean_motion};

    #[test]
    fn lifted_prediction_matches_rollout() {
        let (a, b) = hcw_discretized(mean_motion(400.0), 0.2);
        let hp = 8;
        let (phi, gamma) = prediction_matrices(&a, &b, hp);
        let x0 = Vec6::new(1.0, -2.0, 3.0, 0.1, 0.2, -0.3);
        let us: Vec<Vec3> = (0..hp).map(|k| Vec3::new(k as f64 * 0.01, -0.02, 0.005)).collect();
        let ustack = DVector::from_iterator(3 * hp, us.iter().flat_map(|u| u.iter().copied()));
        let lifted = &phi * DVector::from_column_slice(x0.as_slice()) + &gamma * ustack;
        let mut x = x0;
        for k in 0..hp {
            x = a * x + b * us[k];
            for d in 0..6 {
                assert!((lifted[k * 6 + d] - x[d]).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn move_blocking_holds_the_last_block() {
        let t = move_blocking_matrix(4, 2);
        let u = DVector::from_vec(vec![10.0, 20.0, 30.0, 1.0, 2.0, 3.0]);
        let full = t * u;
        let want = [10.0, 20.0, 30.0, 1.0, 2.0, 3.0, 1.0, 2.0, 3.0, 1.0, 2.0, 3.0];
        assert_eq!(full.as_slice(), &want);
    }

    #[test]
    fn unconstrained_solution_matches_the_normal_equations() {
        let (a, b) = hcw_discretized(1.13e-3, 1.0);
        let (hp, hu) = (10, 4);
        let q = MpcBuilder::qbar_diag(hp, 10.0, 1.0, 1.0);
        let bld = MpcBuilder::new(&a, &b, hp, hu, &q, 1e-6);
        let target = DVector::from_iterator(6 * hp, (0..hp).flat_map(|_| [1000.0, 0.0, 0.0, 0.0, 0.0, 0.0]));
        let koz = KozInputs { xg_pred: &[], kkoz: 0, dmin: 0.0, gamma_k: 0.0, w_koz: 0.0 };
        // Bounds far outside the ~1.5e3 unconstrained optimum.
        let qp = bld.build_qp(&Vec6::zeros(), &target, 1e6, 1e6, &Vec3::zeros(), &koz);
        let exact = qp.h.clone().lu().solve(&(-&qp.f)).unwrap();
        let (z, ok) = solve_qp(&qp);
        assert!(ok);
        assert!(z[0] > z[1].abs() && z[0] > 0.0, "first control points toward Lady at +x");
        let rel = (&z - &exact).norm() / exact.norm();
        assert!(rel < 1e-6, "rel err {rel}");
    }
}
