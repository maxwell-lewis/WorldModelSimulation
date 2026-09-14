//! Game algebraic Riccati equation (GARE) solver for the zero-sum LQ game.
//!
//! Solves the saddle-point discrete Riccati equation
//!
//! ```text
//! P = A_dᵀ P A_d + Q − A_dᵀ P ~B (~R + ~Bᵀ P ~B)⁻¹ ~Bᵀ P A_d
//! ```
//!
//! with `~B = [-B_d, B_d]`, `~R = blkdiag(R_G, -γ² R_B)` (indefinite), by
//! direct fixed-point iteration `P_{n+1} = RHS(P_n)` starting from `P_0 = Q`
//! (the method the Python module docstring describes). For this system the
//! closed-loop poles sit very near 1, so convergence takes ~10k cheap 6×6
//! iterations; the result matches scipy's `solve_discrete_are` to ~1e-9
//! relative.
//!
//! Failure modes treated as "no solution at this γ": the inner matrix
//! `M = ~R + ~Bᵀ P ~B` singular, `M` losing the saddle-point inertia
//! (3 positive / 3 negative eigenvalues, matching `~R`), `‖P‖` blowing up
//! (> 1e16), or no convergence within the iteration cap.

use lbg_dynamics::{Mat3, Mat3x6, Mat6, Mat6x3};

pub struct GareSolution {
    pub p: Mat6,
    /// Guard's gain (top 3 rows of K): u_G* = -K_G z.
    pub k_g: Mat3x6,
    /// Bandit's gain (bottom 3 rows of K), for diagnostics.
    pub k_b: Mat3x6,
    pub iterations: usize,
}

// Convergence rate is set by the closed-loop spectral radius, which is very
// close to 1 here (dt=0.2 against orbital timescales): ~10k iterations in
// practice, each a cheap 6×6 update.
const MAX_ITER: usize = 200_000;
const REL_TOL: f64 = 1e-13;
const DIVERGE_NORM: f64 = 1e16;

pub fn solve_lqdg_riccati(
    a_d: &Mat6,
    b_d: &Mat6x3,
    q: &Mat6,
    r_g: &Mat3,
    r_b: &Mat3,
    gamma: f64,
) -> Option<GareSolution> {
    // ~B = [-B_d, B_d]  (Guard occupies the FIRST 3 input columns / top 3 rows of K)
    let mut b_tilde = Mat6::zeros();
    b_tilde.fixed_view_mut::<6, 3>(0, 0).copy_from(&(-b_d));
    b_tilde.fixed_view_mut::<6, 3>(0, 3).copy_from(b_d);

    // ~R = blkdiag(R_G, -γ² R_B), indefinite.
    let mut r_tilde = Mat6::zeros();
    r_tilde.fixed_view_mut::<3, 3>(0, 0).copy_from(r_g);
    r_tilde
        .fixed_view_mut::<3, 3>(3, 3)
        .copy_from(&(-(gamma * gamma) * r_b));

    let bt = b_tilde.transpose();
    let at = a_d.transpose();

    let mut p = *q;
    for iter in 0..MAX_ITER {
        let m = r_tilde + bt * p * b_tilde;
        if !saddle_inertia_ok(&m) {
            return None;
        }
        let lu = m.lu();
        let rhs = bt * p * a_d;
        let k = lu.solve(&rhs)?; // None: M singular → no solution at this γ
        let p_next_raw = at * p * a_d + q - at * p * b_tilde * k;
        // Symmetrize to keep the iteration on the symmetric manifold.
        let p_next = (p_next_raw + p_next_raw.transpose()) * 0.5;
        if !p_next.iter().all(|x| x.is_finite()) || p_next.norm() > DIVERGE_NORM {
            return None;
        }
        let diff = (p_next - p).norm();
        let converged = diff <= REL_TOL * p_next.norm().max(1.0);
        p = p_next;
        if converged {
            let m = r_tilde + bt * p * b_tilde;
            let k = m.lu().solve(&(bt * p * a_d))?;
            let k_g: Mat3x6 = k.fixed_view::<3, 6>(0, 0).into_owned();
            let k_b: Mat3x6 = k.fixed_view::<3, 6>(3, 0).into_owned();
            return Some(GareSolution {
                p,
                k_g,
                k_b,
                iterations: iter + 1,
            });
        }
    }
    None
}

/// The saddle-point solution requires `~R + ~Bᵀ P ~B` to keep the inertia of
/// `~R`: 3 positive and 3 negative eigenvalues. Losing it means γ is below
/// the H∞ bound (no stabilizing solution).
fn saddle_inertia_ok(m: &Mat6) -> bool {
    let sym = (m + m.transpose()) * 0.5;
    let eig = sym.symmetric_eigen();
    let pos = eig.eigenvalues.iter().filter(|&&e| e > 0.0).count();
    let neg = eig.eigenvalues.iter().filter(|&&e| e < 0.0).count();
    pos == 3 && neg == 3
}
