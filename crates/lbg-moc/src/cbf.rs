//! Hard ECBF safety projection (`MetaAgentTest/lbg_core/cbf.py`).
//!
//! ```text
//! min ||u - u_cmd||^2   s.t.  n^T u >= rhs,  |u_i| <= u_max
//! ```
//!
//! Python solves this with quadprog. Here it is solved exactly: the KKT
//! conditions give u(lambda) = clip(u_cmd + lambda n) with lambda >= 0, and
//! g(lambda) = n^T u(lambda) is nondecreasing and piecewise linear, so the
//! active lambda is found by walking its breakpoints. When no box point
//! satisfies the half-space, quadprog raises and the Python fallback (bump
//! along n by the deficit, then clip) applies; that is reproduced too.

use lbg_dynamics::Vec3;

fn clip_box(u: &Vec3, m: f64) -> Vec3 {
    u.map(|v| v.clamp(-m, m))
}

pub fn cbf_project(u_cmd: &Vec3, n_hat: &Vec3, rhs: f64, u_max: f64) -> Vec3 {
    let m = u_max;
    let at = |lam: f64| clip_box(&(u_cmd + lam * n_hat), m);
    let g = |lam: f64| n_hat.dot(&at(lam));

    if g(0.0) >= rhs {
        return at(0.0);
    }
    // Best achievable n^T u over the box.
    let g_max: f64 = (0..3)
        .map(|i| if n_hat[i] != 0.0 { n_hat[i].abs() * m } else { n_hat[i] * u_cmd[i].clamp(-m, m) })
        .sum();
    if g_max < rhs {
        // Infeasible: quadprog raises ValueError; Python's fallback.
        let defc = rhs - n_hat.dot(u_cmd);
        let u = if defc > 0.0 { u_cmd + defc * n_hat } else { *u_cmd };
        return clip_box(&u, m);
    }
    // Breakpoints where a component enters or leaves the box.
    let mut bps: Vec<f64> = vec![0.0];
    for i in 0..3 {
        if n_hat[i] != 0.0 {
            for bound in [-m, m] {
                let lam = (bound - u_cmd[i]) / n_hat[i];
                if lam > 0.0 {
                    bps.push(lam);
                }
            }
        }
    }
    bps.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let mut lo = 0.0;
    let mut g_lo = g(0.0);
    for &hi in bps.iter().skip(1) {
        let g_hi = g(hi);
        if g_hi >= rhs {
            // g is linear on [lo, hi].
            let lam = if g_hi > g_lo { lo + (rhs - g_lo) * (hi - lo) / (g_hi - g_lo) } else { hi };
            return at(lam);
        }
        lo = hi;
        g_lo = g_hi;
    }
    // Every component with n_i != 0 is saturated and rhs == g_max.
    at(lo)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inactive_when_safe() {
        let u = Vec3::new(0.01, 0.0, 0.0);
        assert_eq!(cbf_project(&u, &Vec3::new(1.0, 0.0, 0.0), -100.0, 0.05), u);
    }

    #[test]
    fn corrects_when_unsafe() {
        let n = Vec3::new(1.0, 0.0, 0.0);
        let u = cbf_project(&Vec3::new(-0.02, 0.0, 0.0), &n, 0.005, 0.05);
        assert!((n.dot(&u) - 0.005).abs() < 1e-15);
        assert!((u - Vec3::new(0.005, 0.0, 0.0)).norm() < 1e-15);
    }

    #[test]
    fn already_feasible_does_not_move() {
        let u = Vec3::new(0.005, 0.01, 0.02);
        assert_eq!(cbf_project(&u, &Vec3::new(1.0, 0.0, 0.0), 0.001, 0.05), u);
    }

    #[test]
    fn oblique_projection_with_a_saturating_axis() {
        // n = (1,1,0)/sqrt2; u_cmd = (0.04, -0.03, 0); rhs large enough that
        // x saturates at 0.05 before the constraint is met.
        let n = Vec3::new(1.0, 1.0, 0.0) / 2f64.sqrt();
        let c = Vec3::new(0.04, -0.03, 0.0);
        let rhs = 0.06 / 2f64.sqrt(); // needs x + y = 0.06
        let u = cbf_project(&c, &n, rhs, 0.05);
        assert!((u[0] - 0.05).abs() < 1e-15);
        assert!((u[1] - 0.01).abs() < 1e-15);
        assert!((n.dot(&u) - rhs).abs() < 1e-15);
        // Optimality: brute force over a grid never beats it.
        let best = (u - c).norm_squared();
        for i in 0..=100 {
            for j in 0..=100 {
                let v = Vec3::new(-0.05 + i as f64 * 1e-3, -0.05 + j as f64 * 1e-3, 0.0);
                if n.dot(&v) >= rhs - 1e-12 {
                    assert!((v - c).norm_squared() >= best - 1e-12);
                }
            }
        }
    }

    #[test]
    fn infeasible_uses_the_python_fallback() {
        let n = Vec3::new(1.0, 0.0, 0.0);
        let u = cbf_project(&Vec3::new(0.0, 0.01, 0.0), &n, 1.0, 0.05);
        assert_eq!(u, Vec3::new(0.05, 0.01, 0.0));
    }
}
