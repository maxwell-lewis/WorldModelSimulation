//! Hill-Clohessy-Wiltshire dynamics for the LBG game.
//!
//! Single source of truth for the discretized dynamics `(A_d, B_d)`:
//! every policy and the simulator must consume [`hcw_discretized`].
//!
//! State convention: 6-vector `[rx, ry, rz, vx, vy, vz]`, meters and m/s,
//! LVLH frame (x radial, y along-track, z cross-track).

use nalgebra::{SMatrix, SVector};

pub type Vec3 = SVector<f64, 3>;
pub type Vec6 = SVector<f64, 6>;
pub type Mat3 = SMatrix<f64, 3, 3>;
pub type Mat6 = SMatrix<f64, 6, 6>;
pub type Mat6x3 = SMatrix<f64, 6, 3>;
pub type Mat3x6 = SMatrix<f64, 3, 6>;

/// Earth gravitational parameter, m^3/s^2.
pub const MU: f64 = 3.986004418e14;
/// Earth radius, m.
pub const R_E: f64 = 6378e3;
/// Reference orbit altitude, km.
pub const DEFAULT_ALTITUDE_KM: f64 = 400.0;
/// ZOH discretization timestep, s.
pub const DEFAULT_DT: f64 = 0.2;

/// Mean motion `n = sqrt(mu / r0^3)` for a circular orbit at the given altitude.
pub fn mean_motion(altitude_km: f64) -> f64 {
    let r0 = R_E + altitude_km * 1000.0;
    (MU / (r0 * r0 * r0)).sqrt()
}

/// `1 - cos(x)` without cancellation for small `x`.
fn one_minus_cos(x: f64) -> f64 {
    let h = (0.5 * x).sin();
    2.0 * h * h
}

/// `x - sin(x)` without cancellation for small `x` (n·dt ~ 2e-4 here, where
/// direct subtraction loses ~8 digits).
fn x_minus_sin(x: f64) -> f64 {
    if x.abs() < 1e-2 {
        let x2 = x * x;
        // x³/6 · (1 − x²/20 + x⁴/840 − …), plenty for |x| < 1e-2.
        (x * x2 / 6.0) * (1.0 - x2 / 20.0 * (1.0 - x2 / 42.0))
    } else {
        x - x.sin()
    }
}

/// Closed-form CW state transition matrix Φ(t) — exact, no expm needed.
pub fn cw_stm(n: f64, t: f64) -> Mat6 {
    let x = n * t;
    let s = x.sin();
    let c = x.cos();
    let omc = one_minus_cos(x); // 1 - cos(nt)
    let xms = x_minus_sin(x); // nt - sin(nt)
    #[rustfmt::skip]
    let phi = Mat6::from_row_slice(&[
        4.0 - 3.0 * c,   0.0, 0.0,  s / n,           2.0 * omc / n,           0.0,
        -6.0 * xms,      1.0, 0.0, -2.0 * omc / n,   (s - 3.0 * xms) / n,     0.0,
        0.0,             0.0, c,    0.0,             0.0,                     s / n,
        3.0 * n * s,     0.0, 0.0,  c,               2.0 * s,                 0.0,
        -6.0 * n * omc,  0.0, 0.0, -2.0 * s,         4.0 * c - 3.0,           0.0,
        0.0,             0.0, -n * s, 0.0,           0.0,                     c,
    ]);
    phi
}

/// Closed-form ZOH input matrix `B_d = ∫₀^dt Φ(τ) dτ · [0; I3]`.
fn cw_input(n: f64, t: f64) -> Mat6x3 {
    let x = n * t;
    let s = x.sin();
    let omc = one_minus_cos(x);
    let xms = x_minus_sin(x);
    let n2 = n * n;
    // ∫Φrv over [0, t]:
    let i_rv_00 = omc / n2;
    let i_rv_01 = 2.0 * xms / n2;
    let i_rv_11 = (4.0 * omc - 1.5 * x * x) / n2;
    // ∫Φvv over [0, t]:
    let i_vv_00 = s / n;
    let i_vv_01 = 2.0 * omc / n;
    let i_vv_11 = (s - 3.0 * xms) / n;
    #[rustfmt::skip]
    let b = Mat6x3::from_row_slice(&[
        i_rv_00,  i_rv_01, 0.0,
        -i_rv_01, i_rv_11, 0.0,
        0.0,      0.0,     i_rv_00,
        i_vv_00,  i_vv_01, 0.0,
        -i_vv_01, i_vv_11, 0.0,
        0.0,      0.0,     i_vv_00,
    ]);
    b
}

/// ZOH-discretized HCW dynamics: `x_{k+1} = A_d x_k + B_d u_k`.
///
/// Exact closed form (equivalent to `expm([[A, B], [0, 0]] * dt)`).
pub fn hcw_discretized(n: f64, dt: f64) -> (Mat6, Mat6x3) {
    (cw_stm(n, dt), cw_input(n, dt))
}

/// One discrete step.
pub fn step(x: &Vec6, u: &Vec3, a_d: &Mat6, b_d: &Mat6x3) -> Vec6 {
    a_d * x + b_d * u
}

/// Elementwise per-axis clip.
pub fn clip3(u: &Vec3, limit: f64) -> Vec3 {
    Vec3::new(
        u[0].clamp(-limit, limit),
        u[1].clamp(-limit, limit),
        u[2].clamp(-limit, limit),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stm_at_zero_is_identity() {
        let n = mean_motion(DEFAULT_ALTITUDE_KM);
        let phi = cw_stm(n, 0.0);
        assert!((phi - Mat6::identity()).norm() < 1e-14);
    }

    #[test]
    fn stm_composes() {
        // Φ(2dt) == Φ(dt)·Φ(dt) — semigroup property of the exact STM.
        let n = mean_motion(DEFAULT_ALTITUDE_KM);
        let phi1 = cw_stm(n, DEFAULT_DT);
        let phi2 = cw_stm(n, 2.0 * DEFAULT_DT);
        assert!((phi2 - phi1 * phi1).norm() < 1e-12);
    }

    #[test]
    fn drift_periodic_in_plane() {
        // In-plane motion with no secular drift (vy0 = -2 n x0) is periodic
        // with period 2π/n per CW theory.
        let n = mean_motion(DEFAULT_ALTITUDE_KM);
        let period = 2.0 * std::f64::consts::PI / n;
        let x0 = Vec6::new(100.0, 50.0, 0.0, 0.0, -2.0 * n * 100.0, 0.0);
        let x1 = cw_stm(n, period) * x0;
        assert!((x1 - x0).norm() < 1e-6, "not periodic: {:?}", x1 - x0);
    }

    #[test]
    fn clip_elementwise_idempotent() {
        let u = Vec3::new(0.2, -0.01, -0.9);
        let c = clip3(&u, 0.05);
        assert_eq!(c, Vec3::new(0.05, -0.01, -0.05));
        assert_eq!(clip3(&c, 0.05), c);
    }
}
