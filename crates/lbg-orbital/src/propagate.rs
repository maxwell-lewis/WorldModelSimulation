//! Numerical propagation of ECI states.
//!
//! Classical RK4 with the control acceleration held constant across the step
//! (zero-order hold), matching the convention the local HCW game already uses.

use crate::gravity::GravityModel;
use crate::{Vec3, Vec6};

/// One RK4 step of `dt` seconds under constant control acceleration `u`.
pub fn rk4_step(x: &Vec6, u: &Vec3, dt: f64, g: &GravityModel) -> Vec6 {
    let k1 = g.derivative(x, u);
    let k2 = g.derivative(&(x + k1 * (dt * 0.5)), u);
    let k3 = g.derivative(&(x + k2 * (dt * 0.5)), u);
    let k4 = g.derivative(&(x + k3 * dt), u);
    x + (k1 + k2 * 2.0 + k3 * 2.0 + k4) * (dt / 6.0)
}

/// `steps` RK4 steps under the same constant control acceleration.
pub fn propagate(x: &Vec6, u: &Vec3, dt: f64, steps: usize, g: &GravityModel) -> Vec6 {
    let mut s = *x;
    for _ in 0..steps {
        s = rk4_step(&s, u, dt, g);
    }
    s
}

/// Free-drift trajectory, `steps + 1` samples starting at `x`.
pub fn propagate_trail(x: &Vec6, dt: f64, steps: usize, g: &GravityModel) -> Vec<Vec6> {
    let mut out = Vec::with_capacity(steps + 1);
    let mut s = *x;
    out.push(s);
    let zero = Vec3::zeros();
    for _ in 0..steps {
        s = rk4_step(&s, &zero, dt, g);
        out.push(s);
    }
    out
}

/// Specific orbital energy, J/kg. Constant under two-body drift; a useful
/// integrator-quality probe.
pub fn specific_energy(x: &Vec6) -> f64 {
    let r = Vec3::new(x[0], x[1], x[2]).norm();
    let v2 = Vec3::new(x[3], x[4], x[5]).norm_squared();
    0.5 * v2 - crate::consts::MU / r
}
