//! Full-planet orbital dynamics for the LBG game.
//!
//! Where [`lbg_dynamics`](../lbg_dynamics/index.html) models the local
//! Hill–Clohessy–Wiltshire box around a single reference orbit, this crate
//! models craft anywhere around the planet: ECI Cartesian states, two-body
//! gravity plus J2, RK4 propagation, classical orbital elements, and the LVLH
//! frame transforms that let the existing HCW guard policies keep operating
//! once the engagement closes to a few tens of km.
//!
//! State convention is unchanged in shape — a 6-vector `[rx, ry, rz, vx, vy,
//! vz]` in metres and m/s — but the frame is now **ECI with the origin at
//! Earth's centre**, so positions are ~6.8e6 m and speeds ~7.7e3 m/s.

use nalgebra::{SMatrix, SVector};

/// 3-vector, m or m/s or m/s^2 depending on context.
pub type Vec3 = SVector<f64, 3>;
/// ECI state `[r; v]`.
pub type Vec6 = SVector<f64, 6>;
/// 3x3 matrix, typically a rotation.
pub type Mat3 = SMatrix<f64, 3, 3>;

pub mod consts;
pub mod elements;
pub mod geometry;
pub mod gravity;
pub mod lvlh;
pub mod propagate;
pub mod safety;

pub use consts::{MU, OMEGA_EARTH, R_E};
pub use elements::{coe_to_rv, osculating_ring, rv_to_coe, Coe};
pub use geometry::{
    drift_rate, drift_rate_for_alt, phase_gap, plane_error, transverse_hat, wrap_pi,
};
pub use gravity::GravityModel;
pub use lvlh::LvlhFrame;
pub use propagate::{propagate, propagate_trail, rk4_step, specific_energy};
pub use safety::{altitude, perigee_altitude, AltitudeLimits, Violation};

/// Position part of an ECI state.
pub fn pos(x: &Vec6) -> Vec3 {
    Vec3::new(x[0], x[1], x[2])
}

/// Velocity part of an ECI state.
pub fn vel(x: &Vec6) -> Vec3 {
    Vec3::new(x[3], x[4], x[5])
}

/// Assemble an ECI state from position and velocity.
pub fn state(r: &Vec3, v: &Vec3) -> Vec6 {
    Vec6::new(r[0], r[1], r[2], v[0], v[1], v[2])
}

/// Elementwise per-axis clamp, matching `lbg_dynamics::clip3`.
pub fn clip3(u: &Vec3, limit: f64) -> Vec3 {
    Vec3::new(
        u[0].clamp(-limit, limit),
        u[1].clamp(-limit, limit),
        u[2].clamp(-limit, limit),
    )
}
