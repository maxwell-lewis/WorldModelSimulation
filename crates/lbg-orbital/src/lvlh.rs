//! LVLH (Hill) frame attached to a reference ECI state.
//!
//! This is the bridge that lets the existing, fixture-validated HCW guard
//! policies keep working inside the global simulation. Within a few tens of km
//! of the reference orbit, the relative state produced here is exactly the
//! 6-vector those policies were written against.
//!
//! Basis follows the project convention: **x radial, y along-track, z
//! cross-track**.
//!
//! ```text
//! e_x = r / |r|
//! e_z = h / |h|        h = r x v
//! e_y = e_z x e_x
//! ```

use crate::{Mat3, Vec3, Vec6};

/// A right-handed LVLH frame together with its rotation rate.
#[derive(Debug, Clone, Copy)]
pub struct LvlhFrame {
    /// Columns are `e_x, e_y, e_z` in ECI. Maps LVLH vectors to ECI.
    pub rot: Mat3,
    /// Frame angular velocity expressed **in LVLH coordinates**: `(0, 0, |h|/r^2)`.
    pub omega: Vec3,
    /// The reference state the frame is attached to.
    pub origin: Vec6,
}

impl LvlhFrame {
    /// Build the frame carried by the reference ECI state `x_ref`.
    pub fn from_state(x_ref: &Vec6) -> Self {
        let r = Vec3::new(x_ref[0], x_ref[1], x_ref[2]);
        let v = Vec3::new(x_ref[3], x_ref[4], x_ref[5]);
        let h = r.cross(&v);

        let e_x = r.normalize();
        let e_z = h.normalize();
        let e_y = e_z.cross(&e_x);

        let rot = Mat3::from_columns(&[e_x, e_y, e_z]);
        let omega = Vec3::new(0.0, 0.0, h.norm() / r.norm_squared());
        Self { rot, omega, origin: *x_ref }
    }

    /// ECI state -> LVLH relative state `[rho, rho_dot]`.
    ///
    /// The velocity carries the `-omega x rho` transport term, so a co-orbital
    /// craft at rest relative to the reference reports zero relative velocity.
    pub fn to_lvlh(&self, x: &Vec6) -> Vec6 {
        let dr = Vec3::new(x[0] - self.origin[0], x[1] - self.origin[1], x[2] - self.origin[2]);
        let dv = Vec3::new(x[3] - self.origin[3], x[4] - self.origin[4], x[5] - self.origin[5]);
        let rho = self.rot.transpose() * dr;
        let rho_dot = self.rot.transpose() * dv - self.omega.cross(&rho);
        Vec6::new(rho[0], rho[1], rho[2], rho_dot[0], rho_dot[1], rho_dot[2])
    }

    /// LVLH relative state -> ECI state. Exact inverse of [`Self::to_lvlh`].
    pub fn to_eci(&self, rel: &Vec6) -> Vec6 {
        let rho = Vec3::new(rel[0], rel[1], rel[2]);
        let rho_dot = Vec3::new(rel[3], rel[4], rel[5]);
        let dr = self.rot * rho;
        let dv = self.rot * (rho_dot + self.omega.cross(&rho));
        Vec6::new(
            self.origin[0] + dr[0],
            self.origin[1] + dr[1],
            self.origin[2] + dr[2],
            self.origin[3] + dv[0],
            self.origin[4] + dv[1],
            self.origin[5] + dv[2],
        )
    }

    /// LVLH position offset -> ECI position.
    pub fn point_to_eci(&self, rho: &Vec3) -> Vec3 {
        let r = Vec3::new(self.origin[0], self.origin[1], self.origin[2]);
        r + self.rot * rho
    }

    /// LVLH acceleration -> ECI acceleration. Pure rotation: control
    /// accelerations are free vectors, so no transport terms apply.
    pub fn accel_to_eci(&self, u: &Vec3) -> Vec3 {
        self.rot * u
    }

    /// ECI acceleration -> LVLH acceleration.
    pub fn accel_to_lvlh(&self, u: &Vec3) -> Vec3 {
        self.rot.transpose() * u
    }

    /// Mean motion of the reference orbit as the HCW policies expect it,
    /// derived from the instantaneous radius (exact for a circular orbit).
    pub fn mean_motion(&self) -> f64 {
        let r = Vec3::new(self.origin[0], self.origin[1], self.origin[2]).norm();
        (crate::consts::MU / (r * r * r)).sqrt()
    }
}
