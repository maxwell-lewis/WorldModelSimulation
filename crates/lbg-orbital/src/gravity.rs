//! Gravitational acceleration models.

use crate::consts::{J2, MU, R_E};
use crate::{Vec3, Vec6};

/// Which gravity terms are included.
///
/// J2 defaults to on: over the multi-orbit horizons the global game runs, the
/// oblateness-driven RAAN and argument-of-perigee regression is the difference
/// between "a textbook Kepler orbit" and something that behaves like a real
/// LEO satellite. It costs one extra term per evaluation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct GravityModel {
    /// Include the J2 oblateness perturbation.
    pub j2: bool,
}

impl Default for GravityModel {
    fn default() -> Self {
        Self { j2: true }
    }
}

impl GravityModel {
    /// Point-mass only.
    pub const TWO_BODY: Self = Self { j2: false };
    /// Point mass plus J2.
    pub const J2: Self = Self { j2: true };

    /// Gravitational acceleration at ECI position `r`, m/s^2.
    pub fn accel(&self, r: &Vec3) -> Vec3 {
        let r2 = r.norm_squared();
        let rn = r2.sqrt();
        let two_body = -MU / (r2 * rn) * r;
        if !self.j2 {
            return two_body;
        }

        // a_J2 = -(3/2) J2 mu R_E^2 / r^5 * [x(1-5z^2/r^2), y(1-5z^2/r^2), z(3-5z^2/r^2)]
        let z_r2 = (r[2] * r[2]) / r2;
        let k = -1.5 * J2 * MU * R_E * R_E / (r2 * r2 * rn);
        let xy_factor = 1.0 - 5.0 * z_r2;
        let z_factor = 3.0 - 5.0 * z_r2;
        two_body + Vec3::new(k * r[0] * xy_factor, k * r[1] * xy_factor, k * r[2] * z_factor)
    }

    /// State derivative `[v, g(r) + u]` for the ECI state `x` under control
    /// acceleration `u`.
    pub fn derivative(&self, x: &Vec6, u: &Vec3) -> Vec6 {
        let r = Vec3::new(x[0], x[1], x[2]);
        let a = self.accel(&r) + u;
        Vec6::new(x[3], x[4], x[5], a[0], a[1], a[2])
    }
}

/// Secular RAAN regression rate for a near-circular orbit, rad/s.
///
/// Useful as a sanity check and for the visualization's orbit ghosts.
pub fn raan_drift_rate(a: f64, e: f64, inc: f64) -> f64 {
    let n = crate::consts::mean_motion(a);
    let p = a * (1.0 - e * e);
    -1.5 * n * J2 * (R_E / p).powi(2) * inc.cos()
}
