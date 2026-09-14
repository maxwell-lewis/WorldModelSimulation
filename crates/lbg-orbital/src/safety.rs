//! Altitude guardrails.
//!
//! The floor is enforced twice on purpose. [`AltitudeLimits::filter`] keeps a
//! well-behaved craft out of trouble by removing thrust that digs deeper into
//! the exclusion band; [`AltitudeLimits::violated`] terminates a craft that
//! punches through anyway (arriving with enough downward velocity that no
//! bounded thrust could have saved it).

use crate::consts::R_E;
use crate::{Vec3, Vec6};

/// Which bound was crossed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum Violation {
    /// Below the altitude floor.
    Low,
    /// Above the altitude ceiling.
    High,
}

/// Altitude band a craft must stay inside, in metres above [`R_E`].
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct AltitudeLimits {
    /// Hard floor. Below this the craft is lost.
    pub min_alt: f64,
    /// Hard ceiling.
    pub max_alt: f64,
    /// Width of the soft band above the floor (and below the ceiling) in which
    /// [`Self::filter`] starts pushing back.
    pub margin: f64,
    /// Restoring acceleration applied at the very edge of the hard bound, m/s^2.
    /// Ramps linearly from zero at the outer edge of the margin band.
    pub restore_accel: f64,
}

impl Default for AltitudeLimits {
    fn default() -> Self {
        Self {
            min_alt: 200_000.0,
            max_alt: 2_000_000.0,
            margin: 50_000.0,
            restore_accel: 0.05,
        }
    }
}

/// Geocentric altitude of an ECI state, m.
pub fn altitude(x: &Vec6) -> f64 {
    Vec3::new(x[0], x[1], x[2]).norm() - R_E
}

/// Osculating perigee altitude, m. Negative for an orbit that intersects the
/// Earth. `-inf` for a degenerate state.
pub fn perigee_altitude(x: &Vec6) -> f64 {
    let c = crate::elements::rv_to_coe(x);
    if !c.a.is_finite() {
        return f64::NEG_INFINITY;
    }
    c.perigee_radius() - R_E
}

/// Radial unit vector of an ECI state.
fn r_hat(x: &Vec6) -> Vec3 {
    Vec3::new(x[0], x[1], x[2]).normalize()
}

/// In-plane transverse unit vector: the part of the velocity orthogonal to
/// `r_hat`, normalized. For a circular orbit this is simply the velocity
/// direction. `None` for a purely radial trajectory, where no transverse
/// direction exists.
fn t_hat(x: &Vec6) -> Option<Vec3> {
    let rh = r_hat(x);
    let v = Vec3::new(x[3], x[4], x[5]);
    let t = v - v.dot(&rh) * rh;
    let n = t.norm();
    if n > 1e-9 {
        Some(t / n)
    } else {
        None
    }
}

impl AltitudeLimits {
    /// Check the hard bounds.
    pub fn violated(&self, x: &Vec6) -> Option<Violation> {
        let alt = altitude(x);
        if alt < self.min_alt {
            Some(Violation::Low)
        } else if alt > self.max_alt {
            Some(Violation::High)
        } else {
            None
        }
    }

    /// How deep into the lower margin band the craft is, in `[0, 1]`.
    /// Zero at or above `min_alt + margin`, one at `min_alt`.
    pub fn low_depth(&self, x: &Vec6) -> f64 {
        if self.margin <= 0.0 {
            return 0.0;
        }
        let alt = altitude(x);
        ((self.min_alt + self.margin - alt) / self.margin).clamp(0.0, 1.0)
    }

    /// How deep into the upper margin band the craft is, in `[0, 1]`.
    pub fn high_depth(&self, x: &Vec6) -> f64 {
        if self.margin <= 0.0 {
            return 0.0;
        }
        let alt = altitude(x);
        ((alt - (self.max_alt - self.margin)) / self.margin).clamp(0.0, 1.0)
    }

    /// How deep into the lower margin band the craft's *perigee* is, in
    /// `[0, 1]`.
    ///
    /// This is the one that matters. Instantaneous altitude only catches a
    /// craft that is already falling; a sustained retrograde burn is purely
    /// transverse, walks the perigee down over an orbit, and would sail through
    /// a radius-only check untouched right up until it hit the floor.
    pub fn perigee_depth(&self, x: &Vec6) -> f64 {
        if self.margin <= 0.0 {
            return 0.0;
        }
        let peri = perigee_altitude(x);
        if !peri.is_finite() {
            return 1.0;
        }
        ((self.min_alt + self.margin - peri) / self.margin).clamp(0.0, 1.0)
    }

    /// Project a commanded acceleration so it cannot drive the craft further
    /// into an exclusion band.
    ///
    /// Project a commanded acceleration so it cannot drive the craft further
    /// into an exclusion band.
    ///
    /// Two independent clamps, on two orthogonal axes:
    ///
    /// - **Radial**, keyed to instantaneous altitude. Inside the lower band the
    ///   radial component is forced to be at least a graded outward value;
    ///   inside the upper band, at most a graded inward one. This stops a craft
    ///   diving.
    /// - **Transverse**, keyed to *perigee* altitude. Inside the lower band the
    ///   in-plane transverse component is forced to be at least a graded
    ///   prograde value. This is the one that actually protects the floor: a
    ///   deorbit burn is transverse, not radial, and would otherwise walk the
    ///   perigee down over an orbit while passing a radius-only check untouched.
    ///
    /// The two axes are orthogonal by construction (`t_hat` is the part of the
    /// velocity perpendicular to `r_hat`), so the clamps cannot fight each
    /// other and the filter is exactly idempotent. The out-of-plane component
    /// is never touched. Outside both bands `u` is returned unchanged, so this
    /// is a no-op over the vast majority of the flight envelope.
    pub fn filter(&self, x: &Vec6, u: &Vec3) -> Vec3 {
        let low = self.low_depth(x);
        let high = self.high_depth(x);
        let peri = self.perigee_depth(x);
        if low <= 0.0 && high <= 0.0 && peri <= 0.0 {
            return *u;
        }
        let mut out = *u;

        if low > 0.0 || high > 0.0 {
            let rh = r_hat(x);
            let radial = out.dot(&rh);
            let mut clamped = radial;
            if low > 0.0 {
                clamped = clamped.max(self.restore_accel * low);
            }
            if high > 0.0 {
                clamped = clamped.min(-self.restore_accel * high);
            }
            out += (clamped - radial) * rh;
        }

        if peri > 0.0 {
            if let Some(th) = t_hat(x) {
                let trans = out.dot(&th);
                let want = self.restore_accel * peri;
                if trans < want {
                    out += (want - trans) * th;
                }
            }
        }
        out
    }
}
