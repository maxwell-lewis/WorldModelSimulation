//! Physical constants for the global (whole-planet) simulation.
//!
//! These are deliberately *not* shared with `lbg-dynamics`. That crate models
//! the local HCW box and pins `R_E = 6378e3` to stay bit-compatible with the
//! Python reference fixtures. The global sim wants the WGS84 equatorial radius
//! instead. The two crates never exchange constants.

/// Earth gravitational parameter, m^3/s^2.
pub const MU: f64 = 3.986004418e14;

/// WGS84 equatorial radius, m.
pub const R_E: f64 = 6_378_137.0;

/// Second zonal harmonic (oblateness) coefficient, dimensionless.
pub const J2: f64 = 1.082_626_68e-3;

/// Earth sidereal rotation rate, rad/s.
pub const OMEGA_EARTH: f64 = 7.292_115_0e-5;

/// Circular-orbit speed at radius `r`, m/s.
pub fn circular_speed(r: f64) -> f64 {
    (MU / r).sqrt()
}

/// Mean motion of an orbit with semi-major axis `a`, rad/s.
pub fn mean_motion(a: f64) -> f64 {
    (MU / (a * a * a)).sqrt()
}

/// Keplerian period of an orbit with semi-major axis `a`, s.
pub fn period(a: f64) -> f64 {
    std::f64::consts::TAU / mean_motion(a)
}
