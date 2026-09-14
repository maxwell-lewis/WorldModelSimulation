//! Classical orbital elements and conversions to/from ECI state vectors.

use crate::consts::MU;
use crate::{Vec3, Vec6};
use std::f64::consts::TAU;

/// Tolerance below which eccentricity is treated as circular.
const E_TOL: f64 = 1e-11;
/// Tolerance below which the node vector is treated as degenerate (equatorial).
const N_TOL: f64 = 1e-11;

/// Classical orbital elements. SI units, angles in radians.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Coe {
    /// Semi-major axis, m.
    pub a: f64,
    /// Eccentricity.
    pub e: f64,
    /// Inclination, rad, in `[0, pi]`.
    pub i: f64,
    /// Right ascension of the ascending node, rad, in `[0, 2pi)`.
    pub raan: f64,
    /// Argument of perigee, rad, in `[0, 2pi)`.
    pub argp: f64,
    /// True anomaly, rad, in `[0, 2pi)`.
    pub nu: f64,
}

impl Coe {
    /// A circular orbit at the given radius.
    pub fn circular(r: f64, i: f64, raan: f64, nu: f64) -> Self {
        Self { a: r, e: 0.0, i, raan, argp: 0.0, nu: wrap_tau(nu) }
    }

    /// Semi-latus rectum, m.
    pub fn p(&self) -> f64 {
        self.a * (1.0 - self.e * self.e)
    }

    /// Perigee radius, m.
    pub fn perigee_radius(&self) -> f64 {
        self.a * (1.0 - self.e)
    }

    /// Apogee radius, m. Meaningless for hyperbolic orbits.
    pub fn apogee_radius(&self) -> f64 {
        self.a * (1.0 + self.e)
    }

    /// Keplerian period, s.
    pub fn period(&self) -> f64 {
        crate::consts::period(self.a)
    }

    /// Copy with the true anomaly advanced by `d` radians.
    pub fn with_nu_offset(&self, d: f64) -> Self {
        Self { nu: wrap_tau(self.nu + d), ..*self }
    }
}

fn wrap_tau(x: f64) -> f64 {
    let m = x % TAU;
    if m < 0.0 {
        m + TAU
    } else {
        m
    }
}

/// Safe `acos` for values that may land a hair outside `[-1, 1]` from rounding.
fn acos_clamped(x: f64) -> f64 {
    x.clamp(-1.0, 1.0).acos()
}

/// ECI state vector -> classical elements.
///
/// Degenerate cases are resolved by convention rather than by producing NaNs:
/// a circular orbit reports `argp = 0` and carries the argument of latitude in
/// `nu`; an equatorial orbit reports `raan = 0` and folds the node into `argp`.
pub fn rv_to_coe(x: &Vec6) -> Coe {
    let r = Vec3::new(x[0], x[1], x[2]);
    let v = Vec3::new(x[3], x[4], x[5]);
    let rn = r.norm();
    let v2 = v.norm_squared();

    let h = r.cross(&v);
    let hn = h.norm();
    // Node vector z_hat x h; zero for an equatorial orbit.
    let node = Vec3::new(-h[1], h[0], 0.0);
    let nn = node.norm();

    let e_vec = ((v2 - MU / rn) * r - r.dot(&v) * v) / MU;
    let e = e_vec.norm();

    let energy = 0.5 * v2 - MU / rn;
    let a = -MU / (2.0 * energy);
    let i = acos_clamped(h[2] / hn);

    let circular = e < E_TOL;
    let equatorial = nn < N_TOL;

    let (raan, argp, nu) = match (circular, equatorial) {
        // Circular equatorial: only the true longitude is defined.
        (true, true) => {
            let mut l = r[1].atan2(r[0]);
            if h[2] < 0.0 {
                l = -l; // retrograde equatorial: measure the other way
            }
            (0.0, 0.0, l)
        }
        // Circular inclined: argument of latitude, measured from the node.
        (true, false) => {
            let raan = raan_from_node(&node, nn);
            let mut u = acos_clamped(node.dot(&r) / (nn * rn));
            if r[2] < 0.0 {
                u = -u;
            }
            (raan, 0.0, u)
        }
        // Elliptical equatorial: longitude of perigee.
        (false, true) => {
            let mut lp = e_vec[1].atan2(e_vec[0]);
            if h[2] < 0.0 {
                lp = -lp;
            }
            (0.0, lp, true_anomaly(&e_vec, e, &r, rn, &v))
        }
        // General case.
        (false, false) => {
            let raan = raan_from_node(&node, nn);
            let mut argp = acos_clamped(node.dot(&e_vec) / (nn * e));
            if e_vec[2] < 0.0 {
                argp = -argp;
            }
            (raan, argp, true_anomaly(&e_vec, e, &r, rn, &v))
        }
    };

    Coe { a, e, i, raan: wrap_tau(raan), argp: wrap_tau(argp), nu: wrap_tau(nu) }
}

fn raan_from_node(node: &Vec3, nn: f64) -> f64 {
    let raan = acos_clamped(node[0] / nn);
    if node[1] < 0.0 {
        -raan
    } else {
        raan
    }
}

fn true_anomaly(e_vec: &Vec3, e: f64, r: &Vec3, rn: f64, v: &Vec3) -> f64 {
    let nu = acos_clamped(e_vec.dot(r) / (e * rn));
    if r.dot(v) < 0.0 {
        -nu
    } else {
        nu
    }
}

/// Classical elements -> ECI state vector.
pub fn coe_to_rv(c: &Coe) -> Vec6 {
    let p = c.p();
    let (sn, cn) = c.nu.sin_cos();
    let r = p / (1.0 + c.e * cn);

    // Perifocal frame.
    let r_pf = Vec3::new(r * cn, r * sn, 0.0);
    let k = (MU / p).sqrt();
    let v_pf = Vec3::new(-k * sn, k * (c.e + cn), 0.0);

    let rot = perifocal_to_eci(c);
    let r_eci = rot * r_pf;
    let v_eci = rot * v_pf;
    Vec6::new(r_eci[0], r_eci[1], r_eci[2], v_eci[0], v_eci[1], v_eci[2])
}

/// Rotation from the perifocal frame to ECI: `R3(-raan) R1(-i) R3(-argp)`.
fn perifocal_to_eci(c: &Coe) -> crate::Mat3 {
    let (so, co) = c.raan.sin_cos();
    let (si, ci) = c.i.sin_cos();
    let (sw, cw) = c.argp.sin_cos();

    crate::Mat3::new(
        co * cw - so * sw * ci,
        -co * sw - so * cw * ci,
        so * si,
        so * cw + co * sw * ci,
        -so * sw + co * cw * ci,
        -co * si,
        sw * si,
        cw * si,
        ci,
    )
}

/// Sample `n` points evenly in true anomaly around the osculating ellipse of
/// `x`, for drawing orbit ghosts. Returns positions only.
pub fn osculating_ring(x: &Vec6, n: usize) -> Vec<Vec3> {
    let c = rv_to_coe(x);
    if !(c.a.is_finite() && c.e < 1.0) {
        return Vec::new();
    }
    (0..=n)
        .map(|k| {
            let nu = TAU * (k as f64) / (n as f64);
            let s = coe_to_rv(&Coe { nu, ..c });
            Vec3::new(s[0], s[1], s[2])
        })
        .collect()
}
