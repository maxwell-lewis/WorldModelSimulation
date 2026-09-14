//! Bandit-side controllers.
//!
//! `BanditPolicy` is the seam the learned world model plugs into later: the
//! commander and the skills talk to this trait, not to any particular
//! controller, so replacing `LvlhEndgame` with a CEM planner over a learned
//! model changes nothing above this line.

use lbg_orbital::lvlh::LvlhFrame;
use lbg_orbital::{Vec3, Vec6};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

pub trait BanditPolicy: Send + Sync {
    fn name(&self) -> &'static str;
    /// Commanded ECI acceleration, m/s^2. Clipping and the altitude filter are
    /// applied by the environment, not here.
    fn accel(&self, x_b: &Vec6, x_l: &Vec6, x_g: &Vec6, t: f64) -> Vec3;
    fn describe(&self) -> Value;
}

/// Glide-slope terminal guidance in the LVLH frame carried by Lady.
///
/// Lady is the reference because she never thrusts, so her orbit is a clean
/// frame — the same reasoning that makes her the reference for the Guard's
/// `LvlhAdapter`.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub struct LvlhEndgame {
    /// Braking authority assumed by the glide slope, m/s^2. Below `u_max` so
    /// the profile stays achievable after clipping.
    pub a_brake: f64,
    /// Guard keep-out radius, m. Inside this the repulsive term switches on.
    pub keepout_m: f64,
    /// Velocity-tracking gain, 1/s.
    pub k_v: f64,
    /// Strength of the Guard repulsion, m/s^2 at contact.
    pub k_repel: f64,
}

impl Default for LvlhEndgame {
    fn default() -> Self {
        Self { a_brake: 0.03, keepout_m: 150.0, k_v: 0.05, k_repel: 0.04 }
    }
}

impl BanditPolicy for LvlhEndgame {
    fn name(&self) -> &'static str {
        "lvlh_endgame"
    }

    fn accel(&self, x_b: &Vec6, x_l: &Vec6, x_g: &Vec6, _t: f64) -> Vec3 {
        let f = LvlhFrame::from_state(x_l);
        let rel_b = f.to_lvlh(x_b);
        let rho = Vec3::new(rel_b[0], rel_b[1], rel_b[2]);
        let rho_dot = Vec3::new(rel_b[3], rel_b[4], rel_b[5]);

        let d = rho.norm();
        if d < 1e-6 {
            return Vec3::zeros();
        }

        // Glide slope: approach speed that a_brake can still shed before
        // contact. Capture requires 5 s of dwell inside 25 m, so this must
        // arrive slow, not fly through.
        let r_capture = 25.0;
        // Coriolis cap. In the rotating LVLH frame a closing speed v costs
        // 2*n*v of transverse acceleration just to hold the line of sight, so a
        // glide slope that asks for more than the available authority can
        // supply cannot be flown: the craft accumulates tangential velocity
        // instead and settles into a relative orbit it cannot shed. Capping the
        // reference speed at a_brake/(2n) keeps the profile inside what thrust
        // can actually hold.
        let n = (lbg_orbital::consts::MU
            / lbg_orbital::rv_to_coe(x_l).a.powi(3))
        .sqrt();
        let v_cap = self.a_brake / (2.0 * n);
        let v_ref = (2.0 * self.a_brake * (d - r_capture).max(0.0))
            .sqrt()
            .min(v_cap);
        let v_want = -rho.normalize() * v_ref;
        let mut u = (v_want - rho_dot) * self.k_v;

        // Guard repulsion, LVLH.
        let rel_g = f.to_lvlh(x_g);
        let rho_g = Vec3::new(rel_g[0], rel_g[1], rel_g[2]);
        let away = rho - rho_g;
        let dg = away.norm();
        if dg > 1e-6 && dg < self.keepout_m {
            let strength = self.k_repel * (1.0 - dg / self.keepout_m);
            u += away.normalize() * strength;
        }

        f.accel_to_eci(&u)
    }

    fn describe(&self) -> Value {
        json!({
            "policy": "lvlh_endgame",
            "a_brake": self.a_brake,
            "keepout_m": self.keepout_m,
            "k_v": self.k_v,
            "k_repel": self.k_repel,
        })
    }
}
