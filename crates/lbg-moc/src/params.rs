//! Simulation inputs, mirroring `MetaAgentTest/lbg_core/simulate.py::Params`.
//!
//! Field names keep the Python spelling (`wL_pos`, `Hp`, `gammaK`, ...) so a
//! Python `Params` serializes straight into this struct. Defaults are the
//! Python defaults and are part of the reproducibility contract.
//!
//! The Lady is **passive**: she never thrusts and drifts under HCW. The
//! Python fields `lady_impulse_a/len/prob` and `lady_static` have no
//! counterpart here; the Python shim rejects any value that would ask for
//! impulses or a frozen Lady.

use serde::Deserialize;

#[allow(non_snake_case)]
#[derive(Debug, Clone, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct MocParams {
    // Earth / orbit
    pub mu_E: f64,
    pub R_E: f64,
    pub h_ref: f64,
    // Sim time
    pub dt: f64,
    pub T_sim: f64,
    // MPC horizons
    pub Hp: usize,
    pub Hu: usize,
    pub Kkoz: usize,
    // Cost weights
    pub wL_pos: f64,
    pub wL_vel: f64,
    pub wU: f64,
    pub wKOZ: f64,
    pub terminal_factor: f64,
    // Constraints
    pub u_max: f64,
    pub du_max: f64,
    pub d_min: f64,
    pub buffer_extra: f64,
    pub gammaK: f64,
    // Hard ECBF gains (relative degree 2)
    pub cbf_k0: f64,
    pub cbf_k1: f64,
    pub use_CBF: bool,
    // Guard
    pub guard_policy: String,
    pub guard_policy_kwargs: serde_json::Value,
    pub guard_kp: f64,
    pub guard_kv: f64,
    // Waypoints, as offsets from Lady
    pub waypoints: Vec<[f64; 3]>,
    pub wp_radius: f64,
}

impl Default for MocParams {
    fn default() -> Self {
        Self {
            mu_E: 3.986004418e14,
            R_E: 6378e3,
            h_ref: 400e3,
            dt: 0.2,
            T_sim: 60.0 * 15.0,
            Hp: 60,
            Hu: 12,
            Kkoz: 8,
            wL_pos: 30.0,
            wL_vel: 5.0,
            wU: 5e-5,
            wKOZ: 1e8,
            terminal_factor: 8.0,
            u_max: 0.03,
            du_max: 0.02,
            d_min: 80.0,
            buffer_extra: 60.0,
            gammaK: 2.0,
            cbf_k0: 2.0,
            cbf_k1: 3.0,
            use_CBF: true,
            guard_policy: "pd".into(),
            guard_policy_kwargs: serde_json::json!({}),
            guard_kp: 2.0e-4,
            guard_kv: 2.0e-3,
            waypoints: Vec::new(),
            wp_radius: 10.0,
        }
    }
}

impl MocParams {
    pub fn n_mean_motion(&self) -> f64 {
        let r0 = self.R_E + self.h_ref;
        (self.mu_E / (r0 * r0 * r0)).sqrt()
    }

    /// Python: `int(round(T_sim / dt))` (round-half-even; T_sim/dt is never
    /// a half-integer for sane inputs).
    pub fn n_sim(&self) -> usize {
        (self.T_sim / self.dt).round_ties_even() as usize
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.Hu < 1 || self.Hu > self.Hp {
            return Err(format!("need 1 <= Hu <= Hp, got Hu={} Hp={}", self.Hu, self.Hp));
        }
        if !(self.dt > 0.0) || !(self.T_sim > 0.0) {
            return Err("dt and T_sim must be positive".into());
        }
        Ok(())
    }
}
