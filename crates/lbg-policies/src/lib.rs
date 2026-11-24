//! Guard policies for the LBG game: `pd`, `lqdg`, `lqdg_defender`.
//!
//! Faithful ports of the Python reference implementations; the Python files
//! are the authority for numerical behavior.

pub mod gare;
pub mod eta;
pub mod global;
pub mod hj_reachability;
pub mod lqdg;
pub mod lqdg_defender;
pub mod lqdg_hybrid;
pub mod pd;
pub mod sentinel;
pub mod zem_dg;

pub use gare::{solve_lqdg_riccati, GareSolution};
pub use eta::{rendezvous_eta, EtaEstimate};
pub use global::{
    known_global_policies, make_global_guard, GlobalGuardPolicy, GuardMode, LvlhAdapter,
    OrbitalGuard, OrbitalGuardParams,
};
pub use lqdg::LqdgGuard;
pub use lqdg_defender::LqdgDefenderGuard;
pub use lqdg_hybrid::LqdgHybridGuard;
pub use pd::PdGuard;
pub use sentinel::SentinelGuard;
pub use zem_dg::ZemDgGuard;

use lbg_dynamics::{Mat6, Mat6x3, Vec3, Vec6};

pub trait GuardPolicy: Send + Sync {
    fn name(&self) -> &'static str;
    fn compute_acceleration(&self, x_b: &Vec6, x_l: &Vec6, x_g: &Vec6, t: f64) -> Vec3;
    /// Prediction convention (fixed by spec, do not change): Bandit FROZEN at
    /// its current state, Lady drifts freely under `A_d`, Guard rolls its own
    /// feedback forward through `(A_d, B_d)`.
    fn predict_horizon(
        &self,
        x_b: &Vec6,
        x_l: &Vec6,
        x_g: &Vec6,
        a_d: &Mat6,
        b_d: &Mat6x3,
        hp: usize,
    ) -> Vec<Vec6>;
    fn describe(&self) -> serde_json::Value;
}

/// Name → constructor registry (mirrors the Python `register_guard_policy`
/// decorator). `params` is a JSON object; missing fields take defaults.
pub fn make_guard(
    name: &str,
    params: &serde_json::Value,
) -> Result<Box<dyn GuardPolicy>, String> {
    match name {
        "pd" => {
            let p: pd::PdParams =
                serde_json::from_value(params.clone()).map_err(|e| e.to_string())?;
            Ok(Box::new(PdGuard::new(p)))
        }
        "lqdg" => {
            let p: lqdg::LqdgParams =
                serde_json::from_value(params.clone()).map_err(|e| e.to_string())?;
            Ok(Box::new(LqdgGuard::new(p)?))
        }
        "lqdg_defender" => {
            let p: lqdg_defender::LqdgDefenderParams =
                serde_json::from_value(params.clone()).map_err(|e| e.to_string())?;
            Ok(Box::new(LqdgDefenderGuard::new(p)?))
        }
        "sentinel" => {
            let p: sentinel::SentinelParams =
                serde_json::from_value(params.clone()).map_err(|e| e.to_string())?;
            Ok(Box::new(SentinelGuard::new(p)))
        }
        "lqdg_hybrid" => {
            let p: lqdg_hybrid::LqdgHybridParams =
                serde_json::from_value(params.clone()).map_err(|e| e.to_string())?;
            Ok(Box::new(LqdgHybridGuard::new(p)?))
        }
        "zem_dg" => {
            let p: zem_dg::ZemDgParams =
                serde_json::from_value(params.clone()).map_err(|e| e.to_string())?;
            Ok(Box::new(ZemDgGuard::new(p)?))
        }
        "hj_reachability" => {
            let p: hj_reachability::HjReachabilityParams =
                serde_json::from_value(params.clone()).map_err(|e| e.to_string())?;
            Ok(Box::new(hj_reachability::HjReachabilityGuard::new(p)?))
        }
        other => Err(format!(
            "unknown guard policy {other:?}; known: pd, lqdg, lqdg_defender, sentinel, \
             lqdg_hybrid, zem_dg, hj_reachability"
        )),
    }
}

/// The Mixture-of-Claws scenario guards. `hj_reachability` is constructible
/// through `make_guard` but kept out of `known_policies`, which is the
/// world-model guard bank (rollout generation and model one-hot width).
pub fn moc_policies() -> &'static [&'static str] {
    &["pd", "lqdg", "lqdg_defender", "lqdg_hybrid", "hj_reachability"]
}

pub fn known_policies() -> &'static [&'static str] {
    &["pd", "lqdg", "lqdg_defender", "sentinel", "lqdg_hybrid", "zem_dg"]
}

#[cfg(test)]
mod registry_tests {
    use super::*;

    #[test]
    fn zem_dg_is_registered() {
        assert!(known_policies().contains(&"zem_dg"));
        let g = make_guard("zem_dg", &serde_json::json!({})).unwrap();
        assert_eq!(g.name(), "zem_dg");
    }

    #[test]
    fn zem_dg_accepts_params() {
        let g = make_guard("zem_dg", &serde_json::json!({"rho": 0.03})).unwrap();
        assert_eq!(g.describe()["rho"], 0.03);
    }

    #[test]
    fn every_known_policy_constructs_with_defaults() {
        for name in known_policies() {
            make_guard(name, &serde_json::json!({}))
                .unwrap_or_else(|e| panic!("{name}: {e}"));
        }
    }
}
