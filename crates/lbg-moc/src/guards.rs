//! Build a Guard from MoC-style `guard_policy` + `guard_policy_kwargs`.
//!
//! The MoC Python constructors use their own keyword names (`rG_diag`,
//! `intercept_in_distance`, ...). This maps them onto the Rust parameter
//! structs in `lbg-policies`, applying the MoC defaults where the Rust
//! defaults differ (the hybrid's thresholds, closing gate and frozen
//! prediction mode). Unknown keys are errors.

use std::sync::atomic::{AtomicBool, Ordering};

use lbg_dynamics::{Mat6, Mat6x3, Vec3, Vec6};
use lbg_policies::{make_guard, GuardPolicy};
use serde_json::{Map, Value};

use crate::params::MocParams;

const LQDG_KEYS: &[(&str, &str)] = &[
    ("q_pos", "q_pos"),
    ("q_vel", "q_vel"),
    ("rG_diag", "rg_diag"),
    ("rB_diag", "rb_diag"),
    ("gamma", "gamma"),
    ("n_mean_motion", "n_mean_motion"),
    ("dt", "dt"),
    ("altitude_km", "altitude_km"),
    ("u_clip", "u_clip"),
    ("gamma_max", "gamma_max"),
];

fn rename(kwargs: &Map<String, Value>, table: &[(&str, &str)], who: &str) -> Result<Map<String, Value>, String> {
    let mut out = Map::new();
    for (k, v) in kwargs {
        let Some((_, rust)) = table.iter().find(|(py, _)| py == k) else {
            return Err(format!("{who}: unsupported kwarg {k:?}"));
        };
        out.insert((*rust).to_string(), v.clone());
    }
    Ok(out)
}

/// The hybrid's child kwargs: only the Bandit-penalty override is mappable,
/// because the Rust hybrid shares every other weight between its two games.
fn child_rb(kwargs: Option<&Value>, who: &str) -> Result<Option<Value>, String> {
    let Some(v) = kwargs else { return Ok(None) };
    if v.is_null() {
        return Ok(None);
    }
    let m = v.as_object().ok_or(format!("{who} must be a dict"))?;
    let mut rb = None;
    for (k, val) in m {
        match k.as_str() {
            "rB_diag" => rb = Some(val.clone()),
            other => return Err(format!("{who}: unsupported child kwarg {other:?}")),
        }
    }
    Ok(rb)
}

pub fn moc_guard_params(p: &MocParams) -> Result<(String, Value), String> {
    let kw = match &p.guard_policy_kwargs {
        Value::Null => Map::new(),
        Value::Object(m) => m.clone(),
        _ => return Err("guard_policy_kwargs must be a dict".into()),
    };
    let name = p.guard_policy.as_str();
    let params = match name {
        "pd" => {
            let mut out = rename(&kw, &[("kp", "kp"), ("kv", "kv")], "pd")?;
            out.entry("kp").or_insert(p.guard_kp.into());
            out.entry("kv").or_insert(p.guard_kv.into());
            out
        }
        "lqdg" => rename(&kw, LQDG_KEYS, "lqdg")?,
        "lqdg_defender" => {
            let mut t = LQDG_KEYS.to_vec();
            t.push(("alpha", "alpha"));
            rename(&kw, &t, "lqdg_defender")?
        }
        "lqdg_hybrid" => {
            let mut kw = kw;
            let def_rb = child_rb(kw.get("defender_kwargs"), "defender_kwargs")?;
            let dir_rb = child_rb(kw.get("intercept_kwargs"), "intercept_kwargs")?;
            kw.remove("defender_kwargs");
            kw.remove("intercept_kwargs");
            let mut out = rename(
                &kw,
                &[
                    ("intercept_in_distance", "engage_on"),
                    ("intercept_out_distance", "engage_off"),
                    ("intercept_closing_threshold", "closing_threshold"),
                    ("alpha", "alpha"),
                    ("n_mean_motion", "n_mean_motion"),
                    ("dt", "dt"),
                    ("altitude_km", "altitude_km"),
                ],
                "lqdg_hybrid",
            )?;
            out.entry("engage_on").or_insert(200.0.into());
            out.entry("engage_off").or_insert(300.0.into());
            out.entry("closing_threshold").or_insert(0.5.into());
            out.insert("freeze_predict_mode".into(), true.into());
            if let Some(v) = def_rb {
                out.insert("rb_diag_defender".into(), v);
            }
            if let Some(v) = dir_rb {
                out.insert("rb_diag_direct".into(), v);
            }
            out
        }
        "hj_reachability" => rename(
            &kw,
            &[
                ("value_function_path", "value_function_path"),
                ("alpha", "alpha"),
                ("n_mean_motion", "n_mean_motion"),
                ("dt", "dt"),
                ("altitude_km", "altitude_km"),
                ("u_clip", "u_clip"),
            ],
            "hj_reachability",
        )?,
        // Live-arm guards outside the MoC five: kwargs are the Rust parameter
        // names, checked by the parameter structs themselves.
        "sentinel" | "zem_dg" => kw,
        other => {
            return Err(format!(
                "unknown MoC guard policy {other:?}; available: {:?} and {:?}",
                lbg_policies::moc_policies(),
                LIVE_ONLY_POLICIES
            ))
        }
    };
    Ok((name.to_string(), Value::Object(params)))
}

/// Guards the live arm can fly that are not in `lbg_policies::moc_policies()`.
pub const LIVE_ONLY_POLICIES: &[&str] = &["sentinel", "zem_dg", "switching"];

pub fn build_guard(p: &MocParams) -> Result<Box<dyn GuardPolicy>, String> {
    if p.guard_policy == "switching" {
        return Ok(Box::new(SwitchingGuard::new(p)?));
    }
    let (name, params) = moc_guard_params(p)?;
    make_guard(&name, &params)
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Trigger {
    /// Flight time, s.
    Time(f64),
    /// Bandit-Lady distance, m.
    Range(f64),
}

/// A Guard that flies `first` until a trigger fires, then `second` for the
/// rest of the flight (one-way, latched). MoC live arm only.
pub struct SwitchingGuard {
    first: Box<dyn GuardPolicy>,
    second: Box<dyn GuardPolicy>,
    trigger: Trigger,
    fired: AtomicBool,
}

impl SwitchingGuard {
    pub fn new(p: &MocParams) -> Result<Self, String> {
        let kw = match &p.guard_policy_kwargs {
            Value::Object(m) => m,
            _ => return Err("switching: guard_policy_kwargs must be a dict".into()),
        };
        for k in kw.keys() {
            if !["first", "second", "switch_t_s", "switch_range_m"].contains(&k.as_str()) {
                return Err(format!("switching: unsupported kwarg {k:?}"));
            }
        }
        let child = |key: &str| -> Result<Box<dyn GuardPolicy>, String> {
            let c = kw
                .get(key)
                .and_then(Value::as_object)
                .ok_or(format!("switching: {key} must be {{\"policy\": ..., \"kwargs\": ...}}"))?;
            for k in c.keys() {
                if k != "policy" && k != "kwargs" {
                    return Err(format!("switching: {key}: unsupported key {k:?}"));
                }
            }
            let policy = c
                .get("policy")
                .and_then(Value::as_str)
                .ok_or(format!("switching: {key}.policy must be a string"))?;
            if policy == "switching" {
                return Err("switching: a child policy cannot be \"switching\"".into());
            }
            let mut cp = p.clone();
            cp.guard_policy = policy.to_string();
            cp.guard_policy_kwargs = c.get("kwargs").cloned().unwrap_or(Value::Object(Map::new()));
            build_guard(&cp).map_err(|e| format!("switching: {key}: {e}"))
        };
        let num = |key: &str| -> Result<Option<f64>, String> {
            match kw.get(key) {
                None | Some(Value::Null) => Ok(None),
                Some(v) => v
                    .as_f64()
                    .filter(|x| x.is_finite() && *x >= 0.0)
                    .map(Some)
                    .ok_or(format!("switching: {key} must be a non-negative number")),
            }
        };
        let trigger = match (num("switch_t_s")?, num("switch_range_m")?) {
            (Some(t), None) => Trigger::Time(t),
            (None, Some(r)) => Trigger::Range(r),
            _ => return Err("switching: give exactly one of switch_t_s, switch_range_m".into()),
        };
        Ok(Self { first: child("first")?, second: child("second")?, trigger, fired: AtomicBool::new(false) })
    }

    fn active(&self) -> &dyn GuardPolicy {
        if self.fired.load(Ordering::Relaxed) {
            self.second.as_ref()
        } else {
            self.first.as_ref()
        }
    }
}

impl GuardPolicy for SwitchingGuard {
    fn name(&self) -> &'static str {
        "switching"
    }

    fn compute_acceleration(&self, x_b: &Vec6, x_l: &Vec6, x_g: &Vec6, t: f64) -> Vec3 {
        if !self.fired.load(Ordering::Relaxed) {
            let hit = match self.trigger {
                Trigger::Time(ts) => t >= ts,
                Trigger::Range(r) => (x_b.fixed_rows::<3>(0) - x_l.fixed_rows::<3>(0)).norm() <= r,
            };
            if hit {
                self.fired.store(true, Ordering::Relaxed);
            }
        }
        self.active().compute_acceleration(x_b, x_l, x_g, t)
    }

    fn predict_horizon(&self, x_b: &Vec6, x_l: &Vec6, x_g: &Vec6, a_d: &Mat6, b_d: &Mat6x3, hp: usize) -> Vec<Vec6> {
        self.active().predict_horizon(x_b, x_l, x_g, a_d, b_d, hp)
    }

    fn describe(&self) -> Value {
        let trigger = match self.trigger {
            Trigger::Time(t) => serde_json::json!({"switch_t_s": t}),
            Trigger::Range(r) => serde_json::json!({"switch_range_m": r}),
        };
        serde_json::json!({
            "policy": "switching",
            "first": self.first.describe(),
            "second": self.second.describe(),
            "trigger": trigger,
            "fired": self.fired.load(Ordering::Relaxed),
        })
    }
}

#[cfg(test)]
mod live_guard_tests {
    use super::*;

    const B: [f64; 6] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    const L: [f64; 6] = [600.0, 300.0, 50.0, 0.0, 0.0, 0.0];
    const G: [f64; 6] = [350.0, 100.0, -40.0, 0.1, -0.05, 0.0];

    fn params(policy: &str, kwargs: Value) -> MocParams {
        MocParams { guard_policy: policy.into(), guard_policy_kwargs: kwargs, ..Default::default() }
    }

    fn accel(g: &dyn GuardPolicy, b: [f64; 6], t: f64) -> Vec3 {
        g.compute_acceleration(&Vec6::from(b), &Vec6::from(L), &Vec6::from(G), t)
    }

    #[test]
    fn unseen_guards_build_and_stay_inside_their_clip() {
        for name in ["sentinel", "zem_dg"] {
            let g = build_guard(&params(name, serde_json::json!({}))).unwrap_or_else(|e| panic!("{name}: {e}"));
            assert_eq!(g.name(), name);
            let u = accel(g.as_ref(), B, 0.0);
            assert!(u.iter().all(|c| c.is_finite() && c.abs() <= 0.05 + 1e-12), "{name}: {u:?}");
            assert!(u.norm() > 0.0, "{name}: zero command");
            assert!(build_guard(&params(name, serde_json::json!({"no_such": 1.0}))).is_err());
        }
    }

    fn switching(trigger: Value) -> Box<dyn GuardPolicy> {
        let mut kw = serde_json::json!({
            "first": {"policy": "lqdg_defender", "kwargs": {"alpha": 0.3}},
            "second": {"policy": "lqdg"},
        });
        kw.as_object_mut().unwrap().extend(trigger.as_object().unwrap().clone());
        build_guard(&params("switching", kw)).unwrap()
    }

    #[test]
    fn switching_flies_first_then_second_and_latches() {
        let first = build_guard(&params("lqdg_defender", serde_json::json!({"alpha": 0.3}))).unwrap();
        let second = build_guard(&params("lqdg", serde_json::json!({}))).unwrap();
        assert_ne!(accel(first.as_ref(), B, 0.0), accel(second.as_ref(), B, 0.0));

        let g = switching(serde_json::json!({"switch_t_s": 100.0}));
        assert_eq!(accel(g.as_ref(), B, 99.8), accel(first.as_ref(), B, 99.8));
        assert_eq!(accel(g.as_ref(), B, 100.0), accel(second.as_ref(), B, 100.0));
        assert_eq!(accel(g.as_ref(), B, 50.0), accel(second.as_ref(), B, 50.0), "time latch");

        // d_BL from B is ~672 m; NEAR is ~130 m from the Lady.
        const NEAR: [f64; 6] = [500.0, 220.0, 20.0, 0.0, 0.0, 0.0];
        let g = switching(serde_json::json!({"switch_range_m": 400.0}));
        assert_eq!(accel(g.as_ref(), B, 0.0), accel(first.as_ref(), B, 0.0));
        assert_eq!(accel(g.as_ref(), NEAR, 10.0), accel(second.as_ref(), NEAR, 10.0));
        assert_eq!(accel(g.as_ref(), B, 20.0), accel(second.as_ref(), B, 20.0), "range latch");
        assert_eq!(g.describe()["fired"], true);
    }

    #[test]
    fn switching_predicts_with_the_active_law() {
        let (a_d, b_d) = lbg_dynamics::hcw_discretized(MocParams::default().n_mean_motion(), 0.2);
        let first = build_guard(&params("lqdg_defender", serde_json::json!({"alpha": 0.3}))).unwrap();
        let g = switching(serde_json::json!({"switch_t_s": 100.0}));
        let (b, l, x) = (Vec6::from(B), Vec6::from(L), Vec6::from(G));
        assert_eq!(g.predict_horizon(&b, &l, &x, &a_d, &b_d, 10), first.predict_horizon(&b, &l, &x, &a_d, &b_d, 10));
    }

    #[test]
    fn switching_rejects_bad_configs() {
        let ok = serde_json::json!({"policy": "pd"});
        for kw in [
            serde_json::json!({"first": ok, "second": ok}),
            serde_json::json!({"first": ok, "second": ok, "switch_t_s": 1.0, "switch_range_m": 2.0}),
            serde_json::json!({"first": ok, "second": {"policy": "nope"}, "switch_t_s": 1.0}),
            serde_json::json!({"first": ok, "second": {"policy": "switching"}, "switch_t_s": 1.0}),
            serde_json::json!({"first": ok, "switch_t_s": 1.0}),
            serde_json::json!({"first": ok, "second": ok, "switch_t_s": 1.0, "extra": 1}),
            serde_json::json!({"first": ok, "second": ok, "switch_t_s": -1.0}),
        ] {
            assert!(build_guard(&params("switching", kw.clone())).is_err(), "{kw}");
        }
    }
}
