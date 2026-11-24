//! Build a Guard from MoC-style `guard_policy` + `guard_policy_kwargs`.
//!
//! The MoC Python constructors use their own keyword names (`rG_diag`,
//! `intercept_in_distance`, ...). This maps them onto the Rust parameter
//! structs in `lbg-policies`, applying the MoC defaults where the Rust
//! defaults differ (the hybrid's thresholds, closing gate and frozen
//! prediction mode). Unknown keys are errors.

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
        other => {
            return Err(format!(
                "unknown MoC guard policy {other:?}; available: {:?}",
                lbg_policies::moc_policies()
            ))
        }
    };
    Ok((name.to_string(), Value::Object(params)))
}

pub fn build_guard(p: &MocParams) -> Result<Box<dyn GuardPolicy>, String> {
    let (name, params) = moc_guard_params(p)?;
    make_guard(&name, &params)
}
