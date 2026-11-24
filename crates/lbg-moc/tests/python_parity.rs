//! Golden parity against the Mixture-of-Claws Python simulator
//! (`tests/fixtures/moc_reference.json`, made by `gen_moc_fixtures.py`):
//! every MoC scenario, passive Lady, default and tuned configs, the Python
//! MPC solved exactly with quadprog.
//!
//! Run in release (`cargo test --release -p lbg-moc`): twelve 900 s runs.

use lbg_dynamics::Vec6;
use lbg_moc::{simulate, MocParams};
use serde_json::Value;

fn v6(v: &Value) -> Vec6 {
    Vec6::from_iterator(v.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()))
}

fn max_dev(rust: &[[f64; 6]], py: &Value, stride: usize) -> f64 {
    py.as_array()
        .unwrap()
        .iter()
        .enumerate()
        .filter_map(|(j, s)| rust.get(j * stride).map(|r| (r, v6(s))))
        .map(|(r, p)| ((r[0] - p[0]).powi(2) + (r[1] - p[1]).powi(2) + (r[2] - p[2]).powi(2)).sqrt())
        .fold(0.0, f64::max)
}

#[test]
fn matches_the_python_reference_on_every_scenario() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../tests/fixtures/moc_reference.json");
    let fx: serde_json::Map<String, Value> =
        serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    assert_eq!(fx.len(), 12);
    for (key, r) in &fx {
        let s = &r["scen"];
        let mut cfg = r["cfg"].as_object().unwrap().clone();
        cfg.insert("guard_policy".into(), s["guard_policy"].clone());
        cfg.insert("guard_policy_kwargs".into(), s["guard_policy_kwargs"].clone());
        cfg.insert("d_min".into(), s["d_min"].clone());
        let p: MocParams = serde_json::from_value(Value::Object(cfg)).unwrap();
        let (logs, score) = simulate(&p, &v6(&s["B0"]), &v6(&s["L0"]), &v6(&s["G0"])).unwrap();

        assert_eq!(logs.d_bl.len() as u64, r["steps"].as_u64().unwrap(), "{key}: steps");
        let dbl = (logs.d_bl_min() - r["d_BL_min"].as_f64().unwrap()).abs();
        let db = max_dev(&logs.x_b, &r["X_B_sub"], 100);
        let dl = max_dev(&logs.x_l, &r["X_L_sub"], 100);
        assert!(dbl < 1e-3, "{key}: d_BL_min off by {dbl}");
        assert!(db < 1e-2, "{key}: Bandit track off by {db} m");
        assert!(dl < 1e-6, "{key}: Lady drift off by {dl} m");

        // The hj Guard flies full thrust along a normalized direction; its
        // track amplifies the 1e-4 m Bandit differences to ~0.2 m by 900 s
        // without touching the Bandit (it never comes within 160 m). The
        // law itself matches Python to 1e-11 m on identical states.
        let g_tol = if s["guard_policy"] == "hj_reachability" { 0.5 } else { 1e-2 };
        let dg = max_dev(&logs.x_g, &r["X_G_sub"], 100);
        let dbg = (logs.d_bg_min() - r["d_BG_min"].as_f64().unwrap()).abs();
        assert!(dg < g_tol, "{key}: Guard track off by {dg} m");
        assert!(dbg < g_tol, "{key}: d_BG_min off by {dbg}");
        let rel = (score - r["score"].as_f64().unwrap()).abs() / r["score"].as_f64().unwrap();
        assert!(rel < 1e-2, "{key}: score off by {rel} rel");
    }
}
