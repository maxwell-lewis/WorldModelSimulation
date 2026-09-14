//! Golden-fixture tests: policy outputs vs the Python reference.
//!
//! Tolerances per spec: PD sample outputs ~1e-12 (same math, same order);
//! GARE-derived quantities ~1e-6 relative vs scipy (different solver, same
//! fixed point); horizons looser since gain differences compound.

use lbg_dynamics::{hcw_discretized, mean_motion, Vec6, DEFAULT_ALTITUDE_KM};
use lbg_policies::{make_guard, GuardPolicy};

fn fixture() -> serde_json::Value {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/fixtures/reference.json"
    );
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

fn vec6(v: &serde_json::Value) -> Vec6 {
    let a: Vec<f64> = v.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect();
    Vec6::from_row_slice(&a)
}

fn approx(a: f64, b: f64, atol: f64, rtol: f64, ctx: &str) {
    assert!(
        (a - b).abs() <= atol + rtol * b.abs(),
        "{ctx}: {a} vs {b} (diff {})",
        (a - b).abs()
    );
}

fn check_samples(
    policy: &dyn GuardPolicy,
    section: &serde_json::Value,
    u_atol: f64,
    u_rtol: f64,
    h_atol: f64,
    h_rtol: f64,
) {
    let n = mean_motion(DEFAULT_ALTITUDE_KM);
    let (a_d, b_d) = hcw_discretized(n, 0.2);
    let hp = 50;
    for (si, s) in section["samples"].as_array().unwrap().iter().enumerate() {
        let x_b = vec6(&s["x_B"]);
        let x_l = vec6(&s["x_L"]);
        let x_g = vec6(&s["x_G"]);
        let u = policy.compute_acceleration(&x_b, &x_l, &x_g, 0.0);
        for k in 0..3 {
            approx(
                u[k],
                s["u_G"][k].as_f64().unwrap(),
                u_atol,
                u_rtol,
                &format!("sample {si} u_G[{k}]"),
            );
        }
        let horizon = policy.predict_horizon(&x_b, &x_l, &x_g, &a_d, &b_d, hp);
        assert_eq!(horizon.len(), hp);
        // Fixture layout: 6 rows × Hp columns.
        for step in 0..hp {
            for i in 0..6 {
                approx(
                    horizon[step][i],
                    s["predict_horizon"][i][step].as_f64().unwrap(),
                    h_atol,
                    h_rtol,
                    &format!("sample {si} horizon step {step} comp {i}"),
                );
            }
        }
    }
}

#[test]
fn pd_matches_reference() {
    let f = fixture();
    let policy = make_guard("pd", &serde_json::json!({})).unwrap();
    check_samples(policy.as_ref(), &f["pd"], 1e-12, 0.0, 1e-8, 1e-9);
}

#[test]
fn lqdg_gare_matches_scipy() {
    let f = fixture();
    let policy = make_guard("lqdg", &serde_json::json!({})).unwrap();
    let d = policy.describe();
    // scipy fails at γ=3.0 and the Python bump lands on 4.5 — the Rust
    // solver must reproduce the same gamma_used.
    assert_eq!(
        d["gamma_used"].as_f64().unwrap(),
        f["lqdg"]["gamma_used"].as_f64().unwrap(),
        "gamma_used mismatch"
    );
    approx(
        d["K_G_norm"].as_f64().unwrap(),
        norm2(&f["lqdg"]["K_G"]),
        0.0,
        1e-6,
        "K_G norm",
    );
    approx(
        d["P_norm"].as_f64().unwrap(),
        norm2(&f["lqdg"]["P"]),
        0.0,
        1e-6,
        "P norm",
    );
}

#[test]
fn lqdg_matches_reference() {
    let f = fixture();
    let policy = make_guard("lqdg", &serde_json::json!({})).unwrap();
    check_samples(policy.as_ref(), &f["lqdg"], 1e-9, 1e-6, 1e-5, 1e-5);
}

#[test]
fn lqdg_defender_gare_matches_scipy() {
    let f = fixture();
    let policy = make_guard("lqdg_defender", &serde_json::json!({})).unwrap();
    let d = policy.describe();
    assert_eq!(
        d["gamma_used"].as_f64().unwrap(),
        f["lqdg_defender"]["gamma_used"].as_f64().unwrap(),
        "gamma_used mismatch"
    );
    approx(
        d["K_G_norm"].as_f64().unwrap(),
        norm2(&f["lqdg_defender"]["K_G"]),
        0.0,
        1e-6,
        "K_G norm",
    );
    approx(
        d["P_norm"].as_f64().unwrap(),
        norm2(&f["lqdg_defender"]["P"]),
        0.0,
        1e-6,
        "P norm",
    );
}

#[test]
fn lqdg_defender_matches_reference() {
    let f = fixture();
    let policy = make_guard("lqdg_defender", &serde_json::json!({})).unwrap();
    check_samples(policy.as_ref(), &f["lqdg_defender"], 1e-9, 1e-6, 1e-5, 1e-5);
}

#[test]
fn lqdg_gare_elementwise() {
    // Full elementwise P and K_G comparison vs scipy at 1e-6 relative.
    let f = fixture();
    for (name, rb) in [("lqdg", 1.0e7), ("lqdg_defender", 1.0e8)] {
        let n = mean_motion(DEFAULT_ALTITUDE_KM);
        let (a_d, b_d) = hcw_discretized(n, 0.2);
        let q = lbg_dynamics::Mat6::from_diagonal(&Vec6::new(1.0, 1.0, 1.0, 100.0, 100.0, 100.0));
        let r_g = lbg_dynamics::Mat3::identity() * 1.0e8;
        let r_b = lbg_dynamics::Mat3::identity() * rb;
        let gamma = f[name]["gamma_used"].as_f64().unwrap();
        let sol = lbg_policies::solve_lqdg_riccati(&a_d, &b_d, &q, &r_g, &r_b, gamma)
            .expect("solver failed at fixture gamma_used");
        let p_ref = &f[name]["P"];
        // For the defender the fixture K_G is already negated; compare raw
        // solver output against the raw scipy gain: k_ref = -fixture K_G.
        let flip = if name == "lqdg_defender" { -1.0 } else { 1.0 };
        for i in 0..6 {
            for j in 0..6 {
                approx(
                    sol.p[(i, j)],
                    p_ref[i][j].as_f64().unwrap(),
                    1e-9,
                    1e-6,
                    &format!("{name} P[{i}][{j}]"),
                );
            }
        }
        for i in 0..3 {
            for j in 0..6 {
                approx(
                    sol.k_g[(i, j)],
                    flip * f[name]["K_G"][i][j].as_f64().unwrap(),
                    1e-12,
                    1e-6,
                    &format!("{name} K_G[{i}][{j}]"),
                );
            }
        }
    }
}

fn norm2(m: &serde_json::Value) -> f64 {
    m.as_array()
        .unwrap()
        .iter()
        .flat_map(|r| r.as_array().unwrap().iter())
        .map(|x| x.as_f64().unwrap().powi(2))
        .sum::<f64>()
        .sqrt()
}

#[test]
fn defender_alpha_validation() {
    for bad in [0.0, 1.0, -0.3, 1.5] {
        assert!(
            make_guard("lqdg_defender", &serde_json::json!({ "alpha": bad })).is_err(),
            "alpha={bad} should be rejected"
        );
    }
}

#[test]
fn unknown_policy_rejected() {
    assert!(make_guard("nope", &serde_json::json!({})).is_err());
}
