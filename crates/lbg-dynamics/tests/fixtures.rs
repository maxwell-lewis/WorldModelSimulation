//! Golden-fixture test: A_d, B_d must match the Python reference (expm trick)
//! to ~1e-12 — same math, closed form vs matrix exponential.

use lbg_dynamics::*;

fn fixture() -> serde_json::Value {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/fixtures/reference.json"
    );
    let s = std::fs::read_to_string(path).expect("fixture file missing — run gen_fixtures.py");
    serde_json::from_str(&s).unwrap()
}

fn mat_from_json(v: &serde_json::Value) -> Vec<Vec<f64>> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|row| {
            row.as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_f64().unwrap())
                .collect()
        })
        .collect()
}

#[test]
fn dynamics_match_python_reference() {
    let f = fixture();
    let n_ref = f["meta"]["n"].as_f64().unwrap();
    let dt = f["meta"]["dt"].as_f64().unwrap();

    let n = mean_motion(DEFAULT_ALTITUDE_KM);
    assert!((n - n_ref).abs() < 1e-18, "mean motion mismatch");

    let (a_d, b_d) = hcw_discretized(n, dt);
    let a_ref = mat_from_json(&f["dynamics"]["A_d"]);
    let b_ref = mat_from_json(&f["dynamics"]["B_d"]);

    for i in 0..6 {
        for j in 0..6 {
            assert!(
                (a_d[(i, j)] - a_ref[i][j]).abs() < 1e-12,
                "A_d[{i}][{j}]: {} vs {}",
                a_d[(i, j)],
                a_ref[i][j]
            );
        }
        for j in 0..3 {
            assert!(
                (b_d[(i, j)] - b_ref[i][j]).abs() < 1e-12,
                "B_d[{i}][{j}]: {} vs {}",
                b_d[(i, j)],
                b_ref[i][j]
            );
        }
    }
}
