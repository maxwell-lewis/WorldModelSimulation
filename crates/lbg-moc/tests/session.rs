//! Session (stateful closed loop) tests. `simulate()` is frozen by a golden
//! hash taken BEFORE the Session refactor; a session advanced in segments
//! without set_params must reproduce simulate() bit for bit.
//!
//! Run in release: `cargo test --release -p lbg-moc --test session`.

use lbg_dynamics::Vec6;
use lbg_moc::{simulate, Logs, MocParams, Session, Triggers, B0, G0, L0};
use serde_json::json;

const SCENARIOS: [(&str, &str, Option<f64>); 5] = [
    ("pd", "pd", None),
    ("lqdg", "lqdg", None),
    ("lqdg_defender_easy", "lqdg_defender", Some(0.3)),
    ("lqdg_hybrid", "lqdg_hybrid", Some(0.3)),
    ("lqdg_defender_hard", "lqdg_defender", Some(0.7)),
];

const GOLDEN: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../tests/fixtures/moc_session_golden.json"
);

fn v(a: [f64; 6]) -> Vec6 {
    Vec6::from_row_slice(&a)
}

fn params(guard: &str, alpha: Option<f64>) -> MocParams {
    let kwargs = match alpha {
        Some(a) => json!({ "alpha": a }),
        None => json!({}),
    };
    serde_json::from_value(json!({ "guard_policy": guard, "guard_policy_kwargs": kwargs })).unwrap()
}

fn fnv(h: &mut u64, x: u64) {
    for b in x.to_le_bytes() {
        *h ^= b as u64;
        *h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
}

fn hash_logs(l: &Logs) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for s in l.x_b.iter().chain(&l.x_l).chain(&l.x_g) {
        for x in s {
            fnv(&mut h, x.to_bits());
        }
    }
    for u in &l.u_b {
        for x in u {
            fnv(&mut h, x.to_bits());
        }
    }
    for x in l.d_bl.iter().chain(&l.d_bg) {
        fnv(&mut h, x.to_bits());
    }
    for c in &l.cbf_active {
        fnv(&mut h, *c as u64);
    }
    fnv(&mut h, l.qp_failures as u64);
    fnv(&mut h, l.d_bl.len() as u64);
    h
}

#[test]
#[ignore = "run ONCE before the Session refactor to freeze simulate(); NEVER regenerate"]
fn dump_golden() {
    let mut m = serde_json::Map::new();
    for (name, guard, alpha) in SCENARIOS {
        let (logs, score) = simulate(&params(guard, alpha), &v(B0), &v(L0), &v(G0)).unwrap();
        m.insert(
            name.into(),
            json!({ "hash": format!("{:016x}", hash_logs(&logs)), "steps": logs.d_bl.len(), "score": score }),
        );
    }
    std::fs::write(GOLDEN, serde_json::to_string_pretty(&m).unwrap()).unwrap();
}

#[test]
fn simulate_matches_pre_refactor_golden() {
    let golden: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(GOLDEN).unwrap()).unwrap();
    for (name, guard, alpha) in SCENARIOS {
        let (logs, _) = simulate(&params(guard, alpha), &v(B0), &v(L0), &v(G0)).unwrap();
        assert_eq!(
            format!("{:016x}", hash_logs(&logs)),
            golden[name]["hash"].as_str().unwrap(),
            "{name}: simulate() changed"
        );
    }
}
fn session(name_guard: &str, alpha: Option<f64>) -> Session {
    Session::new(&params(name_guard, alpha), &v(B0), &v(L0), &v(G0)).unwrap()
}

fn dist(a: &[f64; 6], b: &[f64; 6]) -> f64 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
}

#[test]
fn segmented_session_is_bit_identical_to_simulate() {
    let segs = [7.3, 60.0, 0.2, 120.0, 33.0];
    for (name, guard, alpha) in SCENARIOS {
        let (reference, _) = simulate(&params(guard, alpha), &v(B0), &v(L0), &v(G0)).unwrap();
        let mut s = session(guard, alpha);
        let (mut t, mut i) = (0.0, 0usize);
        while !s.terminal() {
            t += segs[i % segs.len()];
            i += 1;
            s.advance(t, &Triggers::default());
        }
        assert_eq!(hash_logs(s.logs()), hash_logs(&reference), "{name}");
    }
}

#[test]
fn peek_reports_the_start() {
    let s = session("pd", None);
    let r = s.peek();
    assert_eq!(r.reason, "start");
    assert_eq!(r.k, 0);
    assert!((r.d_bg - dist(&B0, &G0)).abs() < 1e-9);
    assert!(r.d_bl_min.is_finite() && r.d_bg_min.is_finite());
    assert!(!r.terminal);
}

#[test]
fn time_stop_lands_on_the_requested_step() {
    let mut s = session("pd", None);
    let r = s.advance(60.0, &Triggers::default());
    assert_eq!(r.reason, "time");
    assert_eq!(r.k, 300);
    assert_eq!(r.steps_since_last, 300);
    let r2 = s.advance(60.0, &Triggers::default());
    assert_eq!(r2.k, 300, "advancing to a past time takes no steps");
    assert_eq!(r2.steps_since_last, 0);
}

#[test]
fn guard_trigger_fires_on_the_first_crossing() {
    let p = params("lqdg", None);
    let (full, _) = simulate(&p, &v(B0), &v(L0), &v(G0)).unwrap();
    let mut s = session("lqdg", None);
    let thr = s.peek().d_bg - 50.0;
    let first = (1..full.x_b.len()).find(|&j| dist(&full.x_b[j], &full.x_g[j]) < thr);
    let r = s.advance(
        900.0,
        &Triggers {
            guard_within: Some(thr),
            ..Default::default()
        },
    );
    let j = first.expect("scenario must cross the threshold");
    assert_eq!(r.reason, "guard_within");
    assert_eq!(r.k, j);
    assert!(r.d_bg < thr);
}

#[test]
fn already_inside_does_not_retrigger() {
    let mut s = session("pd", None);
    let r = s.advance(
        30.0,
        &Triggers {
            guard_within: Some(1.0e6),
            ..Default::default()
        },
    );
    assert_eq!(
        r.reason, "time",
        "distance already below R at segment start must not stop"
    );
}

#[test]
fn end_is_terminal_and_sticky() {
    let mut s = session("pd", None);
    let r = s.advance(f64::INFINITY, &Triggers::default());
    assert!(r.terminal);
    assert!(r.reason == "capture" || r.reason == "horizon");
    let k = r.k;
    let r2 = s.advance(f64::INFINITY, &Triggers::default());
    assert_eq!(r2.k, k);
    assert_eq!(r2.steps_since_last, 0);
}

#[test]
fn set_params_rejects_scenario_keys_atomically() {
    let mut a = session("pd", None);
    let mut b = session("pd", None);
    assert!(a.set_params(&json!({ "guard_policy": "lqdg" })).is_err());
    assert!(a.set_params(&json!({ "d_min": 10.0 })).is_err());
    assert!(a.set_params(&json!({ "u_max": 1.0 })).is_err());
    assert!(
        a.set_params(&json!({ "wL_pos": 500.0, "use_CBF": false }))
            .is_err(),
        "bad key anywhere rejects all"
    );
    a.run_to_end();
    b.run_to_end();
    assert_eq!(
        hash_logs(a.logs()),
        hash_logs(b.logs()),
        "rejected calls changed nothing"
    );
}

fn tuned() -> serde_json::Value {
    json!({ "wL_pos": 5, "wL_vel": 50, "wU": 0.0005, "wKOZ": 1e10, "terminal_factor": 8.0, "gammaK": 1,
            "Kkoz": 12, "buffer_extra": 120, "cbf_k0": 20, "cbf_k1": 20,
            "waypoints": [[50.0, -22.6, 0.0], [0.0, 0.0, 0.0]], "wp_radius": 25.0 })
}

fn tuned_params() -> MocParams {
    let mut v = json!({ "guard_policy": "lqdg", "guard_policy_kwargs": {} });
    for (k, x) in tuned().as_object().unwrap() {
        v[k] = x.clone();
    }
    serde_json::from_value(v).unwrap()
}

#[test]
fn set_params_changes_the_rest_of_the_flight_per_key() {
    // Each key is changed alone at 60 s on the lqdg scenario (the Guard comes
    // close and the ECBF engages there; on pd the cbf/keep-out keys do nothing).
    let cases: [(&str, serde_json::Value); 12] = [
        ("wL_pos", json!(500.0)),
        ("wL_vel", json!(500.0)),
        ("wU", json!(0.01)),
        ("wKOZ", json!(1.0)),
        ("terminal_factor", json!(50.0)),
        ("gammaK", json!(0.5)),
        ("Kkoz", json!(2)),
        ("buffer_extra", json!(3000.0)),
        ("cbf_k0", json!(0.5)),
        ("cbf_k1", json!(0.5)),
        ("waypoints", json!([[0.0, 0.0, 60.0]])),
        ("wp_radius", json!(150.0)),
    ];
    assert_eq!(cases.len(), lbg_moc::TUNABLE_KEYS.len());
    for (key, val) in cases {
        let mut a = session("lqdg", None);
        let mut b = session("lqdg", None);
        if key == "wp_radius" {
            let wp = json!({ "waypoints": [[0.0, 0.0, 60.0]], "wp_radius": 5.0 });
            a.set_params(&wp).unwrap();
            b.set_params(&wp).unwrap();
        }
        a.advance(60.0, &Triggers::default());
        b.advance(60.0, &Triggers::default());
        assert_eq!(
            hash_logs(a.logs()),
            hash_logs(b.logs()),
            "{key}: pre-change"
        );
        a.set_params(&json!({ key: val })).unwrap();
        a.run_to_end();
        b.run_to_end();
        assert_ne!(hash_logs(a.logs()), hash_logs(b.logs()), "{key}: no effect");
    }
}

#[test]
fn lady_trigger_fires_on_the_first_crossing() {
    let (full, _) = simulate(&params("pd", None), &v(B0), &v(L0), &v(G0)).unwrap();
    let mut s = session("pd", None);
    let thr = s.peek().d_bl - 100.0;
    let j = (1..full.x_b.len())
        .find(|&j| dist(&full.x_b[j], &full.x_l[j]) < thr)
        .expect("crosses");
    let r = s.advance(
        900.0,
        &Triggers {
            lady_within: Some(thr),
            ..Default::default()
        },
    );
    assert_eq!(r.reason, "lady_within");
    assert_eq!(r.k, j);
    assert!(r.d_bl < thr);
}

/// First (R, j1, j3) with d(j1) < R, d reaching >= R after j1, and j3 the
/// first step after that exit with d < R again.
fn find_dip(d: &[f64]) -> Option<(f64, usize, usize)> {
    let mins: Vec<usize> = (1..d.len() - 1)
        .filter(|&j| d[j] < d[j - 1] && d[j] <= d[j + 1])
        .collect();
    for (i, &j1) in mins.iter().enumerate() {
        for &jb in &mins[i + 1..] {
            let r = d[jb] + 1.0;
            if d[j1] >= r {
                continue;
            }
            let Some(e) = (j1..d.len()).find(|&k| d[k] >= r) else {
                continue;
            };
            if let Some(j3) = (e..d.len()).find(|&k| d[k] < r) {
                return Some((r, j1, j3));
            }
        }
    }
    None
}

#[test]
fn trigger_refires_after_exit_and_reentry_within_one_segment() {
    // Segment starts INSIDE R, leaves, re-enters. Segment-start logic
    // (d_start >= R) would never fire; the per-step edge fires at j3.
    for (guard, alpha) in [("pd", None), ("lqdg", None), ("lqdg_defender", Some(0.3))] {
        let (full, _) = simulate(&params(guard, alpha), &v(B0), &v(L0), &v(G0)).unwrap();
        for lady in [false, true] {
            let d: Vec<f64> = (0..full.x_b.len())
                .map(|j| dist(&full.x_b[j], if lady { &full.x_l[j] } else { &full.x_g[j] }))
                .collect();
            let Some((r, j1, j3)) = find_dip(&d) else {
                continue;
            };
            let mut s = session(guard, alpha);
            s.advance(j1 as f64 * 0.2, &Triggers::default());
            assert_eq!(s.peek().k, j1);
            let trig = if lady {
                Triggers {
                    lady_within: Some(r),
                    ..Default::default()
                }
            } else {
                Triggers {
                    guard_within: Some(r),
                    ..Default::default()
                }
            };
            let rep = s.advance(f64::INFINITY, &trig);
            assert_eq!(
                rep.reason,
                if lady { "lady_within" } else { "guard_within" }
            );
            assert_eq!(rep.k, j3);
            return;
        }
    }
    panic!("no scenario has an inside -> outside -> inside dip");
}

#[test]
fn resending_waypoints_resets_the_index() {
    let wp = json!({ "waypoints": [[50.0, -22.6, 0.0], [0.0, 0.0, 0.0]], "wp_radius": 25.0 });
    let mut a = session("lqdg", None);
    let mut b = session("lqdg", None);
    a.set_params(&wp).unwrap();
    b.set_params(&wp).unwrap();
    // Past step 1173 (280 s > 234.6 s): waypoint 0 has been reached (checked
    // against a full simulate() run while writing this test).
    a.advance(280.0, &Triggers::default());
    b.advance(280.0, &Triggers::default());
    assert_eq!(hash_logs(a.logs()), hash_logs(b.logs()));
    a.set_params(&json!({ "waypoints": wp["waypoints"].clone() }))
        .unwrap();
    a.run_to_end();
    b.run_to_end();
    assert_ne!(
        hash_logs(a.logs()),
        hash_logs(b.logs()),
        "index reset must change the flight"
    );
}

#[test]
fn cbf_trigger_stops_at_the_first_engaged_step() {
    let (full, _) = simulate(&params("lqdg", None), &v(B0), &v(L0), &v(G0)).unwrap();
    let j = full
        .cbf_active
        .iter()
        .position(|&c| c)
        .expect("scenario engages the CBF");
    let mut s = session("lqdg", None);
    let r = s.advance(
        f64::INFINITY,
        &Triggers {
            stop_on_cbf: true,
            ..Default::default()
        },
    );
    assert_eq!(r.reason, "cbf_engaged");
    assert_eq!(r.k, j + 1, "stop is after the engaged step is flown");
    assert_eq!(r.steps_since_last, j + 1);
}

#[test]
fn segment_stats_match_the_logs() {
    let (full, _) = simulate(&params("lqdg", None), &v(B0), &v(L0), &v(G0)).unwrap();
    let mut s = session("lqdg", None);
    s.advance(100.0, &Triggers::default());
    let r = s.advance(400.0, &Triggers::default());
    let (lo, hi) = (500usize, 2000usize);
    assert_eq!((r.k, r.steps_since_last), (hi, hi - lo));
    let n = full.cbf_active[lo..hi].iter().filter(|&&c| c).count();
    assert_eq!(r.cbf_frac_since_last, n as f64 / (hi - lo) as f64);
    let dmin = params("lqdg", None).d_min;
    assert_eq!(
        r.breach_since_last,
        full.d_bg[lo..hi].iter().any(|&d| d < dmin)
    );
    assert_eq!(
        r.d_bl_min,
        full.d_bl[..hi]
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min)
    );
    assert_eq!(
        r.d_bg_min,
        full.d_bg[..hi]
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min)
    );
}

#[test]
fn capture_path_is_bit_identical_and_sticky() {
    let p = tuned_params();
    let (reference, _) = simulate(&p, &v(B0), &v(L0), &v(G0)).unwrap();
    let mut s = Session::new(&p, &v(B0), &v(L0), &v(G0)).unwrap();
    let segs = [45.0, 90.0, 13.0];
    let (mut t, mut i, mut last) = (0.0, 0usize, None);
    while !s.terminal() {
        t += segs[i % 3];
        i += 1;
        last = Some(s.advance(t, &Triggers::default()));
    }
    let r = last.unwrap();
    assert_eq!(r.reason, "capture");
    assert!(s.captured() && r.terminal);
    assert_eq!(hash_logs(s.logs()), hash_logs(&reference));
    // Absolute anchor from the Python-parity source run.
    assert_eq!(s.logs().d_bl.len(), 1149);
    assert!(
        (s.score() - 3358.786192842269).abs() < 1e-6 * 3358.79,
        "score {}",
        s.score()
    );
    let r2 = s.advance(f64::INFINITY, &Triggers::default());
    assert_eq!(
        (r2.k, r2.steps_since_last, r2.reason.as_str()),
        (r.k, 0, "capture")
    );
}

#[test]
fn nan_until_means_now() {
    let mut s = session("pd", None);
    let r = s.advance(f64::NAN, &Triggers::default());
    assert_eq!((r.reason.as_str(), r.k), ("time", 0));
}
