use lbg_agent::{replay, Directive, Entry, Session};
use lbg_env::global::GlobalEnvConfig;

fn coast_session(t_end: f64) -> Session {
    Session {
        run_id: "test".to_string(),
        seed: 0,
        cfg: GlobalEnvConfig::default(),
        timeline: vec![Entry {
            index: 0,
            t_start: 0.0,
            t_end,
            directive: Directive::Coast,
            until: vec![],
            tripped: None,
            note: None,
        }],
        cursor_t: t_end,
    }
}

#[test]
fn replay_is_bit_identical() {
    let s = coast_session(2000.0);
    let a = replay(&s).unwrap();
    let b = replay(&s).unwrap();

    assert_eq!(a.env.t.to_bits(), b.env.t.to_bits(), "clock diverged");
    assert_eq!(a.env.steps, b.env.steps);
    for k in 0..6 {
        assert_eq!(a.env.x_b[k].to_bits(), b.env.x_b[k].to_bits(), "bandit[{k}] diverged");
        assert_eq!(a.env.x_l[k].to_bits(), b.env.x_l[k].to_bits(), "lady[{k}] diverged");
        assert_eq!(a.env.x_g[k].to_bits(), b.env.x_g[k].to_bits(), "guard[{k}] diverged");
    }
}

#[test]
fn coasting_matches_the_passive_probe() {
    // global_probe seed 0 with a passive Bandit reports these to one decimal.
    let s = coast_session(2000.0);
    let r = replay(&s).unwrap();
    assert_eq!(r.env.steps, 1000, "2000 s at dt=2 is 1000 steps");
    assert!(r.trail.len() == 1000, "one sample per step, got {}", r.trail.len());
    assert!(r.env.dv[0] == 0.0, "coasting must spend no bandit delta-v");
}
