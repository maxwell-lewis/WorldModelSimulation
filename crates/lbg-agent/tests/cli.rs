use lbg_agent::checkpoint::Checkpoint;
use lbg_agent::{advance, replay, undo, Directive, Session};
use lbg_env::global::GlobalEnvConfig;

fn fresh() -> Session {
    Session {
        run_id: "test".to_string(),
        seed: 0,
        cfg: GlobalEnvConfig::default(),
        timeline: vec![],
        cursor_t: 0.0,
    }
}

#[test]
fn undo_truncates_and_replays() {
    let mut s = fresh();
    advance(&mut s, Directive::Coast, vec![Checkpoint::TElapsed { s: 100.0 }]).unwrap();
    let after_first = replay(&s).unwrap().env.x_b;
    advance(&mut s, Directive::Coast, vec![Checkpoint::TElapsed { s: 100.0 }]).unwrap();
    assert_eq!(s.timeline.len(), 2);

    let r = undo(&mut s, 1).unwrap();
    assert_eq!(s.timeline.len(), 1, "undo(1) keeps the first entry");
    for k in 0..6 {
        assert_eq!(
            r.env.x_b[k].to_bits(),
            after_first[k].to_bits(),
            "undo must land exactly where the first advance did"
        );
    }
}

#[test]
fn undo_rejects_an_index_past_the_end() {
    let mut s = fresh();
    assert!(undo(&mut s, 5).is_err());
}

#[test]
fn golden_status_shape_is_stable() {
    // Guards the tool-output contract the skills and the agent are written
    // against. Regenerate deliberately if the shape is meant to change.
    let text = include_str!("fixtures/seed0_status.json");
    let golden: serde_json::Value = serde_json::from_str(text).unwrap();

    let mut s = fresh();
    s.run_id = "golden-inproc".to_string();
    advance(
        &mut s,
        Directive::PhaseTo { alt_km: 900.0 },
        vec![Checkpoint::BurnComplete],
    )
    .unwrap();
    advance(&mut s, Directive::Drift, vec![Checkpoint::TElapsed { s: 10_000.0 }]).unwrap();
    let r = replay(&s).unwrap();
    let got = lbg_agent::status_block(&s, &r);

    assert_eq!(got["t"], golden["t"], "clock drifted from the fixture");
    assert_eq!(
        got["elements"]["bandit"]["a_m"], golden["elements"]["bandit"]["a_m"],
        "bandit orbit drifted from the fixture"
    );
    assert_eq!(
        got["guard"]["mode"], golden["guard"]["mode"],
        "guard mode drifted from the fixture"
    );
}

/// Both timeline shapes must parse. `plan_phasing` emits the pair form, the
/// skills document the object form, and an agent will naturally pipe the first
/// into a tool expecting the second.
#[test]
fn a_candidate_timeline_parses_in_either_shape() {
    use serde_json::json;
    let object_form = json!([
        {"directive": {"kind": "phase_to", "alt_km": 750.0},
         "until": [{"kind": "burn_complete"}]}
    ]);
    let pair_form = json!([
        [{"kind": "phase_to", "alt_km": 750.0}, [{"kind": "burn_complete"}]]
    ]);
    let a = lbg_agent::parse_timeline(&object_form).unwrap().unwrap();
    let b = lbg_agent::parse_timeline(&pair_form).unwrap().unwrap();
    assert_eq!(a, b);
    assert_eq!(a.len(), 1);
    assert_eq!(a[0].0, Directive::PhaseTo { alt_km: 750.0 });

    assert!(lbg_agent::parse_timeline(&serde_json::Value::Null).unwrap().is_none());
    assert!(lbg_agent::parse_timeline(&json!([42])).is_err());
}
