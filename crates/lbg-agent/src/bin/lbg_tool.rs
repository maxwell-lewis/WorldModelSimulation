//! JSON tool interface to the commander layer. One object in, one object out.
//!
//! ```text
//! lbg-tool <subcommand> --json '<object>'
//! ```
//!
//! Every subcommand prints exactly one JSON object on stdout. Failures print
//! `{"ok": false, "error": "..."}` and exit 1. Arguments are parsed by hand to
//! keep this crate's dependency set matching the rest of the workspace.

use lbg_agent::checkpoint::Checkpoint;
use lbg_agent::{
    advance, guardmodel, handoff, load, phasing, replay, report, save, status_block, tactics,
    undo, Directive, Session,
};
use lbg_env::global::GlobalEnvConfig;
use serde_json::{json, Value};

fn main() {
    match run() {
        Ok(v) => println!("{}", serde_json::to_string(&v).unwrap()),
        Err(e) => {
            println!("{}", json!({ "ok": false, "error": e }));
            std::process::exit(1);
        }
    }
}

fn run() -> Result<Value, String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let cmd = args
        .first()
        .ok_or_else(|| "usage: lbg-tool <subcommand> --json '<object>'".to_string())?
        .clone();

    let mut body: Value = json!({});
    let mut i = 1;
    while i < args.len() {
        if args[i] == "--json" {
            let raw = args
                .get(i + 1)
                .ok_or_else(|| "--json needs an argument".to_string())?;
            body = serde_json::from_str(raw).map_err(|e| format!("bad --json: {e}"))?;
            i += 2;
        } else {
            return Err(format!("unknown argument {:?}", args[i]));
        }
    }

    match cmd.as_str() {
        "new" => cmd_new(&body),
        "status" => {
            let s = session(&body)?;
            let r = replay(&s)?;
            Ok(status_block(&s, &r))
        }
        "plan_phasing" => {
            let s = session(&body)?;
            let n = body["n_candidates"].as_u64().unwrap_or(4) as usize;
            let margin = body["arrival_margin_s"].as_f64().unwrap_or(3000.0);
            let plans = phasing::solve_phasing(&s, n, margin)?;
            Ok(json!({ "ok": true, "run_id": s.run_id, "plans": plans }))
        }
        "assess_guard" => {
            let s = session(&body)?;
            let candidate = lbg_agent::parse_timeline(&body["timeline"])?;
            guardmodel::assess_guard(&s, candidate)
        }
        "propose_tactic" => {
            let s = session(&body)?;
            let n = body["n"].as_u64().unwrap_or(3) as usize;
            let ts = tactics::propose_tactics(&s, n)?;
            Ok(json!({ "ok": true, "run_id": s.run_id, "tactics": ts }))
        }
        "advance" => {
            let mut s = session(&body)?;
            let d: Directive = serde_json::from_value(body["directive"].clone())
                .map_err(|e| format!("bad directive: {e}"))?;
            let until: Vec<Checkpoint> = serde_json::from_value(
                body.get("until").cloned().unwrap_or_else(|| json!([])),
            )
            .map_err(|e| format!("bad until: {e}"))?;
            let r = advance(&mut s, d, until)?;
            attach_note(&mut s, &body);
            save(&s)?;
            let mut out = status_block(&s, &r);
            out["tripped"] = json!(s.timeline.last().and_then(|e| e.tripped.clone()));
            Ok(out)
        }
        "handoff" => {
            let mut s = session(&body)?;
            // Two terminal controllers: the analytic glide slope, and the CEM
            // planner over the learned guard model. The analytic one stays the
            // default because it is the one with a measured envelope.
            let r = if body["policy"].as_str() == Some("model") {
                let model = body["model"]
                    .as_str()
                    .unwrap_or("train/checkpoints/endgame_guard.json")
                    .to_string();
                let cfg = if body["params"].is_null() {
                    None
                } else {
                    Some(
                        serde_json::from_value(body["params"].clone())
                            .map_err(|e| format!("bad params: {e}"))?,
                    )
                };
                let seed = body["seed"].as_u64().unwrap_or(s.seed);
                lbg_agent::handoff_model(&mut s, &model, cfg, seed)?
            } else {
                let params = if body["params"].is_null() {
                    None
                } else {
                    Some(
                        serde_json::from_value(body["params"].clone())
                            .map_err(|e| format!("bad params: {e}"))?,
                    )
                };
                handoff(&mut s, params)?
            };
            attach_note(&mut s, &body);
            save(&s)?;
            Ok(report(&s, &r))
        }
        "report" => {
            let s = session(&body)?;
            let r = replay(&s)?;
            Ok(report(&s, &r))
        }
        "undo" => {
            let mut s = session(&body)?;
            let k = body["to_index"]
                .as_u64()
                .ok_or_else(|| "undo needs to_index".to_string())?
                as usize;
            let r = undo(&mut s, k)?;
            save(&s)?;
            Ok(status_block(&s, &r))
        }
        other => Err(format!(
            "unknown subcommand {other:?}; known: new, status, plan_phasing, \
             assess_guard, propose_tactic, advance, handoff, report, undo"
        )),
    }
}

/// Record the caller's `note` against the entry just appended.
///
/// Applied after the fact rather than threaded through `advance`, so the
/// library's signatures stay about flying the episode and the annotation stays
/// a property of the tool interface.
fn attach_note(s: &mut Session, body: &Value) {
    if let (Some(note), Some(entry)) = (body["note"].as_str(), s.timeline.last_mut()) {
        entry.note = Some(note.to_string());
    }
}

fn session(body: &Value) -> Result<Session, String> {
    let id = body["run_id"]
        .as_str()
        .ok_or_else(|| "run_id is required".to_string())?;
    load(id)
}

fn cmd_new(body: &Value) -> Result<Value, String> {
    let seed = body["seed"].as_u64().ok_or_else(|| "seed is required".to_string())?;
    let run_id = body["run_id"]
        .as_str()
        .map(|s| s.to_string())
        .unwrap_or_else(|| format!("seed{seed}"));

    let cfg: GlobalEnvConfig = if body["cfg"].is_null() {
        GlobalEnvConfig::default()
    } else {
        serde_json::from_value(body["cfg"].clone()).map_err(|e| format!("bad cfg: {e}"))?
    };

    let s = Session { run_id, seed, cfg, timeline: vec![], cursor_t: 0.0 };
    save(&s)?;
    let r = replay(&s)?;
    Ok(status_block(&s, &r))
}
