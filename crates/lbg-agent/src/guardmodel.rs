//! What the Guard is doing, and what it will do about a candidate plan.
//!
//! The exploitable fact, and the reason this module exists: the Guard acts on a
//! *prediction*, not on a measurement. Until 2026-08-30 that prediction drifted
//! both craft ballistically; it now propagates the Bandit under the
//! minimum-time campaign `rendezvous_eta` prescribes. So the gap the agent
//! plans into is no longer "the Guard cannot see thrust" but "the Guard assumes
//! one specific profile, at its own `u_clip`, ignoring plane error, refreshed
//! only every `predict_interval` seconds and acted on through a slow PD law."
//!
//! This module publishes that prediction, the arrival-time estimate driving the
//! `Anticipate` mode, and — for a candidate plan — the absolute time at which
//! each of the Guard's boundaries first trips if that plan is flown.

use crate::checkpoint::{guard_mode, Checkpoint};
use crate::{executor_for, replay, sample, Directive, Session};
use lbg_env::global::GlobalEnv;
use serde_json::{json, Value};

/// Every mode `OrbitalGuard` can publish. Anything outside this list means the
/// Guard gained a mode the model has not been taught.
pub const GUARD_MODES: [&str; 4] = ["station", "anticipate", "screen", "engage"];

/// How often the candidate walk re-reads the Guard's estimate, s. Matches
/// `predict_interval`: the cached answer does not move in between.
const PROBE_INTERVAL: f64 = 60.0;

/// The boundaries a candidate plan can cross, in the order they matter.
/// `anticipate_on` is not a range at all — it fires on the arrival estimate —
/// which is exactly why it needs reporting next to the two that are.
#[derive(Clone, Copy, PartialEq)]
enum Boundary {
    Anticipate,
    Screen,
    Engage,
}

impl Boundary {
    fn name(self) -> &'static str {
        match self {
            Boundary::Anticipate => "anticipate_on",
            Boundary::Screen => "screen_on",
            Boundary::Engage => "engage_on",
        }
    }
}

/// Report the Guard's state, its thresholds, and — for a candidate plan — when
/// each boundary trips if that plan is flown.
pub fn assess_guard(
    s: &Session,
    candidate: Option<Vec<(Directive, Vec<Checkpoint>)>>,
) -> Result<Value, String> {
    let mut r = replay(s)?;
    // A replayed episode with an empty timeline has never stepped, so the Guard
    // has never been asked anything and its mode machine, threat prediction and
    // arrival estimate are all still cold. Ask it once, at the current state,
    // before reading them off. `r.env` is a scratch rebuild — the session is
    // untouched either way.
    prime_guard(&r.env);
    let d = r.env.guard().describe();
    let range_bl = r.env.range_bl();

    let th = &d["thresholds"];
    let f = |k: &str| th[k].as_f64().unwrap_or(f64::NAN);
    let (engage_on, screen_on) = (f("engage_on"), f("screen_on"));
    let anticipate_on_s = f("anticipate_on_s");
    let eta_s = d["eta_s"].as_f64();

    let mut out = json!({
        "ok": true,
        "mode": guard_mode(&r.env),
        "known_modes": GUARD_MODES,
        "range_bl_m": range_bl,
        "thresholds": th.clone(),
        "range_to_screen_on_m": range_bl - screen_on,
        "range_to_engage_on_m": range_bl - engage_on,
        "predicted_miss_m": d["predicted_miss_m"].clone(),
        "predicted_t_go_s": d["predicted_t_go_s"].clone(),
        // Which kind of bearing the two fields above are: a campaign bearing
        // when true, a drift bearing when false.
        "powered_predict": d["powered_predict"].clone(),
        "eta_s": d["eta_s"].clone(),
        "eta_drift_alt_km": d["eta_drift_alt_km"].clone(),
        "eta_legs_s": d["eta_legs_s"].clone(),
        // Slack before the Guard starts repositioning. Negative means it
        // already has, whatever the range says.
        "time_to_anticipate_on_s": eta_s.map(|e| e - anticipate_on_s),
        "station_offset": d["station_offset"].clone(),
        "screen_lead": d["screen_lead"].clone(),
        "anticipate_lead": d["anticipate_lead"].clone(),
        "inner_policy": d["inner"]["policy"].clone(),
        "note": "the guard acts on an assumed minimum-time campaign, not on a measurement",
    });

    if let Some(plan) = candidate {
        let (crossings, boundaries) =
            walk_candidate(&mut r.env, &mut r.trail, plan, engage_on, screen_on)?;
        out["candidate_mode_crossings"] = Value::Array(crossings);
        out["candidate_boundaries"] = Value::Array(boundaries);
    }

    Ok(out)
}

/// Ask the Guard for a command at the current state purely so that its cached
/// mode, prediction and estimate are populated. The command itself is dropped:
/// the environment is not stepped.
fn prime_guard(env: &GlobalEnv) {
    let _ = env.guard().accel(&env.x_b, &env.x_l, &env.x_g, env.t);
}

/// Fly the candidate on the replayed episode — which is a scratch copy, since
/// `replay` rebuilt it — recording mode changes and the first crossing of each
/// Guard boundary. The session is never touched: this is advice, not a commit.
fn walk_candidate(
    env: &mut GlobalEnv,
    trail: &mut Vec<crate::Sample>,
    plan: Vec<(Directive, Vec<Checkpoint>)>,
    engage_on: f64,
    screen_on: f64,
) -> Result<(Vec<Value>, Vec<Value>), String> {
    let mut crossings = Vec::new();
    let mut boundaries = Vec::new();
    let mut last_mode = guard_mode(env);
    let mut pending = vec![Boundary::Anticipate, Boundary::Screen, Boundary::Engage];
    let mut next_probe = env.t;

    for (dir, until) in plan {
        if env.done {
            break;
        }
        let t_start = env.t;
        let mode_at_start = guard_mode(env);
        let mut exec = executor_for(&dir);

        while !env.done {
            let u = exec.accel(env);
            env.step(&u);
            trail.push(sample(env));

            let range = env.range_bl();
            let mode = guard_mode(env);
            if mode != last_mode {
                crossings.push(json!({
                    "t": env.t,
                    "from": last_mode,
                    "to": mode,
                    "range_bl_m": range,
                }));
                last_mode = mode.clone();
            }

            // The two range boundaries are exact every step; the estimate is
            // only re-read on the Guard's own refresh clock, so a reported
            // `anticipate_on` time is accurate to `PROBE_INTERVAL`.
            let eta = if env.t >= next_probe {
                next_probe = env.t + PROBE_INTERVAL;
                env.guard().describe()["eta_s"].as_f64()
            } else {
                None
            };
            let anticipate_on_s = if eta.is_some() {
                env.guard().describe()["thresholds"]["anticipate_on_s"].as_f64()
            } else {
                None
            };
            pending.retain(|b| {
                let tripped = match b {
                    Boundary::Anticipate => match (eta, anticipate_on_s) {
                        (Some(e), Some(on)) => e <= on,
                        _ => false,
                    },
                    Boundary::Screen => range < screen_on,
                    Boundary::Engage => range < engage_on,
                };
                if tripped {
                    boundaries.push(json!({
                        "boundary": b.name(),
                        "t": env.t,
                        "range_bl_m": range,
                        "mode": guard_mode(env),
                    }));
                }
                !tripped
            });

            if until
                .iter()
                .any(|c| c.tripped(env, exec.as_ref(), t_start, mode_at_start.as_deref()))
            {
                break;
            }
        }
    }

    Ok((crossings, boundaries))
}
