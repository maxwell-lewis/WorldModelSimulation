//! Strategic commander layer for the global LBG game.
//!
//! The session stores no simulator state. It stores a seed and an ordered list
//! of directives, and rebuilds the episode by replaying from t=0 whenever state
//! is needed. A full twelve-orbit episode is 33 322 steps and replays in about
//! 13 ms, so this is cheaper than snapshotting would be — and `GlobalEnv`
//! cannot be snapshotted anyway: `OrbitalGuard` keeps its mode machine and
//! threat-prediction cache behind a private `Mutex`.

pub mod bandit;
pub mod checkpoint;
pub mod directive;
pub mod guardmodel;
pub mod phasing;
pub mod tactics;
pub mod worldmodel;

pub use checkpoint::Checkpoint;
pub use directive::{executor_for, Directive, Executor};

use lbg_env::global::{GlobalEnv, GlobalEnvConfig};
use lbg_orbital::{altitude, perigee_altitude, pos, rv_to_coe, vel, Vec6};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::path::PathBuf;

/// One committed directive in the episode timeline.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Entry {
    pub index: usize,
    pub t_start: f64,
    pub t_end: f64,
    pub directive: Directive,
    /// Checkpoint list.
    pub until: Vec<Checkpoint>,
    /// Which checkpoint ended this entry, if any.
    pub tripped: Option<String>,
    /// Why the commander issued this directive, in its own words.
    ///
    /// Optional and free-text: the simulation never reads it. It exists so a
    /// flown session can explain itself afterwards — the 3D view's log panel
    /// shows it beside the directive — because a timeline of `phase_to` calls
    /// records what happened and none of the reasoning that produced it.
    #[serde(default)]
    pub note: Option<String>,
}

/// A run. This is the whole persisted state of an episode.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Session {
    pub run_id: String,
    pub seed: u64,
    pub cfg: GlobalEnvConfig,
    pub timeline: Vec<Entry>,
    pub cursor_t: f64,
}

/// One downsampling row of the trajectory.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct Sample {
    pub t: f64,
    pub range_bl: f64,
    pub range_gb: f64,
    pub alt_b: f64,
    /// Bandit osculating perigee altitude, m. In-memory only: `downsample`'s
    /// emitted row shape (and `status_block`'s JSON contract) does not include
    /// this field.
    pub perigee_b: f64,
}

/// The rebuilt episode.
pub struct Replay {
    pub env: GlobalEnv,
    pub trail: Vec<Sample>,
}

/// Summary only: `GlobalEnv` is not `Debug` — its guard keeps a mode machine
/// behind a `Mutex` — and a full trail is thousands of rows either way.
impl std::fmt::Debug for Replay {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Replay")
            .field("t", &self.env.t)
            .field("done", &self.env.done)
            .field("outcome", &self.env.outcome.map(|o| o.as_str()))
            .field("range_bl", &self.env.range_bl())
            .field("range_gb", &self.env.range_gb())
            .field("samples", &self.trail.len())
            .finish()
    }
}

pub fn run_dir(run_id: &str) -> PathBuf {
    PathBuf::from("agent/runs").join(run_id)
}

pub fn save(s: &Session) -> Result<(), String> {
    let dir = run_dir(&s.run_id);
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    let text = serde_json::to_string_pretty(s).map_err(|e| e.to_string())?;
    std::fs::write(dir.join("session.json"), text).map_err(|e| e.to_string())
}

pub fn load(run_id: &str) -> Result<Session, String> {
    let path = run_dir(run_id).join("session.json");
    let text = std::fs::read_to_string(&path)
        .map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    serde_json::from_str(&text).map_err(|e| e.to_string())
}

pub(crate) fn sample(env: &GlobalEnv) -> Sample {
    Sample {
        t: env.t,
        range_bl: env.range_bl(),
        range_gb: env.range_gb(),
        alt_b: altitude(&env.x_b),
        perigee_b: perigee_altitude(&env.x_b),
    }
}

/// Rebuild the episode from the seed and the directive timeline.
///
/// Deterministic by construction: `GlobalEnv::reset` is seeded through
/// `ChaCha8Rng`, and every executor is rebuilt fresh here rather than carried
/// across calls.
pub fn replay(s: &Session) -> Result<Replay, String> {
    let mut env = GlobalEnv::new(s.cfg.clone())?;
    env.reset(s.seed);
    let mut trail = Vec::new();

    for entry in &s.timeline {
        let mut exec = executor_for(&entry.directive);
        while !env.done && env.t < entry.t_end {
            let u = exec.accel(&env);
            env.step(&u);
            trail.push(sample(&env));
        }
    }

    Ok(Replay { env, trail })
}

/// Append a directive to the timeline and run it until a checkpoint trips.
///
/// `EpisodeDone` is always evaluated whether or not the caller asked for it, so
/// a malformed `until` cannot hang. The episode clock terminates the env on its
/// own, which is what makes that sufficient.
pub fn advance(
    s: &mut Session,
    d: Directive,
    until: Vec<Checkpoint>,
) -> Result<Replay, String> {
    if matches!(d, Directive::Endgame { .. } | Directive::EndgameModel { .. }) {
        return Err("endgame is only reachable through the handoff command".to_string());
    }
    // Rebuild the episode up to the cursor.
    let mut r = replay(s)?;
    if r.env.done {
        return Err(format!(
            "episode already finished: {}",
            r.env.outcome.map(|o| o.as_str()).unwrap_or("unknown")
        ));
    }

    let t_start = r.env.t;
    let mode_at_start = checkpoint::guard_mode(&r.env);
    if until.contains(&Checkpoint::GuardModeChange) && mode_at_start.is_none() {
        return Err(format!(
            "guard_mode_change checkpoint requested but guard policy {:?} publishes no mode, \
             so it can never trip",
            s.cfg.guard_policy
        ));
    }
    let mut exec = executor_for(&d);
    let mut tripped: Option<String> = None;

    while !r.env.done {
        let u = exec.accel(&r.env);
        r.env.step(&u);
        r.trail.push(sample(&r.env));

        if let Some(c) = until
            .iter()
            .find(|c| c.tripped(&r.env, exec.as_ref(), t_start, mode_at_start.as_deref()))
        {
            tripped = Some(c.name().to_string());
            break;
        }
        if r.env.done {
            tripped = Some(Checkpoint::EpisodeDone.name().to_string());
        }
    }

    s.timeline.push(Entry {
        index: s.timeline.len(),
        t_start,
        t_end: r.env.t,
        directive: d,
        until,
        tripped,
        note: None,
    });
    s.cursor_t = r.env.t;
    Ok(r)
}

/// Hand control to terminal guidance and run to a terminal outcome.
///
/// The default trigger for calling this is `range_bl < 25 km`: inside HCW
/// validity, and inside the Guard's `engage_off` of 80 km, so the Guard is
/// already in Engage on `sentinel` by the time this runs. That is intended —
/// the endgame fights the validated Hill-frame policy in the regime where that
/// policy is correct.
pub fn handoff(
    s: &mut Session,
    params: Option<bandit::LvlhEndgame>,
) -> Result<Replay, String> {
    handoff_with(s, Directive::Endgame { params: params.unwrap_or_default() })
}

/// Hand control to the model-based planner instead of the analytic law.
///
/// Same contract as `handoff`: terminal, appended once, runs to an outcome.
/// What differs is what is flying — a CEM search over learned opponent
/// behaviour rather than a control law that already knows it.
pub fn handoff_model(
    s: &mut Session,
    model: &str,
    cfg: Option<worldmodel::ModelEndgameConfig>,
    seed: u64,
) -> Result<Replay, String> {
    // Fail here, not mid-episode: a missing model should not look like a
    // Bandit that decided to coast.
    worldmodel::GuardNet::load(model)?;
    handoff_with(
        s,
        Directive::EndgameModel {
            model: model.to_string(),
            cfg: cfg.unwrap_or_default(),
            seed,
        },
    )
}

fn handoff_with(s: &mut Session, d: Directive) -> Result<Replay, String> {
    // Bypass `advance`'s endgame guard deliberately: this is the sanctioned
    // path.
    let mut r = replay(s)?;
    if r.env.done {
        return Err("episode already finished".to_string());
    }
    let t_start = r.env.t;
    let mut exec = executor_for(&d);
    while !r.env.done {
        let u = exec.accel(&r.env);
        r.env.step(&u);
        r.trail.push(sample(&r.env));
    }
    s.timeline.push(Entry {
        index: s.timeline.len(),
        t_start,
        t_end: r.env.t,
        directive: d,
        until: vec![Checkpoint::EpisodeDone],
        tripped: Some("episode_done".to_string()),
        note: None,
    });
    s.cursor_t = r.env.t;
    Ok(r)
}

/// Downsample a trail to at most `n` rows, always keeping the last one.
pub fn downsample(trail: &[Sample], n: usize) -> Vec<[f64; 4]> {
    if trail.is_empty() {
        return vec![];
    }
    let stride = (trail.len() / n.max(1)).max(1);
    let mut out: Vec<[f64; 4]> = trail
        .iter()
        .step_by(stride)
        .map(|s| [s.t, s.range_bl, s.range_gb, s.alt_b])
        .collect();
    let last = trail[trail.len() - 1];
    let last_row = [last.t, last.range_bl, last.range_gb, last.alt_b];
    if out.last() != Some(&last_row) {
        out.push(last_row);
    }
    out
}

fn coe_json(x: &Vec6) -> Value {
    let c = rv_to_coe(x);
    json!({
        "a_m": c.a,
        "e": c.e,
        "i_deg": c.i.to_degrees(),
        "raan_deg": c.raan.to_degrees(),
        "argp_deg": c.argp.to_degrees(),
        "nu_deg": c.nu.to_degrees(),
        "period_s": c.period(),
        "alt_km": altitude(x) / 1000.0,
        "perigee_alt_km": perigee_altitude(x) / 1000.0,
    })
}

/// The single block every subcommand returns. One shape for the agent to learn.
pub fn status_block(s: &Session, r: &Replay) -> Value {
    let env = &r.env;
    let lim = env.limits();

    let d_bl = pos(&env.x_b) - pos(&env.x_l);
    let v_bl = vel(&env.x_b) - vel(&env.x_l);
    let range_bl = d_bl.norm();
    // Negative means closing.
    let closing = if range_bl > 0.0 { v_bl.dot(&d_bl) / range_bl } else { 0.0 };

    json!({
        "ok": true,
        "run_id": s.run_id,
        "seed": s.seed,
        "t": env.t,
        "t_max": env.t_max,
        "t_remaining": (env.t_max - env.t).max(0.0),
        "steps": env.steps,
        "timeline_len": s.timeline.len(),
        "geometry": {
            "range_bl_m": range_bl,
            "range_gb_m": env.range_gb(),
            "range_gl_m": (pos(&env.x_g) - pos(&env.x_l)).norm(),
            "closing_speed_bl_ms": closing,
        },
        "elements": {
            "bandit": coe_json(&env.x_b),
            "lady": coe_json(&env.x_l),
            "guard": coe_json(&env.x_g),
        },
        "altitude": {
            "bandit_km": altitude(&env.x_b) / 1000.0,
            "bandit_perigee_km": perigee_altitude(&env.x_b) / 1000.0,
            "floor_km": lim.min_alt / 1000.0,
            "ceiling_km": lim.max_alt / 1000.0,
            "margin_km": lim.margin / 1000.0,
            "usable_floor_km": (lim.min_alt + lim.margin) / 1000.0,
            "usable_ceiling_km": (lim.max_alt - lim.margin) / 1000.0,
            "in_soft_band": lim.perigee_depth(&env.x_b) > 0.0
                || lim.low_depth(&env.x_b) > 0.0
                || lim.high_depth(&env.x_b) > 0.0,
        },
        "guard": env.guard().describe(),
        "dv": { "bandit_ms": env.dv[0], "guard_ms": env.dv[2] },
        "dock_progress": env.dock_progress(),
        "done": env.done,
        "outcome": env.outcome.map(|o| o.as_str()),
        "trail": downsample(&r.trail, 100),
    })
}

/// Truncate the timeline to `to_index` entries and replay.
///
/// Rewinding is free because state is replayed rather than stored, and an agent
/// that cannot rewind will instead push a failing plan all the way to the clock
/// limit.
pub fn undo(s: &mut Session, to_index: usize) -> Result<Replay, String> {
    if to_index > s.timeline.len() {
        return Err(format!(
            "cannot undo to {to_index}: timeline has {} entries",
            s.timeline.len()
        ));
    }
    s.timeline.truncate(to_index);
    let r = replay(s)?;
    s.cursor_t = r.env.t;
    Ok(r)
}

/// Full episode narrative for the agent's final answer.
pub fn report(s: &Session, r: &Replay) -> Value {
    let entries: Vec<Value> = s
        .timeline
        .iter()
        .map(|e| {
            json!({
                "index": e.index,
                "t_start": e.t_start,
                "t_end": e.t_end,
                "duration_s": e.t_end - e.t_start,
                "directive": e.directive,
                "tripped": e.tripped,
                "note": e.note,
            })
        })
        .collect();

    let mut out = status_block(s, r);
    out["timeline"] = Value::Array(entries);
    out["closest_approach_m"] = json!(r
        .trail
        .iter()
        .map(|x| x.range_bl)
        .fold(f64::INFINITY, f64::min));
    out
}

/// Parse a candidate timeline from JSON, in either shape it is handed in.
///
/// Two shapes exist in the wild and both must work, because the natural thing
/// to do is pipe one tool's output into the next: `plan_phasing` and
/// `propose_tactic_global` serialize their directives as `Vec<(Directive,
/// Vec<Checkpoint>)>`, which is a JSON array *pair* — `[directive, until]` —
/// while the skill docs and `advance` use the named-field object form
/// `{"directive": ..., "until": [...]}`. Accepting only the object form made
/// `plan_phasing`'s own output illegal input to `assess_guard`, which a smoke
/// test of the agent found the hard way.
pub fn parse_timeline(v: &Value) -> Result<Option<Vec<(Directive, Vec<Checkpoint>)>>, String> {
    if v.is_null() {
        return Ok(None);
    }
    let arr = v
        .as_array()
        .ok_or_else(|| "timeline must be an array".to_string())?;
    let mut out = Vec::new();
    for item in arr {
        let (d_raw, u_raw) = match item {
            Value::Array(pair) if pair.len() == 2 => (pair[0].clone(), pair[1].clone()),
            Value::Object(_) => (
                item["directive"].clone(),
                item.get("until").cloned().unwrap_or_else(|| json!([])),
            ),
            other => {
                return Err(format!(
                    "timeline entries must be {{directive, until}} objects or                      [directive, until] pairs, got {other}"
                ))
            }
        };
        let d: Directive = serde_json::from_value(d_raw)
            .map_err(|e| format!("bad directive in timeline: {e}"))?;
        let u: Vec<Checkpoint> = serde_json::from_value(u_raw)
            .map_err(|e| format!("bad until in timeline: {e}"))?;
        out.push((d, u));
    }
    Ok(Some(out))
}
