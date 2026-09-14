//! The commander's log, top right.
//!
//! A campaign is a day long and most of it is coasting, so watching the 3D view
//! alone tells you almost nothing about *why* the Bandit is where it is. This
//! panel replays the decisions alongside the flight: which skill was called,
//! which directive it produced, what checkpoint the commander armed, what
//! actually tripped it, and — when the commander recorded one — the reasoning
//! it gave at the time.
//!
//! Two sources, deliberately distinguished:
//!
//! - **Scripted** lines come from the saved session. They are what the
//!   commander did, and they are revealed as the clock passes each entry's
//!   start and end times.
//! - **Live** lines are observations of this playback — Guard mode changes, the
//!   endgame prompt, the outcome. They are not agent decisions and are marked
//!   with a leading `.` rather than a skill name, so the panel never implies
//!   the commander said something it did not.
//!
//! Text is ASCII only: the default font ships no arrow or bullet glyphs, and a
//! missing glyph renders as a tofu box, which looks like a bug rather than a
//! decoration.

use bevy::prelude::*;
use bevy::text::FontSize;
use lbg_agent::{Checkpoint, Directive, Entry};

use crate::sim::Sim;
use crate::units::fmt_clock;
use crate::view::{close_enough_to_offer, ViewMode};

/// How many lines the panel shows. Enough for a couple of directives with their
/// notes, not so many that it covers the planet.
const VISIBLE_LINES: usize = 18;

/// Lines of a commander note the panel will show before truncating.
const NOTE_LINES: usize = 3;

#[derive(Component)]
struct AgentLogText;

/// One line waiting for the clock to reach it, or already shown.
struct LogLine {
    t: f64,
    text: String,
    /// A wrapped continuation of the line above. Continuations are indented
    /// under their parent instead of repeating its timestamp — a three-line
    /// note stamped three times reads as three events.
    continuation: bool,
}

#[derive(Resource, Default)]
pub struct AgentLog {
    /// Scripted lines from the session, in time order.
    pending: Vec<LogLine>,
    /// Index of the next scripted line not yet revealed.
    next: usize,
    /// Everything revealed so far, scripted and live interleaved.
    shown: Vec<String>,
    /// Guard mode as of the last frame, for change detection.
    last_mode: Option<String>,
    /// Whether the close-view prompt has already been logged.
    prompted: bool,
    /// Whether the outcome has already been logged.
    ended: bool,
}

/// Width of the timestamp column, in spaces, for indenting continuations.
const STAMP_INDENT: &str = "          ";

impl AgentLog {
    fn push(&mut self, t: f64, text: String) {
        self.shown.push(format!("{}  {text}", fmt_clock(t)));
    }

    fn push_continuation(&mut self, text: String) {
        self.shown.push(format!("{STAMP_INDENT}{text}"));
    }
}

pub struct AgentLogPlugin;

impl Plugin for AgentLogPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<AgentLog>()
            .add_systems(Startup, (setup_panel, build_script))
            .add_systems(
                Update,
                (advance_log, render_log).chain().in_set(crate::VizSet::Overlay),
            );
    }
}

fn setup_panel(mut commands: Commands) {
    commands.spawn((
        AgentLogText,
        Text::new(""),
        // Wrapping is done here, not by the layout engine. The panel is a
        // fixed-width column of aligned columns — timestamp, skill, directive —
        // and letting Bevy re-wrap on top of that breaks the alignment at
        // unpredictable places, which is what made an earlier version look like
        // shredded text.
        TextLayout::linebreak(bevy::text::LineBreak::NoWrap),
        TextFont { font_size: FontSize::Px(11.0), ..default() },
        TextColor(Color::srgb(0.72, 0.80, 0.92)),
        Node {
            position_type: PositionType::Absolute,
            top: px(12),
            right: px(12),
            max_width: px(430),
            overflow: Overflow::clip(),
            ..default()
        },
    ));
}

/// Render a directive the way the skill docs write it, so a line in the panel
/// can be matched against `sim_advance`'s table without translation.
fn directive_text(d: &Directive) -> String {
    match d {
        Directive::Coast => "coast".to_string(),
        Directive::Drift => "drift".to_string(),
        Directive::PhaseTo { alt_km } => format!("phase_to {alt_km:.0} km"),
        Directive::PlaneCorrect { max_dv } => match max_dv {
            Some(dv) => format!("plane_correct max_dv {dv:.0}"),
            None => "plane_correct".to_string(),
        },
        Directive::Decoy { dir_lvlh, duration_s } => format!(
            "decoy [{:.0},{:.0},{:.0}] for {duration_s:.0} s",
            dir_lvlh[0], dir_lvlh[1], dir_lvlh[2]
        ),
        Directive::Endgame { .. } => "endgame".to_string(),
        Directive::EndgameModel { model, .. } => {
            // The file name is the interesting part: which model was flown.
            let name = std::path::Path::new(model)
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("model");
            format!("endgame (CEM over {name})")
        }
    }
}

fn checkpoint_text(c: &Checkpoint) -> String {
    match c {
        Checkpoint::RangeBlBelow { m } => format!("range_bl<{m:.0}"),
        Checkpoint::RangeGbBelow { m } => format!("range_gb<{m:.0}"),
        Checkpoint::PhaseGapBelowDeg { deg } => format!("phase_gap<{deg:.1}deg"),
        Checkpoint::BurnComplete => "burn_complete".to_string(),
        Checkpoint::GuardModeChange => "guard_mode_change".to_string(),
        Checkpoint::TElapsed { s } => format!("t_elapsed {s:.0}s"),
        Checkpoint::TAbsolute { s } => format!("t_absolute {s:.0}s"),
        Checkpoint::PerigeeBelowKm { km } => format!("perigee<{km:.0}km"),
        Checkpoint::EpisodeDone => "episode_done".to_string(),
    }
}

/// Which skill issued an entry. `handoff` has its own command; everything else
/// reaches the environment through `sim_advance`.
fn skill_for(e: &Entry) -> &'static str {
    match e.directive {
        Directive::Endgame { .. } | Directive::EndgameModel { .. } => "handoff",
        _ => "sim_advance",
    }
}

fn build_script(sim: Res<Sim>, mut log: ResMut<AgentLog>) {
    let Some(plan) = sim.plan.as_ref() else {
        log.push(0.0, ".  no run loaded - bandit unpiloted".to_string());
        return;
    };
    let s = &plan.session;
    log.push(
        0.0,
        format!(
            "orbital_status  run {}  seed {}  clock {}",
            s.run_id,
            s.seed,
            fmt_clock(s.cfg.t_max.unwrap_or(0.0))
        ),
    );

    for e in &s.timeline {
        // Two checkpoints is all that fits on a line; the rest are summarised
        // rather than wrapped into an unreadable block.
        let until = if e.until.is_empty() {
            "episode_done".to_string()
        } else {
            let names: Vec<String> = e.until.iter().map(checkpoint_text).collect();
            match names.len() {
                1 => names[0].clone(),
                n => format!("{} +{}", names[0], n - 1),
            }
        };
        log.pending.push(LogLine {
            t: e.t_start,
            text: format!(
                "{} #{}  {}  until {until}",
                skill_for(e),
                e.index,
                directive_text(&e.directive)
            ),
            continuation: false,
        });
        if let Some(note) = &e.note {
            // The commander's own words, indented under the directive they
            // explain. Wrapped by hand: the panel is a fixed-width column and
            // Bevy's text wrapping would break mid-token.
            //
            // Capped at three lines. A commander that writes a paragraph is
            // still useful in `run_report`, but here it would push every other
            // event off the panel.
            let lines = wrap(note, 52);
            let shown = lines.len().min(NOTE_LINES);
            for (i, chunk) in lines.iter().take(shown).enumerate() {
                let last = i + 1 == shown && lines.len() > shown;
                log.pending.push(LogLine {
                    t: e.t_start,
                    text: format!("  \"{chunk}{}", if last { " ..." } else { "" }),
                    continuation: true,
                });
            }
        }
        if let Some(tripped) = &e.tripped {
            log.pending.push(LogLine {
                t: e.t_end,
                text: format!("  -> {tripped} after {}", fmt_clock(e.t_end - e.t_start)),
                continuation: false,
            });
        }
    }
    // Stable, so a note keeps its place directly under the directive it
    // explains rather than being reordered against an equal timestamp.
    log.pending.sort_by(|a, b| a.t.partial_cmp(&b.t).unwrap_or(std::cmp::Ordering::Equal));
}

/// Greedy word wrap to `width` columns.
fn wrap(text: &str, width: usize) -> Vec<String> {
    let mut out = Vec::new();
    let mut line = String::new();
    for word in text.split_whitespace() {
        if !line.is_empty() && line.len() + 1 + word.len() > width {
            out.push(std::mem::take(&mut line));
        }
        if !line.is_empty() {
            line.push(' ');
        }
        line.push_str(word);
    }
    if !line.is_empty() {
        out.push(line);
    }
    out
}

fn advance_log(sim: Res<Sim>, mode: Res<ViewMode>, mut log: ResMut<AgentLog>) {
    let t = sim.env.t;

    // A restart winds the clock back; rewind the script with it rather than
    // leaving the panel describing an episode that is no longer running.
    if log.next > 0 && t < 1.0 {
        log.next = 0;
        log.shown.clear();
        log.last_mode = None;
        log.prompted = false;
        log.ended = false;
    }

    while log.next < log.pending.len() && log.pending[log.next].t <= t {
        let LogLine { t: lt, text, continuation } = &log.pending[log.next];
        let (lt, text, continuation) = (*lt, text.clone(), *continuation);
        log.next += 1;
        if continuation {
            log.push_continuation(text);
        } else {
            log.push(lt, text);
        }
    }

    // Live observations. Marked with `·`: this is the playback talking, not the
    // commander.
    let mode_now = sim.env.guard().describe()["mode"].as_str().map(|s| s.to_string());
    if mode_now != log.last_mode {
        if let (Some(from), Some(to)) = (log.last_mode.clone(), mode_now.clone()) {
            log.push(t, format!(".  guard {from} -> {to}"));
        }
        log.last_mode = mode_now;
    }

    if !log.prompted && *mode == ViewMode::Wide && close_enough_to_offer(&sim) {
        log.prompted = true;
        log.push(t, ".  endgame range - press Z for the close view".to_string());
    }

    if !log.ended {
        if let Some(o) = sim.env.outcome {
            log.ended = true;
            log.push(t, format!(".  {}", crate::sim::outcome_text(o)));
        }
    }
}

fn render_log(log: Res<AgentLog>, mut q: Query<&mut Text, With<AgentLogText>>) {
    let Ok(mut text) = q.single_mut() else {
        return;
    };
    let start = log.shown.len().saturating_sub(VISIBLE_LINES);
    text.0 = log.shown[start..].join("\n");
}
