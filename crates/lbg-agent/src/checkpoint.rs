//! Trip conditions. The agent submits a list; the sim runs until the first one
//! fires, then hands control back.

use crate::phasing::phase_gap;
use crate::Executor;
use lbg_env::global::GlobalEnv;
use lbg_orbital::perigee_altitude;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Checkpoint {
    /// Bandit-to-Lady range drops below `m` metres.
    RangeBlBelow { m: f64 },
    /// Guard-to-Bandit range drops below `m` metres.
    RangeGbBelow { m: f64 },
    /// Absolute phase gap drops below `deg` degrees.
    PhaseGapBelowDeg { deg: f64 },
    /// The active directive reports it has finished.
    BurnComplete,
    /// The Guard's published mode changed.
    GuardModeChange,
    /// `s` seconds have elapsed since this advance began.
    TElapsed { s: f64 },
    /// Absolute episode time `s` reached.
    TAbsolute { s: f64 },
    /// Bandit perigee altitude drops below `km`.
    PerigeeBelowKm { km: f64 },
    /// The episode terminated.
    EpisodeDone,
}

impl Checkpoint {
    /// Name reported back in `tripped`.
    pub fn name(&self) -> &'static str {
        match self {
            Checkpoint::RangeBlBelow { .. } => "range_bl_below",
            Checkpoint::RangeGbBelow { .. } => "range_gb_below",
            Checkpoint::PhaseGapBelowDeg { .. } => "phase_gap_below_deg",
            Checkpoint::BurnComplete => "burn_complete",
            Checkpoint::GuardModeChange => "guard_mode_change",
            Checkpoint::TElapsed { .. } => "t_elapsed",
            Checkpoint::TAbsolute { .. } => "t_absolute",
            Checkpoint::PerigeeBelowKm { .. } => "perigee_below_km",
            Checkpoint::EpisodeDone => "episode_done",
        }
    }

    /// Evaluate against the state after a step.
    pub fn tripped(
        &self,
        env: &GlobalEnv,
        exec: &dyn Executor,
        t_start: f64,
        mode_at_start: Option<&str>,
    ) -> bool {
        match self {
            Checkpoint::RangeBlBelow { m } => env.range_bl() < *m,
            Checkpoint::RangeGbBelow { m } => env.range_gb() < *m,
            Checkpoint::PhaseGapBelowDeg { deg } => {
                phase_gap(&env.x_b, &env.x_l).to_degrees().abs() < *deg
            }
            Checkpoint::BurnComplete => exec.burn_complete(),
            // A guard that publishes no mode must never report a change: with
            // `mode_at_start` and the current mode both `None`, this compares
            // equal and stays false rather than tripping on noise.
            Checkpoint::GuardModeChange => guard_mode(env).as_deref() != mode_at_start,
            Checkpoint::TElapsed { s } => env.t - t_start >= *s,
            Checkpoint::TAbsolute { s } => env.t >= *s,
            Checkpoint::PerigeeBelowKm { km } => perigee_altitude(&env.x_b) / 1000.0 < *km,
            Checkpoint::EpisodeDone => env.done,
        }
    }
}

/// The Guard's published mode, if it publishes one. `OrbitalGuard::describe`
/// exposes `"mode"`; `LvlhAdapter::describe` (the `"lvlh:*"` policies) does
/// not, since a raw Hill-frame policy has no mode machine. `None` means "this
/// guard has no mode concept," not "unknown" — callers must not paper over
/// the distinction, which is what made `GuardModeChange` silently dead under
/// `lvlh:*` guards before this fix.
pub fn guard_mode(env: &GlobalEnv) -> Option<String> {
    env.guard()
        .describe()
        .get("mode")
        .and_then(|v| v.as_str())
        .map(|s| s.to_string())
}
