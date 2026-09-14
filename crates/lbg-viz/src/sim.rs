//! Owns the simulation and drives it forward.
//!
//! The environment is the single source of truth. Every frame this plugin runs
//! however many sim steps the current time scale calls for, then writes the
//! resulting positions onto the craft entities. Nothing else in the app is
//! allowed to mutate craft state.

use bevy::prelude::*;
use lbg_agent::{executor_for, Directive, Executor, Session};
use lbg_env::global::{GlobalEnv, GlobalEnvConfig, GlobalOutcome};
use lbg_orbital::Vec3 as SimVec3;

use crate::units::state_to_render_rel;

/// Which craft an entity represents.
#[derive(Component, Debug, Clone, Copy, PartialEq, Eq)]
pub enum Craft {
    Bandit,
    Lady,
    Guard,
}

impl Craft {
    pub const ALL: [Craft; 3] = [Craft::Bandit, Craft::Lady, Craft::Guard];

    pub fn label(&self) -> &'static str {
        match self {
            Craft::Bandit => "Bandit",
            Craft::Lady => "Lady",
            Craft::Guard => "Guard",
        }
    }

    /// Marker and trail colour.
    pub fn color(&self) -> Color {
        match self {
            Craft::Bandit => Color::srgb(1.0, 0.35, 0.30),
            Craft::Lady => Color::srgb(0.95, 0.95, 1.00),
            Craft::Guard => Color::srgb(0.35, 0.70, 1.00),
        }
    }

    /// Index into the environment's per-craft delta-v array.
    pub fn dv_index(&self) -> usize {
        match self {
            Craft::Bandit => 0,
            Craft::Lady => 1,
            Craft::Guard => 2,
        }
    }
}

/// A saved commander session, flown alongside the simulation.
///
/// The session stores directives, not states, so the viewer flies them exactly
/// the way `lbg_agent::replay` does — same executors, rebuilt from scratch,
/// same order. What is on screen is therefore the campaign the commander
/// actually committed to, not a recording of positions.
pub struct FlownPlan {
    /// The session as saved, kept whole so the log panel can read the parts the
    /// flight itself does not need: checkpoint lists, what tripped each entry,
    /// and any note the commander attached.
    pub session: Session,
    /// `(t_end, directive)` in timeline order.
    entries: Vec<(f64, Directive)>,
    /// Index of the entry currently being flown.
    idx: usize,
    /// Executor for that entry. Rebuilt whenever `idx` moves, and on restart.
    exec: Box<dyn Executor>,
}

impl FlownPlan {
    fn from_session(s: &Session) -> Option<Self> {
        let entries: Vec<(f64, Directive)> = s
            .timeline
            .iter()
            .map(|e| (e.t_end, e.directive.clone()))
            .collect();
        let first = entries.first()?.1.clone();
        Some(Self { session: s.clone(), entries, idx: 0, exec: executor_for(&first) })
    }

    fn rewind(&mut self) {
        self.idx = 0;
        if let Some((_, d)) = self.entries.first() {
            self.exec = executor_for(d);
        }
    }

    /// Directive name for the HUD, or `None` once the plan is exhausted.
    pub fn label(&self) -> Option<&'static str> {
        self.entries.get(self.idx).map(|(_, d)| match d {
            Directive::Coast => "coast",
            Directive::Drift => "drift",
            Directive::PhaseTo { .. } => "phase_to",
            Directive::PlaneCorrect { .. } => "plane_correct",
            Directive::Decoy { .. } => "decoy",
            Directive::Endgame { .. } => "endgame",
            Directive::EndgameModel { .. } => "endgame (model)",
        })
    }

    /// Target altitude of the active `phase_to`, for the HUD.
    pub fn target_alt_km(&self) -> Option<f64> {
        match self.entries.get(self.idx).map(|(_, d)| d) {
            Some(Directive::PhaseTo { alt_km }) => Some(*alt_km),
            _ => None,
        }
    }

    pub fn step_index(&self) -> (usize, usize) {
        (self.idx.min(self.entries.len()), self.entries.len())
    }

    /// Bandit acceleration for this tick. Advances to the next timeline entry
    /// when the current one's end time is reached; zero once they run out.
    fn accel(&mut self, env: &GlobalEnv) -> SimVec3 {
        while self.idx < self.entries.len() && env.t >= self.entries[self.idx].0 {
            self.idx += 1;
            if let Some((_, d)) = self.entries.get(self.idx) {
                self.exec = executor_for(d);
            }
        }
        if self.idx >= self.entries.len() {
            return SimVec3::zeros();
        }
        self.exec.accel(env)
    }
}

/// The live simulation.
#[derive(Resource)]
pub struct Sim {
    pub env: GlobalEnv,
    pub seed: u64,
    /// The commander campaign being flown, when the viewer was pointed at a
    /// saved run. `None` leaves the Bandit unpiloted, which is the original
    /// scenario view.
    pub plan: Option<FlownPlan>,
}

impl Sim {
    pub fn state(&self, craft: Craft) -> lbg_orbital::Vec6 {
        match craft {
            Craft::Bandit => self.env.x_b,
            Craft::Lady => self.env.x_l,
            Craft::Guard => self.env.x_g,
        }
    }
}

/// Playback controls.
#[derive(Resource)]
pub struct SimControls {
    pub paused: bool,
    /// Simulated seconds per wall-clock second.
    pub time_scale: f64,
    /// Cap on sim steps per frame, so a large time scale cannot stall the
    /// render loop. The env runs at millions of steps/s, so this is generous.
    pub max_steps_per_frame: usize,
    /// Sim seconds owed but not yet stepped, carried across frames so the rate
    /// stays honest instead of quantizing to whole frames.
    pub accumulator: f64,
}

impl Default for SimControls {
    fn default() -> Self {
        // `LBG_VIZ_TIME_SCALE` matters for headless capture: a campaign runs
        // for hours of sim time, and waiting for it at 200x is minutes of wall
        // clock per frame grabbed.
        let time_scale = std::env::var("LBG_VIZ_TIME_SCALE")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(200.0);
        Self { paused: false, time_scale, max_steps_per_frame: 20_000, accumulator: 0.0 }
    }
}

/// Available time scales, cycled with `[` and `]`.
pub const TIME_SCALES: [f64; 8] = [1.0, 10.0, 60.0, 200.0, 600.0, 1800.0, 3600.0, 10_800.0];

/// Recent positions of one craft for the trail ribbon.
///
/// Stored in **sim space (ECI, f64)**, not render space: the close view draws
/// the same history about a moving origin, and a trail baked into f32 world
/// coordinates cannot be re-differenced later without losing the metres that
/// view exists to show.
#[derive(Component, Default)]
pub struct Trail {
    pub points: Vec<SimVec3>,
    /// The same history expressed in Lady's LVLH frame at the time of each
    /// sample. The inertial history is useless up close: relative to where Lady
    /// is *now*, a point from an hour ago is hundreds of kilometres away, so
    /// the close view would draw three streaks straight through the frame. In
    /// the rotating frame the same data is the approach itself.
    pub lvlh: Vec<SimVec3>,
    pub capacity: usize,
    /// Sim time of the last recorded sample.
    pub last_sample_t: f64,
}

impl Trail {
    pub fn new(capacity: usize) -> Self {
        Self {
            points: Vec::with_capacity(capacity),
            lvlh: Vec::with_capacity(capacity),
            capacity,
            last_sample_t: f64::NEG_INFINITY,
        }
    }

    pub fn push(&mut self, p: SimVec3, rel: SimVec3) {
        if self.points.len() == self.capacity {
            self.points.remove(0);
            self.lvlh.remove(0);
        }
        self.points.push(p);
        self.lvlh.push(rel);
    }

    pub fn clear(&mut self) {
        self.points.clear();
        self.lvlh.clear();
        self.last_sample_t = f64::NEG_INFINITY;
    }
}

/// How often a trail sample is taken, in sim seconds. One sample every 20 s
/// gives a smooth orbit outline without an unbounded point list.
pub const TRAIL_SAMPLE_INTERVAL: f64 = 20.0;
/// Roughly two orbits of history at the sample interval above.
pub const TRAIL_CAPACITY: usize = 560;

pub struct SimPlugin {
    pub seed: u64,
    /// Run id of a saved commander session to fly. `None` is the unpiloted
    /// scenario view.
    pub run_id: Option<String>,
}

impl Plugin for SimPlugin {
    fn build(&self, app: &mut App) {
        // A saved run carries its own seed and config — clock, spawn box,
        // guard params — so pointing the viewer at a run must reproduce that
        // episode exactly, not the defaults.
        let (cfg, seed, plan) = match &self.run_id {
            Some(id) => {
                let s = lbg_agent::load(id)
                    .unwrap_or_else(|e| panic!("cannot load run {id:?}: {e}"));
                let plan = FlownPlan::from_session(&s);
                if plan.is_none() {
                    warn!("run {id:?} has an empty timeline; flying it unpiloted");
                }
                (s.cfg.clone(), s.seed, plan)
            }
            None => (GlobalEnvConfig::default(), self.seed, None),
        };
        let mut env = GlobalEnv::new(cfg).expect("global env config must be valid");
        env.reset(seed);

        app.insert_resource(Sim { env, seed, plan })
            .init_resource::<SimControls>()
            .add_systems(Update, advance_sim.in_set(crate::VizSet::Step))
            .add_systems(
                Update,
                (record_trails, sync_craft_transforms)
                    .chain()
                    .in_set(crate::VizSet::Sync),
            );
    }
}

/// Restart the episode: the next seed in the scenario view, or the same
/// campaign again when a saved run is being flown — stepping to another seed
/// there would fly a plan built for a different episode.
pub fn restart(sim: &mut Sim, controls: &mut SimControls) {
    match sim.plan.as_mut() {
        Some(plan) => plan.rewind(),
        None => sim.seed = sim.seed.wrapping_add(1),
    }
    sim.env.reset(sim.seed);
    controls.accumulator = 0.0;
}

fn advance_sim(time: Res<Time>, mut sim: ResMut<Sim>, mut controls: ResMut<SimControls>) {
    if controls.paused || sim.env.done {
        return;
    }
    let dt = sim.env.cfg.dt;
    controls.accumulator += time.delta_secs() as f64 * controls.time_scale;

    let mut budget = controls.max_steps_per_frame;
    while controls.accumulator >= dt && budget > 0 && !sim.env.done {
        // With a run loaded the Bandit flies that campaign; without one it is
        // unpiloted and the scenario plays out as pure orbital mechanics.
        // Split the borrow: the executor needs `&env` while it lives in
        // `sim.plan`.
        let Sim { env, plan, .. } = &mut *sim;
        let u = match plan {
            Some(p) => p.accel(env),
            None => SimVec3::zeros(),
        };
        sim.env.step(&u);
        controls.accumulator -= dt;
        budget -= 1;
    }
    // Do not let an impossible backlog accumulate if the budget was exhausted.
    if budget == 0 {
        controls.accumulator = 0.0;
    }
}

fn record_trails(sim: Res<Sim>, mut q: Query<(&Craft, &mut Trail)>) {
    let t = sim.env.t;
    for (craft, mut trail) in q.iter_mut() {
        // A reset winds the clock back; drop stale history rather than drawing
        // a line across the planet.
        if t < trail.last_sample_t {
            trail.clear();
        }
        if t - trail.last_sample_t < TRAIL_SAMPLE_INTERVAL {
            continue;
        }
        trail.last_sample_t = t;
        let x = sim.state(*craft);
        let f = lbg_orbital::lvlh::LvlhFrame::from_state(&sim.env.x_l);
        let rel = f.to_lvlh(&x);
        trail.push(
            lbg_orbital::pos(&x),
            SimVec3::new(rel[0], rel[1], rel[2]),
        );
    }
}

fn sync_craft_transforms(
    sim: Res<Sim>,
    origin: Res<crate::view::RenderOrigin>,
    mut q: Query<(&Craft, &mut Transform)>,
) {
    for (craft, mut tf) in q.iter_mut() {
        tf.translation = state_to_render_rel(&sim.state(*craft), origin.0);
    }
}

/// Human-readable outcome for the HUD banner.
pub fn outcome_text(o: GlobalOutcome) -> &'static str {
    match o {
        // ASCII only: the default font has no em dash and renders it as tofu.
        GlobalOutcome::Capture => "BANDIT DOCKED - bandit wins",
        GlobalOutcome::Intercept => "INTERCEPTED - guard wins",
        GlobalOutcome::BanditDeorbit => "BANDIT DEORBITED - below the floor",
        GlobalOutcome::BanditEscape => "BANDIT ESCAPED - above the ceiling",
        GlobalOutcome::Timeout => "TIMEOUT",
    }
}
