//! Screenshots.
//!
//! `F12` grabs a frame at any time. Setting `LBG_VIZ_SCREENSHOT=<path>` grabs
//! one automatically and exits, which is what makes the view verifiable from a
//! terminal — otherwise "it renders" is an unsupported claim.
//!
//! `LBG_VIZ_WARMUP` sets how many frames to wait first (default 180). The
//! atmosphere LUTs and the 5400x2700 Earth texture take a moment to be ready,
//! and capturing before then produces a black frame.
//!
//! `LBG_VIZ_SCREENSHOT_AT=<sim seconds>` waits for the episode clock to reach a
//! point instead of counting frames — the warmup still applies as a floor. A
//! campaign is hours long, so "the frame where the return burn starts" is a
//! statement about sim time, not about frame number.

use bevy::app::AppExit;
use bevy::prelude::*;
use bevy::render::view::screenshot::{save_to_disk, Screenshot};

use crate::sim::Sim;

/// Automatic capture requested by the environment.
#[derive(Resource)]
struct AutoCapture {
    path: String,
    warmup: u32,
    frame: u32,
    taken: bool,
    exit_at: u32,
    /// Episode time to capture at, s. `None` captures as soon as the warmup is
    /// done.
    at_sim_t: Option<f64>,
}

pub struct CapturePlugin;

impl Plugin for CapturePlugin {
    fn build(&self, app: &mut App) {
        app.add_systems(Update, screenshot_on_key);

        if let Ok(path) = std::env::var("LBG_VIZ_SCREENSHOT") {
            let warmup = std::env::var("LBG_VIZ_WARMUP")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(180);
            let at_sim_t = std::env::var("LBG_VIZ_SCREENSHOT_AT")
                .ok()
                .and_then(|s| s.parse().ok());
            app.insert_resource(AutoCapture {
                path,
                warmup,
                frame: 0,
                taken: false,
                exit_at: u32::MAX,
                at_sim_t,
            })
            .add_systems(Update, auto_capture);
        }
    }
}

fn screenshot_on_key(
    mut commands: Commands,
    keys: Res<ButtonInput<KeyCode>>,
    mut counter: Local<u32>,
) {
    if keys.just_pressed(KeyCode::F12) {
        let path = format!("lbg-viz-{}.png", *counter);
        *counter += 1;
        info!("saving screenshot to {path}");
        commands.spawn(Screenshot::primary_window()).observe(save_to_disk(path));
    }
}

fn auto_capture(
    mut commands: Commands,
    mut cap: ResMut<AutoCapture>,
    sim: Res<Sim>,
    mut exit: MessageWriter<AppExit>,
) {
    cap.frame += 1;

    // The episode ending is also a cue: waiting for a sim time past a capture
    // that already docked would hang forever.
    let clock_ready = match cap.at_sim_t {
        Some(t) => sim.env.t >= t || sim.env.done,
        None => true,
    };
    if !cap.taken && cap.frame >= cap.warmup && clock_ready {
        cap.taken = true;
        // The save is asynchronous, so give it a few frames to land on disk
        // before tearing the app down.
        cap.exit_at = cap.frame + 60;
        info!("capturing to {}", cap.path);
        commands
            .spawn(Screenshot::primary_window())
            .observe(save_to_disk(cap.path.clone()));
    }

    if cap.frame >= cap.exit_at {
        exit.write(AppExit::Success);
    }
}
