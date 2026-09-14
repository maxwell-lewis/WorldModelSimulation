//! 3D view of the whole-planet Lady-Bandit-Guard game.
//!
//! ```text
//! crates/lbg-viz/fetch_assets.sh        # once, for the Earth textures
//! cargo run --release -p lbg-viz -- [seed]
//! cargo run --release -p lbg-viz -- --run <run_id>
//! ```
//!
//! With a seed the Bandit is unpiloted and the view is the scenario itself —
//! the Bandit parked on the far side of the planet, the Guard holding station
//! near Lady, and the orbital geometry any planner has to work against.
//!
//! With `--run` it loads a commander session from `agent/runs/<run_id>` and
//! flies that campaign: the session's own seed and config, and its directives
//! executed the same way `lbg_agent::replay` executes them. That is the chase.

mod agentlog;
mod camera;
mod capture;
mod craft;
mod earth;
mod hud;
mod labels;
mod sim;
mod units;
mod view;

use bevy::prelude::*;

/// The per-frame order every viz system belongs to.
///
/// Bevy runs `Update` systems in parallel unless told otherwise, and this app
/// has a strict data dependency chain: the simulation moves the craft, their
/// transforms follow, the camera frames them, and only then can anything
/// measure the result. Left unordered, each stage could read the previous
/// frame's answer, which is what "choppy and flashing" actually was.
#[derive(SystemSet, Debug, Clone, PartialEq, Eq, Hash)]
pub enum VizSet {
    /// Advance the environment.
    Step,
    /// Write craft transforms and trails from the new state.
    Sync,
    /// Place the camera against those transforms.
    Camera,
    /// Everything that measures the frame: marker scaling, gizmos, HUD.
    Overlay,
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let run_id = args
        .iter()
        .position(|a| a == "--run")
        .and_then(|i| args.get(i + 1))
        .cloned();
    let seed: u64 = args
        .first()
        .filter(|a| !a.starts_with("--"))
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);

    let mut app = App::new();
    app.insert_resource(ClearColor(Color::BLACK))
        .add_plugins(
            DefaultPlugins
                .set(WindowPlugin {
                    primary_window: Some(Window {
                        title: match &run_id {
                            Some(id) => format!("LBG — orbital — {id}"),
                            None => "LBG — orbital".to_string(),
                        },
                        ..default()
                    }),
                    ..default()
                })
                // Bevy resolves assets relative to the executable, which puts
                // them under target/release/. Pin the path to the crate so the
                // binary finds its textures wherever it is run from.
                .set(AssetPlugin {
                    file_path: concat!(env!("CARGO_MANIFEST_DIR"), "/assets").to_string(),
                    ..default()
                }),
        )
        .add_plugins((
            sim::SimPlugin { seed, run_id },
            view::ViewPlugin,
            earth::EarthPlugin,
            camera::CameraPlugin,
            craft::CraftPlugin,
            labels::LabelPlugin,
            hud::HudPlugin,
            agentlog::AgentLogPlugin,
            capture::CapturePlugin,
        ))
        // One ordered pass per frame. Without this the systems race: markers
        // were scaled against last frame's camera and labels projected through
        // it, so everything shimmered by a frame's worth of motion.
        .configure_sets(
            Update,
            (VizSet::Step, VizSet::Sync, VizSet::Camera, VizSet::Overlay).chain(),
        );

    // Frame-time diagnostics on demand. "Choppy" has two very different causes
    // — a low frame rate, and systems reading each other's output a frame late
    // — and they need different fixes, so measure before choosing.
    if std::env::var("LBG_VIZ_FPS").is_ok() {
        app.add_plugins((
            bevy::diagnostic::FrameTimeDiagnosticsPlugin::default(),
            bevy::diagnostic::LogDiagnosticsPlugin {
                wait_duration: std::time::Duration::from_secs(2),
                filter: Some(
                    [
                        bevy::diagnostic::FrameTimeDiagnosticsPlugin::FPS,
                        bevy::diagnostic::FrameTimeDiagnosticsPlugin::FRAME_TIME,
                    ]
                    .into_iter()
                    .collect(),
                ),
                ..default()
            },
        ));
    }

    app.run();
}
