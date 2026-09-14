//! Orbit camera.
//!
//! Left-drag rotates, the wheel zooms, `Tab` cycles what is being looked at.
//! The near plane is rescaled with the viewing distance: a fixed near plane
//! cannot serve both a whole-planet view 40 000 km out and a close look at a
//! craft, and getting it wrong shows up immediately as z-fighting across the
//! Earth's surface.

use bevy::camera::{Exposure, Hdr};
use bevy::core_pipeline::tonemapping::Tonemapping;
use bevy::light::AtmosphereEnvironmentMapLight;
use bevy::input::mouse::{AccumulatedMouseMotion, AccumulatedMouseScroll};
use bevy::pbr::{AtmosphereMode, AtmosphereSettings};
use bevy::post_process::bloom::Bloom;
use bevy::prelude::*;

use crate::sim::{Craft, Sim};
use crate::units::{state_to_render_rel, EARTH_RADIUS, SKYBOX_RADIUS};

/// What the camera is looking at.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Focus {
    Earth,
    Craft(Craft),
}

impl Focus {
    pub const CYCLE: [Focus; 4] = [
        Focus::Earth,
        Focus::Craft(Craft::Bandit),
        Focus::Craft(Craft::Lady),
        Focus::Craft(Craft::Guard),
    ];

    pub fn label(&self) -> &'static str {
        match self {
            Focus::Earth => "Earth",
            Focus::Craft(c) => c.label(),
        }
    }
}

#[derive(Resource)]
pub struct OrbitCamera {
    pub focus: Focus,
    pub yaw: f32,
    pub pitch: f32,
    pub distance: f32,
}

impl Default for OrbitCamera {
    fn default() -> Self {
        Self {
            focus: Focus::Earth,
            yaw: 0.6,
            pitch: 0.35,
            // Far enough out to see the whole planet and both orbits.
            distance: std::env::var("LBG_VIZ_DIST")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(EARTH_RADIUS * 3.5),
        }
    }
}

const PITCH_LIMIT: f32 = std::f32::consts::FRAC_PI_2 - 0.02;
/// Five metres. The wide view never needs this, but the close view is looking
/// at a 25 m capture sphere, and a 2 km floor would make the whole endgame a
/// single dot.
const MIN_DISTANCE: f32 = 5.0;
const MAX_DISTANCE: f32 = EARTH_RADIUS * 30.0;

pub struct CameraPlugin;

impl Plugin for CameraPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<OrbitCamera>()
            .add_systems(Startup, spawn_camera)
            .add_systems(
                Update,
                (orbit_input, cycle_focus, apply_camera)
                    .chain()
                    .in_set(crate::VizSet::Camera),
            );
    }
}

fn spawn_camera(mut commands: Commands, orbit: Res<OrbitCamera>) {
    let cam = commands.spawn((
        Camera3d::default(),
        // HDR is what makes bloom (and therefore the atmospheric limb and the
        // craft markers) read correctly. In 0.19 it is a marker component
        // rather than a `Camera` field.
        Hdr,
        Projection::Perspective(PerspectiveProjection {
            fov: std::f32::consts::FRAC_PI_4,
            near: near_plane(orbit.distance),
            far: SKYBOX_RADIUS * 2.0,
            ..default()
        }),
        Transform::from_xyz(0.0, 0.0, orbit.distance).looking_at(Vec3::ZERO, Vec3::Y),
        // Raymarched is the mode Bevy documents for planets seen from orbit;
        // the default lookup-texture mode loses accuracy at long range.
        AtmosphereSettings {
            rendering_method: AtmosphereMode::Raymarched,
            // The default of 16 raymarch samples is tuned for looking up at the
            // sky from the ground. Across a whole planetary limb it shows as
            // concentric banding, so buy more samples.
            sky_max_samples: 64,
            ..default()
        },
        // These three are the atmosphere example's own settings, and they are
        // what make the limb glow land in a sensible brightness range.
        Exposure { ev100: exposure_ev100() },
        Tonemapping::AcesFitted,
        // With no global ambient light, this is what lights the shadowed side
        // of anything in orbit: skylight scattered off the atmosphere.
        AtmosphereEnvironmentMapLight::default(),
    )).id();

    if std::env::var("LBG_VIZ_NO_BLOOM").is_err() {
        commands.entity(cam).insert(Bloom::NATURAL);
    }
}

/// Camera exposure. Overridable so the look can be tuned without a rebuild.
fn exposure_ev100() -> f32 {
    std::env::var("LBG_VIZ_EV100")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(13.0)
}

/// Near plane scaled to the viewing distance, floored so it never collapses.
/// The floor is centimetres rather than metres so the close view can sit a few
/// tens of metres off a craft without clipping it away.
fn near_plane(distance: f32) -> f32 {
    (distance * 1.0e-3).clamp(0.05, 50_000.0)
}

/// Far plane, scaled with the near plane rather than pinned to the starfield.
///
/// The wide view needs to see a 2e9 m skybox; the close view needs to see 150 m
/// of empty space. Holding far at the skybox radius while the near plane drops
/// to centimetres gives a depth range of 1e10, and at that ratio the mesh pass
/// silently drops everything — gizmos and UI keep drawing, so the symptom is
/// three invisible craft in a view that otherwise looks correct. Ask for only
/// the depth actually needed.
fn far_plane(distance: f32) -> f32 {
    (distance * 1.0e4).clamp(1.0e5, SKYBOX_RADIUS * 2.0)
}

fn orbit_input(
    mouse_buttons: Res<ButtonInput<MouseButton>>,
    motion: Res<AccumulatedMouseMotion>,
    scroll: Res<AccumulatedMouseScroll>,
    mut orbit: ResMut<OrbitCamera>,
    mut auto_fit: ResMut<crate::view::AutoFit>,
) {
    if mouse_buttons.pressed(MouseButton::Left) {
        orbit.yaw -= motion.delta.x * 0.004;
        orbit.pitch = (orbit.pitch - motion.delta.y * 0.004).clamp(-PITCH_LIMIT, PITCH_LIMIT);
    }
    if scroll.delta.y != 0.0 {
        // Touching the wheel hands framing back to the user; the close view
        // stops following the range from here on.
        auto_fit.0 = false;
        // Multiplicative zoom, so a wheel click covers the same fraction of the
        // remaining distance whether you are at 40 000 km or 4 km.
        let factor = (1.0 - scroll.delta.y * 0.12).clamp(0.2, 5.0);
        orbit.distance = (orbit.distance * factor).clamp(MIN_DISTANCE, MAX_DISTANCE);
    }
}

fn cycle_focus(keys: Res<ButtonInput<KeyCode>>, mut orbit: ResMut<OrbitCamera>) {
    if !keys.just_pressed(KeyCode::Tab) {
        return;
    }
    let i = Focus::CYCLE.iter().position(|f| *f == orbit.focus).unwrap_or(0);
    orbit.focus = Focus::CYCLE[(i + 1) % Focus::CYCLE.len()];
    // Coming from a planet-wide view straight onto a craft would leave it a
    // speck; pull in to a range where the craft and its neighbourhood are both
    // legible.
    orbit.distance = match orbit.focus {
        Focus::Earth => EARTH_RADIUS * 3.5,
        Focus::Craft(_) => 60_000.0,
    };
}

/// Focus point in render space, about the current render origin.
pub fn focus_point(focus: Focus, sim: &Sim, origin: &crate::view::RenderOrigin) -> Vec3 {
    match focus {
        // Earth sits at the world origin, so in the close view — where the
        // origin is Lady — the planet's centre is thousands of kilometres away
        // in the other direction. That is correct, and it is also why the close
        // view hides it.
        Focus::Earth => crate::units::to_render(-origin.0),
        Focus::Craft(c) => state_to_render_rel(&sim.state(c), origin.0),
    }
}

fn apply_camera(
    orbit: Res<OrbitCamera>,
    sim: Res<Sim>,
    origin: Res<crate::view::RenderOrigin>,
    mut q: Query<(&mut Transform, &mut Projection), With<Camera3d>>,
) {
    let target = focus_point(orbit.focus, &sim, &origin);
    let dir = Vec3::new(
        orbit.pitch.cos() * orbit.yaw.sin(),
        orbit.pitch.sin(),
        orbit.pitch.cos() * orbit.yaw.cos(),
    );
    for (mut tf, mut projection) in q.iter_mut() {
        tf.translation = target + dir * orbit.distance;
        tf.look_at(target, Vec3::Y);
        if let Projection::Perspective(p) = projection.as_mut() {
            p.near = near_plane(orbit.distance);
            p.far = far_plane(orbit.distance);
        }
    }
}
