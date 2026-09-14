//! The three craft: markers, trails, orbit ghosts and the altitude floor.
//!
//! Markers are drawn at a fixed apparent size rather than to scale. A real
//! satellite at this range is far below a pixel, and the point of the view is
//! the geometry between the three of them, not their hulls.

use bevy::prelude::*;
use lbg_orbital::elements::osculating_ring;

use crate::camera::OrbitCamera;
use crate::sim::{Craft, Sim, Trail, TRAIL_CAPACITY};
use crate::units::{to_render, to_render_rel, EARTH_RADIUS};
use crate::view::{RenderOrigin, ViewMode};

/// Apparent marker radius as a fraction of the viewing distance. About six
/// pixels at a 45 degree field of view on a 1080p window.
const MARKER_SCREEN_FRACTION: f32 = 0.0045;

/// Draw the osculating orbit of each craft.
#[derive(Resource)]
pub struct ShowOrbits(pub bool);

/// Cached orbit rings, in sim coordinates.
///
/// The osculating ellipse is recomputed from the current state, so while a
/// craft is thrusting it changes every step — and at 600x time scale that is
/// several steps per frame. Redrawing it each frame made the rings jitter
/// visibly, which read as flashing across the whole view. Recomputing on a
/// fixed wall-clock cadence and holding the result between updates is both
/// smoother and cheaper.
#[derive(Resource, Default)]
pub struct OrbitRings {
    rings: Vec<(Craft, Vec<lbg_orbital::Vec3>)>,
    last_update: f32,
}

/// How often the rings are re-derived, in seconds of wall clock.
const RING_REFRESH_S: f32 = 0.25;

/// Draw the altitude floor shell.
#[derive(Resource)]
pub struct ShowFloor(pub bool);

pub struct CraftPlugin;

impl Plugin for CraftPlugin {
    fn build(&self, app: &mut App) {
        app.insert_resource(ShowOrbits(true))
            .insert_resource(ShowFloor(false))
            .init_resource::<OrbitRings>()
            .add_systems(Startup, spawn_craft)
            .add_systems(
                Update,
                (
                    toggle_overlays,
                    scale_markers,
                    draw_trails,
                    draw_orbits,
                    draw_floor,
                    draw_close_view,
                )
                    .in_set(crate::VizSet::Overlay),
            );
    }
}

fn spawn_craft(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    // A unit sphere, rescaled per frame by `scale_markers`.
    let mesh = meshes.add(Sphere::new(1.0).mesh().ico(3).unwrap());
    for craft in Craft::ALL {
        let c = craft.color().to_linear();
        commands.spawn((
            craft,
            Trail::new(TRAIL_CAPACITY),
            Mesh3d(mesh.clone()),
            MeshMaterial3d(materials.add(StandardMaterial {
                base_color: craft.color(),
                // Unlit and emissive so a marker on the night side of the
                // planet is still visible, and so bloom picks it up.
                unlit: true,
                emissive: LinearRgba::rgb(c.red * 6.0, c.green * 6.0, c.blue * 6.0),
                ..default()
            })),
            Transform::default(),
        ));
    }
}

fn toggle_overlays(
    keys: Res<ButtonInput<KeyCode>>,
    mut orbits: ResMut<ShowOrbits>,
    mut floor: ResMut<ShowFloor>,
) {
    if keys.just_pressed(KeyCode::KeyO) {
        orbits.0 = !orbits.0;
    }
    if keys.just_pressed(KeyCode::KeyF) {
        floor.0 = !floor.0;
    }
}

/// Keep markers at a constant apparent size regardless of camera distance.
fn scale_markers(
    camera: Query<&Transform, (With<Camera3d>, Without<Craft>)>,
    mut q: Query<&mut Transform, With<Craft>>,
) {
    let Ok(cam) = camera.single() else {
        return;
    };
    for mut tf in q.iter_mut() {
        let d = cam.translation.distance(tf.translation).max(1.0);
        tf.scale = Vec3::splat(d * MARKER_SCREEN_FRACTION);
    }
}

fn draw_trails(
    mut gizmos: Gizmos,
    sim: Res<Sim>,
    origin: Res<RenderOrigin>,
    mode: Res<ViewMode>,
    orbit: Res<OrbitCamera>,
    q: Query<(&Craft, &Trail)>,
) {
    match *mode {
        ViewMode::Wide => {
            for (craft, trail) in q.iter() {
                if trail.points.len() < 2 {
                    continue;
                }
                gizmos.linestrip(
                    trail.points.iter().map(|p| to_render_rel(*p, origin.0)),
                    craft.color(),
                );
            }
        }
        ViewMode::Close => {
            // The rotating-frame history, rotated back out through Lady's
            // *current* frame: that is what makes an approach read as an
            // approach instead of as a streak across the sky.
            //
            // Only the local tail of it, though. The recorded history reaches
            // back hundreds of kilometres, and in a frame 150 m across every
            // one of those samples is off-screen — three lines to the horizon,
            // which is exactly what the inertial trail looked like. Walk back
            // from the present and stop at the first sample outside the
            // neighbourhood being viewed.
            let f = lbg_orbital::lvlh::LvlhFrame::from_state(&sim.env.x_l);
            let lady = to_render_rel(lbg_orbital::pos(&sim.env.x_l), origin.0);
            // Clip to what the camera can see, not to the current separation.
            // Keying it to the range made the visible tail grow and shrink as
            // the craft closed, so the trail appeared to pulse.
            let clip = (orbit.distance as f64 * 8.0).max(300.0);
            for (craft, trail) in q.iter() {
                let tail: Vec<_> = trail
                    .lvlh
                    .iter()
                    .rev()
                    .take_while(|p| p.norm() < clip)
                    .map(|p| lady + to_render(f.accel_to_eci(p)))
                    .collect();
                if tail.len() < 2 {
                    continue;
                }
                gizmos.linestrip(tail, craft.color());
            }
        }
    }
}

/// Draw each craft's osculating orbit, so a thrusting Bandit's transfer ellipse
/// can be watched as it forms. This is by far the most informative overlay: it
/// turns an invisible manoeuvre into a visible change of shape.
fn draw_orbits(
    mut gizmos: Gizmos,
    sim: Res<Sim>,
    show: Res<ShowOrbits>,
    origin: Res<RenderOrigin>,
    mode: Res<ViewMode>,
    time: Res<Time>,
    mut cache: ResMut<OrbitRings>,
) {
    // A 6 800 km ring drawn in a view whose whole frame is 150 m across is one
    // straight line through everything. The close view has its own overlay.
    if !show.0 || *mode == ViewMode::Close {
        return;
    }

    let now = time.elapsed_secs();
    if cache.rings.is_empty() || now - cache.last_update >= RING_REFRESH_S {
        cache.last_update = now;
        cache.rings.clear();
        for craft in Craft::ALL {
            cache.rings.push((craft, osculating_ring(&sim.state(craft), 128)));
        }
    }

    for (craft, ring) in &cache.rings {
        if ring.len() < 2 {
            continue;
        }
        let c = craft.color().to_linear();
        let dim = Color::linear_rgba(c.red, c.green, c.blue, 0.28);
        gizmos.linestrip(ring.iter().map(|p| to_render_rel(*p, origin.0)), dim);
    }
}

/// Outline the altitude floor. Drawn as latitude/longitude rings rather than a
/// translucent shell, which would wash out the planet underneath.
fn draw_floor(
    mut gizmos: Gizmos,
    sim: Res<Sim>,
    show: Res<ShowFloor>,
    orbit: Res<OrbitCamera>,
    origin: Res<RenderOrigin>,
    mode: Res<ViewMode>,
) {
    if !show.0 || *mode == ViewMode::Close {
        return;
    }
    let r = EARTH_RADIUS + sim.env.limits().min_alt as f32;
    let color = Color::srgba(1.0, 0.45, 0.2, 0.35);
    let c = to_render(-origin.0);
    // Three great circles give a readable cage without hiding the surface.
    gizmos.circle(
        Isometry3d::new(c, Quat::from_rotation_x(std::f32::consts::FRAC_PI_2)),
        r,
        color,
    );
    gizmos.circle(Isometry3d::from_translation(c), r, color);
    gizmos.circle(
        Isometry3d::new(c, Quat::from_rotation_z(std::f32::consts::FRAC_PI_2)),
        r,
        color,
    );
    let _ = orbit;
}

/// Close-view overlay: the capture sphere around Lady, the Guard's intercept
/// sphere, and the LVLH axes the endgame controller actually works in.
///
/// Drawn only in the close view, where a 25 m circle is a circle rather than a
/// sub-pixel dot.
fn draw_close_view(
    mut gizmos: Gizmos,
    sim: Res<Sim>,
    mode: Res<ViewMode>,
    origin: Res<RenderOrigin>,
) {
    if *mode != ViewMode::Close {
        return;
    }
    let env = &sim.env;
    let lady = to_render_rel(lbg_orbital::pos(&env.x_l), origin.0);
    let bandit = to_render_rel(lbg_orbital::pos(&env.x_b), origin.0);
    let guard = to_render_rel(lbg_orbital::pos(&env.x_g), origin.0);

    // Craft markers, drawn as gizmos here rather than relying on the mesh
    // markers the wide view uses. At this scale the mesh pass is unreliable —
    // the camera's near plane is centimetres while the scene is metres — and a
    // view whose entire purpose is showing where three craft are cannot depend
    // on that. Gizmos share the pipeline that already draws the capture sphere,
    // which is visible at every distance tested.
    let pip = (sim.env.range_bl() as f32 * 0.04).clamp(0.4, 40.0);
    for (p, craft) in [(lady, Craft::Lady), (bandit, Craft::Bandit)] {
        for rot in [
            Quat::IDENTITY,
            Quat::from_rotation_x(std::f32::consts::FRAC_PI_2),
            Quat::from_rotation_z(std::f32::consts::FRAC_PI_2),
        ] {
            gizmos.circle(Isometry3d::new(p, rot), pip, craft.color());
        }
    }

    // Capture sphere: three rings rather than a shell, so what is inside it
    // stays visible. Green because crossing it is the win condition.
    let cap = env.cfg.r_capture as f32;
    let green = Color::srgba(0.31, 0.88, 0.60, 0.55);
    for rot in [
        Quat::IDENTITY,
        Quat::from_rotation_x(std::f32::consts::FRAC_PI_2),
        Quat::from_rotation_z(std::f32::consts::FRAC_PI_2),
    ] {
        gizmos.circle(Isometry3d::new(lady, rot), cap, green);
    }

    // The Guard's intercept sphere is 1 m: too small to read as a circle at any
    // useful zoom, so it is drawn as a cross instead of pretending otherwise.
    let r_int = env.cfg.r_intercept as f32;
    let red = Color::srgba(1.0, 0.35, 0.30, 0.8);
    for axis in [Vec3::X, Vec3::Y, Vec3::Z] {
        gizmos.line(guard - axis * r_int * 3.0, guard + axis * r_int * 3.0, red);
    }

    // Line of sight, and the Guard's line to the Bandit: the two distances the
    // endgame is a race between.
    gizmos.line(bandit, lady, Color::srgba(0.55, 0.75, 1.0, 0.5));
    gizmos.line(guard, bandit, Color::srgba(1.0, 0.5, 0.4, 0.35));

    // LVLH axes on Lady: radial out, along-track, cross-track. Scaled to the
    // current separation so they frame the action instead of vanishing.
    let f = lbg_orbital::lvlh::LvlhFrame::from_state(&env.x_l);
    let span = (env.range_bl() as f32).max(cap * 2.0) * 1.4;
    for (dir, color, _name) in [
        (lbg_orbital::Vec3::new(1.0, 0.0, 0.0), Color::srgba(0.9, 0.5, 0.5, 0.35), "radial"),
        (lbg_orbital::Vec3::new(0.0, 1.0, 0.0), Color::srgba(0.5, 0.9, 0.5, 0.35), "along"),
        (lbg_orbital::Vec3::new(0.0, 0.0, 1.0), Color::srgba(0.5, 0.6, 0.9, 0.35), "cross"),
    ] {
        let eci = f.accel_to_eci(&dir);
        let end = lady + to_render(eci) * span;
        gizmos.line(lady, end, color);
    }
}
