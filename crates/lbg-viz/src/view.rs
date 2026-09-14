//! View modes: the wide planetary view, and the close endgame view.
//!
//! The wide view draws the world where it is — Earth at the world origin, craft
//! at their true ECI positions in metres. That is what makes Bevy's
//! `Atmosphere` correct for free, and it is why the planet cannot simply be
//! moved: `earth::pin_atmosphere_to_origin` holds the scattering volume at the
//! world origin, so a floating origin and the atmosphere are mutually
//! exclusive.
//!
//! The endgame needs the opposite trade. A dock is 17 m across at an orbital
//! radius of 6.8e6 m, which is below what f32 can resolve there, so the close
//! view moves the origin onto Lady, differences in f64 first (see
//! [`crate::units::to_render_rel`]), and turns the planet, its atmosphere and
//! the starfield off. What is left is an instrument view: three craft, the
//! capture sphere, and the LVLH axes they are moving in.
//!
//! `Z` toggles it. It is also offered automatically — as a HUD prompt, never a
//! forced switch — once the Bandit is inside a few kilometres of Lady.

use bevy::light::atmosphere::Atmosphere;
use bevy::light::AtmosphereEnvironmentMapLight;
use bevy::prelude::*;
use lbg_orbital::Vec3 as SimVec3;

use crate::sim::{Craft, Sim};

/// Origin that render space is measured about, in sim coordinates (ECI, m).
/// Zero in the wide view; Lady's position in the close view.
#[derive(Resource, Default)]
pub struct RenderOrigin(pub SimVec3);

/// Which view is active.
#[derive(Resource, Default, PartialEq, Eq, Clone, Copy)]
pub enum ViewMode {
    #[default]
    Wide,
    Close,
}

/// Range at which the close view starts being suggested, m.
pub const CLOSE_VIEW_PROMPT_M: f64 = 5_000.0;

/// Closest the close view will ever open at, m. A dock is 17 m across, so
/// anything nearer than this frames one marker and nothing else.
pub const CLOSE_VIEW_MIN_DISTANCE: f32 = 60.0;

/// Camera distance that frames Lady and the Bandit together.
///
/// Fitted on entry rather than held fixed: the close view is useful anywhere
/// from a kilometre out to the dock itself, and opening at a fixed 150 m when
/// the Bandit is still 900 m away puts it off-screen — which reads as "the
/// close view is broken", not as "zoom out".
pub fn fit_distance(range_bl: f64) -> f32 {
    ((range_bl as f32) * 2.2).clamp(CLOSE_VIEW_MIN_DISTANCE, 20_000.0)
}

/// The planet's `Atmosphere`, parked here while the close view is on. It is a
/// component rather than a setting, so the only way to switch scattering off is
/// to take it off the entity and give it back afterwards.
#[derive(Resource)]
struct StashedAtmosphere(Atmosphere);

/// A pending request to switch views, from the `Z` key or from
/// `LBG_VIZ_CLOSE=1`. The env var exists so a headless capture can photograph
/// the close view: it is keyboard-driven otherwise, and a screenshot cannot
/// press a key.
#[derive(Resource, Default)]
struct ToggleRequest(bool);

/// Whether the close view is still fitting itself to the Bandit-Lady range.
///
/// Set on entry and cleared the moment the wheel is touched. Fitting once on
/// entry is not enough: the view can be opened an hour before the dock, when
/// the pair is still kilometres apart, and by the time it matters a fixed
/// distance frames two markers in the same pixel. Fitting forever is worse — it
/// would fight the user's own zoom.
#[derive(Resource)]
pub struct AutoFit(pub bool);

impl Default for AutoFit {
    fn default() -> Self {
        Self(true)
    }
}

pub struct ViewPlugin;

impl Plugin for ViewPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<RenderOrigin>()
            .init_resource::<ViewMode>()
            .init_resource::<AutoFit>()
            .insert_resource(ToggleRequest(
                std::env::var("LBG_VIZ_CLOSE").is_ok_and(|v| v != "0"),
            ))
            // The render origin is what every transform is measured about, so
            // it belongs with the sync stage, before the camera and overlays
            // read positions that depend on it.
            .add_systems(
                Update,
                (request_toggle, toggle_view, update_origin, follow_range)
                    .chain()
                    .in_set(crate::VizSet::Sync),
            );
    }
}

fn request_toggle(keys: Res<ButtonInput<KeyCode>>, mut req: ResMut<ToggleRequest>) {
    if keys.just_pressed(KeyCode::KeyZ) {
        req.0 = true;
    }
}

/// Is the geometry close enough that the close view is worth offering?
pub fn close_enough_to_offer(sim: &Sim) -> bool {
    sim.env.range_bl() < CLOSE_VIEW_PROMPT_M
}

fn toggle_view(
    mut req: ResMut<ToggleRequest>,
    mut mode: ResMut<ViewMode>,
    mut auto_fit: ResMut<AutoFit>,
    mut commands: Commands,
    stashed: Option<Res<StashedAtmosphere>>,
    planet: Query<(Entity, Option<&Atmosphere>), With<crate::earth::AtmosphereHost>>,
    camera: Query<Entity, With<Camera3d>>,
    scenery: Query<Entity, With<crate::earth::HideInCloseView>>,
    mut visibility: Query<&mut Visibility>,
) {
    if !req.0 {
        return;
    }
    req.0 = false;
    *mode = match *mode {
        ViewMode::Wide => ViewMode::Close,
        ViewMode::Close => ViewMode::Wide,
    };
    let close = *mode == ViewMode::Close;

    // World-anchored scenery is thousands of kilometres out of place once the
    // origin moves onto Lady, so it goes away with the wide view.
    for e in scenery.iter() {
        if let Ok(mut v) = visibility.get_mut(e) {
            *v = if close { Visibility::Hidden } else { Visibility::Inherited };
        }
    }

    if close {
        // The scattering volume is pinned to the world origin, which is no
        // longer where the planet appears to be.
        if let Ok((entity, Some(atmosphere))) = planet.single() {
            commands.insert_resource(StashedAtmosphere(atmosphere.clone()));
            commands.entity(entity).remove::<Atmosphere>();
        }
        // The camera's environment-map light is sourced from that atmosphere;
        // it goes with it.
        if let Ok(cam) = camera.single() {
            commands.entity(cam).remove::<AtmosphereEnvironmentMapLight>();
        }
        // Framing itself is held by `follow_range`. This only decides whether
        // it follows the closing range or a pinned `LBG_VIZ_DIST`.
        auto_fit.0 = std::env::var("LBG_VIZ_DIST").is_err();
    } else {
        if let (Ok((entity, None)), Some(s)) = (planet.single(), stashed.as_ref()) {
            commands.entity(entity).insert(s.0.clone());
        }
        if let Ok(cam) = camera.single() {
            commands.entity(cam).insert(AtmosphereEnvironmentMapLight::default());
        }
        auto_fit.0 = true;
    }
}

/// Keep the close view framed on the closing pair, until the user zooms.
/// Hold the close view's framing every frame rather than setting it once on
/// entry.
///
/// Setting it at the toggle made the framing depend on system ordering, and the
/// symptom was an identical command producing a 150 m frame on one run and a
/// 3.5 km frame on the next. Asserting it continuously is both simpler and
/// reproducible: focus is Lady, and the distance either tracks the closing
/// range or holds the `LBG_VIZ_DIST` override a scripted capture asked for.
fn follow_range(
    sim: Res<Sim>,
    mode: Res<ViewMode>,
    auto_fit: Res<AutoFit>,
    mut orbit: ResMut<crate::camera::OrbitCamera>,
) {
    if *mode != ViewMode::Close {
        return;
    }
    orbit.focus = crate::camera::Focus::Craft(Craft::Lady);
    match std::env::var("LBG_VIZ_DIST").ok().and_then(|v| v.parse().ok()) {
        Some(d) => orbit.distance = d,
        None if auto_fit.0 => orbit.distance = fit_distance(sim.env.range_bl()),
        None => {}
    }
}

/// The close view measures everything from Lady, because she never thrusts:
/// the same reasoning that makes her the LVLH reference for both the Guard's
/// adapter and the Bandit's terminal guidance.
fn update_origin(sim: Res<Sim>, mode: Res<ViewMode>, mut origin: ResMut<RenderOrigin>) {
    origin.0 = match *mode {
        ViewMode::Wide => SimVec3::zeros(),
        ViewMode::Close => lbg_orbital::pos(&sim.state(Craft::Lady)),
    };
}
