//! Text overlay: clock, geometry, guard mode, controls.

use bevy::prelude::*;
use bevy::text::FontSize;

use crate::camera::OrbitCamera;
use crate::craft::{ShowFloor, ShowOrbits};
use crate::sim::{outcome_text, restart, Craft, Sim, SimControls, TIME_SCALES};
use crate::view::{close_enough_to_offer, ViewMode};
use crate::units::{fmt_clock, fmt_distance};

#[derive(Component)]
struct HudText;

#[derive(Component)]
struct HelpText;

pub struct HudPlugin;

impl Plugin for HudPlugin {
    fn build(&self, app: &mut App) {
        app.add_systems(Startup, setup_hud)
            .add_systems(
                Update,
                (handle_controls, update_hud).in_set(crate::VizSet::Overlay),
            );
    }
}

fn setup_hud(mut commands: Commands) {
    commands.spawn((
        HudText,
        Text::new(""),
        TextFont { font_size: FontSize::Px(14.0), ..default() },
        TextColor(Color::srgb(0.88, 0.92, 1.0)),
        Node {
            position_type: PositionType::Absolute,
            top: px(12),
            left: px(12),
            ..default()
        },
    ));

    commands.spawn((
        HelpText,
        Text::new(
            "drag  orbit      wheel  zoom      Tab  focus      Z  close view\n\
             Space pause      [ ]    time scale\n\
             O     orbits     F      altitude floor      R  new episode",
        ),
        TextFont { font_size: FontSize::Px(12.0), ..default() },
        TextColor(Color::srgb(0.55, 0.60, 0.70)),
        Node {
            position_type: PositionType::Absolute,
            bottom: px(12),
            left: px(12),
            ..default()
        },
    ));
}

fn handle_controls(
    keys: Res<ButtonInput<KeyCode>>,
    mut sim: ResMut<Sim>,
    mut controls: ResMut<SimControls>,
    mut trails: Query<&mut crate::sim::Trail>,
) {
    if keys.just_pressed(KeyCode::Space) {
        controls.paused = !controls.paused;
    }
    if keys.just_pressed(KeyCode::BracketLeft) || keys.just_pressed(KeyCode::BracketRight) {
        let up = keys.just_pressed(KeyCode::BracketRight);
        let i = TIME_SCALES
            .iter()
            .position(|s| (*s - controls.time_scale).abs() < 1e-6)
            .unwrap_or(0);
        let n = TIME_SCALES.len();
        let j = if up { (i + 1).min(n - 1) } else { i.saturating_sub(1) };
        controls.time_scale = TIME_SCALES[j];
    }
    if keys.just_pressed(KeyCode::KeyR) {
        restart(&mut sim, &mut controls);
        for mut t in trails.iter_mut() {
            t.clear();
        }
    }
}

fn update_hud(
    sim: Res<Sim>,
    controls: Res<SimControls>,
    orbit: Res<OrbitCamera>,
    show_orbits: Res<ShowOrbits>,
    show_floor: Res<ShowFloor>,
    mode: Res<ViewMode>,
    mut q: Query<&mut Text, With<HudText>>,
) {
    let Ok(mut text) = q.single_mut() else {
        return;
    };
    let env = &sim.env;
    let [ab, al, ag] = env.altitudes();
    let lim = env.limits();

    let mut s = String::new();
    s.push_str(&format!(
        "seed {}   t {} / {}   x{}{}\n",
        sim.seed,
        fmt_clock(env.t),
        fmt_clock(env.t_max),
        controls.time_scale as u64,
        if controls.paused { "  [PAUSED]" } else { "" }
    ));
    s.push_str(&format!("focus {}\n", orbit.focus.label()));
    // What the Bandit is doing, when a commander campaign is being flown. The
    // unpiloted scenario view says so rather than leaving the line blank.
    match sim.plan.as_ref() {
        Some(plan) => {
            let (i, n) = plan.step_index();
            match (plan.label(), plan.target_alt_km()) {
                (Some(l), Some(alt)) => s.push_str(&format!(
                    "bandit  {l} {alt:.0} km   step {}/{n}\n\n",
                    (i + 1).min(n)
                )),
                (Some(l), None) => {
                    s.push_str(&format!("bandit  {l}   step {}/{n}\n\n", (i + 1).min(n)))
                }
                (None, _) => s.push_str(&format!("bandit  plan complete ({n} steps)\n\n")),
            }
        }
        None => s.push_str("bandit  unpiloted\n\n"),
    }

    s.push_str(&format!(
        "bandit-lady   {}\nguard-bandit  {}\n\n",
        fmt_distance(env.range_bl()),
        fmt_distance(env.range_gb())
    ));

    for (craft, alt) in [(Craft::Bandit, ab), (Craft::Lady, al), (Craft::Guard, ag)] {
        s.push_str(&format!(
            "{:<7} alt {:>8}   dv {:>6.1} m/s\n",
            craft.label(),
            fmt_distance(alt),
            env.dv[craft.dv_index()]
        ));
    }

    let peri = lbg_orbital::perigee_altitude(&env.x_b);
    s.push_str(&format!(
        "\nbandit perigee {}   floor {}\n",
        fmt_distance(peri),
        fmt_distance(lim.min_alt)
    ));
    if peri < lim.min_alt + lim.margin {
        s.push_str("  ! inside the floor margin - thrust is being filtered\n");
    }

    let d = env.guard().describe();
    s.push_str(&format!(
        "\nguard mode    {}\n",
        d["mode"].as_str().unwrap_or("?")
    ));
    if let Some(miss) = d["predicted_miss_m"].as_f64() {
        s.push_str(&format!(
            "predicted miss {} in {}\n",
            fmt_distance(miss),
            fmt_clock(d["predicted_t_go_s"].as_f64().unwrap_or(0.0))
        ));
    }

    // In the close view the relative state is the whole story, so report it in
    // the frame the endgame controller actually works in.
    if *mode == ViewMode::Close {
        let f = lbg_orbital::lvlh::LvlhFrame::from_state(&env.x_l);
        let rel = f.to_lvlh(&env.x_b);
        s.push_str(&format!(
            "\nclose view (LVLH about Lady)\n             rho   R {:>8.1}  A {:>8.1}  C {:>8.1} m\n             rate  R {:>8.2}  A {:>8.2}  C {:>8.2} m/s\n",
            rel[0], rel[1], rel[2], rel[3], rel[4], rel[5]
        ));
    } else if close_enough_to_offer(&sim) && env.outcome.is_none() {
        s.push_str("\n>> press Z for the close view <<\n");
    }

    if env.dock_progress() > 0.0 {
        s.push_str(&format!("\ndocking dwell {:.0}%\n", env.dock_progress() * 100.0));
    }

    s.push_str(&format!(
        "\noverlays: orbits {}   floor {}\n",
        if show_orbits.0 { "on" } else { "off" },
        if show_floor.0 { "on" } else { "off" }
    ));

    if let Some(o) = env.outcome {
        s.push_str(&format!("\n== {} ==\npress R for a new episode\n", outcome_text(o)));
    }

    text.0 = s;
}
