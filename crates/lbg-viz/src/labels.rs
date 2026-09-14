//! Name tags that follow the craft.
//!
//! Three coloured dots are only legible if you already know the colour code.
//! These project each craft's world position into the viewport every frame and
//! park a UI label just above it, so the view answers "who is who" on its own.
//!
//! A label is hidden when its craft is behind the camera or off-screen —
//! `world_to_viewport` happily returns coordinates for points behind the near
//! plane, and without the check the Bandit's name sits in the corner of the
//! screen while the Bandit itself is on the far side of the planet.

use bevy::prelude::*;
use bevy::text::FontSize;

use crate::sim::{Craft, Sim};
use crate::units::fmt_distance;
use crate::view::{RenderOrigin, ViewMode};

/// Vertical offset from the marker to its label, in logical pixels.
const LABEL_OFFSET_PX: f32 = 16.0;

/// How far outside the viewport a label may sit before it is hidden, in logical
/// pixels. Hysteresis against edge flicker.
const LABEL_MARGIN_PX: f32 = 48.0;

#[derive(Component)]
pub struct CraftLabel(pub Craft);

pub struct LabelPlugin;

impl Plugin for LabelPlugin {
    fn build(&self, app: &mut App) {
        app.add_systems(Startup, spawn_labels)
            // `PostUpdate`, after transform propagation. This system projects
            // through the camera's `GlobalTransform`, which Bevy computes in
            // `TransformSystems::Propagate` — reading it in `Update`
            // gets the *previous* frame's camera, so every label trailed the
            // marker it names by one frame of motion and flickered on and off
            // near the screen edges.
            .add_systems(
                PostUpdate,
                position_labels.after(bevy::transform::TransformSystems::Propagate),
            );
    }
}

fn spawn_labels(mut commands: Commands) {
    for craft in Craft::ALL {
        commands.spawn((
            CraftLabel(craft),
            Text::new(craft.label()),
            TextFont { font_size: FontSize::Px(13.0), ..default() },
            TextColor(craft.color()),
            Node {
                position_type: PositionType::Absolute,
                left: px(0),
                top: px(0),
                ..default()
            },
            // Hidden until the first projection succeeds, so a label never
            // flashes in the top-left corner on the opening frame.
            //
            // `Hidden`/`Visible` explicitly, never `Inherited`: these are root
            // UI nodes, and a root `Inherited` resolves against nothing.
            Visibility::Hidden,
        ));
    }
}

fn position_labels(
    sim: Res<Sim>,
    origin: Res<RenderOrigin>,
    mode: Res<ViewMode>,
    camera: Query<(&Camera, &GlobalTransform)>,
    mut labels: Query<(&CraftLabel, &mut Node, &mut Visibility, &mut Text)>,
) {
    let Ok((camera, cam_tf)) = camera.single() else {
        return;
    };
    for (label, mut node, mut vis, mut text) in labels.iter_mut() {
        let world = crate::units::state_to_render_rel(&sim.state(label.0), origin.0);

        // In the close view the separations are the story, so the labels carry
        // them: "Bandit 17.8 m" beats a bare name when three markers are inside
        // one screen width.
        let name = label.0.label();
        let wanted = match (*mode, label.0) {
            (ViewMode::Close, Craft::Bandit) => {
                format!("{name}  {}", fmt_distance(sim.env.range_bl()))
            }
            (ViewMode::Close, Craft::Guard) => {
                format!("{name}  {}", fmt_distance(sim.env.range_gb()))
            }
            _ => name.to_string(),
        };
        // Same reasoning as the visibility write: assigning an identical string
        // still marks `Text` changed and forces a re-layout every frame.
        if text.0 != wanted {
            text.0 = wanted;
        }

        // Visibility is only written when it actually changes. Assigning the
        // same value every frame is not free here: it marks the component
        // changed, and a label that flips hidden/visible on alternate frames
        // reads as flashing text.
        let mut want = Visibility::Hidden;

        let to_craft = world - cam_tf.translation();
        if to_craft.dot(cam_tf.forward().as_vec3()) > 0.0 {
            if let Ok(p) = camera.world_to_viewport(cam_tf, world) {
                // A margin rather than a hard edge. Without it a marker sitting
                // exactly on the viewport boundary — which happens constantly
                // while the camera tracks a moving craft — toggles the label on
                // and off every frame.
                let size = camera.logical_viewport_size().unwrap_or(Vec2::new(1920.0, 1080.0));
                let inside = p.x > -LABEL_MARGIN_PX
                    && p.y > -LABEL_MARGIN_PX
                    && p.x < size.x + LABEL_MARGIN_PX
                    && p.y < size.y + LABEL_MARGIN_PX;
                if inside {
                    // Whole pixels: a text node placed on a fractional pixel is
                    // re-rasterised every frame and shimmers.
                    node.left = px(p.x.round() as i32);
                    node.top = px((p.y - LABEL_OFFSET_PX).round() as i32);
                    want = Visibility::Visible;
                }
            }
        }
        if *vis != want {
            *vis = want;
        }
    }
}
