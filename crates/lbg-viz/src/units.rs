//! Units and the sim -> render conversion.
//!
//! **World units are metres, 1:1 with the simulation.** That is a deliberate
//! choice rather than the usual "scale everything down": Bevy's `Atmosphere`
//! takes real planetary radii in metres, so matching the sim's units is what
//! makes the atmospheric scattering physically correct for free.
//!
//! The cost is f32 precision. At Earth's radius an f32 resolves about 0.8 m,
//! which is invisible at the ranges the wide view shows — craft are drawn as
//! scaled markers, not to-scale satellites. The endgame *does* need
//! metre-level zoom, and that is what [`to_render_rel`] is for: it differences
//! against a moving origin in f64 and only then narrows, so the close view gets
//! metres where the wide view gets kilometres.
//!
//! Frames also differ. The simulation uses ECI with **z along the spin axis**;
//! Bevy is y-up. [`to_render`] swaps them, and it is the only place that
//! conversion is allowed to happen.

use bevy::prelude::*;
use lbg_orbital::Vec6;

/// Earth's equatorial radius in world units (metres).
pub const EARTH_RADIUS: f32 = lbg_orbital::consts::R_E as f32;

/// Top of the rendered atmosphere shell, metres from the centre.
pub const ATMOSPHERE_RADIUS: f32 = EARTH_RADIUS + 100_000.0;

/// Radius of the starfield shell. Far enough to read as infinitely distant,
/// near enough to stay inside f32's comfortable range.
pub const SKYBOX_RADIUS: f32 = 2.0e9;

/// ECI (z-up) position, in metres, to Bevy world space (y-up).
pub fn to_render(p: nalgebra::SVector<f64, 3>) -> Vec3 {
    Vec3::new(p[0] as f32, p[2] as f32, -(p[1] as f32))
}

/// The same conversion about a moving origin, differenced in **f64** before it
/// is narrowed.
///
/// This is what makes the close view possible. An f32 resolves about 0.8 m at
/// Earth's radius, so a 17 m dock rendered in absolute world coordinates is
/// mostly quantisation noise. Subtracting the origin first keeps the whole
/// difference in f64 and hands f32 a number of order metres, where it has
/// plenty of precision left.
pub fn to_render_rel(
    p: nalgebra::SVector<f64, 3>,
    origin: nalgebra::SVector<f64, 3>,
) -> Vec3 {
    to_render(p - origin)
}

/// Position part of an ECI state, about a moving origin.
pub fn state_to_render_rel(x: &Vec6, origin: nalgebra::SVector<f64, 3>) -> Vec3 {
    to_render_rel(lbg_orbital::pos(x), origin)
}

/// Format a distance for the HUD, picking a sensible unit.
pub fn fmt_distance(m: f64) -> String {
    if m.abs() >= 1.0e6 {
        format!("{:.0} km", m / 1000.0)
    } else if m.abs() >= 1000.0 {
        format!("{:.1} km", m / 1000.0)
    } else {
        format!("{m:.1} m")
    }
}

/// Format a duration for the HUD as `HH:MM:SS`.
pub fn fmt_clock(s: f64) -> String {
    let total = s.max(0.0) as u64;
    format!("{:02}:{:02}:{:02}", total / 3600, (total % 3600) / 60, total % 60)
}
