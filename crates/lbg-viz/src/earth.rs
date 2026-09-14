//! The planet: surface, atmosphere, sun and starfield.
//!
//! Everything here lives at true scale in metres. Bevy 0.19's `Atmosphere`
//! takes real planetary radii, and its `Raymarched` mode is documented as the
//! one intended for planets seen from orbit, so the atmospheric limb comes out
//! physically correct rather than being faked with a shell of translucent
//! geometry.

use bevy::asset::RenderAssetUsages;
use bevy::image::{
    Image, ImageAddressMode, ImageFilterMode, ImageLoaderSettings, ImageSampler,
    ImageSamplerDescriptor,
};
use bevy::light::{atmosphere::ScatteringMedium, light_consts::lux, Atmosphere};
use bevy::prelude::*;
use bevy::render::render_resource::{Extent3d, TextureDimension, TextureFormat};

use crate::sim::Sim;
use crate::units::{ATMOSPHERE_RADIUS, EARTH_RADIUS, SKYBOX_RADIUS};

/// ECI direction to Bevy world space. Mirrors [`crate::units::to_render`] for a
/// vector that is already a `bevy::Vec3` rather than an nalgebra one.
fn to_render_dir(v: Vec3) -> Vec3 {
    Vec3::new(v.x, v.z, -v.y)
}

/// Marker for the rotating Earth mesh.
#[derive(Component)]
pub struct EarthSurface;

/// Anything the close view hides: the planet's surface and the starfield. The
/// close view floats its origin onto Lady, so world-anchored scenery would be
/// in the wrong place by thousands of kilometres.
#[derive(Component)]
pub struct HideInCloseView;

/// The entity carrying the planet's `Atmosphere`. Needed as a marker because
/// the close view removes that component, and an entity cannot be found by a
/// component it no longer has.
#[derive(Component)]
pub struct AtmosphereHost;

/// Marker for the sun's directional light.
#[derive(Component)]
pub struct Sun;

/// Direction from Earth to the Sun, in ECI. Fixed for now: over the hours an
/// episode spans, the Sun moves less than a degree, and a static sun keeps the
/// terminator stable enough to read the geometry against.
#[derive(Resource)]
pub struct SunDirection(pub Vec3);

impl Default for SunDirection {
    fn default() -> Self {
        // Chosen so the default camera sees a mostly-lit disc with the
        // terminator running across it: about 53 degrees off the default view
        // direction. Face-on lighting flattens the planet and back-lighting
        // hides the surface entirely.
        let v = std::env::var("LBG_VIZ_SUN")
            .ok()
            .and_then(|s| {
                let p: Vec<f32> = s.split(',').filter_map(|x| x.trim().parse().ok()).collect();
                (p.len() == 3).then(|| Vec3::new(p[0], p[1], p[2]))
            })
            .unwrap_or(Vec3::new(-0.34, -0.92, 0.20));
        Self(v.normalize())
    }
}

pub struct EarthPlugin;

impl Plugin for EarthPlugin {
    fn build(&self, app: &mut App) {
        app
            // No global fill light. The only illumination is the Sun and what
            // the atmosphere scatters, which is what makes the night side
            // actually dark and the city lights legible.
            .insert_resource(GlobalAmbientLight::NONE)
            .init_resource::<SunDirection>()
            .add_systems(Startup, (setup_earth, setup_sun, setup_starfield))
            .add_systems(Update, (spin_earth, pin_atmosphere_to_origin));
    }
}

fn setup_earth(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut mediums: ResMut<Assets<ScatteringMedium>>,
    asset_server: Res<AssetServer>,
) {
    // The textures are NASA imagery fetched by `fetch_assets.sh` and are not in
    // the repository. If they are missing the asset server logs it and the
    // material falls back to its base colour, so the app still runs.
    // Equirectangular maps must wrap in longitude and clamp in latitude, or the
    // seam at the antimeridian and the pinch at the poles both show.
    let equirect = |srgb: bool| {
        move |settings: &mut ImageLoaderSettings| {
            settings.is_srgb = srgb;
            settings.sampler = ImageSampler::Descriptor(ImageSamplerDescriptor {
                address_mode_u: ImageAddressMode::Repeat,
                address_mode_v: ImageAddressMode::ClampToEdge,
                mag_filter: ImageFilterMode::Linear,
                min_filter: ImageFilterMode::Linear,
                mipmap_filter: ImageFilterMode::Linear,
                ..default()
            });
        }
    };

    let color: Handle<Image> = asset_server
        .load_builder()
        .with_settings(equirect(true))
        .load("textures/earth_color.jpg");
    let night: Handle<Image> = asset_server
        .load_builder()
        .with_settings(equirect(true))
        .load("textures/earth_night.jpg");

    commands.spawn((
        EarthSurface,
        HideInCloseView,
        Mesh3d(meshes.add(Sphere::new(EARTH_RADIUS).mesh().uv(128, 64))),
        MeshMaterial3d(materials.add(StandardMaterial {
            base_color: Color::srgb(0.10, 0.16, 0.28),
            base_color_texture: Some(color),
            // City lights. Bevy applies emissive uniformly rather than only on
            // the night side, so this is kept dim: enough to read as lights,
            // not enough to glow through the daylit hemisphere.
            emissive_texture: Some(night),
            emissive: LinearRgba::rgb(0.42, 0.35, 0.24),
            perceptual_roughness: 0.85,
            metallic: 0.0,
            ..default()
        })),
        // The uv sphere's poles lie on its local Y, which is the render-space
        // image of the ECI z axis, so Earth's spin axis is already correct.
        Transform::default(),
    ));

    // Atmosphere. Its GlobalTransform *is* the planet centre, and the
    // component's on-add hook parks that centre at `-Y * inner_radius` — the
    // right default for a camera standing on the ground, and 6378 km wrong
    // here. Left uncorrected it puts the camera inside a misplaced atmosphere
    // and the whole planet renders as uniform milky haze.
    if std::env::var("LBG_VIZ_NO_ATMOSPHERE").is_ok() {
        return;
    }
    // Bevy's Earth medium is calibrated for a viewer inside the atmosphere. Seen
    // from thousands of km out, the in-scattering saturates and the daylit
    // hemisphere turns into a featureless milky disc — the continents disappear
    // entirely. Thinning the medium keeps the limb glow and the blue cast while
    // letting the surface through.
    let density = std::env::var("LBG_VIZ_ATMO_DENSITY")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(0.25);
    let medium = mediums.add(ScatteringMedium::earth(256, 256).with_density_multiplier(density));
    commands.spawn((
        AtmosphereHost,
        Atmosphere {
            inner_radius: EARTH_RADIUS,
            outer_radius: ATMOSPHERE_RADIUS,
            ground_albedo: Vec3::splat(0.3),
            medium,
        },
        Transform::default(),
        GlobalTransform::default(),
    ));
}

/// Keep the atmosphere centred on the planet, overriding the on-add hook.
fn pin_atmosphere_to_origin(mut q: Query<&mut GlobalTransform, With<Atmosphere>>) {
    for mut t in q.iter_mut() {
        if *t != GlobalTransform::IDENTITY {
            *t = GlobalTransform::IDENTITY;
        }
    }
}

fn setup_sun(mut commands: Commands, sun: Res<SunDirection>) {
    commands.spawn((
        Sun,
        DirectionalLight {
            illuminance: lux::RAW_SUNLIGHT,
            // Shadow maps are sized for human-scale scenes and buy nothing at
            // planetary range; the terminator comes from the lighting itself.
            shadow_maps_enabled: false,
            ..default()
        },
        // `SunDirection` is an ECI vector, so it has to go through the same
        // frame conversion as everything else before it becomes a Transform.
        // Light travels from the Sun toward Earth, so the light looks *down*
        // the sun direction.
        Transform::from_translation(to_render_dir(sun.0) * EARTH_RADIUS * 4.0)
            .looking_at(Vec3::ZERO, Vec3::Y),
    ));
}

fn setup_starfield(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut images: ResMut<Assets<Image>>,
) {
    let stars = images.add(star_texture(2048, 1024, 9_000));
    commands.spawn((
        Mesh3d(meshes.add(Sphere::new(SKYBOX_RADIUS).mesh().uv(32, 16))),
        MeshMaterial3d(materials.add(StandardMaterial {
            base_color: Color::WHITE,
            base_color_texture: Some(stars),
            unlit: true,
            // The camera is inside this sphere, so its faces must not be culled.
            cull_mode: None,
            ..default()
        })),
        Transform::default(),
        HideInCloseView,
    ));
}

/// Build an equirectangular starfield.
///
/// Generated rather than downloaded: it keeps the app's only required assets to
/// the three Earth textures, and a deterministic LCG means the sky is identical
/// on every run, which matters when comparing screenshots.
fn star_texture(width: u32, height: u32, count: u32) -> Image {
    let mut data = vec![0u8; (width * height * 4) as usize];
    // Opaque black background.
    for px in data.chunks_exact_mut(4) {
        px[3] = 255;
    }

    let mut rng: u64 = 0x2545_F491_4F6C_DD1D;
    let mut next = || {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((rng >> 33) as u32) as f64 / (u32::MAX >> 1) as f64
    };

    for _ in 0..count {
        let x = (next() * width as f64) as u32 % width;
        // Uniform on the sphere rather than uniform in the image, so stars do
        // not bunch up at the poles.
        let v = 1.0 - 2.0 * next();
        let y = (((v.acos() / std::f64::consts::PI) * height as f64) as u32).min(height - 1);

        // A few bright stars carry most of the visual interest; the rest are
        // faint. Squaring a uniform gives that distribution cheaply.
        let m = next();
        let brightness = (m * m * 255.0) as u8;
        // Slight blue-white to yellow-white spread.
        let warmth = next();
        let r = (brightness as f64 * (0.85 + 0.15 * warmth)) as u8;
        let b = (brightness as f64 * (1.0 - 0.15 * warmth)) as u8;

        let i = ((y * width + x) * 4) as usize;
        data[i] = r.max(data[i]);
        data[i + 1] = brightness.max(data[i + 1]);
        data[i + 2] = b.max(data[i + 2]);
    }

    Image::new(
        Extent3d { width, height, depth_or_array_layers: 1 },
        TextureDimension::D2,
        data,
        TextureFormat::Rgba8UnormSrgb,
        RenderAssetUsages::RENDER_WORLD,
    )
}

/// Rotate Earth on the simulation clock, so the spin stays consistent with
/// whatever time acceleration is active.
fn spin_earth(sim: Res<Sim>, mut q: Query<&mut Transform, With<EarthSurface>>) {
    let angle = (lbg_orbital::consts::OMEGA_EARTH * sim.env.t) as f32;
    for mut tf in q.iter_mut() {
        tf.rotation = Quat::from_rotation_y(angle);
    }
}
