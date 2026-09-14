# Global Orbital Simulation + 3D Environment — Design

Date: 2026-08-29
Status: approved for implementation (physics + 3D environment stage)

## Goal

Lift the LBG game out of the 2 km HCW/LVLH box and onto the whole planet.

- Full ECI two-body (+J2) dynamics for all three craft.
- Bandit spawns on the **far side of Earth** from Lady; it must fly a real orbital
  transfer to reach her.
- Bandit is forbidden from dipping too low — an altitude floor with both a hard
  termination and a soft safety filter.
- Guard is upgraded to defend across the whole orbit, not just inside the
  linearization box.
- A Bevy 3D environment with a good-looking Earth to watch it happen.

Out of scope for this stage: retraining the world model, MPC/CEM planning in the
global frame, PyO3 bindings for the global env, RL reward shaping. The existing
HCW stack (`Env`, five `GuardPolicy` implementations, world-model v2) stays
untouched and keeps passing its fixtures.

## Non-goals / invariants

- `lbg-dynamics` (HCW, `hcw_discretized`, CW STM) is **not modified**. It remains
  the single source of truth for the local-frame game and all existing fixtures.
- `Env`, `EnvConfig`, `Outcome`, `GuardPolicy` and the five guard policies keep
  their current signatures. New global code is additive.

## Architecture

Five pieces, four new:

```
crates/lbg-orbital   NEW  ECI two-body + J2, RK4, orbital elements,
                          LVLH frame transforms, altitude guardrails
crates/lbg-env       ext  new module `global.rs` -> GlobalEnv, GlobalOutcome
crates/lbg-policies  ext  new module `global.rs` -> GlobalGuardPolicy,
                          LvlhAdapter<P>, OrbitalGuard FSM
crates/lbg-viz       NEW  Bevy 0.19 app: Earth, atmosphere, craft, camera, HUD
crates/lbg-dynamics  --   unchanged
```

Dependency direction: `lbg-viz -> lbg-env -> {lbg-orbital, lbg-policies}` and
`lbg-policies -> {lbg-orbital, lbg-dynamics}`. No cycles.

---

## 1. `lbg-orbital` — the physics

State stays a 6-vector `[rx, ry, rz, vx, vy, vz]`, but now **ECI**, meters and
m/s, origin at Earth's centre. Magnitudes ~6.8e6 m and ~7.7e3 m/s.

### Modules

`consts.rs`
- `MU = 3.986004418e14`, `R_E = 6378137.0` (WGS84 equatorial), `J2 = 1.08262668e-3`,
  `OMEGA_EARTH = 7.2921150e-5` rad/s.
- Note: `lbg-dynamics::R_E` is `6378e3`. The global crate uses the WGS84 value.
  The two are never mixed — `lbg-orbital` never calls into `lbg-dynamics`.

`gravity.rs`
```rust
pub struct GravityModel { pub j2: bool }
impl GravityModel { pub fn accel(&self, r: &Vec3) -> Vec3 }
```
Two-body `-mu r / |r|^3`, plus the standard J2 oblateness term when enabled.
J2 is on by default: it is what makes "the whole planet" behave differently from
a textbook Kepler orbit (RAAN and argp drift), and it is cheap.

`propagate.rs`
```rust
pub fn rk4_step(x: &Vec6, u: &Vec3, dt: f64, g: &GravityModel) -> Vec6
pub fn propagate(x: &Vec6, u: &Vec3, dt: f64, steps: usize, g: &GravityModel) -> Vec6
pub fn propagate_trail(x: &Vec6, dt: f64, steps: usize, g: &GravityModel) -> Vec<Vec6>
```
Classical RK4 with the control acceleration `u` held constant over the step
(ZOH, matching the HCW convention). At `dt = 1 s` in LEO the per-orbit energy
drift is well under a millimetre of semi-major axis.

`elements.rs`
```rust
pub struct Coe { pub a, e, i, raan, argp, nu: f64 }   // SI + radians
pub fn rv_to_coe(x: &Vec6) -> Coe
pub fn coe_to_rv(c: &Coe) -> Vec6
pub fn period(a: f64) -> f64
pub fn perigee_radius(c: &Coe) -> f64
pub fn apogee_radius(c: &Coe) -> f64
```
Handles the circular and equatorial edge cases by falling back to argument of
latitude / true longitude, so a perfectly circular orbit does not produce NaNs.

`lvlh.rs` — the bridge back to the existing guards.
```rust
pub struct LvlhFrame { pub rot: Mat3, pub omega: Vec3, pub origin: Vec6 }
impl LvlhFrame {
    pub fn from_state(x_ref: &Vec6) -> Self;   // columns: r_hat, along-track, h_hat
    pub fn to_lvlh(&self, x: &Vec6) -> Vec6;   // includes -omega x rho velocity term
    pub fn from_lvlh_pos(&self, rho: &Vec3) -> Vec3;
    pub fn accel_to_eci(&self, u: &Vec3) -> Vec3;
}
```
Basis matches the CLAUDE.md convention exactly: **x radial**, **y along-track**,
**z cross-track** (`e_x = r/|r|`, `e_z = h/|h|`, `e_y = e_z x e_x`).
Angular velocity `omega = |h| / |r|^2` about `e_z`, so relative velocity is
`rho_dot = R^T (v - v_ref) - omega x rho`.

This is the whole reason the existing guard stack survives: within a few tens of
km of Lady, `to_lvlh` reproduces the HCW state the guards were written for.

`safety.rs`
```rust
pub struct AltitudeLimits { pub min_alt: f64, pub max_alt: f64, pub margin: f64 }
pub fn altitude(x: &Vec6) -> f64;
pub fn perigee_altitude(x: &Vec6) -> f64;
impl AltitudeLimits {
    pub fn violated(&self, x: &Vec6) -> Option<Violation>;   // Low | High
    pub fn filter(&self, x: &Vec6, u: &Vec3) -> Vec3;        // soft floor
}
```
`filter` applies two independent clamps on two orthogonal axes:

- **Radial**, keyed to instantaneous altitude. Inside the margin band above
  `min_alt` the radial component of `u` is forced to be at least a graded
  outward value, mirrored for `max_alt`. This stops a craft diving.
- **Transverse**, keyed to *perigee* altitude. Inside the band the in-plane
  transverse component is forced to be at least a graded prograde value.

The second clamp is the one that actually protects the floor, and it is easy to
miss: a deorbit burn is purely transverse. A radius-only guardrail lets a
sustained retrograde burn walk the perigee all the way down over an orbit while
never once triggering, so the craft sails through the soft filter and only the
hard termination catches it. Keying the transverse clamp to perigee rather than
current altitude also catches the craft that is at a perfectly healthy altitude
right now but sitting on a doomed ellipse.

`t_hat` is built as the part of the velocity perpendicular to `r_hat`, so the
two clamped axes are orthogonal by construction, they cannot fight each other,
and the filter is exactly idempotent. The out-of-plane component is never
touched. Outside both bands `u` is returned unchanged.

The floor is enforced twice on purpose: the filter keeps a sane agent out of
trouble, the termination catches an agent that punches through anyway.

### Tests

- Circular orbit: propagate one analytic period, position returns within 1 m.
- Energy: specific orbital energy drift over 3 orbits < 1e-9 relative.
- `rv_to_coe`/`coe_to_rv` round-trip to 1e-9, including circular and equatorial.
- J2: RAAN regression over one day matches the analytic secular rate to 1%.
- LVLH vs HCW: seed two craft 500 m apart in a circular orbit, propagate both
  500 s in ECI, convert to LVLH each step; compare against `hcw_discretized`
  propagation of the initial relative state. Agreement to < 1 % of separation
  confirms both the frame convention and the sign of the Coriolis term.
- `AltitudeLimits::filter` is idempotent, is the identity outside both bands,
  and leaves the tangential components of `u` untouched inside them.

---

## 2. `lbg-env::global` — the game

```rust
pub enum GlobalOutcome { Capture, Intercept, Timeout, BanditDeorbit, BanditEscape }
```
`Deorbit` = bandit below the floor. `Escape` = bandit above the ceiling.
Both are bandit losses. Lady and Guard are not terminated by altitude (Lady
never thrusts; the Guard's own filter keeps it legal).

```rust
pub struct GlobalEnvConfig {
    dt: f64,                    // 2.0 s
    t_max: Option<f64>,         // None => t_max_orbits * Lady's period
    t_max_orbits: f64,          // 12.0
    j2: bool,                   // true
    u_max: f64,                 // 0.05 m/s^2, per axis, LVLH-free (ECI axes)
    r_capture: f64,             // 25.0 m
    r_intercept: f64,           // 1.0 m
    dock_time: f64,             // 5.0 s
    min_altitude_km: f64,       // 200.0
    max_altitude_km: f64,       // 2000.0
    floor_margin_km: f64,       // 50.0
    guard_policy: String,       // "orbital" (wraps an inner HCW guard)
    guard_params: Value,
    init: GlobalInitConfig,
}

pub struct GlobalInitConfig {
    lady_alt_km: f64,           // 400.0
    lady_inc_deg: f64,          // 51.6
    bandit_phase_deg: (f64,f64),// (150.0, 210.0) -- "other side of the world"
    bandit_alt_km: (f64,f64),   // (350.0, 550.0)
    bandit_inc_offset_deg: f64, // +-2.0
    bandit_raan_offset_deg: f64,// +-2.0
    guard_range_km: (f64,f64),  // (1.0, 20.0) from Lady
    guard_vel_max: f64,         // 0.5 m/s relative
}
```

### Spawn

1. Lady: circular, `lady_alt_km`, inclination `lady_inc_deg`, RAAN and true
   anomaly drawn from the seeded RNG. No thrust, ever.
2. Bandit: same RAAN/inclination up to the small seeded offsets, true anomaly
   `nu_L + phase` where `phase ~ U(150, 210) deg` — genuinely on the far side,
   ~13 000 km of straight-line distance, with a small plane error so the problem
   is not exactly planar.
3. Guard: co-orbital with Lady, placed by drawing an LVLH offset 1–20 km from
   Lady and converting back to ECI, with a velocity matched to the local
   circular rate plus a small seeded perturbation.

Rejection sampling: resample if the bandit's initial perigee altitude is already
below `min_altitude_km`, or if the guard starts inside `r_intercept` of anything.

### Step

Per tick, in order:
1. Guard computes `u_G` in ECI from the current `(x_B, x_L, x_G, t)`.
2. Bandit's `u_B` is clipped per axis to `u_max`, then passed through
   `AltitudeLimits::filter`. The filtered value is what is recorded and what
   counts against the delta-v budget — the agent sees what it actually got.
3. Guard's `u_G` gets the same clip and filter.
4. All three advance one RK4 step. Lady with `u = 0`.

Termination, checked on the **segment** between consecutive states (the existing
`segment_closest` helper moves into shared use, unchanged):
- Intercept if `min |r_G - r_B| < r_intercept` — Guard wins, checked first.
- Capture if bandit dwells continuously inside `r_capture` of Lady for
  `dock_time`, same dwell accrual rule as the local env.
- `BanditDeorbit` / `BanditEscape` on altitude violation.
- `Timeout` at `t_max`.

Delta-v accounting per craft as before.

### Why `t_max` is twelve orbits, and why `dt` is 2 s

The first draft of this spec said three orbits (~4.6 h). That was wrong, and the
test suite caught it. Working off a 180 degree phase gap in LEO is governed by
the drift rate between two orbits, `~1.5 n (da/a)`, and it is slow:

| strategy | achievable `da` | drift rate | time for 180 deg |
|---|---|---|---|
| drop to the 250 km soft floor | -150 km | 3.8e-5 rad/s | ~23 h |
| drop to the 200 km hard floor | -200 km | 5.2e-5 rad/s | ~17 h |
| climb to the 2000 km ceiling | +1600 km | 3.1e-4 rad/s | ~2.8 h of drift |

Thrust does not rescue this. At 0.05 m/s^2 a straight-line dash covers only
~3500 km in three orbits, against a ~13 500 km chord. Phasing is the only route,
and phasing takes hours.

So the default clock is **twelve of Lady's periods (~18.5 h)**, the smallest
round number under which even the floor-limited strategy completes. The
`phasing_is_feasible_within_the_default_clock` test pins this to the actual
altitude limits so the constant cannot silently drift out from under the
scenario.

This also makes the altitude floor genuinely interesting rather than decorative.
The floor sits 200 km below Lady while the ceiling sits 1600 km above, so
climbing is roughly six times more time-efficient than diving — but it costs far
more delta-v to reach and to undo. The floor is what forces that trade to be a
real decision instead of an obvious one.

`dt` moves from the local game's 0.2 s to **2 s**. Episodes now span hours, and
RK4 at 2 s holds LEO specific energy to better than 1e-9 relative over several
orbits. The segment-based termination checks keep the 1 m intercept sphere safe
at that step size.

---

## 3. `lbg-policies::global` — the upgraded Guard

```rust
pub trait GlobalGuardPolicy: Send + Sync {
    fn name(&self) -> &'static str;
    fn accel(&self, x_b: &Vec6, x_l: &Vec6, x_g: &Vec6, t: f64) -> Vec3;  // ECI
    fn describe(&self) -> serde_json::Value;
}
```

### `LvlhAdapter<P: GuardPolicy>`

Builds the LVLH frame about **Lady** (she is the thing being defended and she
never thrusts, so her orbit is the natural reference), converts all three states
into it, calls the wrapped HCW guard, and rotates the resulting acceleration
back to ECI. Valid while separations stay inside a few tens of km — which the
FSM below guarantees before it delegates.

### `OrbitalGuard` — the mode FSM

> **Amended 2026-08-30.** The FSM described below is the original three-mode
> machine. It gained a fourth mode, `Anticipate`, and a powered threat
> prediction; see
> `2026-08-30-anticipating-guard-and-commander-run-design.md`. Setting
> `anticipate_on: 0.0` and `powered_predict: false` restores exactly what is
> written here.

The existing guards fall apart when the bandit is 13 000 km away: HCW is a local
linearization, and `u_G = -K_G (x_B - x_G)` on a 13 000 km error vector just
saturates the clip and burns the guard's whole budget flying nowhere useful.
So the Guard gets an outer loop:

- **Station** (bandit range > `screen_on`, default 200 km): hold a co-orbital
  station near Lady. Target an LVLH offset of `station_offset` (default 2 km,
  placed on the side of Lady the bandit will arrive from), driven by a PD law in
  the LVLH frame. Cheap; the point is to be rested and in position.
- **Screen** (`engage_on` < range < `screen_off`, default 30–300 km): the bandit
  is committed to an approach. Propagate the bandit's osculating orbit forward
  and find the closest approach to Lady's propagated position over the next
  half-period; that gives an approach direction. Move to a point
  `screen_lead` (default 5 km) from Lady along that direction, so the Guard sits
  between Lady and where the bandit is going to come from.
- **Engage** (range < `engage_on`, default 50 km): delegate to `LvlhAdapter`
  wrapping the configured inner guard (any of pd / lqdg / lqdg_defender /
  sentinel / lqdg_hybrid). This is exactly the validated behaviour, now firing in
  the regime where it is actually correct.

Hysteresis on both boundaries (`*_on` < `*_off`) so the mode does not chatter,
using the same `AtomicBool`-style state the existing `lqdg_hybrid` uses.

Mode and the predicted intercept point go into `describe()` so the HUD can show
them.

Registry: `make_global_guard(name, params) -> Result<Box<dyn GlobalGuardPolicy>, String>`
with `"orbital"` (params select the inner policy, default `"lqdg_defender"`) and
`"lvlh:<inner>"` as a raw pass-through for debugging.

### Tests

- With bandit and guard both within 1 km of Lady, `LvlhAdapter` output matches
  the raw HCW guard's output rotated into ECI, to 1e-9.
- `OrbitalGuard` mode transitions fire at the configured thresholds and do not
  chatter when the range dithers across a boundary.
- Station mode: over one orbit with the bandit parked on the far side, the
  Guard's range to Lady stays bounded (it station-keeps rather than drifting).

---

## 4. `crates/lbg-viz` — the 3D environment

A Bevy 0.19 binary. **World units are metres, 1:1 with the sim.** Bevy 0.19's
`Atmosphere` component takes real planetary radii in metres, so matching the
sim's units is what makes the atmosphere correct for free.

f32 at Earth radius resolves ~0.8 m, which is invisible at the scales being
viewed; craft are drawn as scaled markers, not to-scale satellites. A floating
origin is deliberately deferred until something actually needs metre-level zoom.

### Plugins

`SimPlugin`
- `Resource GlobalEnvRes(GlobalEnv)`, `Resource SimControls { paused, time_scale, steps_per_frame }`.
- Steps the env in `FixedUpdate`, `steps_per_frame` ticks per frame, derived from
  `time_scale` (1x .. 1000x). Writes craft states into components.
- Space = pause, `[`/`]` = time scale, `R` = reset with next seed.

`EarthPlugin`
- Sphere mesh, radius `R_E`, 128 sectors, with a `StandardMaterial` carrying the
  NASA Blue Marble colour map, a night-lights emissive map and the topography
  map as a normal/roughness hint.
- `Atmosphere::earth(...)` with `inner_radius = R_E`, `outer_radius = R_E + 100 km`,
  spawned at the origin, and `AtmosphereSettings { mode: AtmosphereMode::Raymarched, .. }`
  on the camera — the mode Bevy documents as intended for "planets seen from orbit".
- A `DirectionalLight` for the Sun at `light_consts::lux::RAW_SUNLIGHT`, direction
  from a configurable sun vector; Earth rotates at `OMEGA_EARTH * time_scale`.
- Starfield: a large inverted-sphere skybox with a procedurally generated star
  texture (seeded point stars with a slight colour spread) so it needs no asset
  download and stays deterministic.

`CraftPlugin`
- One entity per craft with `Craft { kind }`, an unlit emissive sphere marker
  scaled to stay ~6 px on screen regardless of camera distance, and a colour per
  craft (Lady white, Bandit red, Guard blue).
- Trails: a fixed-length ring buffer of past positions per craft, drawn with
  `Gizmos::linestrip`.
- Osculating-orbit ghosts: `coe_to_rv` sampled around the current ellipse, drawn
  as a dim linestrip. This is the single most useful debugging view — you can see
  the bandit's transfer ellipse form as it thrusts.
- A translucent shell at `min_altitude_km` so the floor is visible.

`CameraPlugin`
- Orbit camera: LMB drag to rotate, wheel to zoom, focus cycles between Earth /
  Lady / Bandit / Guard with `Tab`. Near plane adapts as
  `max(1.0, focus_distance * 1e-3)` to avoid z-fighting at planetary range while
  still allowing close inspection.
- `Exposure { ev100: 13.0 }`, `Tonemapping::AcesFitted`, `Bloom::NATURAL` — the
  settings Bevy's own atmosphere example uses, which is what makes the limb glow
  read correctly.

`HudPlugin`
- Bevy UI text: sim time, time scale, per-craft altitude and speed, bandit-Lady
  and guard-bandit ranges, guard mode, dwell progress, delta-v used, outcome
  banner on termination.

### Assets

`crates/lbg-viz/assets/` is gitignored. A small `xtask`-style script,
`crates/lbg-viz/fetch_assets.sh`, downloads the three public-domain NASA images
(Blue Marble colour, night lights, topography) and the app falls back to flat
procedural colours with a clear log line if they are absent, so the build never
depends on the network.

Bevy is added with the `jpeg` feature since the NASA images are JPEG.

### What the implementation actually taught us

Three things only showed up once there were pixels on screen, and all three are
recorded in `crates/lbg-viz/README.md` for whoever edits this next:

1. **Bevy's Earth atmosphere is calibrated for a viewer inside it.** From
   thousands of km out the in-scattering saturates: the daylit hemisphere
   becomes a featureless milky disc with the continents entirely gone. Neither
   `AtmosphereMode::Raymarched` nor a 4x increase in `sky_max_samples` changed a
   single pixel — both were verified to be reaching the shader before being
   ruled out. The dial that works is
   `ScatteringMedium::with_density_multiplier`, defaulted to 0.25.
2. **`Atmosphere`'s on-add hook parks the planet centre at `-Y * inner_radius`.**
   Correct for a camera standing on the ground, 6378 km wrong for a planet at
   the origin. It needs an explicit override.
3. **The ECI-to-render frame conversion has to be applied to directions too.**
   The sun direction was stored as ECI and consumed as render-space, which lit
   the far side of the planet. This is a quiet failure rather than a loud one —
   the result still looks like a plausible render — which is exactly why
   `units::to_render` is the single allowed place for that conversion.

### Success criteria

- `cargo run -p lbg-viz` opens a window showing Earth with a visible atmospheric
  limb, a starfield, and three craft on plausible orbits.
- The bandit visibly starts on the opposite side of the planet from Lady.
- Time scale up to 1000x runs smoothly; orbits close on themselves.
- Guard mode shown in the HUD changes from Station to Screen to Engage as the
  bandit closes.

---

## Build order

1. `lbg-orbital` with its tests. Nothing else compiles against it yet.
2. `lbg-policies::global` (`LvlhAdapter` first, its equivalence test is the proof
   the frame convention is right; then `OrbitalGuard`).
3. `lbg-env::global`.
4. `lbg-viz`, in the order Earth -> camera -> craft -> HUD, so there is something
   on screen early.

Each step lands with its tests. The existing test suite must stay green
throughout — it is the regression net for "we did not touch the local game".
