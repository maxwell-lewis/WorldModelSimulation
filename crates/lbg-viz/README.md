# lbg-viz

3D view of the whole-planet Lady–Bandit–Guard game, built on Bevy 0.19.

```sh
./crates/lbg-viz/fetch_assets.sh          # once — NASA Earth textures, ~4 MB
cargo run --release -p lbg-viz -- [seed]          # scenario: unpiloted bandit
cargo run --release -p lbg-viz -- --run <run_id>  # fly a commander campaign
```

The app runs without the textures (flat colours, a logged error per missing
file), so the build never depends on the network.

## What you are looking at

Earth at true scale, in metres, with the three craft on their real orbits. The
Bandit spawns on the far side of the planet — roughly 13 400 km of straight-line
distance — so at the start it is usually hidden behind the Earth and only its
orbit ring is visible.

With a bare seed the Bandit is unpiloted: the view is the physics and the
scenario, not an agent flying it.

With `--run <run_id>` it loads `agent/runs/<run_id>/session.json` — a saved
commander session — and flies it. The session's own seed and config are used, so
the episode is the one the commander actually flew, including its clock and
spawn box; the directives are executed through the same `executor_for` that
`lbg_agent::replay` uses. Nothing is replayed from stored positions, because
nothing is stored: a session holds directives, and the physics is re-run.

The HUD's third line is what makes a many-hour campaign legible — the active
directive and how far through the timeline it is, e.g. `bandit  phase_to 750 km
step 2/11`.

| | |
|---|---|
| white | Lady, the protected satellite |
| red | Bandit |
| blue | Guard |

Solid lines are flown history; dim closed rings are each craft's current
osculating orbit. The rings are the most useful overlay — a thrusting craft's
transfer ellipse visibly changes shape as it burns.

## Controls

| key | |
|---|---|
| `Z` | close view — the endgame at metre scale |
| drag | orbit the camera |
| wheel | zoom (multiplicative, so it behaves at any range) |
| `Tab` | cycle focus: Earth → Bandit → Lady → Guard |
| `Space` | pause |
| `[` `]` | time scale, 1x to 10 800x |
| `O` | toggle orbit rings |
| `F` | toggle the altitude floor cage |
| `R` | next seed |
| `F12` | screenshot |

## The close view

`Z` switches to an instrument view of the endgame: Lady at the centre, the
green capture sphere at its real 25 m radius, the LVLH axes, and the two ranges
the endgame is a race between. The HUD switches with it and reports the relative
state in Lady's frame, which is the frame the terminal controller works in.

It is a different rendering mode, not a zoom. A dock is 17 m across at an
orbital radius of 6 771 km, which is below what f32 resolves there, so the close
view floats the render origin onto Lady and does the subtraction in f64 first.
That is incompatible with the atmosphere — `pin_atmosphere_to_origin` holds the
scattering volume at the world origin — so entering the mode lifts `Atmosphere`
off the planet and hides the planet and the starfield until you leave.

Trails are recorded twice for the same reason: inertially, and in Lady's
rotating frame. An inertial track drawn about a moving origin is three streaks
to the horizon. Even the rotating one is clipped to the neighbourhood in view,
since it reaches back hundreds of kilometres.

## The commander log

Top right, when a run is loaded. It reveals the session's decisions as the clock
reaches them — skill, directive, the checkpoints armed, what tripped them, and
the free-text `note` the commander attached, quoted. Lines beginning `.` are
observations of the playback (guard mode changes, the outcome) rather than
anything the commander said; the distinction is deliberate.

Notes come from `lbg-tool`'s `note` field and are stored on the timeline entry.
A session flown without them still replays, it just has nothing to say.

## Environment variables

`LBG_VIZ_SCREENSHOT=<path>` captures one frame and exits, which is what makes
the view verifiable from a terminal. `LBG_VIZ_WARMUP=<frames>` (default 180)
sets how long to wait first — the atmosphere LUTs and the 5400x2700 Earth
texture are not ready immediately, and capturing too early gives a black frame.

`LBG_VIZ_SCREENSHOT_AT=<sim seconds>` waits for the episode clock instead of a
frame count (warmup still applies as a floor, and the episode ending also
releases the wait). `LBG_VIZ_TIME_SCALE=<x>` sets the starting time scale. The
two together are how a campaign is captured at chosen moments: a 24-hour episode
at 200x is two minutes of wall clock per frame grabbed, and at 7200x it is
twelve seconds.

The rest are look-tuning knobs, kept because getting the atmosphere to read
correctly took several passes and they are the dials that mattered:

| variable | default | |
|---|---|---|
| `LBG_VIZ_ATMO_DENSITY` | `0.25` | scattering density multiplier |
| `LBG_VIZ_EV100` | `13.0` | camera exposure |
| `LBG_VIZ_SUN` | `-0.34,-0.92,0.20` | sun direction, **ECI** |
| `LBG_VIZ_DIST` | `3.5 * R_E` | initial camera distance, m |
| `LBG_VIZ_NO_ATMOSPHERE` | unset | skip the atmosphere |
| `LBG_VIZ_NO_BLOOM` | unset | skip bloom |
| `LBG_VIZ_CLOSE` | unset | start in the close view (a capture cannot press `Z`) |
| `LBG_VIZ_TIME_SCALE` | `200` | starting time scale |
| `LBG_VIZ_SCREENSHOT_AT` | unset | capture when the episode clock reaches this, s |
| `LBG_VIZ_FPS` | unset | log frame time and FPS every 2 s |

## Frame order

Every system belongs to one of four sets — `Step`, `Sync`, `Camera`, `Overlay` —
chained in `main.rs`, and the label placement runs in `PostUpdate` after
transform propagation. This is not tidiness. Bevy runs `Update` systems in
parallel unless told otherwise, and the app has a strict data dependency: the
environment moves the craft, transforms follow, the camera frames them, and only
then can anything measure the result. Unordered, each stage read the previous
frame's answer and the whole view shimmered. Labels were worse — they project
through the camera's `GlobalTransform`, which does not exist until
`TransformSystems::Propagate`, so in `Update` they were always a frame behind.

Two related smoothness rules, both learned from visible flicker:

- **Do not write a component with the value it already has.** Assigning the same
  `Visibility` or `Text` every frame still marks it changed, and re-layout of a
  label every frame shimmers. Compare first.
- **Do not key what is drawn to something that changes every step.** The orbit
  rings are osculating elements, which move while a craft thrusts; recomputing
  them per frame made them jitter. They refresh on a 0.25 s wall-clock cadence
  and are held in between.

## Two things worth knowing before editing this

**World units are metres, 1:1 with the simulation.** Bevy's `Atmosphere` takes
real planetary radii, so matching the sim's units is what makes the scattering
correct for free. The cost is f32 precision — about 0.8 m at Earth's radius,
invisible at the ranges being viewed. Craft are drawn as fixed-apparent-size
markers rather than to scale. A floating origin is deliberately deferred until
something actually needs metre-level zoom.

**Frames differ.** The simulation is ECI with **z** along the spin axis; Bevy is
y-up. `units::to_render` is the only place that conversion belongs. Getting this
wrong is quiet rather than loud — the first version of the sun direction was
treated as render-space when it was ECI, which simply lit the far side of the
planet and looked plausible enough to miss.

**Bevy's Earth atmosphere is calibrated for a viewer inside it.** Seen from
thousands of km out, the in-scattering saturates and the daylit hemisphere
becomes a featureless milky disc with the continents completely gone. The fix is
`ScatteringMedium::with_density_multiplier`, not the exposure or the
`AtmosphereMode`. Both `AtmosphereMode::Raymarched` and a higher
`sky_max_samples` are also set, and neither alone made any visible difference.
Also note that `Atmosphere`'s on-add hook parks the planet centre at
`-Y * inner_radius`, which is 6378 km wrong when the planet is at the origin.
