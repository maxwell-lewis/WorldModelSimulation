//! The whole-planet LBG game.
//!
//! Same three craft and the same win conditions as the local HCW game, but now
//! in ECI over the entire Earth: the Bandit spawns on the far side of the
//! planet and has to fly a real orbital transfer to reach Lady, while staying
//! inside an altitude band, and the Guard defends across that whole distance.
//!
//! The local [`Env`](crate::Env) is untouched and remains the environment the
//! existing world model and planners are trained against.

use lbg_dynamics::{clip3, Vec3, Vec6};
use lbg_orbital::consts::R_E;
use lbg_orbital::elements::{rv_to_coe, Coe};
use lbg_orbital::gravity::GravityModel;
use lbg_orbital::lvlh::LvlhFrame;
use lbg_orbital::propagate::rk4_step;
use lbg_orbital::safety::{altitude, AltitudeLimits, Violation};
use lbg_orbital::{coe_to_rv, perigee_altitude, pos};
use lbg_policies::global::{make_global_guard, GlobalGuardPolicy};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};
use std::f64::consts::{PI, TAU};

use crate::segment_closest;

/// How a global episode ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GlobalOutcome {
    /// Bandit docked with Lady. Bandit wins.
    Capture,
    /// Guard touched the Bandit. Guard wins.
    Intercept,
    /// Bandit dropped below the altitude floor. Bandit loses.
    BanditDeorbit,
    /// Bandit climbed above the altitude ceiling. Bandit loses.
    BanditEscape,
    /// Clock ran out.
    Timeout,
}

impl GlobalOutcome {
    pub fn as_str(&self) -> &'static str {
        match self {
            GlobalOutcome::Capture => "capture",
            GlobalOutcome::Intercept => "intercept",
            GlobalOutcome::BanditDeorbit => "bandit_deorbit",
            GlobalOutcome::BanditEscape => "bandit_escape",
            GlobalOutcome::Timeout => "timeout",
        }
    }
}

/// Initial-condition sampling for the global game.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct GlobalInitConfig {
    /// Lady's circular orbit altitude, km.
    pub lady_alt_km: f64,
    /// Lady's inclination, degrees.
    pub lady_inc_deg: f64,

    /// True-anomaly offset of the Bandit from Lady, degrees. The default range
    /// straddles 180 degrees: genuinely the other side of the world.
    pub bandit_phase_deg: (f64, f64),
    /// Bandit's initial circular altitude range, km.
    pub bandit_alt_km: (f64, f64),
    /// Half-width of the Bandit's inclination offset from Lady's plane, degrees.
    pub bandit_inc_offset_deg: f64,
    /// Half-width of the Bandit's RAAN offset from Lady's plane, degrees.
    pub bandit_raan_offset_deg: f64,

    /// Guard's initial range from Lady, km.
    pub guard_range_km: (f64, f64),
    /// Half-width of the Guard's initial relative velocity, m/s per axis.
    pub guard_vel_max: f64,
}

impl Default for GlobalInitConfig {
    fn default() -> Self {
        Self {
            lady_alt_km: 400.0,
            lady_inc_deg: 51.6,
            bandit_phase_deg: (150.0, 210.0),
            bandit_alt_km: (350.0, 550.0),
            bandit_inc_offset_deg: 2.0,
            bandit_raan_offset_deg: 2.0,
            guard_range_km: (1.0, 20.0),
            guard_vel_max: 0.5,
        }
    }
}

/// Configuration for the global game.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct GlobalEnvConfig {
    /// Integration and control timestep, s.
    pub dt: f64,
    /// Episode clock, s. `None` means `t_max_orbits` of Lady's orbital period.
    pub t_max: Option<f64>,
    /// Episode clock in Lady orbital periods, used when `t_max` is `None`.
    ///
    /// Twelve is not arbitrary. Working off a 180-degree phase gap in LEO is
    /// slow: the drift rate between two orbits is `~1.5 n da/a`, so dropping
    /// from Lady's 400 km all the way to the 200 km floor buys only about
    /// 5.2e-5 rad/s and still needs ~60 000 s to swing half a revolution.
    /// Twelve periods (~18.5 h) is the smallest round clock under which the
    /// floor-limited phasing strategy is actually completable — see the
    /// `phasing_is_feasible_within_the_default_clock` test, which pins this
    /// down so the constant cannot silently drift out from under the scenario.
    pub t_max_orbits: f64,
    /// Include J2 in the true dynamics.
    pub j2: bool,

    /// Per-axis acceleration limit for Bandit and Guard, m/s^2.
    pub u_max: f64,
    /// Per-axis limit for the Guard alone, m/s^2. `None` means "the same as the
    /// Bandit", which is the spec default.
    ///
    /// It exists because symmetric thrust makes the Guard structurally unable to
    /// intercept: two craft with equal authority, one of which is already on a
    /// docking trajectory, cannot be forced together by the other. Measured, the
    /// Guard's closest approach across a bench sweep was 285-1385 m against a
    /// 1 m intercept sphere, with zero intercepts in 36 runs, and tightening its
    /// gains only moved that to 285 m. Whether the Guard is meant to be able to
    /// win is a design question; this is the knob that decides it.
    pub guard_u_max: Option<f64>,
    /// Docking radius, m.
    pub r_capture: f64,
    /// Guard contact radius, m.
    pub r_intercept: f64,
    /// Continuous dwell inside `r_capture` required to count as a dock, s.
    /// Zero restores instantaneous fly-by capture.
    pub dock_time: f64,

    /// Altitude floor, km. Below this the Bandit is lost.
    pub min_altitude_km: f64,
    /// Altitude ceiling, km.
    pub max_altitude_km: f64,
    /// Width of the soft band inside which thrust is filtered, km.
    pub altitude_margin_km: f64,
    /// Restoring acceleration at the hard bound, m/s^2.
    pub altitude_restore_accel: f64,

    /// Global guard policy name, e.g. `"orbital"`.
    pub guard_policy: String,
    /// Parameters for that policy.
    pub guard_params: serde_json::Value,

    pub init: GlobalInitConfig,
}

impl Default for GlobalEnvConfig {
    fn default() -> Self {
        Self {
            // 2 s rather than the local game's 0.2 s: episodes now span hours,
            // and RK4 at 2 s holds LEO energy to better than 1e-9 relative over
            // several orbits. The segment checks keep the 1 m intercept sphere
            // safe at this step size.
            dt: 2.0,
            t_max: None,
            t_max_orbits: 12.0,
            j2: true,
            u_max: 0.05,
            guard_u_max: None,
            r_capture: 25.0,
            r_intercept: 1.0,
            dock_time: 5.0,
            min_altitude_km: 200.0,
            max_altitude_km: 2000.0,
            altitude_margin_km: 50.0,
            altitude_restore_accel: 0.05,
            guard_policy: "orbital".to_string(),
            guard_params: serde_json::json!({}),
            init: GlobalInitConfig::default(),
        }
    }
}

/// One tick of the global game.
#[derive(Debug, Clone)]
pub struct GlobalStepResult {
    pub x_b: Vec6,
    pub x_l: Vec6,
    pub x_g: Vec6,
    pub t: f64,
    /// Guard acceleration actually applied (post clip and altitude filter), ECI.
    pub u_g: Vec3,
    /// Bandit acceleration actually applied (post clip and altitude filter), ECI.
    pub u_b: Vec3,
    pub done: bool,
    pub outcome: Option<GlobalOutcome>,
}

/// The whole-planet environment.
pub struct GlobalEnv {
    pub cfg: GlobalEnvConfig,
    guard: Box<dyn GlobalGuardPolicy>,
    gravity: GravityModel,
    limits: AltitudeLimits,

    pub x_b: Vec6,
    pub x_l: Vec6,
    pub x_g: Vec6,
    pub t: f64,
    pub steps: usize,
    pub done: bool,
    pub outcome: Option<GlobalOutcome>,
    /// Δv per craft (Bandit, Lady, Guard), m/s.
    pub dv: [f64; 3],
    /// Continuous time spent inside the capture sphere, s.
    pub dwell: f64,

    /// Episode clock resolved at reset, s.
    pub t_max: f64,
    max_steps: usize,
}

impl GlobalEnv {
    pub fn new(cfg: GlobalEnvConfig) -> Result<Self, String> {
        if cfg.dt <= 0.0 {
            return Err("dt must be positive".to_string());
        }
        if cfg.min_altitude_km >= cfg.max_altitude_km {
            return Err("min_altitude_km must be below max_altitude_km".to_string());
        }
        let guard = make_global_guard(&cfg.guard_policy, &cfg.guard_params)?;
        let gravity = GravityModel { j2: cfg.j2 };
        let limits = AltitudeLimits {
            min_alt: cfg.min_altitude_km * 1000.0,
            max_alt: cfg.max_altitude_km * 1000.0,
            margin: cfg.altitude_margin_km * 1000.0,
            restore_accel: cfg.altitude_restore_accel,
        };
        Ok(Self {
            cfg,
            guard,
            gravity,
            limits,
            x_b: Vec6::zeros(),
            x_l: Vec6::zeros(),
            x_g: Vec6::zeros(),
            t: 0.0,
            steps: 0,
            done: false,
            outcome: None,
            dv: [0.0; 3],
            dwell: 0.0,
            t_max: 0.0,
            max_steps: 0,
        })
    }

    pub fn guard(&self) -> &dyn GlobalGuardPolicy {
        self.guard.as_ref()
    }

    pub fn limits(&self) -> AltitudeLimits {
        self.limits
    }

    pub fn gravity(&self) -> GravityModel {
        self.gravity
    }

    /// Seeded initial conditions: Lady in a circular orbit, the Bandit on the
    /// far side of the planet, the Guard co-orbital with Lady.
    pub fn reset(&mut self, seed: u64) -> (Vec6, Vec6, Vec6) {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let init = &self.cfg.init;

        let lady_a = R_E + init.lady_alt_km * 1000.0;
        let lady_i = init.lady_inc_deg.to_radians();

        let (x_b, x_l, x_g) = loop {
            let raan = rng.gen_range(0.0..TAU);
            let nu = rng.gen_range(0.0..TAU);
            let lady_coe = Coe::circular(lady_a, lady_i, raan, nu);
            let x_l = coe_to_rv(&lady_coe);

            // Bandit: the other side of the world, with a small plane error so
            // the problem is not exactly coplanar.
            let phase = rng
                .gen_range(init.bandit_phase_deg.0..=init.bandit_phase_deg.1)
                .to_radians();
            let b_alt = rng.gen_range(init.bandit_alt_km.0..=init.bandit_alt_km.1) * 1000.0;
            let di = rng.gen_range(-init.bandit_inc_offset_deg..=init.bandit_inc_offset_deg);
            let dr = rng.gen_range(-init.bandit_raan_offset_deg..=init.bandit_raan_offset_deg);
            let bandit_coe = Coe::circular(
                R_E + b_alt,
                (lady_i + di.to_radians()).clamp(0.0, PI),
                raan + dr.to_radians(),
                nu + phase,
            );
            let x_b = coe_to_rv(&bandit_coe);

            // Guard: co-orbital with Lady, a few km off in a random direction.
            let f = LvlhFrame::from_state(&x_l);
            let dir = sample_unit(&mut rng);
            let range = rng.gen_range(init.guard_range_km.0..=init.guard_range_km.1) * 1000.0;
            let rho = dir * range;
            let rho_dot = Vec3::new(
                rng.gen_range(-init.guard_vel_max..=init.guard_vel_max),
                rng.gen_range(-init.guard_vel_max..=init.guard_vel_max),
                rng.gen_range(-init.guard_vel_max..=init.guard_vel_max),
            );
            let x_g = f.to_eci(&Vec6::new(
                rho[0], rho[1], rho[2], rho_dot[0], rho_dot[1], rho_dot[2],
            ));

            if self.valid_start(&x_b, &x_l, &x_g) {
                break (x_b, x_l, x_g);
            }
        };

        self.x_b = x_b;
        self.x_l = x_l;
        self.x_g = x_g;
        self.t = 0.0;
        self.steps = 0;
        self.done = false;
        self.outcome = None;
        self.dv = [0.0; 3];
        self.dwell = 0.0;

        self.t_max = self
            .cfg
            .t_max
            .unwrap_or_else(|| self.cfg.t_max_orbits * rv_to_coe(&self.x_l).period());
        self.max_steps = (self.t_max / self.cfg.dt).round() as usize;

        // The Guard's mode machine and threat cache must not leak across
        // episodes.
        self.guard.reset();

        (self.x_b, self.x_l, self.x_g)
    }

    /// Reject starts that are already terminal or already illegal.
    fn valid_start(&self, x_b: &Vec6, x_l: &Vec6, x_g: &Vec6) -> bool {
        let peri = perigee_altitude(x_b);
        if peri < self.limits.min_alt || altitude(x_b) > self.limits.max_alt {
            return false;
        }
        // Nothing may start already touching.
        let gb = (pos(x_g) - pos(x_b)).norm();
        let bl = (pos(x_b) - pos(x_l)).norm();
        let gl = (pos(x_g) - pos(x_l)).norm();
        gb > self.cfg.r_intercept * 10.0
            && bl > self.cfg.r_capture * 10.0
            && gl > self.cfg.r_intercept * 10.0
    }

    /// Advance one tick with the agent's (unclipped, ECI) Bandit acceleration.
    pub fn step(&mut self, u_b_raw: &Vec3) -> GlobalStepResult {
        assert!(!self.done, "step() called on finished episode");

        // Guard decides from the current state, then both thrusting craft are
        // clipped and passed through the altitude filter. The filtered command
        // is what is applied, what is reported, and what is billed to the Δv
        // budget: the agent sees what it actually got.
        let u_g_raw = self.guard.accel(&self.x_b, &self.x_l, &self.x_g, self.t);
        let u_g = self
            .limits
            .filter(
                &self.x_g,
                &clip3(&u_g_raw, self.cfg.guard_u_max.unwrap_or(self.cfg.u_max)),
            );
        let u_b = self
            .limits
            .filter(&self.x_b, &clip3(u_b_raw, self.cfg.u_max));

        let prev_b = self.x_b;
        let prev_l = self.x_l;
        let prev_g = self.x_g;

        let zero = Vec3::zeros();
        self.x_b = rk4_step(&prev_b, &u_b, self.cfg.dt, &self.gravity);
        self.x_l = rk4_step(&prev_l, &zero, self.cfg.dt, &self.gravity);
        self.x_g = rk4_step(&prev_g, &u_g, self.cfg.dt, &self.gravity);

        self.dv[0] += u_b.norm() * self.cfg.dt;
        self.dv[2] += u_g.norm() * self.cfg.dt;

        self.t += self.cfg.dt;
        self.steps += 1;

        // Anti-tunneling: check the closest approach along the step, not just at
        // the sample points. A 1 m intercept sphere is far smaller than the
        // per-step motion.
        let cap = segment_closest(
            &(pos(&prev_b) - pos(&prev_l)),
            &(pos(&self.x_b) - pos(&self.x_l)),
        );
        let int = segment_closest(
            &(pos(&prev_g) - pos(&prev_b)),
            &(pos(&self.x_g) - pos(&self.x_b)),
        );

        let intercepted = int.dist < self.cfg.r_intercept;
        let captured = if self.cfg.dock_time <= 0.0 {
            cap.dist < self.cfg.r_capture
        } else {
            // Spheres are convex: both endpoints inside means the whole step
            // stayed inside, so one dt of dwell accrues.
            let inside_prev = (pos(&prev_b) - pos(&prev_l)).norm() < self.cfg.r_capture;
            let inside_now = (pos(&self.x_b) - pos(&self.x_l)).norm() < self.cfg.r_capture;
            self.dwell = if inside_prev && inside_now {
                self.dwell + self.cfg.dt
            } else {
                0.0
            };
            self.dwell + 1e-9 >= self.cfg.dock_time
        };

        let violation = self.limits.violated(&self.x_b);

        // Guard contact breaks an in-progress dock: intercept wins ties.
        let outcome = if intercepted {
            Some(GlobalOutcome::Intercept)
        } else if captured {
            Some(GlobalOutcome::Capture)
        } else {
            match violation {
                Some(Violation::Low) => Some(GlobalOutcome::BanditDeorbit),
                Some(Violation::High) => Some(GlobalOutcome::BanditEscape),
                None if self.steps >= self.max_steps => Some(GlobalOutcome::Timeout),
                None => None,
            }
        };
        if outcome.is_some() {
            self.done = true;
            self.outcome = outcome;
        }

        GlobalStepResult {
            x_b: self.x_b,
            x_l: self.x_l,
            x_g: self.x_g,
            t: self.t,
            u_g,
            u_b,
            done: self.done,
            outcome,
        }
    }

    /// Bandit-to-Lady range, m.
    pub fn range_bl(&self) -> f64 {
        (pos(&self.x_b) - pos(&self.x_l)).norm()
    }

    /// Guard-to-Bandit range, m.
    pub fn range_gb(&self) -> f64 {
        (pos(&self.x_g) - pos(&self.x_b)).norm()
    }

    /// Progress toward a completed dock, in `[0, 1]`. Zero when dwell docking
    /// is disabled.
    pub fn dock_progress(&self) -> f64 {
        if self.cfg.dock_time <= 0.0 {
            0.0
        } else {
            (self.dwell / self.cfg.dock_time).clamp(0.0, 1.0)
        }
    }

    /// Altitudes of (Bandit, Lady, Guard), m.
    pub fn altitudes(&self) -> [f64; 3] {
        [altitude(&self.x_b), altitude(&self.x_l), altitude(&self.x_g)]
    }
}

fn sample_unit(rng: &mut ChaCha8Rng) -> Vec3 {
    loop {
        let v = Vec3::new(
            rng.gen_range(-1.0..1.0),
            rng.gen_range(-1.0..1.0),
            rng.gen_range(-1.0..1.0),
        );
        let n = v.norm();
        if n > 1e-3 && n <= 1.0 {
            return v / n;
        }
    }
}
