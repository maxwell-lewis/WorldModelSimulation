//! LBG game environment: episode loop, termination, seeded initialization,
//! episode records.
//!
//! Step order per tick: Guard computes `u_G` from current states; Bandit's
//! `u_B` comes from the agent (clipped to `u_max`); Lady's `u_L = 0`; all
//! three advance through `(A_d, B_d)` simultaneously. Capture/intercept are
//! checked on the *segment* between consecutive states to avoid tunneling
//! through the small (1 m) intercept sphere.

use lbg_dynamics::{clip3, hcw_discretized, mean_motion, Mat6, Mat6x3, Vec3, Vec6};
use lbg_policies::{make_guard, GuardPolicy};
use rand::Rng;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Outcome {
    Capture,
    Intercept,
    Timeout,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct InitConfig {
    pub lady_pos_max: f64,
    pub lady_vel_max: f64,
    pub bandit_range_min: f64,
    pub bandit_range_max: f64,
    pub bandit_vel_max: f64,
    pub guard_frac_min: f64,
    pub guard_frac_max: f64,
    pub guard_jitter: f64,
    pub guard_vel_max: f64,
    pub max_separation: f64,
}

impl Default for InitConfig {
    fn default() -> Self {
        Self {
            lady_pos_max: 50.0,
            lady_vel_max: 0.05,
            bandit_range_min: 300.0,
            bandit_range_max: 1800.0,
            bandit_vel_max: 0.5,
            guard_frac_min: 0.0,
            guard_frac_max: 0.6,
            guard_jitter: 100.0,
            guard_vel_max: 0.2,
            max_separation: 2000.0,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LadyEvasion {
    pub mean_interval: f64,
    pub dv_max: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GuardSwitch {
    pub t: f64,
    pub policy: String,
    #[serde(default)]
    pub params: serde_json::Value,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SwitchConfig {
    pub mean_interval: f64,
    pub pool: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct EnvConfig {
    pub dt: f64,
    pub altitude_km: f64,
    pub t_max: f64,
    pub r_capture: f64,
    pub dock_time: f64,
    pub r_intercept: f64,
    pub u_max: f64,
    pub guard_u_max: Option<f64>,
    pub guard_policy: String,
    pub guard_params: serde_json::Value,
    #[serde(default)]
    pub guard_switches: Vec<GuardSwitch>,
    #[serde(default)]
    pub guard_switch_random: Option<SwitchConfig>,
    pub init: InitConfig,
    pub lady_evasion: Option<LadyEvasion>,
}

impl Default for EnvConfig {
    fn default() -> Self {
        Self {
            dt: 0.2,
            altitude_km: 400.0,
            t_max: 240.0,
            r_capture: 25.0,
            dock_time: 5.0,
            r_intercept: 1.0,
            u_max: 0.05,
            guard_u_max: None,
            guard_policy: "pd".to_string(),
            guard_params: serde_json::json!({}),
            guard_switches: Vec::new(),
            guard_switch_random: None,
            init: InitConfig::default(),
            lady_evasion: None,
        }
    }
}

impl EnvConfig {
    pub fn wide_10km() -> Self {
        Self {
            t_max: 1800.0,
            r_capture: 1.0,
            dock_time: 5.0,
            guard_u_max: Some(0.05),
            init: InitConfig {
                bandit_range_min: 300.0,
                bandit_range_max: 10_000.0,
                guard_jitter: 500.0,
                max_separation: 10_500.0,
                ..InitConfig::default()
            },
            ..Self::default()
        }
    }
}

#[derive(Debug, Clone)]
pub struct StepResult {
    pub x_b: Vec6,
    pub x_l: Vec6,
    pub x_g: Vec6,
    pub t: f64,
    pub u_g: Vec3,
    pub u_b: Vec3,
    pub done: bool,
    pub outcome: Option<Outcome>,
}

pub struct Env {
    pub cfg: EnvConfig,
    pub a_d: Mat6,
    pub b_d: Mat6x3,
    guards: Vec<Box<dyn GuardPolicy>>,
    switch_times: Vec<f64>,
    realized: Vec<GuardSwitch>,
    guard_idx: usize,
    pub x_b: Vec6,
    pub x_l: Vec6,
    pub x_g: Vec6,
    pub t: f64,
    pub steps: usize,
    max_steps: usize,
    pub done: bool,
    pub outcome: Option<Outcome>,
    pub dv: [f64; 3],
    pub dwell: f64,
    evasion_rng: Option<ChaCha8Rng>,
}

impl Env {
    pub fn new(cfg: EnvConfig) -> Result<Self, String> {
        let n = mean_motion(cfg.altitude_km);
        let (a_d, b_d) = hcw_discretized(n, cfg.dt);
        let mut switches = cfg.guard_switches.clone();
        switches.sort_by(|a, b| a.t.partial_cmp(&b.t).unwrap_or(std::cmp::Ordering::Equal));
        let mut guards: Vec<Box<dyn GuardPolicy>> =
            vec![make_guard(&cfg.guard_policy, &cfg.guard_params)?];
        let mut switch_times = Vec::with_capacity(switches.len());
        for s in &switches {
            guards.push(make_guard(&s.policy, &s.params)?);
            switch_times.push(s.t);
        }
        if let Some(sc) = &cfg.guard_switch_random {
            if !cfg.guard_switches.is_empty() {
                return Err(
                    "guard_switches and guard_switch_random are mutually exclusive: set one or the other, not both"
                        .to_string(),
                );
            }
            if sc.mean_interval <= 0.0 {
                return Err(format!(
                    "guard_switch_random.mean_interval must be > 0.0, got {}",
                    sc.mean_interval
                ));
            }
            if sc.pool.is_empty() {
                return Err("guard_switch_random.pool must not be empty".to_string());
            }
            for name in &sc.pool {
                make_guard(name, &serde_json::json!({}))?;
            }
        }
        let max_steps = (cfg.t_max / cfg.dt).round() as usize;
        Ok(Self {
            cfg,
            a_d,
            b_d,
            guards,
            switch_times,
            realized: Vec::new(),
            guard_idx: 0,
            x_b: Vec6::zeros(),
            x_l: Vec6::zeros(),
            x_g: Vec6::zeros(),
            t: 0.0,
            steps: 0,
            max_steps,
            done: false,
            outcome: None,
            dv: [0.0; 3],
            dwell: 0.0,
            evasion_rng: None,
        })
    }

    pub fn guard(&self) -> &dyn GuardPolicy {
        self.guards[self.guard_idx].as_ref()
    }

    pub fn active_guard_name(&self) -> &str {
        self.guard().name()
    }

    pub fn realized_switches(&self) -> &[GuardSwitch] {
        &self.realized
    }

    pub fn reset(&mut self, seed: u64) -> (Vec6, Vec6, Vec6) {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let ic = self.cfg.init.clone();
        loop {
            let x_l = sample_state(&mut rng, ic.lady_pos_max, ic.lady_vel_max);
            let dir = sample_unit(&mut rng);
            let dist = sample_range(&mut rng, ic.bandit_range_min, ic.bandit_range_max);
            let r_b = x_l.fixed_rows::<3>(0).into_owned() + dist * dir;
            let v_b = sample_vec(&mut rng, ic.bandit_vel_max);
            let x_b = stack(r_b, v_b);
            let frac = sample_range(&mut rng, ic.guard_frac_min, ic.guard_frac_max);
            let r_g = x_l.fixed_rows::<3>(0).into_owned()
                + frac * (r_b - x_l.fixed_rows::<3>(0).into_owned())
                + sample_vec(&mut rng, ic.guard_jitter);
            let v_g = sample_vec(&mut rng, ic.guard_vel_max);
            let x_g = stack(r_g, v_g);

            let d_bl = (pos(&x_b) - pos(&x_l)).norm();
            let d_gb = (pos(&x_g) - pos(&x_b)).norm();
            let d_gl = (pos(&x_g) - pos(&x_l)).norm();
            let ok = d_bl <= ic.max_separation
                && d_gb <= ic.max_separation
                && d_gl <= ic.max_separation
                && d_bl > self.cfg.r_capture
                && d_gb > self.cfg.r_intercept;
            if ok {
                self.x_b = x_b;
                self.x_l = x_l;
                self.x_g = x_g;
                self.t = 0.0;
                self.steps = 0;
                self.done = false;
                self.outcome = None;
                self.dv = [0.0; 3];
                self.dwell = 0.0;
                self.guard_idx = 0;
                self.realized = self.cfg.guard_switches.clone();
                self.realized
                    .sort_by(|a, b| a.t.partial_cmp(&b.t).unwrap_or(std::cmp::Ordering::Equal));
                if let Some(sc) = self.cfg.guard_switch_random.clone() {
                    let mut srng = ChaCha8Rng::seed_from_u64(seed ^ 0x5717_C4ED_0F1E_2D3C);
                    let n_steps = (self.cfg.t_max / self.cfg.dt).round() as usize;
                    let p = self.cfg.dt / sc.mean_interval;
                    let mut bank: Vec<Box<dyn GuardPolicy>> =
                        vec![make_guard(&self.cfg.guard_policy, &self.cfg.guard_params)
                            .expect("validated in Env::new")];
                    let mut times = Vec::new();
                    for k in 1..n_steps {
                        if srng.gen::<f64>() < p {
                            let pick = sc.pool[srng.gen_range(0..sc.pool.len())].clone();
                            let t = k as f64 * self.cfg.dt;
                            bank.push(
                                make_guard(&pick, &serde_json::json!({}))
                                    .expect("pool validated in Env::new"),
                            );
                            times.push(t);
                            self.realized.push(GuardSwitch {
                                t,
                                policy: pick,
                                params: serde_json::json!({}),
                            });
                        }
                    }
                    self.guards = bank;
                    self.switch_times = times;
                }
                self.evasion_rng = self
                    .cfg
                    .lady_evasion
                    .as_ref()
                    .map(|_| ChaCha8Rng::seed_from_u64(seed ^ 0xE7A5_1015_ABCD_EF01));
                return (x_b, x_l, x_g);
            }
        }
    }

    pub fn step(&mut self, u_b_raw: &Vec3) -> StepResult {
        assert!(!self.done, "step() called on finished episode");
        while self.guard_idx < self.switch_times.len()
            && self.t + 1e-9 >= self.switch_times[self.guard_idx]
        {
            self.guard_idx += 1;
        }
        let u_g_raw = self
            .guard()
            .compute_acceleration(&self.x_b, &self.x_l, &self.x_g, self.t);
        let u_g = match self.cfg.guard_u_max {
            Some(cap) => clip3(&u_g_raw, cap),
            None => u_g_raw,
        };
        let u_b = clip3(u_b_raw, self.cfg.u_max);
        let u_l = if let (Some(ev), Some(rng)) =
            (&self.cfg.lady_evasion, self.evasion_rng.as_mut())
        {
            if rng.gen::<f64>() < self.cfg.dt / ev.mean_interval {
                let dir = sample_unit(rng);
                let dv = rng.gen_range(0.0..ev.dv_max);
                dir * (dv / self.cfg.dt)
            } else {
                Vec3::zeros()
            }
        } else {
            Vec3::zeros()
        };

        let prev_b = self.x_b;
        let prev_l = self.x_l;
        let prev_g = self.x_g;

        self.x_b = self.a_d * prev_b + self.b_d * u_b;
        self.x_l = self.a_d * prev_l + self.b_d * u_l;
        self.x_g = self.a_d * prev_g + self.b_d * u_g;

        self.dv[0] += u_b.norm() * self.cfg.dt;
        self.dv[1] += u_l.norm() * self.cfg.dt;
        self.dv[2] += u_g.norm() * self.cfg.dt;

        self.t += self.cfg.dt;
        self.steps += 1;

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
            let inside_prev = (pos(&prev_b) - pos(&prev_l)).norm() < self.cfg.r_capture;
            let inside_now = (pos(&self.x_b) - pos(&self.x_l)).norm() < self.cfg.r_capture;
            self.dwell = if inside_prev && inside_now {
                self.dwell + self.cfg.dt
            } else {
                0.0
            };
            self.dwell + 1e-9 >= self.cfg.dock_time
        };
        let outcome = match (captured, intercepted) {
            (_, true) => Some(Outcome::Intercept),
            (true, false) => Some(Outcome::Capture),
            (false, false) if self.steps >= self.max_steps => Some(Outcome::Timeout),
            _ => None,
        };
        if outcome.is_some() {
            self.done = true;
            self.outcome = outcome;
        }
        StepResult {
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
}

pub(crate) struct Closest {
    pub(crate) dist: f64,
    #[allow(dead_code)]
    pub(crate) s: f64,
}

pub(crate) fn segment_closest(p0: &Vec3, p1: &Vec3) -> Closest {
    let w = p1 - p0;
    let ww = w.dot(&w);
    let s = if ww > 0.0 {
        (-p0.dot(&w) / ww).clamp(0.0, 1.0)
    } else {
        0.0
    };
    Closest {
        dist: (p0 + s * w).norm(),
        s,
    }
}

fn pos(x: &Vec6) -> Vec3 {
    x.fixed_rows::<3>(0).into_owned()
}

fn stack(r: Vec3, v: Vec3) -> Vec6 {
    Vec6::new(r[0], r[1], r[2], v[0], v[1], v[2])
}

fn sample_vec(rng: &mut ChaCha8Rng, half_width: f64) -> Vec3 {
    if half_width <= 0.0 {
        return Vec3::zeros();
    }
    Vec3::new(
        rng.gen_range(-half_width..half_width),
        rng.gen_range(-half_width..half_width),
        rng.gen_range(-half_width..half_width),
    )
}

fn sample_range(rng: &mut ChaCha8Rng, min: f64, max: f64) -> f64 {
    if max > min {
        rng.gen_range(min..max)
    } else {
        min
    }
}

fn sample_unit(rng: &mut ChaCha8Rng) -> Vec3 {
    loop {
        let v = sample_vec(rng, 1.0);
        let n = v.norm();
        if n > 1e-3 && n <= 1.0 {
            return v / n;
        }
    }
}

fn sample_state(rng: &mut ChaCha8Rng, pos_max: f64, vel_max: f64) -> Vec6 {
    stack(sample_vec(rng, pos_max), sample_vec(rng, vel_max))
}


#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StepRecord {
    pub t: f64,
    pub x_b: [f64; 6],
    pub x_l: [f64; 6],
    pub x_g: [f64; 6],
    pub u_b: [f64; 3],
    pub u_g: [f64; 3],
    #[serde(default)]
    pub guard_policy: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EpisodeRecord {
    pub seed: u64,
    pub guard_policy: String,
    #[serde(default)]
    pub guard_switches: Vec<GuardSwitch>,
    pub bandit_policy: String,
    pub outcome: Outcome,
    pub n_steps: usize,
    pub dv: [f64; 3],
    pub steps: Vec<StepRecord>,
}

pub fn to_array6(v: &Vec6) -> [f64; 6] {
    [v[0], v[1], v[2], v[3], v[4], v[5]]
}

pub fn to_array3(v: &Vec3) -> [f64; 3] {
    [v[0], v[1], v[2]]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn env(policy: &str) -> Env {
        Env::new(EnvConfig {
            guard_policy: policy.to_string(),
            ..EnvConfig::default()
        })
        .unwrap()
    }

    #[test]
    fn wide_10km_spawns_inside_its_own_bounds() {
        let cfg = EnvConfig::wide_10km();
        assert_eq!(cfg.t_max, 1800.0);
        assert_eq!(cfg.r_capture, 1.0);
        assert_eq!(cfg.dock_time, 5.0);
        assert_eq!(cfg.guard_u_max, Some(0.05));
        assert_eq!(cfg.dt, 0.2);
        assert_eq!(cfg.r_intercept, 1.0);
        assert_eq!(cfg.init.bandit_range_min, 300.0);
        assert_eq!(cfg.init.bandit_range_max, 10_000.0);
        assert_eq!(cfg.init.guard_jitter, 500.0);
        assert_eq!(cfg.init.max_separation, 10_500.0);

        let mut e = Env::new(EnvConfig::wide_10km()).unwrap();
        let ic = e.cfg.init.clone();
        for seed in 0..1000 {
            let (x_b, x_l, x_g) = e.reset(seed);
            let d_bl = (pos(&x_b) - pos(&x_l)).norm();
            let d_gb = (pos(&x_g) - pos(&x_b)).norm();
            let d_gl = (pos(&x_g) - pos(&x_l)).norm();
            assert!(d_bl <= ic.max_separation, "seed {seed}: d_bl {d_bl}");
            assert!(d_gb <= ic.max_separation, "seed {seed}: d_gb {d_gb}");
            assert!(d_gl <= ic.max_separation, "seed {seed}: d_gl {d_gl}");
            assert!(d_bl >= ic.bandit_range_min - 1e-9, "seed {seed}: d_bl {d_bl}");
            assert!(d_bl <= ic.bandit_range_max + 1e-9, "seed {seed}: d_bl {d_bl}");
            assert!(d_bl > e.cfg.r_capture && d_gb > e.cfg.r_intercept);
        }
    }

    #[test]
    fn wide_10km_clock_permits_the_crossing() {
        let cfg = EnvConfig::wide_10km();
        let n = mean_motion(cfg.altitude_km);
        let (a_d, b_d) = hcw_discretized(n, cfg.dt);

        let mut x_b = Vec6::new(10_000.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        let mut x_l = Vec6::zeros();
        let steps = (cfg.t_max / cfg.dt).round() as usize;
        let mut min_d = f64::INFINITY;

        for _ in 0..steps {
            let rel_r = pos(&x_b) - pos(&x_l);
            let rel_v = x_b.fixed_rows::<3>(3).into_owned() - x_l.fixed_rows::<3>(3).into_owned();
            let d = rel_r.norm();
            min_d = min_d.min(d);
            let v_des = -(2.0 * cfg.u_max * d).sqrt() * (rel_r / d.max(1e-9));
            let u_b = clip3(&(2.0 * (v_des - rel_v)), cfg.u_max);
            x_b = a_d * x_b + b_d * u_b;
            x_l = a_d * x_l;
        }
        assert!(
            min_d < 1.0,
            "10 km crossing did not reach the 1 m capture radius within {} s (best {min_d:.2} m)",
            cfg.t_max
        );
    }

    #[test]
    fn reset_respects_bounds() {
        let mut e = env("pd");
        for seed in 0..50 {
            let (x_b, x_l, x_g) = e.reset(seed);
            let d_bl = (pos(&x_b) - pos(&x_l)).norm();
            let d_gb = (pos(&x_g) - pos(&x_b)).norm();
            let d_gl = (pos(&x_g) - pos(&x_l)).norm();
            assert!(d_bl <= 2000.0 && d_gb <= 2000.0 && d_gl <= 2000.0);
            assert!(d_bl > e.cfg.r_capture && d_gb > e.cfg.r_intercept);
        }
    }

    #[test]
    fn deterministic_reset() {
        let mut e1 = env("pd");
        let mut e2 = env("pd");
        assert_eq!(e1.reset(42), e2.reset(42));
    }

    #[test]
    fn timeout_after_max_steps() {
        let mut e = env("pd");
        e.reset(7);
        let mut last = None;
        for _ in 0..1200 {
            let r = e.step(&Vec3::zeros());
            last = Some(r.clone());
            if r.done {
                break;
            }
        }
        let last = last.unwrap();
        assert!(last.done);
        assert_eq!(e.steps, 1200);
        assert_eq!(last.outcome, Some(Outcome::Timeout));
        assert!((e.t - 240.0).abs() < 1e-9);
    }

    #[test]
    fn segment_check_catches_tunneling() {
        let p0 = Vec3::new(-0.6, 0.05, 0.0);
        let p1 = Vec3::new(0.6, 0.05, 0.0);
        let c = segment_closest(&p0, &p1);
        assert!(p0.norm() > 0.5 && p1.norm() > 0.5);
        assert!(c.dist < 0.1);
        assert!((c.s - 0.5).abs() < 1e-12);
    }

    #[test]
    fn docking_requires_dwell_not_flyby() {
        let mut e = env("pd");
        e.reset(3);
        e.x_b = e.x_l + Vec6::new(10.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        let mut outcome = None;
        let mut steps = 0;
        for _ in 0..40 {
            let r = e.step(&Vec3::zeros());
            steps += 1;
            if let Some(o) = r.outcome {
                outcome = Some(o);
                break;
            }
        }
        assert_eq!(outcome, Some(Outcome::Capture));
        assert!(steps >= 25, "captured after only {steps} steps — fly-by?");
        assert!(e.dwell + 1e-9 >= 5.0);
    }

    #[test]
    fn flyby_does_not_capture() {
        let mut e = env("pd");
        e.reset(3);
        e.x_b = e.x_l + Vec6::new(-30.0, 0.0, 0.0, 15.0, 0.0, 0.0);
        for _ in 0..60 {
            let r = e.step(&Vec3::zeros());
            assert_ne!(r.outcome, Some(Outcome::Capture), "fly-by captured");
            if r.done {
                break;
            }
        }
    }

    #[test]
    fn legacy_flyby_capture_when_dock_time_zero() {
        let mut e = Env::new(EnvConfig {
            guard_policy: "pd".into(),
            dock_time: 0.0,
            ..EnvConfig::default()
        })
        .unwrap();
        e.reset(3);
        e.x_b = e.x_l + Vec6::new(10.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        let r = e.step(&Vec3::zeros());
        assert_eq!(r.outcome, Some(Outcome::Capture));
    }

    #[test]
    fn dv_accounting() {
        let mut e = env("pd");
        e.reset(1);
        let u = Vec3::new(0.05, 0.0, 0.0);
        e.step(&u);
        assert!((e.dv[0] - 0.05 * 0.2).abs() < 1e-15);
        assert_eq!(e.dv[1], 0.0);
    }

    #[test]
    fn evasive_lady_moves_and_is_deterministic() {
        let cfg = EnvConfig {
            guard_policy: "pd".into(),
            lady_evasion: Some(LadyEvasion { mean_interval: 5.0, dv_max: 0.5 }),
            ..EnvConfig::default()
        };
        let run = |seed| {
            let mut e = Env::new(cfg.clone()).unwrap();
            e.reset(seed);
            let ballistic0 = e.x_l;
            let mut xl_ballistic = ballistic0;
            for _ in 0..500 {
                e.step(&Vec3::zeros());
                xl_ballistic = e.a_d * xl_ballistic;
            }
            (e.x_l, xl_ballistic, e.dv[1])
        };
        let (xl_a, ball_a, dv_a) = run(42);
        let (xl_b, _, dv_b) = run(42);
        assert_eq!(xl_a, xl_b);
        assert_eq!(dv_a, dv_b);
        assert!((xl_a - ball_a).norm() > 1.0, "Lady never evaded");
        assert!(dv_a > 0.0);
    }

    #[test]
    fn evasion_off_is_exactly_ballistic() {
        let mut e = env("pd");
        e.reset(42);
        let mut xl = e.x_l;
        for _ in 0..200 {
            e.step(&Vec3::zeros());
            xl = e.a_d * xl;
        }
        assert_eq!(e.x_l, xl);
        assert_eq!(e.dv[1], 0.0);
    }

    #[test]
    fn works_with_all_policies() {
        for p in lbg_policies::known_policies() {
            let mut e = env(p);
            e.reset(11);
            for _ in 0..10 {
                let r = e.step(&Vec3::new(0.01, 0.0, 0.0));
                if r.done {
                    break;
                }
            }
        }
    }

    #[test]
    fn guard_u_max_none_is_inert() {
        let mut e = Env::new(EnvConfig {
            guard_policy: "pd".to_string(),
            guard_u_max: None,
            ..EnvConfig::default()
        })
        .unwrap();
        e.reset(7);
        for _ in 0..200 {
            let expect = e
                .guard()
                .compute_acceleration(&e.x_b, &e.x_l, &e.x_g, e.t);
            let r = e.step(&Vec3::zeros());
            assert_eq!(r.u_g, expect, "uncapped guard action must be the raw policy output");
            if r.done {
                break;
            }
        }
    }

    #[test]
    fn guard_u_max_clips_pd_at_long_range() {
        let init = InitConfig {
            bandit_range_min: 8000.0,
            bandit_range_max: 8000.0,
            max_separation: 10_500.0,
            ..InitConfig::default()
        };
        let base = EnvConfig {
            guard_policy: "pd".to_string(),
            t_max: 60.0,
            init,
            ..EnvConfig::default()
        };

        let mut capped = Env::new(EnvConfig {
            guard_u_max: Some(0.05),
            ..base.clone()
        })
        .unwrap();
        capped.reset(11);
        let mut max_capped: f64 = 0.0;
        for _ in 0..100 {
            let r = capped.step(&Vec3::zeros());
            max_capped = max_capped.max(r.u_g.iter().fold(0.0_f64, |m, &v| m.max(v.abs())));
            if r.done {
                break;
            }
        }
        assert!(
            max_capped <= 0.05 + 1e-12,
            "capped guard exceeded its limit: {max_capped}"
        );

        let mut free = Env::new(EnvConfig {
            guard_u_max: None,
            ..base
        })
        .unwrap();
        free.reset(11);
        let mut max_free: f64 = 0.0;
        for _ in 0..100 {
            let r = free.step(&Vec3::zeros());
            max_free = max_free.max(r.u_g.iter().fold(0.0_f64, |m, &v| m.max(v.abs())));
            if r.done {
                break;
            }
        }
        assert!(
            max_free > 0.05,
            "test is vacuous unless the uncapped PD guard exceeds 0.05: {max_free}"
        );
    }

    #[test]
    fn no_switches_is_inert() {
        let mut e = Env::new(EnvConfig {
            guard_policy: "lqdg".to_string(),
            ..EnvConfig::default()
        })
        .unwrap();
        e.reset(3);
        let reference = make_guard("lqdg", &serde_json::json!({})).unwrap();
        for _ in 0..300 {
            assert_eq!(e.active_guard_name(), "lqdg");
            let expect = reference.compute_acceleration(&e.x_b, &e.x_l, &e.x_g, e.t);
            let r = e.step(&Vec3::new(0.01, 0.0, 0.0));
            assert_eq!(r.u_g, expect, "an empty schedule must not change who acts");
            if r.done {
                break;
            }
        }
    }

    #[test]
    fn scripted_switch_changes_the_control_law() {
        let mut e = Env::new(EnvConfig {
            guard_policy: "pd".to_string(),
            guard_switches: vec![GuardSwitch {
                t: 10.0,
                policy: "lqdg".to_string(),
                params: serde_json::json!({}),
            }],
            ..EnvConfig::default()
        })
        .unwrap();
        e.reset(5);

        let pd = make_guard("pd", &serde_json::json!({})).unwrap();
        while e.t < 9.9 {
            let expect = pd.compute_acceleration(&e.x_b, &e.x_l, &e.x_g, e.t);
            assert_eq!(e.active_guard_name(), "pd");
            let r = e.step(&Vec3::zeros());
            assert_eq!(r.u_g, expect, "pre-switch action must be PD's");
            assert!(!r.done, "episode ended before the switch; pick another seed");
        }
        while e.t < 10.1 {
            e.step(&Vec3::zeros());
        }
        assert_eq!(e.active_guard_name(), "lqdg");

        let lqdg = make_guard("lqdg", &serde_json::json!({})).unwrap();
        let expect = lqdg.compute_acceleration(&e.x_b, &e.x_l, &e.x_g, e.t);
        let r = e.step(&Vec3::zeros());
        assert_eq!(r.u_g, expect, "post-switch action must be LQDG's");
    }

    #[test]
    fn unknown_switch_policy_fails_at_construction() {
        let err = Env::new(EnvConfig {
            guard_switches: vec![GuardSwitch {
                t: 1.0,
                policy: "nonesuch".to_string(),
                params: serde_json::json!({}),
            }],
            ..EnvConfig::default()
        })
        .err()
        .expect("constructing an Env with an unknown switch policy must fail");
        assert!(err.contains("nonesuch"), "{err}");
    }

    fn random_switch_cfg() -> EnvConfig {
        EnvConfig {
            guard_policy: "pd".to_string(),
            guard_switch_random: Some(SwitchConfig {
                mean_interval: 40.0,
                pool: vec![
                    "pd".to_string(),
                    "lqdg".to_string(),
                    "lqdg_defender".to_string(),
                ],
            }),
            ..EnvConfig::default()
        }
    }

    #[test]
    fn random_schedule_is_seeded_and_fires() {
        let mut a = Env::new(random_switch_cfg()).unwrap();
        let mut b = Env::new(random_switch_cfg()).unwrap();
        a.reset(9);
        b.reset(9);
        let ta: Vec<f64> = a.realized_switches().iter().map(|s| s.t).collect();
        let tb: Vec<f64> = b.realized_switches().iter().map(|s| s.t).collect();
        assert_eq!(ta, tb, "the schedule must be a function of the seed alone");
        assert!(
            !ta.is_empty(),
            "a 240 s episode with a 40 s mean interval must switch at least once"
        );

        let mut seen = vec![a.active_guard_name().to_string()];
        for _ in 0..1200 {
            let r = a.step(&Vec3::zeros());
            let n = a.active_guard_name().to_string();
            if seen.last().map(String::as_str) != Some(n.as_str()) {
                seen.push(n);
            }
            if r.done {
                break;
            }
        }
        assert!(seen.len() > 1, "the active guard never changed: {seen:?}");
    }

    #[test]
    fn switching_does_not_perturb_initial_conditions() {
        let mut plain = Env::new(EnvConfig {
            guard_policy: "pd".to_string(),
            ..EnvConfig::default()
        })
        .unwrap();
        let mut switching = Env::new(random_switch_cfg()).unwrap();
        assert_eq!(plain.reset(17), switching.reset(17));
    }

    #[test]
    fn unknown_pool_policy_fails_at_construction() {
        let err = Env::new(EnvConfig {
            guard_switch_random: Some(SwitchConfig {
                mean_interval: 40.0,
                pool: vec!["nonesuch".to_string()],
            }),
            ..EnvConfig::default()
        })
        .err()
        .expect("constructing an Env with an unknown pool policy must fail");
        assert!(err.contains("nonesuch"), "{err}");
    }

    #[test]
    fn scripted_schedule_appears_in_realized_switches() {
        let mut e = Env::new(EnvConfig {
            guard_policy: "pd".to_string(),
            guard_switches: vec![
                GuardSwitch {
                    t: 20.0,
                    policy: "lqdg".to_string(),
                    params: serde_json::json!({}),
                },
                GuardSwitch {
                    t: 5.0,
                    policy: "lqdg_defender".to_string(),
                    params: serde_json::json!({}),
                },
            ],
            ..EnvConfig::default()
        })
        .unwrap();
        e.reset(1);
        let realized = e.realized_switches();
        assert_eq!(realized.len(), 2, "scripted switches must land in realized_switches()");
        assert_eq!(realized[0].t, 5.0);
        assert_eq!(realized[0].policy, "lqdg_defender");
        assert_eq!(realized[1].t, 20.0);
        assert_eq!(realized[1].policy, "lqdg");
    }

    #[test]
    fn scripted_and_random_switches_are_mutually_exclusive() {
        let err = Env::new(EnvConfig {
            guard_policy: "pd".to_string(),
            guard_switches: vec![GuardSwitch {
                t: 10.0,
                policy: "lqdg".to_string(),
                params: serde_json::json!({}),
            }],
            guard_switch_random: Some(SwitchConfig {
                mean_interval: 40.0,
                pool: vec!["pd".to_string()],
            }),
            ..EnvConfig::default()
        })
        .err()
        .expect("constructing an Env with both scripted and random switches must fail");
        assert!(err.contains("guard_switches"), "{err}");
        assert!(err.contains("guard_switch_random"), "{err}");
    }

    #[test]
    fn zero_mean_interval_fails_at_construction() {
        let err = Env::new(EnvConfig {
            guard_policy: "pd".to_string(),
            guard_switch_random: Some(SwitchConfig {
                mean_interval: 0.0,
                pool: vec!["pd".to_string()],
            }),
            ..EnvConfig::default()
        })
        .err()
        .expect("constructing an Env with mean_interval 0.0 must fail");
        assert!(err.contains("mean_interval"), "{err}");
    }
}
