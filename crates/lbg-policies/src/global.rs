//! Guard policies for the global (whole-planet) game.
//!
//! The five existing policies are Hill-frame policies: they consume a relative
//! state that is only meaningful inside the HCW linearization, a box a few tens
//! of km across. Handed a bandit 13 000 km away on the far side of the planet,
//! `u_G = -K_G (x_B - x_G)` saturates the clip and burns the Guard's entire
//! budget flying nowhere useful.
//!
//! So the Guard gets an outer loop. [`OrbitalGuard`] runs a three-mode state
//! machine on the bandit-to-Lady range, station-keeping while the threat is
//! distant, moving to interpose once it commits to an approach, and handing
//! control to the validated HCW policy only in the regime where that policy is
//! actually correct.

use std::sync::Mutex;

use lbg_dynamics::{Vec3, Vec6};
use lbg_orbital::elements::rv_to_coe;
use lbg_orbital::gravity::GravityModel;
use lbg_orbital::lvlh::LvlhFrame;
use lbg_orbital::propagate::rk4_step;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::eta::{rendezvous_eta, EtaEstimate};
use crate::{make_guard, GuardPolicy};

/// A guard that acts in the ECI frame over the whole planet.
pub trait GlobalGuardPolicy: Send + Sync {
    fn name(&self) -> &'static str;
    /// Commanded acceleration in **ECI**, m/s^2. Clipping and the altitude
    /// safety filter are applied by the environment, not here.
    fn accel(&self, x_b: &Vec6, x_l: &Vec6, x_g: &Vec6, t: f64) -> Vec3;
    fn describe(&self) -> Value;
    /// Drop any per-episode internal state. Called by the environment on reset
    /// so mode machines and caches do not leak across episodes. Stateless
    /// policies need not override this.
    fn reset(&self) {}
}

// ---------------------------------------------------------------------------
// LVLH adapter
// ---------------------------------------------------------------------------

/// Runs an existing HCW [`GuardPolicy`] inside the LVLH frame carried by Lady.
///
/// Lady is the reference because she is the asset being defended and she never
/// thrusts, so her orbit is a clean, freely-drifting frame. Valid while all
/// three craft sit within a few tens of km of her.
pub struct LvlhAdapter {
    inner: Box<dyn GuardPolicy>,
}

impl LvlhAdapter {
    pub fn new(inner: Box<dyn GuardPolicy>) -> Self {
        Self { inner }
    }

    pub fn inner(&self) -> &dyn GuardPolicy {
        self.inner.as_ref()
    }

    /// Convert to LVLH about Lady, run the wrapped policy, rotate the result
    /// back into ECI.
    pub fn accel_eci(&self, x_b: &Vec6, x_l: &Vec6, x_g: &Vec6, t: f64) -> Vec3 {
        let f = LvlhFrame::from_state(x_l);
        let rel_b = f.to_lvlh(x_b);
        let rel_l = f.to_lvlh(x_l); // exactly zero by construction
        let rel_g = f.to_lvlh(x_g);
        let u_lvlh = self.inner.compute_acceleration(&rel_b, &rel_l, &rel_g, t);
        f.accel_to_eci(&u_lvlh)
    }
}

impl GlobalGuardPolicy for LvlhAdapter {
    fn name(&self) -> &'static str {
        "lvlh"
    }

    fn accel(&self, x_b: &Vec6, x_l: &Vec6, x_g: &Vec6, t: f64) -> Vec3 {
        self.accel_eci(x_b, x_l, x_g, t)
    }

    fn describe(&self) -> Value {
        json!({ "policy": "lvlh", "inner": self.inner.describe() })
    }
}

// ---------------------------------------------------------------------------
// Orbital guard
// ---------------------------------------------------------------------------

/// Which regime the Guard believes it is in.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum GuardMode {
    /// Threat is far away and slow to arrive. Hold a co-orbital station near
    /// Lady.
    Station,
    /// The Bandit's fastest possible campaign now arrives inside the
    /// anticipation window. Move onto the predicted approach line early, while
    /// there is still time to get there and settle.
    Anticipate,
    /// Threat has committed to an approach. Interpose along the predicted
    /// approach direction.
    Screen,
    /// Threat is inside HCW validity. Hand over to the wrapped Hill-frame guard.
    Engage,
}

impl GuardMode {
    pub fn as_str(&self) -> &'static str {
        match self {
            GuardMode::Station => "station",
            GuardMode::Anticipate => "anticipate",
            GuardMode::Screen => "screen",
            GuardMode::Engage => "engage",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct OrbitalGuardParams {
    /// Name of the Hill-frame policy used in `Engage`.
    pub inner: String,
    /// Parameters forwarded to that policy.
    pub inner_params: Value,

    /// Enter `Engage` below this bandit-to-Lady range, m.
    pub engage_on: f64,
    /// Leave `Engage` above this range, m. Must exceed `engage_on`.
    pub engage_off: f64,
    /// Enter `Screen` below this range, m.
    pub screen_on: f64,
    /// Fall back to `Station` above this range, m. Must exceed `screen_on`.
    pub screen_off: f64,

    /// LVLH offset from Lady held in `Station`, m. Default is 2 km trailing.
    pub station_offset: [f64; 3],
    /// Distance from Lady, along the predicted approach direction, held in
    /// `Screen`, m.
    pub screen_lead: f64,

    /// Enter `Anticipate` when the Bandit's minimum-time campaign arrives
    /// within this many of Lady's orbital periods. Zero disables anticipation
    /// and restores the three-mode machine exactly.
    pub anticipate_on: f64,
    /// Fall back to `Station` once that estimate exceeds this many periods.
    /// Must exceed `anticipate_on` whenever anticipation is enabled.
    pub anticipate_off: f64,
    /// Distance from Lady, along the predicted arrival bearing, held in
    /// `Anticipate`, m. Larger than `screen_lead` because there is time to
    /// cover it.
    pub anticipate_lead: f64,
    /// Drift rings sampled by the arrival-time estimate.
    pub eta_alt_samples: usize,
    /// Bottom of the band the estimate searches, km. This is the *usable*
    /// floor -- the hard floor plus the soft margin -- because a plan targeting
    /// the hard floor gets its thrust rewritten mid-burn.
    pub usable_alt_min_km: f64,
    /// Top of that band, km. Likewise the hard ceiling minus the margin.
    pub usable_alt_max_km: f64,
    /// Thrust the Guard assumes the Bandit has, m/s^2. `None` means "the same
    /// as mine" -- the assumption made explicit rather than accidental.
    pub assumed_bandit_u_max: Option<f64>,

    /// Position gain of the station/screen PD law, s^-2.
    pub kp: f64,
    /// Velocity gain of the station/screen PD law, s^-1.
    pub kv: f64,
    /// Per-axis clip on the station/screen command, m/s^2.
    pub u_clip: f64,

    /// How far ahead to look when predicting the bandit's approach, s.
    /// Zero or negative means one half of Lady's orbital period.
    pub predict_horizon: f64,
    /// Step size of that prediction, s.
    pub predict_dt: f64,
    /// How often the prediction is refreshed, s. The result is cached in
    /// between; recomputing a few hundred RK4 steps at every control tick is
    /// pure waste when the answer moves slowly.
    pub predict_interval: f64,
    /// Include J2 in the threat prediction.
    pub j2: bool,
    /// Propagate the Bandit under its assumed minimum-time thrust profile when
    /// predicting the threat, instead of drifting it ballistically. Setting
    /// this false, together with `anticipate_on: 0.0`, restores the original
    /// three-mode ballistic Guard exactly.
    pub powered_predict: bool,
    /// Cap on the powered prediction horizon, in half-periods of Lady, so a
    /// pathological arrival-time estimate cannot stall a control tick.
    pub max_powered_orbits: f64,
}

impl Default for OrbitalGuardParams {
    fn default() -> Self {
        Self {
            // Denial-first interposition: sentinel holds the Lady->Bandit
            // corridor rather than chasing across open space, which is the
            // right structure for a game where the Bandit must come to Lady.
            // Left empty so that naming a different `inner` is enough to get
            // that policy's own defaults; `global_inner_defaults` supplies the
            // kilometre-scale gains when this stays empty.
            inner: "sentinel".to_string(),
            inner_params: json!({}),
            engage_on: 50_000.0,
            engage_off: 80_000.0,
            screen_on: 300_000.0,
            screen_off: 500_000.0,
            station_offset: [0.0, -2_000.0, 0.0],
            screen_lead: 5_000.0,
            anticipate_on: 3.0,
            anticipate_off: 4.5,
            anticipate_lead: 10_000.0,
            eta_alt_samples: 24,
            usable_alt_min_km: 250.0,
            usable_alt_max_km: 1_950.0,
            assumed_bandit_u_max: None,
            kp: 1.0e-4,
            kv: 2.0e-2,
            u_clip: 0.05,
            predict_horizon: -1.0,
            predict_dt: 30.0,
            predict_interval: 60.0,
            j2: true,
            powered_predict: true,
            max_powered_orbits: 6.0,
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct Prediction {
    /// Simulation time the cached value was computed at.
    t: f64,
    /// Unit approach direction in ECI, from Lady toward where the bandit is
    /// predicted to be at closest approach.
    dir: Vec3,
    /// The same bearing expressed in Lady's LVLH frame, cached at prediction
    /// time because `describe` has no access to her state.
    dir_lvlh: Vec3,
    /// Predicted closest-approach distance, m.
    miss: f64,
    /// Time until that closest approach, s.
    t_go: f64,
    /// Whether anything has been computed yet.
    valid: bool,
}

impl Default for Prediction {
    fn default() -> Self {
        Self {
            t: f64::NEG_INFINITY,
            dir: Vec3::zeros(),
            dir_lvlh: Vec3::zeros(),
            miss: f64::INFINITY,
            t_go: 0.0,
            valid: false,
        }
    }
}

struct GuardState {
    mode: GuardMode,
    pred: Prediction,
    /// Cached arrival-time estimate and the sim time it was taken at. Refreshed
    /// on the same slow clock as `pred`: the answer moves slowly and the mode
    /// machine only needs it to within a minute.
    eta: EtaEstimate,
    eta_t: f64,
}

/// Whole-planet Guard: a mode machine wrapping a Hill-frame policy.
pub struct OrbitalGuard {
    params: OrbitalGuardParams,
    engage: LvlhAdapter,
    gravity: GravityModel,
    state: Mutex<GuardState>,
}

/// Global-scale defaults for an inner policy, used when `inner_params` is left
/// empty. The Hill-frame policies' own defaults are local-game numbers sized
/// for a ~100 m box; `Engage` opens at 50 km and hands them kilometres.
///
/// `sentinel`'s block law is a second-order system `s^2 + kv*s + kp`: these
/// saturate the clip at the 2 km block radius (`kp = u_clip / r_block`) and
/// damp both phases critically (`kv = 2*sqrt(kp)`). Anything not listed here
/// keeps its own defaults.
fn global_inner_defaults(inner: &str) -> Value {
    match inner {
        "sentinel" => json!({
            "r_block": 2_000.0,
            "engage_dist": 8_000.0,
            "kp_block": 2.5e-5,
            "kv_block": 1.0e-2,
            "kp_int": 1.0e-4,
            "kv_int": 2.0e-2,
            "t_go_max": 120.0,
        }),
        _ => json!({}),
    }
}

impl OrbitalGuard {
    pub fn new(params: OrbitalGuardParams) -> Result<Self, String> {
        if params.engage_off <= params.engage_on {
            return Err("engage_off must exceed engage_on".to_string());
        }
        if params.screen_off <= params.screen_on {
            return Err("screen_off must exceed screen_on".to_string());
        }
        if params.screen_on <= params.engage_on {
            return Err("screen_on must exceed engage_on".to_string());
        }
        if params.anticipate_on > 0.0 && params.anticipate_off <= params.anticipate_on {
            return Err("anticipate_off must exceed anticipate_on".to_string());
        }
        if params.usable_alt_max_km <= params.usable_alt_min_km {
            return Err("usable_alt_max_km must exceed usable_alt_min_km".to_string());
        }
        // An empty `inner_params` means "use the scale-appropriate defaults",
        // which is what keeps `{"inner": "lqdg_defender"}` a legal override:
        // one policy's gains are never handed to another.
        let inner_params = if params.inner_params == json!({}) {
            global_inner_defaults(&params.inner)
        } else {
            params.inner_params.clone()
        };
        let inner = make_guard(&params.inner, &inner_params)?;
        let gravity = GravityModel { j2: params.j2 };
        Ok(Self {
            engage: LvlhAdapter::new(inner),
            gravity,
            params,
            state: Mutex::new(GuardState {
                mode: GuardMode::Station,
                pred: Prediction::default(),
                eta: EtaEstimate::unreachable(),
                eta_t: f64::NEG_INFINITY,
            }),
        })
    }

    /// Current mode. Exposed for the HUD and for tests.
    pub fn mode(&self) -> GuardMode {
        self.state.lock().unwrap().mode
    }

    /// The last cached arrival-time estimate. For tests and the HUD.
    pub fn eta(&self) -> EtaEstimate {
        self.state.lock().unwrap().eta
    }

    /// Thrust the Guard assumes the Bandit has.
    fn assumed_u_max(&self) -> f64 {
        self.params.assumed_bandit_u_max.unwrap_or(self.params.u_clip)
    }

    /// Reset the mode machine and drop the cached prediction.
    pub fn reset_state(&self) {
        let mut s = self.state.lock().unwrap();
        s.mode = GuardMode::Station;
        s.pred = Prediction::default();
        s.eta = EtaEstimate::unreachable();
        s.eta_t = f64::NEG_INFINITY;
    }

    /// Mode transition. Range owns both close-in boundaries exactly as before;
    /// the arrival-time estimate owns only the far one, so a Bandit that is
    /// already close is a threat whatever its estimate reads.
    ///
    /// `t_l` is Lady's orbital period, which is what the anticipation
    /// thresholds are expressed in.
    fn next_mode(&self, current: GuardMode, range: f64, eta: f64, t_l: f64) -> GuardMode {
        let p = &self.params;
        let on = p.anticipate_on * t_l;
        let off = p.anticipate_off * t_l;
        // `eta < on` is false for an infinite eta and for `anticipate_on = 0`,
        // which is what makes zero a clean disable.
        let anticipating = eta < on;
        match current {
            GuardMode::Engage => {
                if range > p.engage_off {
                    GuardMode::Screen
                } else {
                    GuardMode::Engage
                }
            }
            GuardMode::Screen => {
                if range < p.engage_on {
                    GuardMode::Engage
                } else if range > p.screen_off {
                    if anticipating {
                        GuardMode::Anticipate
                    } else {
                        GuardMode::Station
                    }
                } else {
                    GuardMode::Screen
                }
            }
            GuardMode::Anticipate => {
                if range < p.engage_on {
                    GuardMode::Engage
                } else if range < p.screen_on {
                    GuardMode::Screen
                } else if eta > off {
                    GuardMode::Station
                } else {
                    GuardMode::Anticipate
                }
            }
            GuardMode::Station => {
                if range < p.engage_on {
                    GuardMode::Engage
                } else if range < p.screen_on {
                    GuardMode::Screen
                } else if anticipating {
                    GuardMode::Anticipate
                } else {
                    GuardMode::Station
                }
            }
        }
    }

    /// Where is the Bandit going to be closest to Lady, and from what
    /// direction?
    ///
    /// Dispatches between the ballistic drift the Guard has always used and a
    /// propagation under the Bandit's assumed minimum-time campaign. The
    /// ballistic version cannot see the Bandit's future thrust, which over a
    /// seventeen-hour phasing campaign means its bearing is the bearing of an
    /// arrival the Bandit does not intend to fly.
    fn predict(&self, x_b: &Vec6, x_l: &Vec6, eta: &EtaEstimate) -> Prediction {
        if self.params.powered_predict && eta.is_reachable() && eta.eta > 0.0 {
            self.predict_powered(x_b, x_l, eta)
        } else {
            self.predict_ballistic(x_b, x_l)
        }
    }

    /// Roll the Bandit forward under gravity plus the thrust profile of the
    /// minimum-time campaign in `eta`: transverse at `u_max` out to the drift
    /// ring, coast, then transverse the other way back onto Lady's ring. This
    /// is the same profile `AltServo` actually flies, so the Guard is
    /// predicting the manoeuvre rather than the drift.
    fn predict_powered(&self, x_b: &Vec6, x_l: &Vec6, eta: &EtaEstimate) -> Prediction {
        let p = &self.params;
        let t_l = rv_to_coe(x_l).period();
        let horizon = eta.eta.clamp(p.predict_dt, 0.5 * t_l * p.max_powered_orbits);
        let steps = ((horizon / p.predict_dt).round() as usize).max(1);
        let u_max = self.assumed_u_max();
        let sign_out = if eta.drift_a >= rv_to_coe(x_b).a { 1.0 } else { -1.0 };

        let zero = Vec3::zeros();
        let mut b = *x_b;
        let mut l = *x_l;
        let mut best = f64::INFINITY;
        let mut best_dir = Vec3::zeros();
        let mut best_t = 0.0;

        for k in 0..=steps {
            let d = Vec3::new(b[0] - l[0], b[1] - l[1], b[2] - l[2]);
            let n = d.norm();
            if n < best {
                best = n;
                best_t = k as f64 * p.predict_dt;
                if n > 1.0 {
                    best_dir = d / n;
                }
            }
            if k < steps {
                let tau = k as f64 * p.predict_dt;
                let s = if tau < eta.t_out {
                    sign_out
                } else if tau < eta.t_out + eta.t_drift {
                    0.0
                } else {
                    -sign_out
                };
                let u_b = if s == 0.0 {
                    zero
                } else {
                    match lbg_orbital::geometry::transverse_hat(&b) {
                        Some(th) => th * (s * u_max),
                        None => zero,
                    }
                };
                b = rk4_step(&b, &u_b, p.predict_dt, &self.gravity);
                l = rk4_step(&l, &zero, p.predict_dt, &self.gravity);
            }
        }

        if best_dir.norm_squared() < 0.5 {
            let d = Vec3::new(x_b[0] - x_l[0], x_b[1] - x_l[1], x_b[2] - x_l[2]);
            if d.norm() > 1.0 {
                best_dir = d.normalize();
            }
        }

        let f = LvlhFrame::from_state(x_l);
        Prediction {
            t: 0.0,
            dir: best_dir,
            dir_lvlh: f.accel_to_lvlh(&best_dir),
            miss: best,
            t_go: best_t,
            valid: true,
        }
    }

    /// Both craft are drifted forward under gravity alone. That deliberately
    /// ignores the bandit's future thrust — the Guard cannot know it — but it is
    /// enough to tell which side of Lady the threat is arriving from, which is
    /// all `Screen` needs.
    fn predict_ballistic(&self, x_b: &Vec6, x_l: &Vec6) -> Prediction {
        let p = &self.params;
        let horizon = if p.predict_horizon > 0.0 {
            p.predict_horizon
        } else {
            0.5 * rv_to_coe(x_l).period()
        };
        let steps = ((horizon / p.predict_dt).round() as usize).max(1);

        let zero = Vec3::zeros();
        let mut b = *x_b;
        let mut l = *x_l;
        let mut best = f64::INFINITY;
        let mut best_dir = Vec3::zeros();
        let mut best_t = 0.0;

        for k in 0..=steps {
            let d = Vec3::new(b[0] - l[0], b[1] - l[1], b[2] - l[2]);
            let n = d.norm();
            if n < best {
                best = n;
                best_t = k as f64 * p.predict_dt;
                if n > 1.0 {
                    best_dir = d / n;
                }
            }
            if k < steps {
                b = rk4_step(&b, &zero, p.predict_dt, &self.gravity);
                l = rk4_step(&l, &zero, p.predict_dt, &self.gravity);
            }
        }

        // Degenerate prediction (dead-on collision course, or the bandit is
        // already on top of Lady): fall back to the current bearing.
        if best_dir.norm_squared() < 0.5 {
            let d = Vec3::new(x_b[0] - x_l[0], x_b[1] - x_l[1], x_b[2] - x_l[2]);
            if d.norm() > 1.0 {
                best_dir = d.normalize();
            }
        }

        let f = LvlhFrame::from_state(x_l);
        Prediction {
            t: 0.0,
            dir: best_dir,
            dir_lvlh: f.accel_to_lvlh(&best_dir),
            miss: best,
            t_go: best_t,
            valid: true,
        }
    }

    /// PD tracking of an LVLH target point, expressed back in ECI.
    fn track_lvlh_point(&self, f: &LvlhFrame, x_g: &Vec6, rho_target: &Vec3) -> Vec3 {
        let rel = f.to_lvlh(x_g);
        let rho = Vec3::new(rel[0], rel[1], rel[2]);
        let rho_dot = Vec3::new(rel[3], rel[4], rel[5]);
        let u = self.params.kp * (rho_target - rho) - self.params.kv * rho_dot;
        f.accel_to_eci(&lbg_dynamics::clip3(&u, self.params.u_clip))
    }
}

impl GlobalGuardPolicy for OrbitalGuard {
    fn name(&self) -> &'static str {
        "orbital"
    }

    fn accel(&self, x_b: &Vec6, x_l: &Vec6, x_g: &Vec6, t: f64) -> Vec3 {
        let range = Vec3::new(x_b[0] - x_l[0], x_b[1] - x_l[1], x_b[2] - x_l[2]).norm();
        let t_l = rv_to_coe(x_l).period();

        let (mode, pred) = {
            let mut s = self.state.lock().unwrap();

            // The arrival-time estimate refreshes on its own slow clock, and
            // the mode machine reads it, so it must be updated first. `eta_t`
            // starts at negative infinity, so the first call always refreshes;
            // `t` running backwards (an episode reset) forces one too.
            let eta_stale =
                t < s.eta_t || (t - s.eta_t) >= self.params.predict_interval;
            if eta_stale {
                s.eta = rendezvous_eta(
                    x_b,
                    x_l,
                    self.assumed_u_max(),
                    lbg_orbital::consts::R_E + self.params.usable_alt_min_km * 1000.0,
                    lbg_orbital::consts::R_E + self.params.usable_alt_max_km * 1000.0,
                    self.params.eta_alt_samples,
                );
                s.eta_t = t;
            }

            s.mode = self.next_mode(s.mode, range, s.eta.eta, t_l);

            // Refresh the threat prediction on its own slower clock. `t` running
            // backwards (an episode reset) also forces a refresh.
            let stale = !s.pred.valid
                || t < s.pred.t
                || (t - s.pred.t) >= self.params.predict_interval;
            if stale && s.mode != GuardMode::Engage {
                let eta = s.eta;
                let mut p = self.predict(x_b, x_l, &eta);
                p.t = t;
                s.pred = p;
            }
            (s.mode, s.pred)
        };

        let f = LvlhFrame::from_state(x_l);
        match mode {
            GuardMode::Engage => self.engage.accel_eci(x_b, x_l, x_g, t),
            GuardMode::Station => {
                let o = self.params.station_offset;
                self.track_lvlh_point(&f, x_g, &Vec3::new(o[0], o[1], o[2]))
            }
            GuardMode::Anticipate | GuardMode::Screen => {
                // Sit between Lady and where the threat is coming from. The
                // only difference between the two modes is how far out that
                // point sits: in `Anticipate` there are hours to cover the
                // distance, in `Screen` there are minutes.
                let lead = if mode == GuardMode::Anticipate {
                    self.params.anticipate_lead
                } else {
                    self.params.screen_lead
                };
                let rho_target = if pred.valid && pred.dir.norm_squared() > 0.5 {
                    f.accel_to_lvlh(&pred.dir) * lead
                } else {
                    let o = self.params.station_offset;
                    Vec3::new(o[0], o[1], o[2])
                };
                self.track_lvlh_point(&f, x_g, &rho_target)
            }
        }
    }

    fn describe(&self) -> Value {
        let s = self.state.lock().unwrap();
        // Thresholds are stored in periods; report them in seconds too, using
        // the nominal 400 km period, so a reader does not have to convert.
        let t_l = lbg_orbital::consts::period(lbg_orbital::consts::R_E + 400_000.0);
        json!({
            "policy": "orbital",
            "mode": s.mode.as_str(),
            "predicted_miss_m": if s.pred.valid { Value::from(s.pred.miss) } else { Value::Null },
            "predicted_t_go_s": if s.pred.valid { Value::from(s.pred.t_go) } else { Value::Null },
            "predicted_dir_eci": [s.pred.dir[0], s.pred.dir[1], s.pred.dir[2]],
            "predicted_dir_lvlh": [s.pred.dir_lvlh[0], s.pred.dir_lvlh[1], s.pred.dir_lvlh[2]],
            "eta_s": if s.eta.is_reachable() { Value::from(s.eta.eta) } else { Value::Null },
            "eta_drift_alt_km": if s.eta.is_reachable() {
                Value::from((s.eta.drift_a - lbg_orbital::consts::R_E) / 1000.0)
            } else {
                Value::Null
            },
            "eta_legs_s": {
                "out": s.eta.t_out, "drift": s.eta.t_drift, "back": s.eta.t_back,
            },
            "thresholds": {
                "engage_on": self.params.engage_on,
                "engage_off": self.params.engage_off,
                "screen_on": self.params.screen_on,
                "screen_off": self.params.screen_off,
                "anticipate_on_orbits": self.params.anticipate_on,
                "anticipate_off_orbits": self.params.anticipate_off,
                "anticipate_on_s": self.params.anticipate_on * t_l,
                "anticipate_off_s": self.params.anticipate_off * t_l,
            },
            "station_offset": self.params.station_offset,
            "screen_lead": self.params.screen_lead,
            "anticipate_lead": self.params.anticipate_lead,
            "powered_predict": self.params.powered_predict,
            "inner": self.engage.inner().describe(),
        })
    }

    fn reset(&self) {
        self.reset_state();
    }
}

// ---------------------------------------------------------------------------
// Registry
// ---------------------------------------------------------------------------

/// Name -> constructor for global guards.
///
/// - `"orbital"` — the three-mode planet-scale guard. `params` are
///   [`OrbitalGuardParams`]; `inner` selects the Hill-frame policy it hands over
///   to in `Engage`.
/// - `"lvlh:<inner>"` — raw pass-through of a Hill-frame policy with no mode
///   machine. Only sensible for debugging or for scenarios that start close in.
pub fn make_global_guard(
    name: &str,
    params: &Value,
) -> Result<Box<dyn GlobalGuardPolicy>, String> {
    if let Some(inner) = name.strip_prefix("lvlh:") {
        return Ok(Box::new(LvlhAdapter::new(make_guard(inner, params)?)));
    }
    match name {
        "orbital" => {
            let p: OrbitalGuardParams =
                serde_json::from_value(params.clone()).map_err(|e| e.to_string())?;
            Ok(Box::new(OrbitalGuard::new(p)?))
        }
        other => Err(format!(
            "unknown global guard {other:?}; known: orbital, lvlh:<{}>",
            crate::known_policies().join("|")
        )),
    }
}

pub fn known_global_policies() -> &'static [&'static str] {
    &["orbital", "lvlh:pd", "lvlh:lqdg", "lvlh:lqdg_defender", "lvlh:sentinel", "lvlh:lqdg_hybrid"]
}
