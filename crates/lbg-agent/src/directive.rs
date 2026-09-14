//! What the Bandit does between checkpoints.
//!
//! A directive is a controller, evaluated every tick, that returns an ECI
//! acceleration. `GlobalEnv::step` then clips it to `u_max` and passes it
//! through the altitude filter, so a directive may command anything; what it
//! gets is reported back.

use lbg_env::global::GlobalEnv;
use lbg_orbital::Vec3;
use serde::{Deserialize, Serialize};

/// A Bandit maneuver.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Directive {
    /// Zero thrust.
    Coast,
    /// Zero thrust, held deliberately to bank phase. Distinct from `Coast` only
    /// in intent, which the report reads back to the agent.
    Drift,
    /// Drive the semi-major axis to a circular orbit at `alt_km` and hold it.
    PhaseTo { alt_km: f64 },
    /// Burn normal to the orbit plane, nulling the plane error against Lady.
    /// Thrust only fires near the relative node, where a plane change is
    /// cheapest; away from the node the executor coasts.
    PlaneCorrect { max_dv: Option<f64> },
    /// Deliberate off-plan burn along an LVLH-about-Lady direction, to bias the
    /// Guard's threat prediction. The Guard propagates the Bandit under an
    /// *assumed* minimum-time campaign, so a sustained push in a direction that
    /// campaign does not contain moves the closest approach it predicts, and
    /// therefore the bearing it screens.
    Decoy { dir_lvlh: [f64; 3], duration_s: f64 },
    /// Terminal guidance. `advance` rejects this; `handoff` is the only
    /// command that may append it.
    Endgame { params: crate::bandit::LvlhEndgame },
    /// Terminal guidance that *plans* rather than tracks: CEM/MPC over the
    /// learned guard model. Carries the model path so the session replays to
    /// the same trajectory, and a seed because the search is stochastic.
    EndgameModel {
        model: String,
        cfg: crate::worldmodel::ModelEndgameConfig,
        seed: u64,
    },
}

/// A directive's per-episode execution state. Rebuilt from scratch on every
/// replay, which is what keeps replay deterministic.
///
/// `Send + Sync` because the viewer keeps one in a Bevy resource while flying a
/// saved session. Every executor here is a plain struct, so the bound costs
/// nothing.
pub trait Executor: Send + Sync {
    /// Commanded ECI acceleration for this tick, m/s^2.
    fn accel(&mut self, env: &GlobalEnv) -> Vec3;
    /// Has this directive finished the work it set out to do?
    fn burn_complete(&self) -> bool;
}

struct CoastExec;

impl Executor for CoastExec {
    fn accel(&mut self, _env: &GlobalEnv) -> Vec3 {
        Vec3::zeros()
    }
    fn burn_complete(&self) -> bool {
        true
    }
}

/// Continuous transverse altitude servo.
///
/// A low-thrust spiral rather than a Hohmann transfer. For a 400 -> 200 km
/// change the spiral costs 116.0 m/s against Hohmann's 115.7 m/s, and delta-v
/// is not a budgeted resource here — only `u_max` and the clock are. In
/// exchange there is no apsis-alignment timing, no coast arc, and no two-burn
/// state machine.
///
/// **The control law.** Thrust is transverse, and its signed magnitude is one
/// smooth expression combining the two things that must both be true at the
/// end — the right size of orbit, and a round one:
///
/// ```text
/// s = (target_a - a)/a_scale  -  (e/e_scale) * cos(nu)
/// u = u_max * clamp(s, -1, 1)
/// ```
///
/// The first term is the spiral: constant sign, driving `a` at `da/dt = 2u/n`.
/// The second is circularization. From Gauss, `de/dt = 2 u cos(nu) / v`, so a
/// term proportional to `-cos(nu)` makes `de/dt` negative at every point in the
/// orbit, while its own contribution to `da/dt` averages to zero over a
/// revolution — it rounds the orbit off without moving its size.
///
/// That holds while `s` is unsaturated. During the coarse leg `s` clamps to
/// +/-1, the `cos(nu)` modulation is lost, and the term stops actively driving
/// `e` down; there it only bounds the ripple, which is what `e_scale` is sized
/// for below.
///
/// **Why not steer the apsides directly.** That was tried and does not work.
/// Thrust at one apsis moves the opposite one (`dr_p/dt ∝ 1 - cos nu`,
/// `dr_a/dt ∝ 1 + cos nu`), which is exact at the apex but has a `1 - 2/pi`
/// cross-term once smeared over a half orbit. Two failure modes follow: far
/// from target the near apsis races to the target while the far one lags,
/// opening `e` to 0.018 and — on a descent — driving perigee into the soft
/// band, where `AltitudeLimits::filter` pins it and the servo limit-cycles.
/// Near the target the convergence rate is the small difference of two large
/// opposed burns, about 5 km per 1000 s, far too slow for the clock.
///
/// **Why `e_scale` is 0.01 and not smaller.** Bang-bang transverse thrust
/// leaves an osculating eccentricity ripple of `2*u_max/(v*n)` ≈ 0.0115.
/// `e_scale` sets how hard the law fights that ripple; at 0.01 the
/// circularization term is comparable to it, so the ripple is suppressed as it
/// forms rather than frozen in at cutoff. Much smaller and the term dominates
/// the spiral during the coarse leg and stalls the transfer.
struct AltServo {
    /// Desired circular radius, m.
    target_r: f64,
    /// Semi-major-axis error at which the spiral term saturates, m.
    a_scale: f64,
    /// Eccentricity at which the circularization term saturates.
    e_scale: f64,
    /// Arrival band on the semi-major axis, m.
    tol_a: f64,
    /// Arrival band on eccentricity.
    tol_e: f64,
    arrived: bool,
}

impl AltServo {
    fn new(target_r: f64) -> Self {
        Self {
            target_r,
            a_scale: 100_000.0,
            e_scale: 0.01,
            tol_a: 10_000.0,
            tol_e: 2.0e-3,
            arrived: false,
        }
    }
}

impl Executor for AltServo {
    fn accel(&mut self, env: &GlobalEnv) -> Vec3 {
        // Latching: once arrived, stay arrived. Kepler holds a circular orbit,
        // and re-firing on numerical noise would burn the clock.
        if self.arrived {
            return Vec3::zeros();
        }
        let coe = lbg_orbital::rv_to_coe(&env.x_b);
        let a_err = self.target_r - coe.a;
        if a_err.abs() <= self.tol_a && coe.e <= self.tol_e {
            self.arrived = true;
            return Vec3::zeros();
        }
        let th = match lbg_orbital::geometry::transverse_hat(&env.x_b) {
            Some(t) => t,
            None => return Vec3::zeros(),
        };
        let spiral = a_err / self.a_scale;
        let circularize = (coe.e / self.e_scale) * coe.nu.cos();
        let s = (spiral - circularize).clamp(-1.0, 1.0);
        th * (env.cfg.u_max * s)
    }
    fn burn_complete(&self) -> bool {
        self.arrived
    }
}

/// Normal-axis plane correction, gated to the relative node.
///
/// A plane change costs `2 v sin(theta/2)`, minimized where the two orbit
/// planes cross. Firing away from the node buys almost no plane change for the
/// same fuel, so the executor waits.
struct PlaneCorrectExec {
    max_dv: Option<f64>,
    spent_dv: f64,
    done: bool,
}

impl Executor for PlaneCorrectExec {
    fn accel(&mut self, env: &GlobalEnv) -> Vec3 {
        if self.done {
            return Vec3::zeros();
        }
        let h_b = lbg_orbital::pos(&env.x_b).cross(&lbg_orbital::vel(&env.x_b));
        let h_l = lbg_orbital::pos(&env.x_l).cross(&lbg_orbital::vel(&env.x_l));
        if h_b.norm() < 1e-6 || h_l.norm() < 1e-6 {
            return Vec3::zeros();
        }
        let n_b = h_b.normalize();
        let n_l = h_l.normalize();
        let err = n_b.dot(&n_l).clamp(-1.0, 1.0).acos();
        if err < 5.0e-4 {
            // Under 0.03 degrees. Done.
            self.done = true;
            return Vec3::zeros();
        }
        if let Some(cap) = self.max_dv {
            if self.spent_dv >= cap {
                self.done = true;
                return Vec3::zeros();
            }
        }

        // The relative node is where the Bandit's radius is parallel to
        // the plane-difference axis `n_b x n_l`.
        let node_axis = n_b.cross(&n_l);
        if node_axis.norm() < 1e-9 {
            self.done = true;
            return Vec3::zeros();
        }
        let node_hat = node_axis.normalize();
        let r_hat = lbg_orbital::pos(&env.x_b).normalize();
        let at_node = r_hat.dot(&node_hat).abs();
        // Fire within about 25 degrees of the node.
        if at_node < 0.9 {
            return Vec3::zeros();
        }

        // `dir` is the direction, tangent to n_b, that points from the
        // Bandit's normal toward Lady's -- i.e. the direction we want
        // dh_b/dt = r x a to point in. Since a plane rotation requires
        // dh_b/dt to be tangent to n_b (any perturbing accel keeps |h_b|'s
        // rate-of-change orthogonal to h_b to first order), `dir` always
        // lies in the Bandit's *current orbital plane* (it's built to be
        // perpendicular to n_b). Thrusting *along* dir is therefore an
        // in-plane burn: r x (a in-plane) is parallel to n_b, so it only
        // changes |h_b| (orbit shape/energy), never the plane orientation.
        // The actual thrust axis that rotates h_b toward dir is the one
        // solving dh_b/dt = r x a = dir, i.e. a proportional to (dir x
        // r_hat) -- which is the cross-track (normal) direction, exactly
        // what every plane-change burn textbook says to use. At the node
        // this reduces to firing along +/-n_b, with the sign flipping
        // depending on which side Lady's plane leans.
        let dir = (n_l - n_b * n_b.dot(&n_l)).normalize();
        let thrust_dir = dir.cross(&r_hat).normalize();
        let u = thrust_dir * env.cfg.u_max;
        self.spent_dv += env.cfg.u_max * env.cfg.dt;
        u
    }

    fn burn_complete(&self) -> bool {
        self.done
    }
}

struct DecoyExec {
    dir: Vec3,
    duration_s: f64,
    elapsed: f64,
}

impl Executor for DecoyExec {
    fn accel(&mut self, env: &GlobalEnv) -> Vec3 {
        if self.elapsed >= self.duration_s || self.dir.norm() < 1e-9 {
            return Vec3::zeros();
        }
        self.elapsed += env.cfg.dt;
        let f = lbg_orbital::lvlh::LvlhFrame::from_state(&env.x_l);
        f.accel_to_eci(&(self.dir.normalize() * env.cfg.u_max))
    }
    fn burn_complete(&self) -> bool {
        self.elapsed >= self.duration_s
    }
}

struct EndgameExec {
    policy: crate::bandit::LvlhEndgame,
}

/// Model-based terminal guidance.
///
/// The planner is built lazily, on the first tick, because it needs Lady's mean
/// motion — which is a property of the episode, not of the directive, and
/// `executor_for` has no environment to read it from.
struct ModelEndgameExec {
    model: String,
    cfg: crate::worldmodel::ModelEndgameConfig,
    seed: u64,
    policy: Option<crate::worldmodel::ModelEndgame>,
    /// Set once if the model cannot be loaded, so the failure is reported once
    /// rather than every tick.
    failed: bool,
}

impl Executor for ModelEndgameExec {
    fn accel(&mut self, env: &GlobalEnv) -> Vec3 {
        use crate::bandit::BanditPolicy;
        if self.policy.is_none() && !self.failed {
            let a = lbg_orbital::rv_to_coe(&env.x_l).a;
            let n = (lbg_orbital::consts::MU / a.powi(3)).sqrt();
            match crate::worldmodel::GuardNet::load(&self.model)
                .and_then(|net| {
                    crate::worldmodel::ModelEndgame::new(net, n, self.cfg, self.seed)
                })
            {
                Ok(p) => self.policy = Some(p),
                Err(e) => {
                    eprintln!("model endgame unavailable ({e}); coasting");
                    self.failed = true;
                }
            }
        }
        match &self.policy {
            Some(p) => p.accel(&env.x_b, &env.x_l, &env.x_g, env.t),
            None => Vec3::zeros(),
        }
    }
    fn burn_complete(&self) -> bool {
        false
    }
}

impl Executor for EndgameExec {
    fn accel(&mut self, env: &GlobalEnv) -> Vec3 {
        use crate::bandit::BanditPolicy;
        self.policy.accel(&env.x_b, &env.x_l, &env.x_g, env.t)
    }
    fn burn_complete(&self) -> bool {
        false
    }
}

pub fn executor_for(d: &Directive) -> Box<dyn Executor> {
    match d {
        Directive::Coast | Directive::Drift => Box::new(CoastExec),
        Directive::PhaseTo { alt_km } => {
            Box::new(AltServo::new(lbg_orbital::R_E + alt_km * 1000.0))
        }
        Directive::PlaneCorrect { max_dv } => {
            Box::new(PlaneCorrectExec { max_dv: *max_dv, spent_dv: 0.0, done: false })
        }
        Directive::Decoy { dir_lvlh, duration_s } => Box::new(DecoyExec {
            dir: Vec3::new(dir_lvlh[0], dir_lvlh[1], dir_lvlh[2]),
            duration_s: *duration_s,
            elapsed: 0.0,
        }),
        Directive::Endgame { params } => Box::new(EndgameExec { policy: *params }),
        Directive::EndgameModel { model, cfg, seed } => Box::new(ModelEndgameExec {
            model: model.clone(),
            cfg: *cfg,
            seed: *seed,
            policy: None,
            failed: false,
        }),
    }
}
