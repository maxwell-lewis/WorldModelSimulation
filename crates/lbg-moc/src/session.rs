//! Stateful closed loop for supervisory (live) control.
//!
//! `Session` is the loop body of the original `simulate()` one step at a
//! time, so a supervisor can stop the flight at checkpoints, re-set the
//! controller's tunable knobs and resume. `simulate()` is
//! `Session::new(..)?.run_to_end()`, so a session advanced in any segments
//! without `set_params` is bit-identical to one `simulate()` call
//! (`tests/session.rs`). The Guard object is built once and lives for the
//! whole flight, so any internal Guard state (the hybrid's mode) carries
//! across checkpoints.

use lbg_dynamics::{hcw_discretized, Mat6, Mat6x3, Vec3, Vec6};
use lbg_policies::GuardPolicy;
use nalgebra::DVector;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::{
    arr, build_guard, cbf_project, composite_score, pos, solve_qp, KozInputs, Logs, MocParams,
    MpcBuilder,
};

/// Keys `set_params` accepts: the ten BOUNDS knobs plus waypoint guidance.
/// Everything else (Guard, initial states, d_min, horizon, dt, u_max, the
/// CBF switch) is the pinned scenario and is rejected.
pub const TUNABLE_KEYS: [&str; 12] = [
    "wL_pos",
    "wL_vel",
    "wU",
    "wKOZ",
    "terminal_factor",
    "gammaK",
    "Kkoz",
    "buffer_extra",
    "cbf_k0",
    "cbf_k1",
    "waypoints",
    "wp_radius",
];

/// Sign of the Guard-acceleration term in the ECBF bound.
///
/// The inherited MoC law (Python original and this port) uses `-n.a_G`. Differentiating
/// `h = |r_B - r_G| - d_min` twice gives `h'' ~ n.(u_B - u_G)`, so the derived bound has
/// `+n.a_G`. The default stays the inherited sign, which every recorded flight used and which
/// `tests/python_parity.rs` pins. Setting the environment variable
/// `LBG_MOC_ECBF_GUARD_SIGN=+1` before the first step selects the derived sign, for
/// sensitivity studies only (`moc/live/sign_check.py`).
fn ecbf_guard_sign() -> f64 {
    static SIGN: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *SIGN.get_or_init(|| match std::env::var("LBG_MOC_ECBF_GUARD_SIGN").as_deref() {
        Ok("+1") | Ok("1") => 1.0,
        _ => -1.0,
    })
}

/// Event stops for `advance`. Distance triggers are edge-triggered per step:
/// they fire on the first step whose distance goes from >= R to < R, so a
/// segment that exits and re-enters R still fires, and a distance already
/// below R at the segment start never fires (that would stop every step).
/// A non-positive or NaN radius never fires.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Triggers {
    pub guard_within: Option<f64>,
    pub lady_within: Option<f64>,
    pub stop_on_cbf: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct StopReport {
    pub t: f64,
    pub k: usize,
    /// "start" | "time" | "guard_within" | "lady_within" | "cbf_engaged" | "capture" | "horizon"
    pub reason: String,
    pub x_b: [f64; 6],
    pub x_l: [f64; 6],
    pub x_g: [f64; 6],
    pub d_bl: f64,
    pub d_bg: f64,
    /// Rate the distance shrinks, m/s (> 0 when closing).
    pub closing_bg: f64,
    pub closing_bl: f64,
    pub steps_since_last: usize,
    pub cbf_frac_since_last: f64,
    pub breach_since_last: bool,
    /// Minima over the logged pre-step samples (`simulate`'s score
    /// semantics); the current state is not included. At the start, before
    /// any sample exists, they are the current distances.
    pub d_bl_min: f64,
    pub d_bg_min: f64,
    pub terminal: bool,
}

pub struct Session {
    p: MocParams,
    guard: Box<dyn GuardPolicy>,
    a_d: Mat6,
    b_d: Mat6x3,
    builder: MpcBuilder,
    xb: Vec6,
    xl: Vec6,
    xg: Vec6,
    k: usize,
    n_sim: usize,
    u_prev: Vec3,
    wp_idx: usize,
    captured: bool,
    logs: Logs,
    seg_steps: usize,
    seg_cbf: usize,
    seg_breach: bool,
}

fn make_builder(p: &MocParams, a_d: &Mat6, b_d: &Mat6x3) -> MpcBuilder {
    let qbar = MpcBuilder::qbar_diag(p.Hp, p.wL_pos, p.wL_vel, p.terminal_factor);
    MpcBuilder::new(a_d, b_d, p.Hp, p.Hu, &qbar, p.wU)
}

fn vel(x: &Vec6) -> Vec3 {
    x.fixed_rows::<3>(3).into_owned()
}

fn closing(r: Vec3, v: Vec3) -> f64 {
    let d = r.norm();
    if d > 1e-9 {
        -r.dot(&v) / d
    } else {
        0.0
    }
}

impl Session {
    pub fn new(p: &MocParams, b0: &Vec6, l0: &Vec6, g0: &Vec6) -> Result<Self, String> {
        p.validate()?;
        let guard = build_guard(p)?;
        let (a_d, b_d) = hcw_discretized(p.n_mean_motion(), p.dt);
        let builder = make_builder(p, &a_d, &b_d);
        let mut logs = Logs::default();
        logs.x_b.push(arr(b0));
        logs.x_l.push(arr(l0));
        logs.x_g.push(arr(g0));
        Ok(Self {
            p: p.clone(),
            guard,
            a_d,
            b_d,
            builder,
            xb: *b0,
            xl: *l0,
            xg: *g0,
            k: 0,
            n_sim: p.n_sim(),
            u_prev: Vec3::zeros(),
            wp_idx: 0,
            captured: false,
            logs,
            seg_steps: 0,
            seg_cbf: 0,
            seg_breach: false,
        })
    }

    pub fn t(&self) -> f64 {
        self.k as f64 * self.p.dt
    }

    pub fn terminal(&self) -> bool {
        self.captured || self.k >= self.n_sim
    }

    pub fn captured(&self) -> bool {
        self.captured
    }

    pub fn logs(&self) -> &Logs {
        &self.logs
    }

    pub fn into_logs(self) -> Logs {
        self.logs
    }

    pub fn score(&self) -> f64 {
        composite_score(self.logs.d_bl_min(), self.logs.d_bg_min())
    }

    /// One closed-loop step: the loop body of the original `simulate()`,
    /// operation for operation. Returns whether the ECBF changed the command.
    fn step(&mut self) -> bool {
        let (a_d, b_d) = (self.a_d, self.b_d);
        let p = &self.p;
        let hp = p.Hp;
        let k = self.k;
        let (xb, xl, xg) = (self.xb, self.xl, self.xg);

        // Passive Lady: free-drift prediction over the horizon.
        let mut target = DVector::zeros(6 * hp);
        let mut x = xl;
        for i in 0..hp {
            x = a_d * x;
            target.rows_mut(i * 6, 6).copy_from(&x);
        }

        // Relative waypoints: offset the whole Lady prediction.
        if self.wp_idx < p.waypoints.len() {
            let off = Vec3::from(p.waypoints[self.wp_idx]);
            if (pos(&xb) - (pos(&xl) + off)).norm() < p.wp_radius {
                self.wp_idx += 1;
            }
            if self.wp_idx < p.waypoints.len() {
                let off = Vec3::from(p.waypoints[self.wp_idx]);
                for i in 0..hp {
                    for d in 0..3 {
                        target[i * 6 + d] += off[d];
                    }
                }
            }
        }

        let xg_pred = self.guard.predict_horizon(&xb, &xl, &xg, &a_d, &b_d, hp);
        let d_bg_now = (pos(&xb) - pos(&xg)).norm().max(1e-9);
        let kkoz = if d_bg_now > p.d_min + p.buffer_extra {
            0
        } else {
            p.Kkoz.min(hp)
        };

        let qp = self.builder.build_qp(
            &xb,
            &target,
            p.u_max,
            p.du_max,
            &self.u_prev,
            &KozInputs {
                xg_pred: &xg_pred,
                kkoz,
                dmin: p.d_min,
                gamma_k: p.gammaK,
                w_koz: p.wKOZ,
            },
        );
        let (z, ok) = solve_qp(&qp);
        let mut u_cmd = if ok {
            Vec3::new(z[0], z[1], z[2])
        } else {
            self.logs.qp_failures += 1;
            (pos(&xl) - pos(&xb)).map(|v| {
                1e-3 * if v > 0.0 {
                    1.0
                } else if v < 0.0 {
                    -1.0
                } else {
                    0.0
                }
            })
        };

        // Belt-and-suspenders rate and magnitude limits.
        let du = (u_cmd - self.u_prev).map(|v| v.clamp(-p.du_max, p.du_max));
        u_cmd = (self.u_prev + du).map(|v| v.clamp(-p.u_max, p.u_max));

        // Hard ECBF projection.
        let r_bg = pos(&xb) - pos(&xg);
        let v_bg = xb.fixed_rows::<3>(3) - xg.fixed_rows::<3>(3);
        let d_bg_k = r_bg.norm().max(1e-9);
        let n_hat = r_bg / d_bg_k;
        let h_val = d_bg_k - p.d_min;
        let h_dot = n_hat.dot(&v_bg);
        let a_g = self
            .guard
            .compute_acceleration(&xb, &xl, &xg, k as f64 * p.dt);
        let rhs = ecbf_guard_sign() * n_hat.dot(&a_g) - p.cbf_k1 * h_dot - p.cbf_k0 * h_val;
        let u_safe = if p.use_CBF {
            cbf_project(&u_cmd, &n_hat, rhs, p.u_max)
        } else {
            u_cmd
        };
        let cbf_active = (u_safe - u_cmd).norm() > 1e-6;
        self.logs.cbf_active.push(cbf_active);

        let d_bl_k = (pos(&xb) - pos(&xl)).norm();
        let d_bg_log = (pos(&xb) - pos(&xg)).norm();
        self.logs.d_bl.push(d_bl_k);
        self.logs.d_bg.push(d_bg_log);
        self.logs.u_b.push([u_safe[0], u_safe[1], u_safe[2]]);

        self.xb = a_d * xb + b_d * u_safe;
        self.xl = a_d * xl;
        self.xg = a_d * xg + b_d * a_g;
        self.logs.x_b.push(arr(&self.xb));
        self.logs.x_l.push(arr(&self.xl));
        self.logs.x_g.push(arr(&self.xg));
        self.u_prev = u_safe;
        if d_bg_log < p.d_min {
            self.seg_breach = true;
        }
        self.k += 1;
        if d_bl_k < 1.0 {
            self.captured = true;
        }
        cbf_active
    }

    pub fn run_to_end(&mut self) {
        while !self.terminal() {
            self.step();
        }
    }

    /// Fly until sim time `until_s` (infinite = to the end), an event in
    /// `trig`, capture, or the horizon, whichever comes first. `until_s`
    /// rounds to the nearest step; NaN means "now" (no steps, reason "time").
    pub fn advance(&mut self, until_s: f64, trig: &Triggers) -> StopReport {
        self.seg_steps = 0;
        self.seg_cbf = 0;
        self.seg_breach = false;
        let until_k = if until_s.is_nan() {
            self.k
        } else if until_s == f64::INFINITY {
            self.n_sim
        } else {
            ((until_s / self.p.dt).round().max(0.0) as usize).min(self.n_sim)
        };
        let mut prev_bg = (pos(&self.xb) - pos(&self.xg)).norm();
        let mut prev_bl = (pos(&self.xb) - pos(&self.xl)).norm();
        loop {
            if self.captured {
                return self.report("capture");
            }
            if self.k >= self.n_sim {
                return self.report("horizon");
            }
            if self.k >= until_k {
                return self.report("time");
            }
            let cbf = self.step();
            self.seg_steps += 1;
            if cbf {
                self.seg_cbf += 1;
            }
            if self.captured {
                return self.report("capture");
            }
            let d_bg = (pos(&self.xb) - pos(&self.xg)).norm();
            let d_bl = (pos(&self.xb) - pos(&self.xl)).norm();
            if let Some(r) = trig.guard_within {
                if prev_bg >= r && d_bg < r {
                    return self.report("guard_within");
                }
            }
            if let Some(r) = trig.lady_within {
                if prev_bl >= r && d_bl < r {
                    return self.report("lady_within");
                }
            }
            if trig.stop_on_cbf && cbf {
                return self.report("cbf_engaged");
            }
            prev_bg = d_bg;
            prev_bl = d_bl;
        }
    }

    /// The current state as a report, without stepping.
    pub fn peek(&self) -> StopReport {
        self.report("start")
    }

    fn report(&self, reason: &str) -> StopReport {
        let d_bl = (pos(&self.xb) - pos(&self.xl)).norm();
        let d_bg = (pos(&self.xb) - pos(&self.xg)).norm();
        let (d_bl_min, d_bg_min) = if self.logs.d_bl.is_empty() {
            (d_bl, d_bg)
        } else {
            (self.logs.d_bl_min(), self.logs.d_bg_min())
        };
        StopReport {
            t: self.t(),
            k: self.k,
            reason: reason.to_string(),
            x_b: arr(&self.xb),
            x_l: arr(&self.xl),
            x_g: arr(&self.xg),
            d_bl,
            d_bg,
            closing_bg: closing(pos(&self.xb) - pos(&self.xg), vel(&self.xb) - vel(&self.xg)),
            closing_bl: closing(pos(&self.xb) - pos(&self.xl), vel(&self.xb) - vel(&self.xl)),
            steps_since_last: self.seg_steps,
            cbf_frac_since_last: if self.seg_steps > 0 {
                self.seg_cbf as f64 / self.seg_steps as f64
            } else {
                0.0
            },
            breach_since_last: self.seg_breach,
            d_bl_min,
            d_bg_min,
            terminal: self.terminal(),
        }
    }

    /// Re-set tunable controller knobs mid-flight. All-or-nothing: any
    /// non-tunable key or invalid value rejects the whole call.
    pub fn set_params(&mut self, overrides: &Value) -> Result<(), String> {
        let obj = overrides
            .as_object()
            .ok_or("set_params expects a JSON object")?;
        let mut p = self.p.clone();
        let num = |k: &str, v: &Value| v.as_f64().ok_or_else(|| format!("{k} must be a number"));
        for (k, v) in obj {
            match k.as_str() {
                "wL_pos" => p.wL_pos = num(k, v)?,
                "wL_vel" => p.wL_vel = num(k, v)?,
                "wU" => p.wU = num(k, v)?,
                "wKOZ" => p.wKOZ = num(k, v)?,
                "terminal_factor" => p.terminal_factor = num(k, v)?,
                "gammaK" => p.gammaK = num(k, v)?,
                "Kkoz" => {
                    p.Kkoz = v
                        .as_u64()
                        .ok_or_else(|| "Kkoz must be a non-negative integer".to_string())?
                        as usize
                }
                "buffer_extra" => p.buffer_extra = num(k, v)?,
                "cbf_k0" => p.cbf_k0 = num(k, v)?,
                "cbf_k1" => p.cbf_k1 = num(k, v)?,
                "waypoints" => {
                    p.waypoints =
                        serde_json::from_value(v.clone()).map_err(|e| format!("waypoints: {e}"))?
                }
                "wp_radius" => p.wp_radius = num(k, v)?,
                other => {
                    return Err(format!(
                        "{other} is not a tunable controller parameter (allowed: {})",
                        TUNABLE_KEYS.join(", ")
                    ))
                }
            }
        }
        p.validate()?;
        if ["wL_pos", "wL_vel", "wU", "terminal_factor"]
            .iter()
            .any(|k| obj.contains_key(*k))
        {
            self.builder = make_builder(&p, &self.a_d, &self.b_d);
        }
        if obj.contains_key("waypoints") {
            self.wp_idx = 0;
        }
        self.p = p;
        Ok(())
    }
}
