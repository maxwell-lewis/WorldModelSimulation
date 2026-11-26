//! PyO3 bindings: lets Python training code step the LBG environment
//! directly instead of consuming exported datasets.
//!
//! ```python
//! import lbg
//! env = lbg.Env(guard_policy="lqdg")
//! x_b, x_l, x_g = env.reset(seed=0)
//! step = env.step([0.01, 0.0, 0.0])   # dict with states, u_g, done, outcome
//! ```

use lbg_dynamics::{Vec3, Vec6};
use lbg_env::{Env as RustEnv, EnvConfig, Outcome};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

fn vec6_to_py(v: &Vec6) -> [f64; 6] {
    lbg_env::to_array6(v)
}

fn parse_u(u: Vec<f64>) -> PyResult<Vec3> {
    if u.len() != 3 {
        return Err(PyValueError::new_err(format!(
            "u_b must have 3 components, got {}",
            u.len()
        )));
    }
    Ok(Vec3::new(u[0], u[1], u[2]))
}

fn parse_x6(v: Vec<f64>) -> PyResult<Vec6> {
    if v.len() != 6 {
        return Err(PyValueError::new_err(format!(
            "state must have 6 components, got {}",
            v.len()
        )));
    }
    Ok(Vec6::from_row_slice(&v))
}

fn rel_pos(a: &Vec6, b: &Vec6) -> Vec3 {
    (a.fixed_rows::<3>(0) - b.fixed_rows::<3>(0)).into_owned()
}

fn pos_dist(a: &Vec6, b: &Vec6) -> f64 {
    rel_pos(a, b).norm()
}

/// (min distance, interpolation parameter) of segment p0→p1 to the origin.
fn seg_min(p0: &Vec3, p1: &Vec3) -> (f64, f64) {
    let w = p1 - p0;
    let ww = w.dot(&w);
    let s = if ww > 0.0 {
        (-p0.dot(&w) / ww).clamp(0.0, 1.0)
    } else {
        0.0
    };
    ((p0 + s * w).norm(), s)
}

fn outcome_str(o: Outcome) -> &'static str {
    match o {
        Outcome::Capture => "capture",
        Outcome::Intercept => "intercept",
        Outcome::Timeout => "timeout",
    }
}

/// LBG pursuit-evasion environment (Bandit is the agent; Guard is scripted).
#[pyclass(name = "Env")]
struct PyEnv {
    inner: RustEnv,
}

#[pymethods]
impl PyEnv {
    /// guard_params is a JSON object string, e.g. '{"gamma": 5.0}'.
    #[new]
    #[pyo3(signature = (guard_policy="pd", guard_params=None, r_capture=25.0,
                        dock_time=5.0,
                        r_intercept=1.0, t_max=240.0, u_max=0.05, dt=0.2,
                        altitude_km=400.0, guard_frac_min=0.0, guard_frac_max=0.6,
                        guard_jitter=100.0, bandit_range_min=300.0, bandit_range_max=1800.0,
                        lady_evasion_interval=0.0, lady_evasion_dv=0.0,
                        guard_u_max=0.0, max_separation=2000.0,
                        switch_interval=0.0, switch_pool=None))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        guard_policy: &str,
        guard_params: Option<&str>,
        r_capture: f64,
        dock_time: f64,
        r_intercept: f64,
        t_max: f64,
        u_max: f64,
        dt: f64,
        altitude_km: f64,
        guard_frac_min: f64,
        guard_frac_max: f64,
        guard_jitter: f64,
        bandit_range_min: f64,
        bandit_range_max: f64,
        lady_evasion_interval: f64,
        lady_evasion_dv: f64,
        guard_u_max: f64,
        max_separation: f64,
        switch_interval: f64,
        switch_pool: Option<&str>,
    ) -> PyResult<Self> {
        let params: serde_json::Value = match guard_params {
            Some(s) => serde_json::from_str(s)
                .map_err(|e| PyValueError::new_err(format!("bad guard_params JSON: {e}")))?,
            None => serde_json::json!({}),
        };
        let mut init = lbg_env::InitConfig::default();
        init.guard_frac_min = guard_frac_min;
        init.guard_frac_max = guard_frac_max;
        init.guard_jitter = guard_jitter;
        init.bandit_range_min = bandit_range_min;
        init.bandit_range_max = bandit_range_max;
        init.max_separation = max_separation;
        let cfg = EnvConfig {
            dt,
            altitude_km,
            t_max,
            r_capture,
            dock_time,
            r_intercept,
            u_max,
            // 0.0 = uncapped, matching the lady_evasion_* convention above.
            guard_u_max: (guard_u_max > 0.0).then_some(guard_u_max),
            guard_policy: guard_policy.to_string(),
            guard_params: params,
            init,
            // Both knobs > 0 enable the moving-target Lady (paper config).
            lady_evasion: (lady_evasion_interval > 0.0 && lady_evasion_dv > 0.0).then(|| {
                lbg_env::LadyEvasion {
                    mean_interval: lady_evasion_interval,
                    dv_max: lady_evasion_dv,
                }
            }),
            guard_switches: Vec::new(),
            // 0.0 = off, matching the lady_evasion_* convention above. A
            // router must cope with any guard, so an unspecified pool
            // defaults to the whole registry rather than a single policy.
            guard_switch_random: (switch_interval > 0.0).then(|| lbg_env::SwitchConfig {
                mean_interval: switch_interval,
                pool: match switch_pool {
                    Some(s) => s.split(',').map(|p| p.trim().to_string()).collect(),
                    None => lbg_policies::known_policies()
                        .iter()
                        .map(|p| p.to_string())
                        .collect(),
                },
            }),
        };
        let inner = RustEnv::new(cfg).map_err(PyRuntimeError::new_err)?;
        Ok(Self { inner })
    }

    /// Seeded reset; returns (x_b, x_l, x_g) as 6-element lists.
    fn reset(&mut self, seed: u64) -> ([f64; 6], [f64; 6], [f64; 6]) {
        let (b, l, g) = self.inner.reset(seed);
        (vec6_to_py(&b), vec6_to_py(&l), vec6_to_py(&g))
    }

    /// Advance one tick with the Bandit acceleration (clipped to u_max
    /// inside). Returns a dict: x_b, x_l, x_g, t, u_b, u_g, done, outcome.
    fn step<'py>(&mut self, py: Python<'py>, u_b: Vec<f64>) -> PyResult<Bound<'py, PyDict>> {
        if self.inner.done {
            return Err(PyRuntimeError::new_err(
                "episode finished; call reset() first",
            ));
        }
        let r = self.inner.step(&parse_u(u_b)?);
        let d = PyDict::new(py);
        d.set_item("x_b", vec6_to_py(&r.x_b))?;
        d.set_item("x_l", vec6_to_py(&r.x_l))?;
        d.set_item("x_g", vec6_to_py(&r.x_g))?;
        d.set_item("t", r.t)?;
        d.set_item("u_b", lbg_env::to_array3(&r.u_b))?;
        d.set_item("u_g", lbg_env::to_array3(&r.u_g))?;
        d.set_item("done", r.done)?;
        d.set_item("outcome", r.outcome.map(outcome_str))?;
        d.set_item("dwell", self.inner.dwell)?;
        Ok(d)
    }

    /// Current (x_b, x_l, x_g, t).
    fn state(&self) -> ([f64; 6], [f64; 6], [f64; 6], f64) {
        (
            vec6_to_py(&self.inner.x_b),
            vec6_to_py(&self.inner.x_l),
            vec6_to_py(&self.inner.x_g),
            self.inner.t,
        )
    }

    /// Guard's own horizon prediction from the current state (spec
    /// convention: Bandit frozen, Lady drifts). Returns hp 6-lists.
    fn predict_guard_horizon(&self, hp: usize) -> Vec<[f64; 6]> {
        let (a_d, b_d) = (self.inner.a_d, self.inner.b_d);
        self.inner
            .guard()
            .predict_horizon(
                &self.inner.x_b,
                &self.inner.x_l,
                &self.inner.x_g,
                &a_d,
                &b_d,
                hp,
            )
            .iter()
            .map(vec6_to_py)
            .collect()
    }

    /// Guard parameters + diagnostics as a JSON string.
    fn describe_guard(&self) -> String {
        self.inner.guard().describe().to_string()
    }

    /// Overwrite the episode state (for planning/debugging). Clears
    /// done/outcome and Δv accounting; `t` defaults to 0.
    #[pyo3(signature = (x_b, x_l, x_g, t=0.0))]
    fn set_state(&mut self, x_b: Vec<f64>, x_l: Vec<f64>, x_g: Vec<f64>, t: f64) -> PyResult<()> {
        self.inner.x_b = parse_x6(x_b)?;
        self.inner.x_l = parse_x6(x_l)?;
        self.inner.x_g = parse_x6(x_g)?;
        self.inner.t = t;
        self.inner.steps = 0;
        self.inner.done = false;
        self.inner.outcome = None;
        self.inner.dv = [0.0; 3];
        Ok(())
    }

    /// Ground-truth closed-loop rollout of candidate Bandit action sequences
    /// from the given start state — the true-simulator branch of an MPC/CEM
    /// planner. Guard plays its real policy each step; Lady drifts; the env
    /// itself is NOT mutated.
    ///
    /// `u_seqs`: N candidate sequences, each a list of [ux, uy, uz]
    /// (clipped to u_max inside). Returns one summary dict per candidate:
    /// min_bl / final_bl (Bandit–Lady segment-min and final distance, m),
    /// min_gb (Guard–Bandit segment-min, m), captured_step /
    /// intercepted_step (1-based step of first event, or None). Rollout
    /// stops at the first capture/intercept, mirroring env termination
    /// (same segment checks; simultaneous events → earlier point on the
    /// segment wins, tie → intercept).
    #[pyo3(signature = (x_b, x_l, x_g, u_seqs, t0=0.0))]
    fn simulate_batch<'py>(
        &self,
        py: Python<'py>,
        x_b: Vec<f64>,
        x_l: Vec<f64>,
        x_g: Vec<f64>,
        u_seqs: Vec<Vec<[f64; 3]>>,
        t0: f64,
    ) -> PyResult<Vec<Bound<'py, PyDict>>> {
        let x_b0 = parse_x6(x_b)?;
        let x_l0 = parse_x6(x_l)?;
        let x_g0 = parse_x6(x_g)?;
        let (a_d, b_d) = (self.inner.a_d, self.inner.b_d);
        let cfg = &self.inner.cfg;
        let guard = self.inner.guard();

        let mut out = Vec::with_capacity(u_seqs.len());
        let dock_steps = if cfg.dock_time <= 0.0 {
            0
        } else {
            (cfg.dock_time / cfg.dt).round() as usize
        };
        for seq in &u_seqs {
            let (mut xb, mut xl, mut xg) = (x_b0, x_l0, x_g0);
            let mut t = t0;
            let mut min_bl = pos_dist(&xb, &xl);
            let mut min_gb = pos_dist(&xg, &xb);
            let mut captured: Option<usize> = None;
            let mut intercepted: Option<usize> = None;
            let mut dwell_steps: usize = 0;
            let mut inside_steps: usize = 0;
            let mut inside_prev = pos_dist(&xb, &xl) < cfg.r_capture;
            for (k, u) in seq.iter().enumerate() {
                let u_g = guard.compute_acceleration(&xb, &xl, &xg, t);
                let u_b = lbg_dynamics::clip3(&Vec3::new(u[0], u[1], u[2]), cfg.u_max);
                let (pb, pl, pg) = (xb, xl, xg);
                xb = a_d * pb + b_d * u_b;
                xl = a_d * pl;
                xg = a_d * pg + b_d * u_g;
                t += cfg.dt;

                let cap = seg_min(&rel_pos(&pb, &pl), &rel_pos(&xb, &xl));
                let int = seg_min(&rel_pos(&pg, &pb), &rel_pos(&xg, &xb));
                min_bl = min_bl.min(cap.0);
                min_gb = min_gb.min(int.0);
                let hit_int = int.0 < cfg.r_intercept;
                if hit_int {
                    intercepted = Some(k + 1);
                    break;
                }
                let hit_cap = if dock_steps == 0 {
                    cap.0 < cfg.r_capture // legacy fly-by capture
                } else {
                    // Dwell rule mirroring the env: both endpoints inside
                    // accrues one step; leaving resets.
                    let inside_now = pos_dist(&xb, &xl) < cfg.r_capture;
                    if inside_now {
                        inside_steps += 1;
                    }
                    dwell_steps = if inside_prev && inside_now {
                        dwell_steps + 1
                    } else {
                        0
                    };
                    inside_prev = inside_now;
                    dwell_steps >= dock_steps
                };
                if hit_cap {
                    captured = Some(k + 1);
                    break;
                }
            }
            let d = PyDict::new(py);
            d.set_item("min_bl", min_bl)?;
            d.set_item("min_gb", min_gb)?;
            d.set_item("final_bl", pos_dist(&xb, &xl))?;
            d.set_item(
                "final_vbl",
                (xb.fixed_rows::<3>(3) - xl.fixed_rows::<3>(3)).norm(),
            )?;
            let rr = rel_pos(&xb, &xl);
            let rv = (xb.fixed_rows::<3>(3) - xl.fixed_rows::<3>(3)).into_owned();
            d.set_item("final_rel_r", [rr[0], rr[1], rr[2]])?;
            d.set_item("final_rel_v", [rv[0], rv[1], rv[2]])?;
            d.set_item("captured_step", captured)?;
            d.set_item("intercepted_step", intercepted)?;
            d.set_item("inside_steps", inside_steps)?;
            out.push(d);
        }
        Ok(out)
    }

    /// Δv spent so far (Bandit, Lady, Guard), m/s.
    #[getter]
    fn dv(&self) -> [f64; 3] {
        self.inner.dv
    }

    /// Discretized dynamics A_d (6×6, row-major nested lists).
    #[getter]
    fn a_d(&self) -> Vec<[f64; 6]> {
        (0..6)
            .map(|i| std::array::from_fn(|j| self.inner.a_d[(i, j)]))
            .collect()
    }

    /// Discretized input matrix B_d (6×3, row-major nested lists).
    #[getter]
    fn b_d(&self) -> Vec<[f64; 3]> {
        (0..6)
            .map(|i| std::array::from_fn(|j| self.inner.b_d[(i, j)]))
            .collect()
    }

    #[getter]
    fn done(&self) -> bool {
        self.inner.done
    }

    /// Continuous seconds spent inside the capture sphere so far.
    #[getter]
    fn dwell(&self) -> f64 {
        self.inner.dwell
    }

    #[getter]
    fn t(&self) -> f64 {
        self.inner.t
    }

    #[getter]
    fn steps(&self) -> usize {
        self.inner.steps
    }

    #[getter]
    fn dt(&self) -> f64 {
        self.inner.cfg.dt
    }

    #[getter]
    fn u_max(&self) -> f64 {
        self.inner.cfg.u_max
    }

    /// Name of the guard policy currently flying (changes mid-episode when
    /// switching is enabled).
    #[getter]
    fn active_guard_name(&self) -> &str {
        self.inner.active_guard_name()
    }
}

// ---------------------------------------------------------------------------
// Mixture-of-Claws simulator (lbg-moc): MPC + ECBF Bandit, passive Lady.
// Params cross as JSON so a Python `Params` dataclass maps field-for-field.
// ---------------------------------------------------------------------------

fn moc_params(params_json: &str) -> PyResult<lbg_moc::MocParams> {
    serde_json::from_str(params_json).map_err(|e| PyValueError::new_err(format!("MoC params: {e}")))
}

fn vec3_arg(v: &[f64], what: &str) -> PyResult<Vec3> {
    if v.len() != 3 {
        return Err(PyValueError::new_err(format!("{what} must have 3 elements")));
    }
    Ok(Vec3::new(v[0], v[1], v[2]))
}

fn logs_dict<'py>(py: Python<'py>, logs: &lbg_moc::Logs, score: f64) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("X_B", logs.x_b.clone())?;
    d.set_item("X_L", logs.x_l.clone())?;
    d.set_item("X_G", logs.x_g.clone())?;
    d.set_item("U_B", logs.u_b.clone())?;
    d.set_item("d_BL", logs.d_bl.clone())?;
    d.set_item("d_BG", logs.d_bg.clone())?;
    d.set_item("cbf_active", logs.cbf_active.clone())?;
    d.set_item("qp_failures", logs.qp_failures)?;
    d.set_item("score", score)?;
    Ok(d)
}

fn json_err<E: std::fmt::Display>(e: E) -> PyErr {
    PyValueError::new_err(e.to_string())
}

/// Stateful MoC closed loop for supervisory control: advance to checkpoints,
/// re-set tunable knobs, resume. Reports cross as JSON strings.
#[pyclass(name = "MocSession")]
struct PyMocSession {
    inner: lbg_moc::Session,
}

#[pymethods]
impl PyMocSession {
    #[new]
    fn new(params_json: &str, b0: Vec<f64>, l0: Vec<f64>, g0: Vec<f64>) -> PyResult<Self> {
        let p = moc_params(params_json)?;
        let (b0, l0, g0) = (parse_x6(b0)?, parse_x6(l0)?, parse_x6(g0)?);
        let inner = lbg_moc::Session::new(&p, &b0, &l0, &g0).map_err(PyValueError::new_err)?;
        Ok(Self { inner })
    }

    /// Fly to sim time `until_s` (or an event); returns the stop report JSON.
    #[pyo3(signature = (until_s, triggers_json=None))]
    fn advance(&mut self, until_s: f64, triggers_json: Option<&str>) -> PyResult<String> {
        let trig: lbg_moc::Triggers = match triggers_json {
            Some(s) => serde_json::from_str(s).map_err(json_err)?,
            None => lbg_moc::Triggers::default(),
        };
        serde_json::to_string(&self.inner.advance(until_s, &trig)).map_err(json_err)
    }

    fn peek(&self) -> PyResult<String> {
        serde_json::to_string(&self.inner.peek()).map_err(json_err)
    }

    fn set_params(&mut self, overrides_json: &str) -> PyResult<()> {
        let v: serde_json::Value = serde_json::from_str(overrides_json).map_err(json_err)?;
        self.inner.set_params(&v).map_err(PyValueError::new_err)
    }

    fn logs<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        logs_dict(py, self.inner.logs(), self.inner.score())
    }

    #[getter]
    fn t(&self) -> f64 {
        self.inner.t()
    }

    #[getter]
    fn terminal(&self) -> bool {
        self.inner.terminal()
    }
}

/// Run one MoC closed loop. Returns a dict with X_B/X_L/X_G (lists of
/// 6-vectors), U_B, d_BL, d_BG, cbf_active, qp_failures and score.
#[pyfunction]
fn moc_simulate<'py>(
    py: Python<'py>,
    params_json: &str,
    b0: Vec<f64>,
    l0: Vec<f64>,
    g0: Vec<f64>,
) -> PyResult<Bound<'py, PyDict>> {
    let p = moc_params(params_json)?;
    let (b0, l0, g0) = (parse_x6(b0)?, parse_x6(l0)?, parse_x6(g0)?);
    let (logs, score) = py
        .detach(|| lbg_moc::simulate(&p, &b0, &l0, &g0))
        .map_err(PyValueError::new_err)?;
    logs_dict(py, &logs, score)
}

/// One MPC solve: Lady target stack (6*Hp) and Guard prediction supplied by
/// the caller. Returns dict(z, ok, dim_u, dim_s, x_pred).
#[pyfunction]
fn moc_mpc_step<'py>(
    py: Python<'py>,
    params_json: &str,
    x_b: Vec<f64>,
    target: Vec<f64>,
    xg_pred: Vec<Vec<f64>>,
    u_prev: Vec<f64>,
    kkoz: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let p = moc_params(params_json)?;
    let x_b = parse_x6(x_b)?;
    let xg: Vec<Vec6> = xg_pred.into_iter().map(parse_x6).collect::<PyResult<_>>()?;
    let u_prev = vec3_arg(&u_prev, "u_prev")?;
    let target = nalgebra::DVector::from_vec(target);
    let (z, ok, dim_u, dim_s, x_pred) =
        lbg_moc::mpc_step(&p, &x_b, &target, &xg, &u_prev, kkoz).map_err(PyValueError::new_err)?;
    let d = PyDict::new(py);
    d.set_item("z", z.as_slice().to_vec())?;
    d.set_item("ok", ok)?;
    d.set_item("dim_u", dim_u)?;
    d.set_item("dim_s", dim_s)?;
    d.set_item("x_pred", x_pred.as_slice().to_vec())?;
    Ok(d)
}

/// Exact ECBF projection: min ||u - u_cmd||^2 s.t. n^T u >= rhs, |u_i| <= u_max.
#[pyfunction]
fn moc_cbf_project(u_cmd: Vec<f64>, n_hat: Vec<f64>, rhs: f64, u_max: f64) -> PyResult<[f64; 3]> {
    let u = lbg_moc::cbf_project(&vec3_arg(&u_cmd, "u_cmd")?, &vec3_arg(&n_hat, "n_hat")?, rhs, u_max);
    Ok([u[0], u[1], u[2]])
}

/// Predicted Guard states (Hp of them) for the MoC guard named in params.
#[pyfunction]
fn moc_predict_guard(
    params_json: &str,
    x_b: Vec<f64>,
    x_l: Vec<f64>,
    x_g: Vec<f64>,
) -> PyResult<Vec<[f64; 6]>> {
    let p = moc_params(params_json)?;
    let guard = lbg_moc::build_guard(&p).map_err(PyValueError::new_err)?;
    let (a_d, b_d) = lbg_dynamics::hcw_discretized(p.n_mean_motion(), p.dt);
    let h = guard.predict_horizon(&parse_x6(x_b)?, &parse_x6(x_l)?, &parse_x6(x_g)?, &a_d, &b_d, p.Hp);
    Ok(h.iter().map(vec6_to_py).collect())
}

/// Guard description (gains, gamma_used, ...) for the MoC guard in params.
#[pyfunction]
fn moc_describe_guard(params_json: &str) -> PyResult<String> {
    let p = moc_params(params_json)?;
    let guard = lbg_moc::build_guard(&p).map_err(PyValueError::new_err)?;
    Ok(guard.describe().to_string())
}

/// Commanded Guard accelerations of the MoC guard in params along a recorded
/// trajectory: one guard is built and stepped through the state triples in
/// order (t = k * dt), so stateful laws keep their hysteresis.
#[pyfunction]
fn moc_guard_accels(
    params_json: &str,
    x_b_seq: Vec<Vec<f64>>,
    x_l_seq: Vec<Vec<f64>>,
    x_g_seq: Vec<Vec<f64>>,
) -> PyResult<Vec<[f64; 3]>> {
    let p = moc_params(params_json)?;
    if x_b_seq.len() != x_l_seq.len() || x_b_seq.len() != x_g_seq.len() {
        return Err(PyValueError::new_err("state sequences must have equal length"));
    }
    let guard = lbg_moc::build_guard(&p).map_err(PyValueError::new_err)?;
    let mut out = Vec::with_capacity(x_b_seq.len());
    for (k, ((b, l), g)) in x_b_seq.into_iter().zip(x_l_seq).zip(x_g_seq).enumerate() {
        let u = guard.compute_acceleration(&parse_x6(b)?, &parse_x6(l)?, &parse_x6(g)?, k as f64 * p.dt);
        out.push([u[0], u[1], u[2]]);
    }
    Ok(out)
}

/// ZOH-discretized HCW matrices (A_d 6x6, B_d 6x3) as nested lists.
#[pyfunction]
fn hcw_discretized(n: f64, dt: f64) -> (Vec<[f64; 6]>, Vec<[f64; 3]>) {
    let (a, b) = lbg_dynamics::hcw_discretized(n, dt);
    let a_rows = (0..6).map(|i| [a[(i, 0)], a[(i, 1)], a[(i, 2)], a[(i, 3)], a[(i, 4)], a[(i, 5)]]).collect();
    let b_rows = (0..6).map(|i| [b[(i, 0)], b[(i, 1)], b[(i, 2)]]).collect();
    (a_rows, b_rows)
}

#[pymodule]
fn lbg(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyEnv>()?;
    m.add_class::<PyMocSession>()?;
    m.add_function(wrap_pyfunction!(moc_simulate, m)?)?;
    m.add_function(wrap_pyfunction!(moc_mpc_step, m)?)?;
    m.add_function(wrap_pyfunction!(moc_cbf_project, m)?)?;
    m.add_function(wrap_pyfunction!(moc_predict_guard, m)?)?;
    m.add_function(wrap_pyfunction!(moc_describe_guard, m)?)?;
    m.add_function(wrap_pyfunction!(moc_guard_accels, m)?)?;
    m.add_function(wrap_pyfunction!(hcw_discretized, m)?)?;
    m.add("MOC_GUARD_POLICIES", lbg_policies::moc_policies().to_vec())?;
    m.add("KNOWN_GUARD_POLICIES", lbg_policies::known_policies().to_vec())?;
    Ok(())
}
