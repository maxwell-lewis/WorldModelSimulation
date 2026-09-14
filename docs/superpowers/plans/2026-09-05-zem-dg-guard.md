# ZEM-DG Guard Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a sixth Guard policy `zem_dg` (zero-effort-miss differential game), regenerate the wide-10 km corpus with all six guards, retrain the physics-informed world model and the mixture-of-experts router, and publish a 3D replay of the best Bandit run against it.

**Architecture:** `zem_dg` is a stateless feedback law in `crates/lbg-policies`, implementing the `GuardPolicy` trait like every other policy. It reads the CW state-transition blocks out of `lbg_dynamics::cw_stm` — the single source of truth for those matrices — evaluated at a state-dependent time-to-go, and commands bang-bang thrust along the gradient of the terminal miss. Everything downstream (rollout generation, dataset one-hot width, world model, router sigma table) widens from five experts to six.

**Tech Stack:** Rust (nalgebra 0.33, serde), Python 3 (PyTorch, numpy) in `train/`, the `lbg` PyO3 module for the environment.

## Global Constraints

- State is a 6-vector `[rx, ry, rz, vx, vy, vz]`, metres and m/s, LVLH.
- `dt = 0.2 s`; reference orbit 400 km; `mean_motion(400.0)`.
- CW matrices are built in exactly one place: `lbg_dynamics::cw_stm` / `hcw_discretized`. Do not rewrite them.
- `predict_horizon` convention, fixed by spec: Bandit FROZEN, Lady drifts freely under `A_d`, Guard rolls its own feedback forward.
- The policy is Lady-blind. It reads `x_l` only to satisfy the trait signature.
- Command norm is exactly `rho`; the policy does not clip internally.
- `cargo` is not on the default PATH. Every cargo command must be prefixed with `export PATH="$HOME/.cargo/bin:$PATH"`.
- Python training commands run from the `train/` directory.
- Checkpoints trained against a shorter `GUARD_POLICIES` list cannot be loaded against the six-way list. New checkpoint name: `checkpoints/v2_guard6.pt`.

---

## File Structure

| File | Responsibility |
|---|---|
| `crates/lbg-policies/src/zem_dg.rs` | **Create.** `ZemDgParams`, `ZemDgGuard`, the ZEM law, `GuardPolicy` impl, unit tests. |
| `crates/lbg-policies/src/lib.rs` | **Modify.** Declare the module, re-export, add the `make_guard` arm and the `known_policies()` entry. |
| `train/dataset.py` | **Modify.** `GUARD_POLICIES` grows to six. |
| `docs/superpowers/specs/2026-09-05-zem-dg-guard-design.md` | Reference spec. Read it before Task 1. |

Data and checkpoint artifacts produced (not committed): `data_wide10k/`, `data_wide10k_eval/`, `checkpoints/v2_guard6.pt`, `checkpoints/router_sigma6.json`, `train/replay_zem_dg.json`.

---

### Task 1: The `zem_dg` policy

**Files:**
- Create: `crates/lbg-policies/src/zem_dg.rs`
- Modify: `crates/lbg-policies/src/lib.rs`

**Interfaces:**
- Consumes: `lbg_dynamics::{cw_stm, mean_motion, Mat6, Mat6x3, Vec3, Vec6}`; `crate::GuardPolicy`.
- Produces: `pub struct ZemDgParams` (serde `Deserialize`, `#[serde(default, deny_unknown_fields)]`) with fields `rho: f64`, `altitude_km: f64`, `n_mean_motion: Option<f64>`, `cap_t_go: bool`, `closing_eps: f64`; and `pub struct ZemDgGuard` with `pub fn new(params: ZemDgParams) -> Result<Self, String>`. Registry name is the string `"zem_dg"`.

- [ ] **Step 1: Write the module with its failing tests**

Create `crates/lbg-policies/src/zem_dg.rs` containing only the tests plus stub types, so the tests compile and fail. Write the whole file as below but with the body of `law` replaced by `unimplemented!()`.

- [ ] **Step 2: Write the real file**

Full content of `crates/lbg-policies/src/zem_dg.rs`:

```rust
//! ZEM-DG Guard — zero-effort-miss differential-game pursuit (original design,
//! no Python reference; validated behaviourally, not against fixtures).
//!
//! The Guard plays a pursuit differential game against the Bandit alone; Lady
//! is not consulted. Let `dr = r_B - r_G`, `dv = v_B - v_G`. The zero-effort
//! miss is the relative position that would obtain at `t_go` if neither craft
//! thrusted again — under Clohessy-Wiltshire drift that is
//! `ZEM = Φ_rr(t_go) dr + Φ_rv(t_go) dv`, where `Φ_rr` and `Φ_rv` are the
//! position-position and position-velocity blocks of the CW state transition
//! matrix. The terminal miss is driven by the Guard's acceleration through
//! `Φ_rv`, so `∂|ZEM|²/∂u ∝ Φ_rvᵀ ZEM` and the maximum-principle solution is
//! bang-bang at full authority along that gradient.
//!
//! `t_go` is a closed-form estimate: range over closing speed while closing,
//! otherwise the bang-bang time `sqrt(2 d / ρ)` needed to null the range at
//! full thrust.
//!
//! **`cap_t_go`** (default `true`, a deliberate deviation from the reference
//! snippet) also caps the closing-branch estimate at that bang-bang time. A
//! barely-closing 10 km geometry otherwise yields `t_go ~ 1e7 s`, hence
//! `n·t_go ~ 1e4 rad`, and the CW STM returns a meaningless oscillation. The
//! cap is a no-op in the fallback branch, where the two are equal by
//! construction. Set it to `false` for the literal reference behaviour.

use lbg_dynamics::{cw_stm, mean_motion, Mat6, Mat6x3, Vec3, Vec6};
use serde::Deserialize;

use crate::GuardPolicy;

#[derive(Debug, Clone, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ZemDgParams {
    /// Commanded acceleration magnitude, m/s². The command norm is exactly
    /// this, so every axis is bounded by it and an elementwise clip at the
    /// same value would be a no-op.
    pub rho: f64,
    pub altitude_km: f64,
    /// Explicit mean motion; overrides `altitude_km` when set.
    pub n_mean_motion: Option<f64>,
    /// Cap `t_go` at the bang-bang time. See the module docs.
    pub cap_t_go: bool,
    /// Closing-speed threshold, m/s, below which the bang-bang estimate is
    /// used instead of range-over-closing-rate.
    pub closing_eps: f64,
}

impl Default for ZemDgParams {
    fn default() -> Self {
        Self {
            rho: 0.05,
            altitude_km: 400.0,
            n_mean_motion: None,
            cap_t_go: true,
            closing_eps: 1.0e-3,
        }
    }
}

pub struct ZemDgGuard {
    p: ZemDgParams,
    n: f64,
}

impl ZemDgGuard {
    pub fn new(params: ZemDgParams) -> Result<Self, String> {
        if !(params.rho > 0.0) {
            return Err(format!("zem_dg: rho must be > 0, got {}", params.rho));
        }
        if !(params.closing_eps > 0.0) {
            return Err(format!(
                "zem_dg: closing_eps must be > 0, got {}",
                params.closing_eps
            ));
        }
        let n = params
            .n_mean_motion
            .unwrap_or_else(|| mean_motion(params.altitude_km));
        if !(n > 0.0) {
            return Err(format!("zem_dg: mean motion must be > 0, got {n}"));
        }
        Ok(Self { p: params, n })
    }

    /// Time-to-go estimate, exposed for tests.
    fn t_go(&self, d: f64, closing: f64) -> f64 {
        let t_bang = (2.0 * d / self.p.rho).sqrt();
        let t = if closing > self.p.closing_eps {
            d / closing
        } else {
            t_bang
        };
        if self.p.cap_t_go {
            t.min(t_bang)
        } else {
            t
        }
    }

    fn law(&self, x_b: &Vec6, x_g: &Vec6) -> Vec3 {
        let dr = x_b.fixed_rows::<3>(0).into_owned() - x_g.fixed_rows::<3>(0).into_owned();
        let dv = x_b.fixed_rows::<3>(3).into_owned() - x_g.fixed_rows::<3>(3).into_owned();
        let d = dr.norm();
        let closing = -dr.dot(&dv) / (d + 1.0e-6);
        let t_go = self.t_go(d, closing);

        let phi = cw_stm(self.n, t_go);
        let phi_rr = phi.fixed_view::<3, 3>(0, 0).into_owned();
        let phi_rv = phi.fixed_view::<3, 3>(0, 3).into_owned();

        let zem = phi_rr * dr + phi_rv * dv;
        let gv = phi_rv.transpose() * zem;
        let ng = gv.norm();
        if ng < 1.0e-6 {
            Vec3::zeros()
        } else {
            self.p.rho * (gv / ng)
        }
    }
}

impl GuardPolicy for ZemDgGuard {
    fn name(&self) -> &'static str {
        "zem_dg"
    }

    fn compute_acceleration(&self, x_b: &Vec6, _x_l: &Vec6, x_g: &Vec6, _t: f64) -> Vec3 {
        self.law(x_b, x_g)
    }

    fn predict_horizon(
        &self,
        x_b: &Vec6,
        x_l: &Vec6,
        x_g: &Vec6,
        a_d: &Mat6,
        b_d: &Mat6x3,
        hp: usize,
    ) -> Vec<Vec6> {
        // Spec convention: Bandit frozen, Lady drifts (and is ignored by this
        // law), Guard rolls its own feedback forward.
        let x_b_frozen = *x_b;
        let mut xl = *x_l;
        let mut xg = *x_g;
        let mut out = Vec::with_capacity(hp);
        for _ in 0..hp {
            xl = a_d * xl;
            let u = self.law(&x_b_frozen, &xg);
            xg = a_d * xg + b_d * u;
            out.push(xg);
        }
        out
    }

    fn describe(&self) -> serde_json::Value {
        serde_json::json!({
            "name": "zem_dg",
            "rho": self.p.rho,
            "altitude_km": self.p.altitude_km,
            "n": self.n,
            "cap_t_go": self.p.cap_t_go,
            "closing_eps": self.p.closing_eps,
            "lady_aware": false,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use lbg_dynamics::{hcw_discretized, DEFAULT_ALTITUDE_KM, DEFAULT_DT};

    fn setup() -> (ZemDgGuard, Mat6, Mat6x3) {
        let n = mean_motion(DEFAULT_ALTITUDE_KM);
        let (a_d, b_d) = hcw_discretized(n, DEFAULT_DT);
        (ZemDgGuard::new(ZemDgParams::default()).unwrap(), a_d, b_d)
    }

    #[test]
    fn command_is_bang_bang_at_rho() {
        let (g, _, _) = setup();
        let x_b = Vec6::new(400.0, -250.0, 90.0, 1.5, -0.7, 0.2);
        let x_g = Vec6::new(-100.0, 60.0, -30.0, -0.3, 0.4, 0.05);
        let u = g.compute_acceleration(&x_b, &Vec6::zeros(), &x_g, 0.0);
        assert!((u.norm() - 0.05).abs() < 1e-12, "norm {} != rho", u.norm());
        for k in 0..3 {
            assert!(u[k].abs() <= 0.05 + 1e-15);
        }
    }

    #[test]
    fn thrusts_toward_a_closing_bandit() {
        // Bandit 200 m out along +x closing at 2 m/s; Guard at rest.
        // The ZEM is dominated by the range term, so the command points +x.
        let (g, _, _) = setup();
        let x_b = Vec6::new(200.0, 0.0, 0.0, -2.0, 0.0, 0.0);
        let x_g = Vec6::zeros();
        let u = g.compute_acceleration(&x_b, &Vec6::zeros(), &x_g, 0.0);
        assert!(u[0] > 0.0, "should thrust toward the Bandit: {u:?}");
    }

    #[test]
    fn receding_bandit_takes_the_bang_bang_branch() {
        let (g, _, _) = setup();
        // d = 100 m, opening at 3 m/s → closing = -3 < closing_eps.
        let t = g.t_go(100.0, -3.0);
        assert!((t - (2.0f64 * 100.0 / 0.05).sqrt()).abs() < 1e-12);
    }

    #[test]
    fn t_go_capped_at_ten_km_with_a_crawling_closing_rate() {
        let (g, _, _) = setup();
        // Uncapped this would be 1e4 / 2e-3 = 5e6 s, i.e. n·t_go ≈ 5.5e3 rad.
        let t = g.t_go(10_000.0, 2.0e-3);
        let n = mean_motion(DEFAULT_ALTITUDE_KM);
        assert!(t <= (2.0f64 * 10_000.0 / 0.05).sqrt() + 1e-9);
        assert!(n * t < 1.0, "n·t_go = {} must stay small", n * t);
    }

    #[test]
    fn uncapped_flag_restores_the_reference_estimate() {
        let g = ZemDgGuard::new(ZemDgParams { cap_t_go: false, ..Default::default() }).unwrap();
        let t = g.t_go(10_000.0, 2.0e-3);
        assert!((t - 10_000.0 / 2.0e-3).abs() < 1e-6);
    }

    #[test]
    fn coincident_states_command_zero() {
        let (g, _, _) = setup();
        let x = Vec6::new(10.0, 20.0, 30.0, 0.1, 0.2, 0.3);
        let u = g.compute_acceleration(&x, &Vec6::zeros(), &x, 0.0);
        assert_eq!(u, Vec3::zeros());
    }

    #[test]
    fn closes_on_a_ballistic_bandit() {
        let (g, a_d, b_d) = setup();
        let mut x_b = Vec6::new(1500.0, 400.0, -200.0, 0.0, 0.0, 0.0);
        let mut x_g = Vec6::new(0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        let d0 = (x_b.fixed_rows::<3>(0) - x_g.fixed_rows::<3>(0)).norm();
        for _ in 0..1000 {
            // 200 s at dt = 0.2
            let u = g.compute_acceleration(&x_b, &Vec6::zeros(), &x_g, 0.0);
            x_g = a_d * x_g + b_d * u;
            x_b = a_d * x_b;
        }
        let d1 = (x_b.fixed_rows::<3>(0) - x_g.fixed_rows::<3>(0)).norm();
        assert!(d1 < d0 - 500.0, "range {d0} → {d1} m in 200 s");
    }

    #[test]
    fn horizon_convention() {
        let (g, a_d, b_d) = setup();
        let x_b = Vec6::new(500.0, 100.0, 0.0, 0.1, 0.0, 0.0);
        let x_l = Vec6::new(5.0, -3.0, 1.0, 0.0, 0.01, 0.0);
        let x_g = Vec6::new(50.0, 20.0, 0.0, 0.0, 0.0, 0.0);
        let h = g.predict_horizon(&x_b, &x_l, &x_g, &a_d, &b_d, 50);
        assert_eq!(h.len(), 50);
        assert!(h.iter().all(|s| s.iter().all(|v| v.is_finite())));
    }

    #[test]
    fn lady_is_ignored() {
        let (g, _, _) = setup();
        let x_b = Vec6::new(400.0, -250.0, 90.0, 1.5, -0.7, 0.2);
        let x_g = Vec6::new(-100.0, 60.0, -30.0, -0.3, 0.4, 0.05);
        let u1 = g.compute_acceleration(&x_b, &Vec6::zeros(), &x_g, 0.0);
        let u2 = g.compute_acceleration(
            &x_b,
            &Vec6::new(900.0, 900.0, 900.0, 3.0, 3.0, 3.0),
            &x_g,
            0.0,
        );
        assert_eq!(u1, u2);
    }

    #[test]
    fn rejects_bad_params() {
        assert!(ZemDgGuard::new(ZemDgParams { rho: 0.0, ..Default::default() }).is_err());
        assert!(ZemDgGuard::new(ZemDgParams { closing_eps: 0.0, ..Default::default() }).is_err());
    }
}
```

- [ ] **Step 3: Wire the module into the crate**

In `crates/lbg-policies/src/lib.rs`, add `pub mod zem_dg;` to the module list (alphabetical, after `sentinel`), and `pub use zem_dg::ZemDgGuard;` to the re-exports.

- [ ] **Step 4: Run the tests**

```bash
export PATH="$HOME/.cargo/bin:$PATH"
cargo test -p lbg-policies zem_dg
```

Expected: 10 passed.

- [ ] **Step 5: Commit**

```bash
git add crates/lbg-policies/src/zem_dg.rs crates/lbg-policies/src/lib.rs
git commit -m "feat(policies): ZEM-DG guard — zero-effort-miss differential game"
```

---

### Task 2: Register `zem_dg` in the policy registry

**Files:**
- Modify: `crates/lbg-policies/src/lib.rs` (`make_guard`, `known_policies`)
- Test: `crates/lbg-policies/src/lib.rs` (new `#[cfg(test)] mod tests` at the bottom, or extend the existing one)

**Interfaces:**
- Consumes: `ZemDgParams`, `ZemDgGuard::new` from Task 1.
- Produces: `make_guard("zem_dg", &json!({}))` returns `Ok`; `known_policies()` has six entries with `"zem_dg"` last.

- [ ] **Step 1: Write the failing test**

Append to `crates/lbg-policies/src/lib.rs`:

```rust
#[cfg(test)]
mod registry_tests {
    use super::*;

    #[test]
    fn zem_dg_is_registered() {
        assert!(known_policies().contains(&"zem_dg"));
        let g = make_guard("zem_dg", &serde_json::json!({})).unwrap();
        assert_eq!(g.name(), "zem_dg");
    }

    #[test]
    fn zem_dg_accepts_params() {
        let g = make_guard("zem_dg", &serde_json::json!({"rho": 0.03})).unwrap();
        assert_eq!(g.describe()["rho"], 0.03);
    }

    #[test]
    fn every_known_policy_constructs_with_defaults() {
        for name in known_policies() {
            make_guard(name, &serde_json::json!({}))
                .unwrap_or_else(|e| panic!("{name}: {e}"));
        }
    }
}
```

- [ ] **Step 2: Run it to see it fail**

```bash
export PATH="$HOME/.cargo/bin:$PATH"
cargo test -p lbg-policies registry_tests
```

Expected: FAIL — `unknown guard policy "zem_dg"`.

- [ ] **Step 3: Add the registry arm**

In `make_guard`, before the `other =>` arm:

```rust
        "zem_dg" => {
            let p: zem_dg::ZemDgParams =
                serde_json::from_value(params.clone()).map_err(|e| e.to_string())?;
            Ok(Box::new(ZemDgGuard::new(p)?))
        }
```

Update the `other =>` error string and `known_policies()`:

```rust
        other => Err(format!(
            "unknown guard policy {other:?}; known: pd, lqdg, lqdg_defender, sentinel, lqdg_hybrid, zem_dg"
        )),
```

```rust
pub fn known_policies() -> &'static [&'static str] {
    &["pd", "lqdg", "lqdg_defender", "sentinel", "lqdg_hybrid", "zem_dg"]
}
```

- [ ] **Step 4: Run the whole workspace test suite**

```bash
export PATH="$HOME/.cargo/bin:$PATH"
cargo test --workspace
```

Expected: all pass. Watch specifically for `crates/lbg-policies/tests/guard_regression.rs` and any test that asserts on the length of `known_policies()` — if one does, update it to 6 and note the change in the commit message.

- [ ] **Step 5: Commit**

```bash
git add crates/lbg-policies/src/lib.rs
git commit -m "feat(policies): register zem_dg as the sixth guard"
```

---

### Task 3: Generate the six-guard wide-10 km corpus

**Files:**
- Produces (untracked): `data_wide10k/`, `data_wide10k_eval/`

**Interfaces:**
- Consumes: `known_policies()` from Task 2 — `--guard all` reads it, so no code change is needed here.
- Produces: `data_wide10k/episodes_<guard>_<bandit>.jsonl` and `transitions_*.jsonl` for six guards × three Bandit kinds.

- [ ] **Step 1: Smoke-test one guard, one bandit, one episode**

```bash
export PATH="$HOME/.cargo/bin:$PATH"
cargo run --release -p lbg-data --bin gen-rollouts -- \
  --preset wide10k --guard zem_dg --bandit pursuit --episodes 1 \
  --seed 0 --out /tmp/zem_smoke
python3 -c "
import json;
ep=json.loads(open('/tmp/zem_smoke/episodes_zem_dg_pursuit.jsonl').readline())
print(ep['outcome'], len(ep['steps']))
import numpy as np
u=np.array([s['u_g'] for s in ep['steps'][1:]])
print('u_g norm min/max', np.linalg.norm(u,axis=1).min(), np.linalg.norm(u,axis=1).max())
"
```

Expected: an outcome and a step count print; `u_g` norms all at or just under `0.05` (bang-bang), never NaN. If any norm is NaN the `t_go` cap is not doing its job — stop and fix Task 1 before generating the corpus.

- [ ] **Step 2: Generate the training corpus**

```bash
export PATH="$HOME/.cargo/bin:$PATH"
cargo run --release -p lbg-data --bin gen-rollouts -- \
  --preset wide10k --guard all --bandit all --episodes 30 \
  --seed 0 --out data_wide10k --transitions
```

Expected: 18 `episodes_*.jsonl` files (6 guards × 3 bandits) plus 18 `transitions_*.jsonl`.

- [ ] **Step 3: Generate the held-out corpus**

```bash
export PATH="$HOME/.cargo/bin:$PATH"
cargo run --release -p lbg-data --bin gen-rollouts -- \
  --preset wide10k --guard all --bandit all --episodes 8 \
  --seed 10000 --out data_wide10k_eval --transitions
```

- [ ] **Step 4: Verify the corpus covers all six guards**

```bash
ls data_wide10k/episodes_*.jsonl | wc -l   # expect 18
ls data_wide10k/episodes_zem_dg_*.jsonl    # expect 3
wc -l data_wide10k/transitions_*.jsonl | tail -1
```

Expected: 18 files, 3 for `zem_dg`, and a total transition count in the millions.

- [ ] **Step 5: Commit the ignore rule if the data directories are not already ignored**

```bash
grep -q data_wide10k .gitignore || printf 'data_wide10k/\ndata_wide10k_eval/\n' >> .gitignore
git add .gitignore && git commit -m "chore: ignore the wide10k six-guard corpus" || true
```

---

### Task 4: Widen the dataset one-hot and retrain the world model

**Files:**
- Modify: `train/dataset.py:9`
- Produces (untracked): `train/checkpoints/v2_guard6.pt`

**Interfaces:**
- Consumes: `data_wide10k/` from Task 3.
- Produces: `GUARD_POLICIES = ["pd", "lqdg", "lqdg_defender", "sentinel", "lqdg_hybrid", "zem_dg"]`, consumed by `train_guard.py`, `eval_task.py`, `router.py`, `calibrate_router.py`. Checkpoint `checkpoints/v2_guard6.pt` storing `{state_dict, hidden, depth}`.

- [ ] **Step 1: Widen the policy list**

In `train/dataset.py`, change line 9 to:

```python
GUARD_POLICIES = ["pd", "lqdg", "lqdg_defender", "sentinel", "lqdg_hybrid", "zem_dg"]
```

The comment below it already warns that narrower checkpoints cannot be loaded; extend it to mention `v2_guard5.pt`:

```python
# NB: checkpoints trained against a shorter policy list (v0*.pt: 3-way,
# v2_guard4*.pt: 4-way, v2_guard5.pt: 5-way one-hot) can't be loaded against
# this list.
```

- [ ] **Step 2: Verify the loader reads the new corpus**

```bash
cd train && python3 -c "
from train_guard import load_pairs
s,o,u,e = load_pairs('../data_wide10k')
print(s.shape, o.shape, u.shape, o.sum(0))
"
```

Expected: `o.shape[1] == 6` and all six columns of `o.sum(0)` non-zero.

- [ ] **Step 3: Train**

```bash
cd train && python3 train_guard.py --data ../data_wide10k \
  --out checkpoints/v2_guard6.pt --epochs 40
```

Expected: a decreasing validation loss, final checkpoint written.

- [ ] **Step 4: Report per-guard accuracy on held-out data**

```bash
cd train && python3 -c "
import numpy as np, torch
from dataset import GUARD_POLICIES, U_SCALE
from train_guard import GuardNet, load_pairs
ck = torch.load('checkpoints/v2_guard6.pt', map_location='cpu', weights_only=False)
net = GuardNet(hidden=ck['hidden'], depth=ck['depth']); net.load_state_dict(ck['state_dict']); net.eval()
s,o,u,_ = load_pairs('../data_wide10k_eval')
with torch.no_grad():
    p = net(torch.from_numpy(s), torch.from_numpy(o)).numpy()
err = (p-u)*U_SCALE
for i,g in enumerate(GUARD_POLICIES):
    m = o[:,i]==1
    if m.sum()==0: continue
    print(f'{g:16s} n={m.sum():8d} rms={np.sqrt((err[m]**2).mean()):.5f} m/s^2  ({100*np.sqrt((err[m]**2).mean())/0.05:.1f}% of u_clip)')
"
```

Expected: a line per guard. `sentinel` historically sits near 16 % of `u_clip`; record where `zem_dg` lands and put the number in the commit message.

- [ ] **Step 5: Commit**

```bash
git add train/dataset.py
git commit -m "feat(train): six-way guard one-hot, world model v2_guard6"
```

---

### Task 5: Recalibrate the router sigma table

**Files:**
- Produces (untracked): `train/checkpoints/router_sigma6.json`

**Interfaces:**
- Consumes: `checkpoints/v2_guard6.pt` from Task 4; `data_wide10k_eval/`.
- Produces: a JSON object keyed by all six guard names, readable by `train/router.py: load_sigmas`.

- [ ] **Step 1: Calibrate**

```bash
cd train && python3 calibrate_router.py --data ../data_wide10k_eval \
  --ckpt checkpoints/v2_guard6.pt --out checkpoints/router_sigma6.json \
  --max-episodes-per-guard 20
```

- [ ] **Step 2: Check every guard is present and print the table**

```bash
cd train && python3 -c "
import json
from dataset import GUARD_POLICIES
from router import load_sigmas
t = json.load(open('checkpoints/router_sigma6.json'))
print(json.dumps(t, indent=2))
load_sigmas('checkpoints/router_sigma6.json', GUARD_POLICIES)
print('all six present')
"
```

Expected: six entries; `load_sigmas` raises `KeyError` if any is missing. Record `zem_dg`'s sigma next to the known table (lqdg_defender 0.00282, pd 0.00481, lqdg 0.00563, lqdg_hybrid 0.00575, sentinel 0.01714).

- [ ] **Step 3: Commit the recorded numbers**

Add the new sigma row to the table in `train/README.md` where the existing sigmas are documented, then:

```bash
git add train/README.md
git commit -m "docs(train): record the six-guard router sigma table"
```

---

### Task 6: Evaluate against `zem_dg` and pick the best run

**Files:**
- Produces: a printed results table; no committed artifact.

**Interfaces:**
- Consumes: `checkpoints/v2_guard6.pt`, the `wide10k` challenge preset.
- Produces: the `(seed, planner)` pair used by Task 7.

- [ ] **Step 1: Run both planners over five seeds**

```bash
cd train && python3 eval_task.py --challenge wide10k --guards zem_dg \
  --planners sim,model --model-type physics --ckpt checkpoints/v2_guard6.pt \
  --episodes 5 --seed 20000 --horizon 100 --replan 20
```

Expected: per-episode outcome, capture time, Δv, and `min_gb`, for both planners.

- [ ] **Step 2: Sanity-check the guard actually engaged**

If every episode ends in capture with a large `min_gb`, confirm the Guard was moving: the `zem_dg` Guard should have spent close to its full authority the whole episode. A `min_gb` above ~1 km on every seed means the Guard never got near the Bandit, which is the expected structural weakness of a Lady-blind pursuer, not a bug — but check one episode's `u_g` norms are ≈ 0.05 before concluding that.

- [ ] **Step 3: Record the best run**

Best = docked; then lowest capture time; then lowest Δv. Note the seed and which planner produced it. Prefer the `model` planner when it ties, since the point of the exercise is the world model.

---

### Task 7: Record and publish the 3D replay

**Files:**
- Produces (untracked): `train/replay_zem_dg.json`
- Produces: a published replay artifact URL.

**Interfaces:**
- Consumes: the winning `(seed, planner)` from Task 6.
- Produces: the replay bundle in the schema `record_replay.py` documents — `{guard, seed, outcome, t_end, dv, r_capture, dock_time, r_intercept, dt, min_gb, challenge, planner, frames, plans}`.

- [ ] **Step 1: Record the bundle**

Substituting the winning seed:

```bash
cd train && python3 record_replay.py --challenge wide10k --guard zem_dg \
  --planner model --model-type physics --ckpt checkpoints/v2_guard6.pt \
  --horizon 100 --replan 20 --seed <WINNING_SEED> --out replay_zem_dg.json
```

Expected: a JSON file whose `outcome` matches what Task 6 reported for that seed. If it does not match, the flags differ from the eval run — reconcile them before publishing.

- [ ] **Step 2: Check the bundle**

```bash
cd train && python3 -c "
import json; d=json.load(open('replay_zem_dg.json'))
print(d['guard'], d['seed'], d['outcome'], d['t_end'], d['dv'], d['min_gb'], len(d['frames']), len(d['plans']))
"
```

Expected: `zem_dg`, the winning seed, the same outcome, and a non-empty `frames` list.

- [ ] **Step 3: Build the replay page**

Read the existing replay artifact's HTML (the mission-replay console, hand-rolled 3D projection with an orbit camera — CSP blocks CDN three.js, so no external 3D library) and re-seed it with this bundle. The page is data-driven by a single `const EP = {...}` line. The view must show the local 10 km Hill-frame box only: Lady at the origin, the Bandit and Guard tracks, the capture and intercept spheres, and the planner's imagined trajectories. No Earth, no global game.

Load the `artifact-design` skill before writing the page.

- [ ] **Step 4: Publish and report**

Publish the artifact and give the user the URL together with the run's numbers: outcome, capture time, Δv, closest Guard approach.

---

## Notes for the implementer

- The expected outcome, stated in the spec before any of this was run: a Lady-blind bang-bang pursuer abandons Lady's approach corridor, so the planner is expected to dock on most or all seeds. That is not a bug and not a reason to retune `zem_dg`. It earns its place as a distinct, highly discriminable expert for the mixture.
- Head-on closing rates against this Guard are much larger than against the reference guards. The environment's segment-based intercept check (minimum distance over the step, not at the sample endpoints) is what keeps the 1 m sphere meaningful at those rates. Do not "fix" a near-miss in the replay by widening the sphere.
- If `cargo test --workspace` fails in `lbg-py` or `lbg-viz`, check whether those crates are in the workspace default members before assuming the change broke them.


---

## Outcome (2026-09-05)

All seven tasks done. Deviations from the plan as written, and why:

- **`cargo test --workspace` runs in release, not debug.** The pre-existing
  `lbg-agent` test `endgame_model` is a global-game integration test that ran
  for 38 CPU-minutes in debug without finishing; in release the whole suite
  passes in 369 s. Result: 200 tests, 0 failures.
- **`crates/lbg-py` needed a `maturin develop --release` rebuild** before
  `lbg.Env(guard_policy="zem_dg")` would construct. The plan did not mention it.
  The project venv is `.venv` at the repo root (torch + the `lbg` module);
  `~/ml-env` has torch but not `lbg`.
- **`record_replay.py` dropped two challenge-preset keys.** It never forwarded
  `max_separation` or `guard_u_max` to `lbg.Env`, so a `--challenge wide10k`
  recording silently used the 2 km spawn box and an uncapped Guard. Fixed as
  part of Task 7; it would have made the replay a different episode from the
  one the benchmark measured.
- **`eval_task.py` gained `--per-episode`.** Task 6 needs a specific seed to
  record, and the summary line does not carry one.
- **Two replays were recorded, not one**, and the page holds both behind a
  toggle: the true-simulator run is the best by capture time, and the world-model
  run is the one that demonstrates the trained model.

The spec's stated prediction — that `zem_dg` would be a weak guard — was wrong,
and the design note now records the measurement and the reason. The world model's
action accuracy in this regime is poor (50% of `u_clip` aggregate) and is
documented in `train/README.md` along with the evidence that the corpus is not at
fault and that planning is nonetheless unaffected.
