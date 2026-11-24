"""Golden fixtures for crates/lbg-moc from the Mixture-of-Claws Python simulator.

Runs MetaAgentTest/lbg_core/simulate.py on every MoC scenario with a PASSIVE
Lady (lady_static=False, lady_impulse_prob=0: HCW drift, no thrust), at the
default config and one tuned config, and records minima, final states and a
trajectory subsample.

The Python MPC normally uses OSQP at its default 1e-3 tolerance, which moves
a 900 s trajectory by up to ~86 m; even at 1e-9 OSQP fails on some steps.
The fixtures are therefore produced with quadprog (exact Goldfarb-Idnani) as
the MPC solver. quadprog itself fails on a few steps (lqdg: 82 of 4500), where
Python flies its fallback law; the Rust solver succeeds there, so the
cbf-activation counts in this file are informational, not asserted.

usage: MOC_SRC=~/Downloads/MetaAgentTest python gen_moc_fixtures.py moc_reference.json
(needs numpy scipy osqp quadprog)
"""
import os, sys, json, numpy as np
sys.path.insert(0, os.path.expanduser(os.environ.get("MOC_SRC", "~/Downloads/MetaAgentTest")))
import osqp
from lbg_core import simulate as sm
from oracle.evaluate import SCENARIOS
_setup = osqp.OSQP.setup
def setup(self, *a, **k):
    k.update(eps_abs=1e-9, eps_rel=1e-9, max_iter=200000, polish=True)
    return _setup(self, *a, **k)
osqp.OSQP.setup = setup
import quadprog
def _qp_exact(H, f, A, b, lb, ub, prev_solution=None, cache=None):
    """Exact dense QP (Goldfarb-Idnani). Tight OSQP still fails on some steps."""
    n = H.shape[0]
    C = np.hstack([-A.T, np.eye(n), -np.eye(n)]); bb = np.concatenate([-b, lb, -ub])
    try:
        return quadprog.solve_qp(H, -f, C, bb, 0)[0], True
    except ValueError:
        return np.zeros(n), False
sm._solve_qp = _qp_exact
out = {}
cfgs = {"default": {}, "tuned": {"wKOZ": 1e10, "Kkoz": 20, "buffer_extra": 150.0, "cbf_k0": 0.5, "cbf_k1": 1.5, "wL_pos": 100.0}}
for scen, s in SCENARIOS.items():
    for cname, cfg in cfgs.items():
        p = sm.Params(**cfg)
        p.guard_policy = s["guard_policy"]; p.guard_policy_kwargs = dict(s["guard_policy_kwargs"])
        p.d_min = s["d_min"]; p.lady_static = False; p.lady_impulse_prob = 0.0
        logs, score = sm.simulate(p, B0=np.array(s["B0"], float), L0=np.array(s["L0"], float), G0=np.array(s["G0"], float))
        sub = slice(0, None, 100)
        out[f"{scen}/{cname}"] = {"cfg": cfg, "scen": s, "score": score,
            "d_BL_min": float(logs.d_BL.min()), "d_BG_min": float(logs.d_BG.min()), "steps": int(logs.d_BL.size),
            "X_B_sub": logs.X_B.T[sub].tolist(), "X_G_sub": logs.X_G.T[sub].tolist(), "X_L_sub": logs.X_L.T[sub].tolist(),
            "cbf_active_info": int(logs.cbf_active.sum())}
        print(scen, cname, f"{logs.d_BL.min():.4f} {logs.d_BG.min():.4f}", flush=True)
json.dump(out, open(sys.argv[1], "w"), indent=1)
