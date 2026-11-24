"""Skill: GP-EI surrogate — propose (and optionally evaluate) next configs.

Fits the same surrogate the BO baseline uses (skopt GP-Matern + Expected
Improvement over the BOUNDS box) on the CURRENT run's observation history and
returns the n most promising next configs. With ``evaluate=True`` it also runs
them, each through ``lbg_core.simulate`` imported inside ``run()`` so the
experiment harness's pinned/enforced replacement binds (counted sims, dedup
cache, budget cap — the refine_to_boundary/plan_waypoints pattern).

History sources, unioned and deduped: the harness observation log
(lbg_core.obs_log, fed by the study Recorder), the caller-supplied ``history``
argument, and this module's own accumulator of past evaluations (covers plain
run_agent.py sessions with no harness).
"""
from __future__ import annotations

import sys

D_BG_SAFE = 80.0
_MIN_FIT = 4          # below this many in-bounds points, sample the space instead
_MAX_N = 10

# Evaluations made by this skill itself, for sessions without the harness
# observation log. In harness runs the pinned simulate records the same sims
# into obs_log too; the rounded-config dedup below collapses the overlap.
_LOCAL_OBS: list[dict] = []

# Adaptive (widen-on-plateau) state, one run at a time. If the observation
# history SHRINKS between calls, a new run has started — reset. Mechanical
# rule so escaping a local box never depends on prompt adherence:
# improvement since the last adaptive call → tight box (shrink=_ADAPT_TIGHT)
# around the best safe config; plateau → double shrink (…0.6 → 1.0 = global).
_ADAPT_TIGHT = 0.3
_ADAPT_EPS = 0.25          # metres of safe-d_BL gain that count as progress
_ADAPT = {"prev_best": None, "shrink": _ADAPT_TIGHT, "n_obs": 0}

# boundary-aware adaptive (v6): the constrained score cliffs at d_BG=80, so a
# config 4 cm inside the keep-out (e.g. the banked far/mid seeds: d_BG 79.94-
# 79.96 at d_BL 16-18!) looks TERRIBLE to a GP fit on it, and the safe-only
# anchor rule treats it as "nothing safe yet" -> global. Boundary mode fixes
# both: GP fits a smooth hinge merit, and near-miss configs anchor a tight
# boundary-crossing box.
_NEAR_SAFE_DBG = 75.0      # d_BG >= this qualifies as an anchor candidate
_BOUNDARY_SHRINK = 0.15    # tight box when the anchor still violates d_BG>=80
_HINGE_MARGIN = 0.5        # aim slightly inside the safe side of 80 m
_HINGE_W = 10.0            # metres of d_BL equivalent per metre of violation


def _hinge_merit(d_BL: float, d_BG: float) -> float:
    """Smooth optimization merit: d_BL plus a graded keep-out penalty (no
    cliff at the 80 m boundary)."""
    return float(d_BL) + _HINGE_W * max(0.0, (D_BG_SAFE + _HINGE_MARGIN) - float(d_BG))


# gradient boundary-crossing (v8): flop far reps accumulate 40+ near-miss
# evals skimming d_BG 79.97-80.00 that isotropic jitter never exploits — the
# per-draw crossing probability is a few % and crossings land anywhere. With
# enough LOCAL samples we can fit a linear model of d_BG (and d_BL) in
# standardized log-param space and step deliberately along +grad(d_BG).
_GRAD_MIN_PTS = 12         # local samples needed before trusting a fit
_GRAD_LOCAL_REL = 0.08     # "local" = within ~8% relative distance per param
_GRAD_TARGETS = (0.6, 1.2, 2.5)   # metres of predicted d_BG gain per step


def _grad_candidates(anchor_cfg: dict, local_obs: list[dict], param_names,
                     n_max: int) -> list[dict]:
    """Fit d_BG ~ z (standardized log10 params) on the local cloud and return
    ladder configs stepping along +grad(d_BG). Empty list when the fit is
    unavailable or degenerate."""
    import numpy as np

    def to_z(cfg):
        return np.array([np.log10(max(1e-12, abs(float(cfg[p]))))
                         for p in param_names])

    za = to_z(anchor_cfg)
    pts, y = [], []
    for o in local_obs:
        z = to_z(o["config"])
        if np.max(np.abs(z - za)) <= np.log10(1 + _GRAD_LOCAL_REL) * 4:
            pts.append(z - za)
            y.append(float(o["d_BG_min"]))
    if len(pts) < _GRAD_MIN_PTS:
        return []
    X = np.vstack(pts)
    yv = np.array(y) - float(np.mean(y))
    scale = np.std(X, axis=0)
    scale[scale < 1e-12] = 1.0
    Xs = X / scale
    beta, *_ = np.linalg.lstsq(np.hstack([Xs, np.ones((len(Xs), 1))]),
                               yv, rcond=None)
    g = beta[:-1] / scale            # d d_BG / d (log10 param)
    gnorm = float(np.linalg.norm(g))
    if not np.isfinite(gnorm) or gnorm < 1e-9:
        return []
    ghat = g / gnorm
    from oracle.evaluate import BOUNDS as _B
    out = []
    for target in _GRAD_TARGETS[: max(1, n_max)]:
        step = (target / gnorm) * ghat        # log10-space step
        # cap per-param move at ~12% relative so the step stays local
        step = np.clip(step, -0.05, 0.05)
        cfg = {}
        for i, p in enumerate(param_names):
            v = float(anchor_cfg[p]) * (10.0 ** float(step[i]))
            cfg[p] = max(1, int(round(v))) if _B[p][2] == "integer" else v
        out.append(cfg)
    return out


# deficit-scaled ladder (v9): v8's fixed targets (0.6/1.2/2.5 m) were 20-75x
# the typical boundary deficit (~0.03 m), so every rung hit the per-param clip
# and collapsed onto one point that cost d_BL 13->23 for +0.02 m of d_BG.
# Scale the targets to the ACTUAL deficit instead, and spend one rung on a
# d_BL-aware direction (grad d_BG orthogonalized against grad d_BL) so the
# crossing does the least damage to closing distance.
_DEFICIT_MULTS = (1.5, 3.0)   # rungs 1-2: need x mult along +grad(d_BG)
_DEFICIT_MARGIN = 0.005       # metres past the boundary to aim for
_DEFICIT_CAP = 0.08           # max per-param move, dex (~20% relative)

# crossing-provenance refine gate (v11): a safe anchor reached by CROSSING
# from a violating basin should be refined with pure jitter — v10's dual mix
# diverted half the draws to the in-box GP there (far 4.45 -> 13.22). No
# d_BL threshold separates the regimes (far best-safe 0.92-21.6 overlaps
# near 0.18-15.07); the near-miss violating COUNT does (far reps carry
# 22-30 obs with d_BG in [75,80), near seed-safe runs 1-7).
_REFINE_MIN_VIOL = 10
_GRAD_RETAIN_MIN = 0.3        # min crossing power kept after orthogonalizing


def _fit_local_gradient(anchor_cfg: dict, local_obs: list[dict], param_names,
                        ykey: str):
    """Least-squares linear fit of ``ykey`` on the standardized log10-param
    cloud around ``anchor_cfg``. Returns the gradient vector in log10-param
    space, or None when too few local points / degenerate."""
    import numpy as np

    def to_z(cfg):
        return np.array([np.log10(max(1e-12, abs(float(cfg[p]))))
                         for p in param_names])

    za = to_z(anchor_cfg)
    pts, y = [], []
    for o in local_obs:
        z = to_z(o["config"])
        if np.max(np.abs(z - za)) <= np.log10(1 + _GRAD_LOCAL_REL) * 4:
            pts.append(z - za)
            y.append(float(o[ykey]))
    if len(pts) < _GRAD_MIN_PTS:
        return None
    X = np.vstack(pts)
    yv = np.array(y) - float(np.mean(y))
    scale = np.std(X, axis=0)
    scale[scale < 1e-12] = 1.0
    Xs = X / scale
    beta, *_ = np.linalg.lstsq(np.hstack([Xs, np.ones((len(Xs), 1))]),
                               yv, rcond=None)
    g = beta[:-1] / scale
    if not np.isfinite(g).all():
        return None
    return g


def _deficit_ladder(anchor_cfg: dict, anchor_dbg: float,
                    local_obs: list[dict], param_names) -> tuple[list[dict],
                                                                 float]:
    """Up to 3 crossing configs: need x 1.5 and need x 3 along +grad(d_BG),
    plus one rung along grad(d_BG) orthogonalized against grad(d_BL) (falls
    back to need x 6 along +grad when the orthogonal direction keeps too
    little crossing power). Returns ([], 0.0) when the fit is unavailable."""
    import numpy as np
    from oracle.evaluate import BOUNDS as _B

    gG = _fit_local_gradient(anchor_cfg, local_obs, param_names, "d_BG_min")
    if gG is None:
        return [], 0.0
    gnorm = float(np.linalg.norm(gG))
    if gnorm < 1e-9:
        return [], 0.0
    need = max(0.0, D_BG_SAFE - float(anchor_dbg)) + _DEFICIT_MARGIN
    steps = [(need * m / gnorm) * (gG / gnorm) for m in _DEFICIT_MULTS]
    # d_BL-aware rung: cross along the component of grad(d_BG) that moves
    # d_BL the least
    gL = _fit_local_gradient(anchor_cfg, local_obs, param_names, "d_BL_min")
    d_perp = None
    if gL is not None and float(np.linalg.norm(gL)) > 1e-9:
        gLh = gL / np.linalg.norm(gL)
        cand = gG - float(gG @ gLh) * gLh
        power = float(np.linalg.norm(cand))     # = gG . d_perp_hat
        if power >= _GRAD_RETAIN_MIN * gnorm:
            d_perp = cand / power
    if d_perp is not None:
        steps.append((need * _DEFICIT_MULTS[0] / float(gG @ d_perp)) * d_perp)
    else:
        steps.append((need * 4.0 / gnorm) * (gG / gnorm))
    out, seen = [], set()
    for step in steps:
        # keep the move local but PRESERVE DIRECTION: per-component clipping
        # flattens the step onto the cap box and loses the fitted crossing
        # direction (v8 rungs collapsed and never crossed). Scale the whole
        # step so the largest component sits at the cap instead.
        mx = float(np.max(np.abs(step)))
        if mx > _DEFICIT_CAP:
            step = step * (_DEFICIT_CAP / mx)
        cfg = {}
        for i, p in enumerate(param_names):
            v = float(anchor_cfg[p]) * (10.0 ** float(step[i]))
            cfg[p] = max(1, int(round(v))) if _B[p][2] == "integer" else v
        key = tuple(round(float(cfg[p]), 9) for p in param_names)
        if key not in seen:
            seen.add(key)
            out.append(cfg)
    return out, need


def _cfg_key(cfg: dict, names) -> tuple:
    return tuple(round(float(cfg[n]), 6) for n in names)


def _in_bounds(cfg: dict, bounds: dict) -> bool:
    for name, (lo, hi, _scale) in bounds.items():
        v = float(cfg.get(name, lo - 1.0))
        if not (lo <= v <= hi):
            return False
    return True


def _remaining_budget() -> int | None:
    """Sims left in the active harness run, or None when no harness installed.
    Reads study_lib.ACTIVE_RECORDER only if study_lib is already imported —
    the skill never imports the experiment harness itself."""
    for mod_name in ("study_lib", "experiments.study_lib"):
        mod = sys.modules.get(mod_name)
        rec = getattr(mod, "ACTIVE_RECORDER", None) if mod else None
        if rec is not None:
            return max(0, int(rec.sim_cap) - int(rec.sim_count))
    return None


def _shrunk_space(center: dict, shrink: float, bounds: dict, param_names):
    """skopt dimensions shrunk to a box of width ``shrink``×(full range) around
    ``center`` (clipped into the full box). Log-scaled params shrink in log
    space; params missing from ``center`` keep their full range."""
    import math
    from skopt.space import Real, Integer

    dims = []
    for name in param_names:
        lo, hi, scale = bounds[name]
        if name not in center:
            c = None
        else:
            c = min(max(float(center[name]), lo), hi)
        if c is None or shrink >= 1.0:
            nlo, nhi = lo, hi
        elif scale == "log":
            llo, lhi = math.log10(lo), math.log10(hi)
            half = shrink * (lhi - llo) / 2.0
            lc = math.log10(c) if c > 0 else llo
            nlo = 10 ** max(llo, lc - half)
            nhi = 10 ** min(lhi, lc + half)
            if nhi <= nlo * (1 + 1e-9):
                nlo, nhi = lo, hi
        else:
            half = shrink * (hi - lo) / 2.0
            nlo = max(lo, c - half)
            nhi = min(hi, c + half)
            if nhi - nlo <= 1e-12:
                nlo, nhi = lo, hi
        if scale == "log":
            dims.append(Real(nlo, nhi, prior="log-uniform", name=name))
        elif scale == "linear":
            dims.append(Real(nlo, nhi, prior="uniform", name=name))
        else:  # integer
            ilo, ihi = int(round(nlo)), int(round(nhi))
            if ihi <= ilo:
                ihi = ilo + 1
            dims.append(Integer(ilo, ihi, name=name))
    return dims


def run(
        n_suggestions: int = 3,
        evaluate: bool = True,
        fixed_params: dict | None = None,
        xi: float = 0.01,
        history: list | None = None,
        seed: int = 0,
        center_config: dict | None = None,
        shrink: float = 0.3,
        adaptive: bool = False,
        boundary: bool = False,
        merit_anchor: bool = False,
        gradient_boundary: bool = False,
        deficit_ladder: bool = False,
        dual_basin: bool = False,
        refine_gate: bool = False,
        **_ignored,
) -> dict:
    """Propose ``n_suggestions`` configs by GP-EI over the run history; when
    ``evaluate`` is set, also simulate them (counted sims) and report metrics.
    ``center_config`` + ``shrink`` restrict the search to a local box of width
    shrink×(full range) around the center (clipped into the full box) — the
    seed-anchored local-search mode. ``adaptive=True`` manages center+shrink
    mechanically: tight box around the best keep-out-safe config while
    improving, doubling toward a global search on plateau (widen-on-plateau
    never depends on the caller remembering to widen)."""
    import numpy as np
    from skopt import Optimizer, Space
    from bo.run_bo import make_skopt_space, _coerce_config
    from oracle.evaluate import PARAM_NAMES, BOUNDS, composite_score, _objective
    from lbg_core import simulate as _sim_mod
    from lbg_core import obs_log
    from lbg_core.simulate import Params
    from lbg_core.run_cache import store_run, new_run_id

    n_suggestions = max(1, min(int(n_suggestions), _MAX_N))
    xi = float(xi)
    seed = int(seed)
    shrink = min(max(float(shrink), 0.01), 1.0)
    fixed_params = dict(fixed_params or {})
    bad_fixed = sorted(set(fixed_params) - set(BOUNDS))
    if bad_fixed:
        return {"ok": False,
                "error": f"unknown fixed_params (not in BOUNDS): {bad_fixed}"}
    if center_config is not None:
        bad_center = sorted(set(center_config) - set(BOUNDS))
        if bad_center:
            return {"ok": False,
                    "error": f"unknown center_config keys: {bad_center}"}

    def _config_to_x(cfg: dict) -> list:
        x = []
        for name in PARAM_NAMES:
            _lo, _hi, scale = BOUNDS[name]
            v = cfg[name]
            x.append(int(round(float(v))) if scale == "integer" else float(v))
        return x

    # ---- assemble history (harness log ∪ caller-supplied ∪ own past evals) ----
    raw_obs: list[dict] = list(obs_log.observations()) + list(_LOCAL_OBS)
    for h in history or []:
        if not isinstance(h, dict) or "config" not in h:
            continue
        entry = {"config": dict(h["config"])}
        for k in ("d_BL_min", "d_BG_min", "feasible"):
            if k in h:
                entry[k] = h[k]
        if "score" in h:
            entry["score"] = float(h["score"])
        elif "d_BL_min" in h and "d_BG_min" in h:
            d_BL, d_BG = float(h["d_BL_min"]), float(h["d_BG_min"])
            entry["score"] = float(_objective(
                d_BL, d_BG, composite_score(d_BL, d_BG), "constrained"))
        else:
            continue
        raw_obs.append(entry)

    seen: set[tuple] = set()
    obs: list[dict] = []
    for o in raw_obs:
        cfg = o.get("config", {})
        if set(PARAM_NAMES) - set(cfg):
            continue
        key = _cfg_key(cfg, PARAM_NAMES)
        if key in seen:
            continue
        seen.add(key)
        obs.append(o)

    # ---- adaptive widen-on-plateau: mechanical center/shrink management ----
    adapt_info = None
    jitter_anchor: dict | None = None
    jitter_violating = False
    jitter_local_obs: list[dict] = []
    jitter_anchor_dbg = 0.0
    if adaptive:
        if len(obs) < _ADAPT["n_obs"]:
            _ADAPT.update(prev_best=None, shrink=_ADAPT_TIGHT)   # new run
        with_metrics = [o for o in obs
                        if o.get("d_BG_min") is not None
                        and o.get("d_BL_min") is not None]
        safe_obs = [o for o in with_metrics if o["d_BG_min"] >= D_BG_SAFE]
        prev = _ADAPT["prev_best"]
        anchor_kind = None
        if boundary:
            # progress metric = smooth hinge merit (defined for every
            # observation with metrics, no safe point required)
            best_metric = min((_hinge_merit(o["d_BL_min"], o["d_BG_min"])
                               for o in with_metrics), default=None)
            # anchor pool: safe first, else near-miss (d_BG >= 75). With
            # merit_anchor, the anchor is simply the min-hinge-merit point of
            # the whole pool — a violating seed with d_BL 18 outranks a safe
            # config at d_BL 52, so the search keeps hammering the better
            # basin instead of drifting to the first safe find (the v6 far
            # failure: reps that crossed into a bad safe config abandoned
            # the seed basin that contained d_BL<1).
            near = [o for o in with_metrics
                    if o["d_BG_min"] >= _NEAR_SAFE_DBG]
            anchor = None
            if merit_anchor and near:
                anchor = min(near, key=lambda o: _hinge_merit(o["d_BL_min"],
                                                              o["d_BG_min"]))
                anchor_kind = ("best_safe"
                               if anchor["d_BG_min"] >= D_BG_SAFE
                               else "near_safe_violating")
            elif not merit_anchor and safe_obs:
                anchor = min(safe_obs, key=lambda o: o["d_BL_min"])
                anchor_kind = "best_safe"
            elif not merit_anchor and near:
                anchor = min(near, key=lambda o: _hinge_merit(o["d_BL_min"],
                                                              o["d_BG_min"]))
                anchor_kind = "near_safe_violating"
            if best_metric is None or anchor is None:
                cur_shrink = 1.0
            elif anchor_kind == "near_safe_violating":
                # a hair inside the keep-out: tiny box to cross the boundary
                cur_shrink = _BOUNDARY_SHRINK
            elif prev is not None and best_metric > prev - _ADAPT_EPS:
                cur_shrink = min(1.0, _ADAPT["shrink"] * 2.0)
            else:
                cur_shrink = _ADAPT_TIGHT
            center_config = (dict(anchor["config"])
                             if anchor is not None and cur_shrink < 1.0
                             else None)
            # out-of-box anchor (e.g. banked seeds with wL_vel=5000, box max
            # 100): a GP box CLIPS the center into a different dynamics
            # regime entirely (observed: d_BL 16 -> 59-82). Perturb the TRUE
            # config unclipped instead — the simulate chokepoint is not
            # bounds-limited (refine_to_boundary precedent).
            if (center_config is not None
                    and not _in_bounds(center_config, BOUNDS)):
                jitter_anchor = dict(center_config)
                jitter_violating = (anchor_kind == "near_safe_violating")
                jitter_local_obs = with_metrics
                jitter_anchor_dbg = float(anchor["d_BG_min"])
                center_config = None   # skip the GP-box path entirely
        else:
            best_metric = min((o["d_BL_min"] for o in safe_obs), default=None)
            if best_metric is None:
                cur_shrink = 1.0         # nothing keep-out-safe yet: global
            elif prev is not None and best_metric > prev - _ADAPT_EPS:
                cur_shrink = min(1.0, _ADAPT["shrink"] * 2.0)   # plateau
            else:
                cur_shrink = _ADAPT_TIGHT    # improving: tighten around best
            pool = safe_obs or [o for o in obs if "config" in o]
            if pool and cur_shrink < 1.0:
                keyf = ((lambda o: o["d_BL_min"]) if safe_obs
                        else (lambda o: o.get("score", float("inf"))))
                center_config = dict(min(pool, key=keyf)["config"])
                anchor_kind = "best_safe" if safe_obs else "best_score"
            else:
                center_config = None     # fully global search
        shrink = cur_shrink
        _ADAPT.update(
            prev_best=best_metric if best_metric is not None else prev,
            shrink=cur_shrink, n_obs=len(obs))
        adapt_info = {"shrink": cur_shrink,
                      "center": ("out_of_box_jitter"
                                 if jitter_anchor is not None
                                 else anchor_kind if center_config is not None
                                 else "global"),
                      "best_metric": best_metric,
                      "mode": "boundary" if boundary else "safe_only"}

    # ---- search space: full box, or shrunk box around center_config ----
    if center_config is not None:
        space = _shrunk_space(center_config, shrink, BOUNDS, PARAM_NAMES)
    else:
        space = make_skopt_space()
    # effective per-dim bounds of the ACTIVE space (GP can only be told points
    # inside it)
    eff_bounds = {d.name: (float(d.low), float(d.high), BOUNDS[d.name][2])
                  for d in space}

    fit_obs = [o for o in obs if _in_bounds(o["config"], eff_bounds)]
    n_out_of_bounds = len(obs) - len(fit_obs)

    note = None
    if jitter_anchor is not None:
        # unclipped relative jitter of the true anchor config (no GP, no box)
        rng = np.random.default_rng(seed)
        sigma = 0.10 * shrink       # shrink 0.15 -> 1.5% relative perturbation
        raw_cands = []
        n_grad = 0
        ladder_need = 0.0
        if deficit_ladder and jitter_violating:
            # deficit-scaled crossing: targets sized to the actual boundary
            # deficit, one rung d_BL-aware (v8's fixed 0.6-2.5 m targets all
            # clipped onto one point)
            grad_cfgs, ladder_need = _deficit_ladder(
                jitter_anchor, jitter_anchor_dbg, jitter_local_obs,
                PARAM_NAMES)
            raw_cands.extend(grad_cfgs)
            n_grad = len(grad_cfgs)
        elif gradient_boundary and jitter_violating:
            # deliberate boundary crossing: linear d_BG model on the local
            # cloud, ladder steps along +grad(d_BG)
            grad_cfgs = _grad_candidates(jitter_anchor, jitter_local_obs,
                                         PARAM_NAMES,
                                         n_max=len(_GRAD_TARGETS))
            raw_cands.extend(grad_cfgs)
            n_grad = len(grad_cfgs)
        # sigma mix: half fine (sigma/3, clean boundary crossings), half
        # standard (exploration). deficit_ladder gates the mix on a VIOLATING
        # anchor — under a safe anchor there is no boundary to cross and the
        # fine draws only halve exploration (the v8 near-cell regression).
        mix = (gradient_boundary
               or (deficit_ladder and jitter_violating))
        # dual-basin (v10): a SAFE out-of-box anchor means there is no
        # boundary to cross — but jitter alone plateaus in the anchor's basin
        # (near sat at d_BL 11-13 for 40+ draws while v5's clipped-box GP
        # found sub-1 m IN-BOX configs). Spend half the draws on a v5-style
        # clipped shrunk-box GP so both basins stay in play.
        dual = dual_basin and not jitter_violating
        n_refine_viol = 0
        if dual and refine_gate:
            n_refine_viol = sum(
                1 for o in jitter_local_obs
                if _NEAR_SAFE_DBG <= o["d_BG_min"] < D_BG_SAFE)
            if n_refine_viol >= _REFINE_MIN_VIOL:
                dual = False        # crossed provenance: refine, don't mix
        n_draws = n_suggestions * 3
        n_box = n_draws // 2 if dual else 0
        jit_cands = []
        for i in range(n_draws - n_box):
            s_i = sigma / 3.0 if (mix and i % 2 == 0) else sigma
            cfg = {}
            for name in PARAM_NAMES:
                v = float(jitter_anchor.get(name, 0.0))
                jv = (v * float(rng.lognormal(0.0, s_i)) if v > 0
                      else v + float(rng.normal(0.0, s_i)))
                _lo2, _hi2, scale = BOUNDS[name]
                cfg[name] = max(1, int(round(jv))) if scale == "integer" \
                    else float(jv)
            jit_cands.append(cfg)
        box_cands: list = []
        if n_box:
            space_box = _shrunk_space(jitter_anchor, shrink, BOUNDS,
                                      PARAM_NAMES)
            eff_box = {d.name: (float(d.low), float(d.high),
                                BOUNDS[d.name][2]) for d in space_box}
            fit_box = [o for o in obs if _in_bounds(o["config"], eff_box)]
            if len(fit_box) >= _MIN_FIT:
                opt_box = Optimizer(space_box, base_estimator="GP",
                                    acq_func="EI", n_initial_points=0,
                                    acq_func_kwargs={"xi": xi},
                                    random_state=seed)
                def _y_box(o: dict) -> float:
                    if (o.get("d_BL_min") is not None
                            and o.get("d_BG_min") is not None):
                        return _hinge_merit(o["d_BL_min"], o["d_BG_min"])
                    return float(o["score"])
                opt_box.tell([_config_to_x(o["config"]) for o in fit_box],
                             [_y_box(o) for o in fit_box])
                box_cands = opt_box.ask(n_points=n_box)
            else:
                box_cands = Space(space_box).rvs(n_samples=n_box,
                                                 random_state=seed)
        # interleave so both basins survive the n_suggestions cut
        for a, b in zip(jit_cands, box_cands):
            raw_cands.extend([a, b])
        longer = jit_cands if len(jit_cands) > len(box_cands) else box_cands
        raw_cands.extend(longer[min(len(jit_cands), len(box_cands)):])
        note = (f"out-of-box anchor (exceeds the search box): proposing "
                f"UNCLIPPED relative perturbations (sigma={sigma:.3f}) of it "
                "instead of a clipped GP box")
        if n_box:
            note += (f"; dual-basin: {n_box} of {n_draws} draws come from a "
                     f"clipped GP box (shrink={shrink}) around the anchor "
                     "so the in-box basin stays in play")
        elif refine_gate and dual_basin and not jitter_violating:
            note += (f"; refine gate: {n_refine_viol} near-miss violating "
                     "observations mark this safe anchor as a CROSSING — "
                     "all draws refine its basin (dual mix suppressed)")
        if n_grad and deficit_ladder:
            note += (f"; first {n_grad} candidates: deficit-scaled "
                     f"+grad(d_BG) ladder (need {ladder_need:.3f} m, "
                     "incl. a d_BL-aware rung)")
        elif n_grad:
            note += (f"; first {n_grad} candidates step along the locally "
                     "fitted +grad(d_BG) to cross the keep-out deliberately")
    elif len(fit_obs) >= _MIN_FIT:
        opt = Optimizer(space, base_estimator="GP", acq_func="EI",
                        n_initial_points=0, acq_func_kwargs={"xi": xi},
                        random_state=seed)
        def _y(o: dict) -> float:
            # boundary mode: smooth hinge merit instead of the constrained
            # score, which cliffs at d_BG=80 and repels the GP from
            # near-boundary basins (banked far/mid seeds sit 4-6 cm inside)
            if (boundary and o.get("d_BL_min") is not None
                    and o.get("d_BG_min") is not None):
                return _hinge_merit(o["d_BL_min"], o["d_BG_min"])
            return float(o["score"])

        opt.tell([_config_to_x(o["config"]) for o in fit_obs],
                 [_y(o) for o in fit_obs])
        # ask extra so post-fixed_params dedup can still fill the quota
        raw_cands = opt.ask(n_points=n_suggestions * 3)
    else:
        note = (f"only {len(fit_obs)} in-bounds observations (<{_MIN_FIT}): "
                "sampled the search space instead of fitting a GP")
        raw_cands = Space(space).rvs(n_samples=n_suggestions * 3,
                                     random_state=seed)

    proposed: list[dict] = []
    prop_keys: set[tuple] = set()
    for x in raw_cands:
        cfg = dict(x) if isinstance(x, dict) else _coerce_config(list(x))
        cfg.update({k: float(v) for k, v in fixed_params.items()})
        if "Kkoz" in cfg:
            cfg["Kkoz"] = int(round(float(cfg["Kkoz"])))
        key = _cfg_key(cfg, PARAM_NAMES)
        if key in seen or key in prop_keys:
            continue
        prop_keys.add(key)
        proposed.append(cfg)
        if len(proposed) >= n_suggestions:
            break

    if not proposed:
        return {"ok": False,
                "error": "all candidates duplicated existing observations; "
                         "vary fixed_params or raise n_suggestions",
                "n_history_used": len(fit_obs)}

    # ---- optionally evaluate through the (possibly pinned) simulate ----
    evaluated: list[dict] = []
    n_sims = 0
    if evaluate:
        remaining = _remaining_budget()
        n_eval = len(proposed) if remaining is None else min(len(proposed),
                                                             remaining)
        if remaining is not None and n_eval == 0:
            note = ((note + "; ") if note else "") + \
                "sim budget exhausted — proposals returned unevaluated"
        for cfg in proposed[:n_eval]:
            p = Params()
            for k, v in cfg.items():
                setattr(p, k, v)
            # late-bound so the experiment harness's pinned simulate applies
            logs, score = _sim_mod.simulate(p)
            n_sims += 1
            d_BL = float(np.min(logs.d_BL))
            d_BG = float(np.min(logs.d_BG))
            raw = composite_score(d_BL, d_BG)
            obj = float(_objective(d_BL, d_BG, raw, "constrained"))
            rid = new_run_id()
            store_run(rid, {"logs": logs, "params": p, "score": float(score)})
            row = {"config": cfg, "d_BL_min": d_BL, "d_BG_min": d_BG,
                   "score": obj, "feasible": d_BG >= D_BG_SAFE, "run_id": rid}
            evaluated.append(row)
            _LOCAL_OBS.append({"config": dict(cfg), "score": obj,
                               "d_BL_min": d_BL, "d_BG_min": d_BG,
                               "feasible": d_BG >= D_BG_SAFE})

    out: dict = {
        "ok": True,
        "proposed": proposed,
        "evaluated": evaluated,
        "n_sims_used": n_sims,
        "n_history_used": len(fit_obs),
        "n_history_out_of_bounds": n_out_of_bounds,
    }
    if center_config is not None:
        out["search_box"] = (f"local, shrink={shrink} around center "
                             "(clipped into the full search box)")
    if adapt_info is not None:
        out["adaptive"] = adapt_info
    if note:
        out["note"] = note
    if evaluated:
        best = min(evaluated, key=lambda r: r["score"])
        safe = [r for r in evaluated if r["feasible"]]
        best_safe = min(safe, key=lambda r: r["d_BL_min"]) if safe else None
        out["best_config"] = best["config"]
        out["best_run_id"] = best["run_id"]
        out["summary"] = (
            f"evaluated {n_sims} GP-EI candidates (history n={len(fit_obs)}); "
            + (f"best safe d_BL_min={best_safe['d_BL_min']:.2f}m "
               f"(d_BG_min={best_safe['d_BG_min']:.2f}m)" if best_safe
               else "no keep-out-safe candidate this batch")
        )
    else:
        out["summary"] = (f"proposed {len(proposed)} configs "
                          f"(history n={len(fit_obs)}), none evaluated")
    return out
