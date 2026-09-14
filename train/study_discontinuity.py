"""Is the world model's error caused by the opponent's discontinuity?

The endgame guard model fits held-out data to 3-7% of u_max and is ~86% wrong
along the trajectory the planner flies. The question this harness answers is
whether that is a property of one guard and one training run, or a structural
limit of fitting a memoryless smooth regressor to a control law containing an
``if``. The distinction decides how the system behaves against opponents that
do not exist yet.

The independent variable is measured separately by ``study_transect.py``, which
sorts the five shipped guards into three rungs: continuous, discontinuous, and
discontinuous with hysteresis.

Experiments, each answering one alternative explanation:

  E1  the ladder under matched conditions - does error track the jump size?
  E2  capacity and data sweeps      - is it a budget problem?      (falsifier)
  E3  feature ablation              - is it missing arithmetic?    (falsifier)
  E4  gated two-expert head         - is it the hypothesis class?
  E5  history input on a hysteretic guard - is memory the floor?
  E6  train continuous, test discontinuous - does anything transfer?

    python study_discontinuity.py --experiments E1 E2
    python study_discontinuity.py --experiments all --epochs 20

Reads the episode JSONL already in ``data/``; writes nothing but a results
table (and ``--json`` if asked).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from dataset import GUARD_POLICIES, U_SCALE, _state_scale

CONTINUOUS = ["pd", "lqdg", "lqdg_defender"]
DISCONTINUOUS = ["sentinel"]
HYSTERETIC = ["lqdg_hybrid"]

# Where each guard branches, and on which range. Used to stratify the error
# around the switch and never as a model input — the point of the study is
# whether a model can find these unaided.
SWITCHES = {
    "sentinel": ("bl", [50.0]),
    "lqdg_hybrid": ("gb", [250.0, 350.0]),
}
# Continuous guards get the same stratification against a fictitious threshold,
# as a control: if the switch band is special for them too, the metric is
# measuring something other than the branch.
CONTROL_SWITCH = ("bl", [50.0])


# --------------------------------------------------------------------------
# data
# --------------------------------------------------------------------------

def load_guard(data_dir: Path, guard: str, cap: int | None = None):
    """Every (state, next u_g) pair for one guard, with the two ranges kept.

    The action is taken from the *next* step because that is the command issued
    in response to the recorded state — the same convention as
    ``train_guard.load_pairs``.
    """
    scale = _state_scale()
    states, actions, d_bl, d_gb, ep_ids = [], [], [], [], []
    ep_counter = 0
    for path in sorted(data_dir.glob("episodes_*.jsonl")):
        with open(path) as fh:
            for line in fh:
                ep = json.loads(line)
                if ep["guard_policy"] != guard:
                    break  # one guard per file; skip the rest cheaply
                ep_counter += 1
                steps = ep["steps"]
                for i in range(len(steps) - 1):
                    s = steps[i]
                    xb = np.asarray(s["x_b"])
                    xl = np.asarray(s["x_l"])
                    xg = np.asarray(s["x_g"])
                    states.append(np.concatenate([xb, xl, xg]) / scale)
                    actions.append(np.asarray(steps[i + 1]["u_g"]) / U_SCALE)
                    d_bl.append(np.linalg.norm(xb[:3] - xl[:3]))
                    d_gb.append(np.linalg.norm(xg[:3] - xb[:3]))
                    ep_ids.append(ep_counter)
    if not states:
        raise SystemExit(f"no data for {guard} under {data_dir}")
    s = np.asarray(states, dtype=np.float32)
    a = np.asarray(actions, dtype=np.float32)
    r = np.stack([np.asarray(d_bl), np.asarray(d_gb)], axis=1)
    e = np.asarray(ep_ids)
    if cap is not None and len(s) > cap:
        # Truncate rather than subsample: E5 stacks consecutive steps into a
        # history, and a random subsample of rows is not a history of anything.
        s, a, r, e = s[:cap], a[:cap], r[:cap], e[:cap]
    return s, a, r, e


def switch_distance(guard: str, ranges: np.ndarray) -> np.ndarray:
    """Distance to the nearest documented branch, in metres."""
    var, thresholds = SWITCHES.get(guard, CONTROL_SWITCH)
    d = ranges[:, 0] if var == "bl" else ranges[:, 1]
    return np.min(np.abs(d[:, None] - np.asarray(thresholds)[None, :]), axis=1)


# --------------------------------------------------------------------------
# features (E3) and history (E5)
# --------------------------------------------------------------------------

def geometry_features(s_norm: np.ndarray) -> np.ndarray:
    """Generic relative-geometry invariants, appended to the raw state.

    Nothing here encodes a guard's parameters. These are the quantities any
    pursuit law is written in — ranges, bearings, closing speed, a time-to-go
    proxy — and the point of the ablation is that an MLP given raw coordinates
    must synthesise all of them (norms, a dot product, a division) before it can
    even locate a switch.
    """
    scale = _state_scale()
    x = s_norm * scale
    r_b, v_b = x[:, 0:3], x[:, 3:6]
    r_l, v_l = x[:, 6:9], x[:, 9:12]
    r_g, v_g = x[:, 12:15], x[:, 15:18]

    bl = r_b - r_l
    gb = r_b - r_g
    d_bl = np.linalg.norm(bl, axis=1, keepdims=True)
    d_gb = np.linalg.norm(gb, axis=1, keepdims=True)
    eps = 1e-9
    u_bl = bl / (d_bl + eps)
    u_gb = gb / (d_gb + eps)
    dv_bl = v_b - v_l
    dv_gb = v_b - v_g
    closing = -np.sum(dv_gb * u_gb, axis=1, keepdims=True)
    t_go = d_gb / np.clip(closing, 0.1, None)

    feats = np.concatenate(
        [
            d_bl / 1000.0,
            d_gb / 1000.0,
            np.log10(d_bl + 1.0),
            np.log10(d_gb + 1.0),
            u_bl,
            u_gb,
            dv_bl,
            dv_gb,
            closing,
            np.clip(t_go, 0.0, 1e3) / 100.0,
        ],
        axis=1,
    )
    return np.concatenate([s_norm, feats.astype(np.float32)], axis=1)


# --------------------------------------------------------------------------
# models
# --------------------------------------------------------------------------

class Mlp(nn.Module):
    """The shipped architecture, with the input width left free."""

    def __init__(self, in_dim: int, hidden: int = 256, depth: int = 3):
        super().__init__()
        dims = [in_dim] + [hidden] * depth
        layers: list[nn.Module] = []
        for a, b in zip(dims[:-1], dims[1:]):
            layers += [nn.Linear(a, b), nn.SiLU()]
        layers.append(nn.Linear(hidden, 3))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class GatedExperts(nn.Module):
    """Two expert heads and a learned gate over them.

    A softmax gate can saturate, so this class *can* represent a jump: the
    output switches branches as the gate crosses over. An ordinary MLP has to
    approximate the same jump with a steep continuous ramp. Parameter count is
    matched to the plain MLP it is compared against by halving the width.
    """

    def __init__(self, in_dim: int, hidden: int = 181, depth: int = 3, experts: int = 2):
        super().__init__()
        self.experts = nn.ModuleList(
            [Mlp(in_dim, hidden, depth) for _ in range(experts)]
        )
        self.gate = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.SiLU(), nn.Linear(hidden, experts)
        )

    def forward(self, x):
        w = torch.softmax(self.gate(x), dim=-1).unsqueeze(-1)
        y = torch.stack([e(x) for e in self.experts], dim=1)
        return (w * y).sum(dim=1)


def n_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


# --------------------------------------------------------------------------
# train / evaluate one cell
# --------------------------------------------------------------------------

def run_cell(
    s: np.ndarray,
    a: np.ndarray,
    switch_d: np.ndarray,
    *,
    model: nn.Module,
    epochs: int,
    batch: int = 4096,
    lr: float = 2e-3,
    seed: int = 0,
    eval_only: tuple | None = None,
):
    """Fit one model and report error overall and near the switch."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(s))
    s, a, switch_d = s[perm], a[perm], switch_d[perm]
    cut = int(len(s) * 0.9)

    st = torch.as_tensor(s[:cut])
    at = torch.as_tensor(a[:cut])
    sv = torch.as_tensor(s[cut:])
    av = torch.as_tensor(a[cut:])
    dv = switch_d[cut:]

    if eval_only is None:
        opt = torch.optim.AdamW(model.parameters(), lr=lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        for _ in range(epochs):
            model.train()
            idx = torch.randperm(len(st))
            for k in range(0, len(st), batch):
                b = idx[k : k + batch]
                loss = nn.functional.mse_loss(model(st[b]), at[b])
                opt.zero_grad()
                loss.backward()
                opt.step()
            sched.step()
    else:
        sv, av, dv = eval_only

    model.eval()
    with torch.no_grad():
        pred = model(sv)
        err = torch.sqrt(((pred - av) ** 2).mean(dim=1)).numpy()

    near = dv < 5.0        # within 5 m of the branch
    far = dv > 50.0        # comfortably away from it
    return {
        "rms": float(np.sqrt((err**2).mean())),
        "rms_near_switch": float(np.sqrt((err[near] ** 2).mean())) if near.any() else float("nan"),
        "rms_far": float(np.sqrt((err[far] ** 2).mean())) if far.any() else float("nan"),
        "n_near": int(near.sum()),
        "n": len(sv),
        "params": n_params(model),
    }


def pct(x: float) -> str:
    return "   n/a" if np.isnan(x) else f"{x * 100:6.2f}"


# --------------------------------------------------------------------------
# experiments
# --------------------------------------------------------------------------

def e1_ladder(data, args, results):
    print("\n=== E1  the ladder: same architecture, same budget, one per guard ===")
    print(
        f"{'guard':<15} {'rung':<22} {'RMS':>7} {'near switch':>12} {'far':>7} "
        f"{'saturated':>10} {'mean|u|':>8}"
    )
    for guard in GUARD_POLICIES:
        s, a, r, _ = data[guard]
        d = switch_distance(guard, r)
        # How much of the time the command sits on the clip, and how big it is.
        # A law that is saturated almost always is effectively bang-bang: its
        # output is a sign pattern, and every error near a sign boundary costs
        # the full clip rather than a small residual.
        sat = float((np.abs(a) > 0.999).any(axis=1).mean())
        mag = float(np.linalg.norm(a, axis=1).mean())
        m = Mlp(s.shape[1], args.hidden, args.depth)
        out = run_cell(s, a, d, model=m, epochs=args.epochs)
        rung = (
            "continuous" if guard in CONTINUOUS
            else "discontinuous" if guard in DISCONTINUOUS
            else "discontinuous + memory"
        )
        print(
            f"{guard:<15} {rung:<22} {pct(out['rms'])} {pct(out['rms_near_switch']):>12} "
            f"{pct(out['rms_far'])} {sat * 100:9.1f}% {mag:8.4f}"
        )
        out["saturated_frac"] = sat
        out["mean_command"] = mag
        results[f"E1:{guard}"] = out


def e2_sweeps(data, args, results):
    print("\n=== E2  budget sweeps on sentinel (the falsifier) ===")
    s, a, r, _ = data["sentinel"]
    d = switch_distance("sentinel", r)

    print("capacity:")
    print(f"{'hidden':>8} {'depth':>6} {'params':>9} {'RMS':>7} {'near switch':>12}")
    for hidden, depth in [(128, 3), (256, 3), (256, 4), (512, 3), (512, 6)]:
        m = Mlp(s.shape[1], hidden, depth)
        out = run_cell(s, a, d, model=m, epochs=args.epochs)
        print(
            f"{hidden:8d} {depth:6d} {out['params']:9d} {pct(out['rms'])} "
            f"{pct(out['rms_near_switch']):>12}"
        )
        results[f"E2:cap:{hidden}x{depth}"] = out

    print("data:")
    print(f"{'fraction':>9} {'samples':>9} {'RMS':>7} {'near switch':>12}")
    for frac in [0.25, 0.5, 1.0]:
        k = int(len(s) * frac)
        m = Mlp(s.shape[1], args.hidden, args.depth)
        out = run_cell(s[:k], a[:k], d[:k], model=m, epochs=args.epochs)
        print(f"{frac:9.2f} {k:9d} {pct(out['rms'])} {pct(out['rms_near_switch']):>12}")
        results[f"E2:data:{frac}"] = out


def e3_features(data, args, results):
    print("\n=== E3  feature ablation on sentinel (the other falsifier) ===")
    s, a, r, _ = data["sentinel"]
    d = switch_distance("sentinel", r)
    print(f"{'inputs':<28} {'dim':>5} {'RMS':>7} {'near switch':>12}")
    for name, feats in [("raw state", s), ("raw + geometry invariants", geometry_features(s))]:
        m = Mlp(feats.shape[1], args.hidden, args.depth)
        out = run_cell(feats, a, d, model=m, epochs=args.epochs)
        print(f"{name:<28} {feats.shape[1]:5d} {pct(out['rms'])} {pct(out['rms_near_switch']):>12}")
        results[f"E3:{name}"] = out


def e4_gated(data, args, results):
    print("\n=== E4  hypothesis class: gated experts vs plain MLP, matched params ===")
    for guard in ["sentinel", "lqdg_hybrid"]:
        s, a, r, _ = data[guard]
        d = switch_distance(guard, r)
        plain = Mlp(s.shape[1], args.hidden, args.depth)
        gated = GatedExperts(s.shape[1], hidden=181, depth=args.depth)
        for name, m in [("plain MLP", plain), ("gated 2-expert", gated)]:
            out = run_cell(s, a, d, model=m, epochs=args.epochs)
            print(
                f"{guard:<15} {name:<16} params {out['params']:8d}  "
                f"RMS {pct(out['rms'])}  near switch {pct(out['rms_near_switch'])}"
            )
            results[f"E4:{guard}:{name}"] = out


def e5_memory(data, args, results):
    print("\n=== E5  memory: does state history close the hysteresis gap? ===")
    print("(history is built from consecutive samples within an episode; see note)")
    guard = "lqdg_hybrid"
    s, a, r, ep = data[guard]
    d = switch_distance(guard, r)
    for k in [1, 2, 4, 8]:
        if k == 1:
            feats, aa, dd = s, a, d
        else:
            # Stack k consecutive steps, keeping only windows that lie inside a
            # single episode — a window straddling a boundary is a history of
            # two different runs and would teach the model noise.
            cols = [s[i : len(s) - (k - 1 - i)] for i in range(k)]
            feats = np.concatenate(cols, axis=1)
            aa = a[k - 1 :]
            dd = d[k - 1 :]
            same = ep[k - 1 :] == ep[: len(ep) - (k - 1)]
            feats, aa, dd = feats[same], aa[same], dd[same]
        m = Mlp(feats.shape[1], args.hidden, args.depth)
        out = run_cell(feats, aa, dd, model=m, epochs=args.epochs)
        print(
            f"history k={k:<2} dim {feats.shape[1]:4d}  RMS {pct(out['rms'])}  "
            f"near switch {pct(out['rms_near_switch'])}"
        )
        results[f"E5:k={k}"] = out


def e6_transfer(data, args, results):
    print("\n=== E6  transfer: train on the continuous three, test on the rest ===")
    s = np.concatenate([data[g][0] for g in CONTINUOUS])
    a = np.concatenate([data[g][1] for g in CONTINUOUS])
    r = np.concatenate([data[g][2] for g in CONTINUOUS])
    d = switch_distance("pd", r)
    m = Mlp(s.shape[1], args.hidden, args.depth)
    out = run_cell(s, a, d, model=m, epochs=args.epochs)
    print(f"{'trained on pd+lqdg+lqdg_defender':<34} RMS {pct(out['rms'])}")
    results["E6:train"] = out

    for guard in DISCONTINUOUS + HYSTERETIC + CONTINUOUS:
        gs, ga, gr, _ = data[guard]
        gd = switch_distance(guard, gr)
        n = min(len(gs), 60000)
        ev = (torch.as_tensor(gs[:n]), torch.as_tensor(ga[:n]), gd[:n])
        out = run_cell(gs, ga, gd, model=m, epochs=0, eval_only=ev)
        seen = "seen" if guard in CONTINUOUS else "UNSEEN"
        print(
            f"  evaluated on {guard:<15} ({seen:<6})  RMS {pct(out['rms'])}  "
            f"near switch {pct(out['rms_near_switch'])}"
        )
        results[f"E6:eval:{guard}"] = out


EXPERIMENTS = {"E1": e1_ladder, "E2": e2_sweeps, "E3": e3_features,
               "E4": e4_gated, "E5": e5_memory, "E6": e6_transfer}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="../data")
    ap.add_argument("--experiments", nargs="+", default=["E1"])
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--depth", type=int, default=3)
    ap.add_argument("--cap", type=int, default=250_000,
                    help="max pairs per guard, so every cell is a fair comparison")
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    names = list(EXPERIMENTS) if "all" in args.experiments else args.experiments
    data_dir = Path(args.data)

    print(f"loading from {data_dir.resolve()} (cap {args.cap} pairs per guard)")
    data = {}
    for guard in GUARD_POLICIES:
        t0 = time.time()
        data[guard] = load_guard(data_dir, guard, args.cap)
        print(f"  {guard:<15} {len(data[guard][0]):7d} pairs  ({time.time() - t0:.1f} s)")

    print(
        "\nAll errors are RMS as a fraction of u_clip, in percent. 'near switch' is\n"
        "within 5 m of the guard's documented branch; continuous guards are scored\n"
        "against a fictitious branch at 50 m as a control."
    )

    results: dict[str, dict] = {}
    for name in names:
        EXPERIMENTS[name](data, args, results)

    if args.json:
        Path(args.json).write_text(json.dumps(results, indent=2))
        print(f"\nwrote {args.json}")


if __name__ == "__main__":
    main()
