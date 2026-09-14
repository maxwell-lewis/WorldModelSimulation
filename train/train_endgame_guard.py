"""Train the endgame world model: û_g(state) for the global-game Guard.

This is the v2 "physics-informed" split carried into the global game. The
Bandit's and Lady's motion is HCW — exact, known, free — so the only thing
worth a network is the opponent's action. The model therefore predicts the
Guard's commanded acceleration in Lady's LVLH frame from the relative state,
and the planner propagates everything else itself.

Why not reuse ``checkpoints/v2_guard5.pt``: that one learned ``sentinel`` at
*local* gains (r_block 15 m, engage_dist 50 m) over separations under 2 km. The
global endgame meets the same law at kilometre gains (r_block 2000 m,
engage_dist 8000 m) from tens of kilometres out. Same policy, different regime,
and a network is only defined where it was trained.

Data comes from ``cargo run --release -p lbg-agent --bin gen-endgame-data``.

Weights are exported as JSON rather than a ``.pt`` because the consumer is
Rust: the planner runs inside ``lbg-agent``, and a three-layer MLP is a few
matrix multiplies. Adding a Torch runtime to the crate to avoid writing them
would be the tail wagging the dog.

    python train_endgame_guard.py --data data_endgame/endgame.jsonl \
        --out checkpoints/endgame_guard.json --epochs 30
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

# Same normalisation as the local game (dataset.py), so the two models are
# directly comparable: positions in km, velocities in m/s, actions in u_max.
POS_SCALE = 1000.0
VEL_SCALE = 1.0
U_SCALE = 0.05


def state_scale() -> np.ndarray:
    per_craft = [POS_SCALE] * 3 + [VEL_SCALE] * 3
    return np.array(per_craft * 3, dtype=np.float64)


class EndgameGuardNet(nn.Module):
    """û_g (in units of u_max) from the normalised 18-vector relative state."""

    def __init__(self, hidden: int = 128, depth: int = 3):
        super().__init__()
        dims = [18] + [hidden] * depth
        layers: list[nn.Module] = []
        for a, b in zip(dims[:-1], dims[1:]):
            layers += [nn.Linear(a, b), nn.SiLU()]
        layers.append(nn.Linear(hidden, 3))
        self.net = nn.Sequential(*layers)

    def forward(self, s):
        return self.net(s)


def load(paths: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read one or more shards.

    Rounds are kept as separate files rather than one growing file: the second
    round is DAgger data flown by the planner, and being able to weigh or drop
    a round is worth more than the tidiness of a single path.
    """
    states, actions, ranges = [], [], []
    for path in paths:
        with open(path) as fh:
            for line in fh:
                row = json.loads(line)
                states.append(row["s"])
                actions.append(row["u_g"])
                ranges.append(row["range"])
    s = np.asarray(states, dtype=np.float64) / state_scale()
    u = np.asarray(actions, dtype=np.float64) / U_SCALE
    return s, u, np.asarray(ranges)


def export(model: EndgameGuardNet, path: str, meta: dict) -> None:
    layers = []
    for m in model.net:
        if isinstance(m, nn.Linear):
            layers.append(
                {
                    "w": m.weight.detach().cpu().numpy().tolist(),
                    "b": m.bias.detach().cpu().numpy().tolist(),
                }
            )
    blob = {
        "format": "endgame_guard_mlp_v1",
        "activation": "silu",
        "pos_scale": POS_SCALE,
        "vel_scale": VEL_SCALE,
        "u_scale": U_SCALE,
        "layers": layers,
        **meta,
    }
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(blob))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", default=["data_endgame/endgame.jsonl"])
    ap.add_argument("--out", default="checkpoints/endgame_guard.json")
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--depth", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--holdout", type=float, default=0.1)
    # The planner only queries the model inside the Guard's engage range, where
    # the Guard is `sentinel` and its command is a function of the state. Beyond
    # it the Guard tracks a cached bearing with hysteresis, which no memoryless
    # network can fit, and training on those samples spends capacity on a target
    # that is not a function of the input while wrecking the conditioning: the
    # range span would run from metres to 220 km.
    ap.add_argument("--max-range-m", type=float, default=60_000.0)
    args = ap.parse_args()

    s, u, rng_m = load(args.data)
    print("shards: " + ", ".join(args.data))
    keep = rng_m < args.max_range_m
    dropped = int((~keep).sum())
    s, u, rng_m = s[keep], u[keep], rng_m[keep]
    print(f"kept {len(s)} samples inside {args.max_range_m / 1000:.0f} km, dropped {dropped}")
    n = len(s)
    rs = np.random.default_rng(0)
    perm = rs.permutation(n)
    s, u, rng_m = s[perm], u[perm], rng_m[perm]
    cut = int(n * (1.0 - args.holdout))
    s_tr, u_tr = s[:cut], u[:cut]
    s_va, u_va, r_va = s[cut:], u[cut:], rng_m[cut:]
    print(f"{n} samples, {cut} train / {n - cut} val; ranges "
          f"{rng_m.min() / 1000:.1f}-{rng_m.max() / 1000:.0f} km")

    dev = "cpu"
    model = EndgameGuardNet(args.hidden, args.depth).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    st = torch.as_tensor(s_tr, dtype=torch.float32)
    ut = torch.as_tensor(u_tr, dtype=torch.float32)
    sv = torch.as_tensor(s_va, dtype=torch.float32)
    uv = torch.as_tensor(u_va, dtype=torch.float32)

    for epoch in range(args.epochs):
        model.train()
        idx = torch.randperm(len(st))
        total = 0.0
        for k in range(0, len(st), args.batch):
            b = idx[k : k + args.batch]
            loss = nn.functional.mse_loss(model(st[b]), ut[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss) * len(b)
        sched.step()
        model.eval()
        with torch.no_grad():
            pred = model(sv)
            val = float(nn.functional.mse_loss(pred, uv))
            # RMS error as a fraction of u_max is the number that matters: it is
            # how wrong the planner's opponent will be, per axis, per step.
            rms = float(torch.sqrt(((pred - uv) ** 2).mean()))
        print(f"epoch {epoch + 1:3d}  train {total / len(st):.5f}  "
              f"val {val:.5f}  rms {rms * 100:.2f}% of u_max")

    # Where the error lives matters more than its average: a model that is
    # accurate at 100 km and wrong at 100 m is useless for docking.
    model.eval()
    with torch.no_grad():
        pred = model(sv).numpy()
    err = np.sqrt(((pred - u_va) ** 2).mean(axis=1))
    edges = [0, 100, 1_000, 10_000, 50_000, 250_000]
    print("\nerror by range band (RMS, % of u_max):")
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (r_va >= lo) & (r_va < hi)
        if m.sum():
            print(f"  {lo / 1000:6.1f}-{hi / 1000:6.1f} km  n={m.sum():7d}  "
                  f"{err[m].mean() * 100:6.2f}%")

    export(model, args.out, {"hidden": args.hidden, "depth": args.depth,
                             "val_mse": val, "val_rms_frac_umax": rms})
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
