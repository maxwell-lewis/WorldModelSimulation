"""World model v2: physics-informed — learn only the guard's action.

(A_d, B_d) are known exactly, Lady is ballistic, Bandit's control is our
own input; the single unknown in the transition function is the guard
policy's acceleration. Learn û_g = f(state, guard_onehot); the planner then
propagates all three craft through the exact dynamics. Bandit/Lady
prediction error is zero by construction — docking precision stops being
model-limited.

Training pairs come from the episode JSONL (steps carry u_g): the action
stored on step i+1 is the one computed from the state at step i.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from dataset import GUARD_POLICIES, U_SCALE, _state_scale


class GuardNet(nn.Module):
    """û_g (in units of 0.05 m/s²) from normalized state + guard one-hot."""

    def __init__(self, hidden: int = 256, depth: int = 3):
        super().__init__()
        dims = [18 + len(GUARD_POLICIES)] + [hidden] * depth
        layers: list[nn.Module] = []
        for a, b in zip(dims[:-1], dims[1:]):
            layers += [nn.Linear(a, b), nn.SiLU()]
        layers.append(nn.Linear(hidden, 3))
        self.net = nn.Sequential(*layers)

    def forward(self, state, guard_onehot):
        return self.net(torch.cat([state, guard_onehot], dim=-1))


def load_pairs(data_dir: str | Path):
    scale = _state_scale()
    states, onehots, u_gs, eps = [], [], [], []
    files = sorted(Path(data_dir).glob("episodes_*.jsonl"))
    if not files:
        raise FileNotFoundError(f"no episodes_*.jsonl under {data_dir}")
    for fpath in files:
        with open(fpath) as fh:
            for line in fh:
                ep = json.loads(line)
                steps = ep["steps"]
                for i in range(len(steps) - 1):
                    s = steps[i]
                    states.append(
                        np.concatenate([s["x_b"], s["x_l"], s["x_g"]]) / scale
                    )
                    nxt = steps[i + 1]
                    onehot = np.zeros(len(GUARD_POLICIES))
                    onehot[
                        GUARD_POLICIES.index(nxt.get("guard_policy") or ep["guard_policy"])
                    ] = 1.0
                    u_gs.append(np.asarray(nxt["u_g"]) / U_SCALE)
                    onehots.append(onehot)
                    eps.append(f"{ep['guard_policy']}:{fpath.name}:{ep['seed']}")
    return (
        np.stack(states).astype(np.float32),
        np.stack(onehots).astype(np.float32),
        np.stack(u_gs).astype(np.float32),
        np.array(eps),
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="../data")
    ap.add_argument("--out", default="checkpoints/v2_guard.pt")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--depth", type=int, default=3)
    ap.add_argument("--arch", choices=["dense", "moe"], default="dense")
    ap.add_argument("--n-experts", type=int, default=8)
    ap.add_argument("--top-k", type=int, default=2)
    ap.add_argument("--balance-weight", type=float, default=0.01)
    ap.add_argument("--save-final", default=None,
                    help="also write the final-epoch weights to this path "
                         "(the --out checkpoint stays best-val)")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    states, onehots, u_gs, eps = load_pairs(args.data)

    uniq = np.unique(eps)
    rng.shuffle(uniq)
    val_eps = set(uniq[: max(1, len(uniq) // 10)].tolist())
    vm = np.isin(eps, list(val_eps))
    tr = (states[~vm], onehots[~vm], u_gs[~vm])
    va = (
        torch.as_tensor(states[vm]),
        torch.as_tensor(onehots[vm]),
        torch.as_tensor(u_gs[vm]),
    )
    print(f"train {len(tr[0])} pairs, val {len(va[0])}")

    if args.arch == "moe":
        from moe_guard import MoEGuardNet
        model = MoEGuardNet(n_experts=args.n_experts, top_k=args.top_k,
                            hidden=args.hidden, depth=args.depth)
        meta = {"n_experts": args.n_experts, "top_k": args.top_k,
                "hidden": args.hidden, "depth": args.depth}
    else:
        model = GuardNet(hidden=args.hidden, depth=args.depth)
        meta = {"hidden": args.hidden, "depth": args.depth}
    if args.arch == "moe":
        # The gate runs on every sample, so it counts as active.
        n_active = (
            sum(p.numel() for p in model.experts[0].parameters()) * args.top_k
            + sum(p.numel() for p in model.gate.parameters())
        )
        print(f"arch {args.arch}: {sum(p.numel() for p in model.parameters()):,} "
              f"parameters, {n_active:,} active per sample")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    best = float("inf")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)

    n = len(tr[0])
    for epoch in range(args.epochs):
        model.train()
        idx = rng.permutation(n)
        epoch_counts = torch.zeros(args.n_experts, dtype=torch.long)
        losses = []
        for i in range(0, n - args.batch_size + 1, args.batch_size):
            j = idx[i : i + args.batch_size]
            sb = torch.as_tensor(tr[0][j])
            ob = torch.as_tensor(tr[1][j])
            if args.arch == "moe":
                pred, balance, counts = model.forward_with_aux(sb, ob)
                mse = torch.mean((pred - torch.as_tensor(tr[2][j])) ** 2)
                loss = mse + args.balance_weight * balance
                epoch_counts += counts
                # Report plain MSE: the balance term is ~1.0 and would put a
                # constant offset on a column labelled train_mse.
                reported = mse
            else:
                pred = model(sb, ob)
                loss = torch.mean((pred - torch.as_tensor(tr[2][j])) ** 2)
                reported = loss
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(reported.item())
        sched.step()
        model.eval()
        with torch.no_grad():
            val = torch.mean((model(va[0], va[1]) - va[2]) ** 2).item()
        print(f"epoch {epoch:3d}  train_mse {np.mean(losses):.3e}  val_mse {val:.3e}",
              flush=True)
        if args.arch == "moe":
            util = (epoch_counts.double() / epoch_counts.sum()).numpy()
            print("    expert util " +
                  " ".join(f"{100*u:4.1f}%" for u in util), flush=True)
        if val < best:
            best = val
            from load_guard_net import save_guard_net
            save_guard_net(model, args.out, **meta)
    # val MSE is in (u/0.05)² units: 1e-4 ≈ 5e-4 m/s² RMS per axis.
    print(f"best val_mse {best:.3e} → {args.out}")

    if args.save_final:
        from load_guard_net import save_guard_net
        save_guard_net(model, args.save_final, **meta)
        print(f"final-epoch weights → {args.save_final}")

    if args.arch == "moe":
        model.eval()
        counts = torch.zeros(len(GUARD_POLICIES), args.n_experts, dtype=torch.long)
        with torch.no_grad():
            for i in range(0, len(va[0]), 65536):
                sl = slice(i, i + 65536)
                w = model.gate_weights(va[0][sl], va[1][sl])
                g = va[1][sl].argmax(1)
                for e in range(args.n_experts):
                    sel = (w[:, e] > 0).long()
                    counts[:, e] += torch.bincount(
                        g, weights=sel.double(), minlength=len(GUARD_POLICIES)
                    ).long()
        print("\nrouting matrix (val, FINAL-epoch model), "
              "% of each guard's samples per expert:")
        print(" " * 16 + " ".join(f"  e{e}" for e in range(args.n_experts)))
        for gi, name in enumerate(GUARD_POLICIES):
            row = counts[gi].double()
            row = 100 * row / max(row.sum().item(), 1)
            print(f"{name:16s} " + " ".join(f"{v:4.0f}" for v in row))

        share = counts.sum(0).double() / counts.sum().double()
        live = int((share > 0).sum())
        print(f"\nexpert share: " + " ".join(f"{100*s:.1f}%" for s in share))
        if share.max() > 0.60 or live < 4:
            print(f"COLLAPSE: max share {100*share.max():.1f}% (limit 60%), "
                  f"{live} experts live (minimum 4). This run FAILED.")
        else:
            print("no collapse: max share "
                  f"{100*share.max():.1f}%, {live} experts live")


if __name__ == "__main__":
    main()
