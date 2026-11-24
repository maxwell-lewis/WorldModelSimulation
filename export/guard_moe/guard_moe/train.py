"""Train a GuardMoE on a pair cache.

    python -m guard_moe.train --data pairs.npz --out guard.pt --device cuda

Loss is MSE on the guard's acceleration (units of u_max) plus a small
load-balance term that keeps the routed experts in use. Validation is on
held-out *episodes*, and the checkpoint with the best validation MSE is kept.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field

import numpy as np
import torch

from . import data, model as model_lib
from .model import GuardMoE

EVAL_BATCH = 65536


@dataclass
class TrainConfig:
    epochs: int = 40
    batch_size: int = 2048
    lr: float = 3e-4
    balance_weight: float = 0.01
    val_frac: float = 0.1
    range_balance: float = 0.0
    seed: int = 0
    device: str = "cpu"
    model: dict = field(default_factory=dict)


def _to_device(pairs: data.Pairs, dev: torch.device):
    return tuple(torch.as_tensor(a, device=dev)
                 for a in (pairs.states, pairs.onehots, pairs.u_g))


@torch.no_grad()
def validation_mse(net: GuardMoE, states, onehots, u_g) -> float:
    net.eval()
    sq = sum(((net(states[i:i + EVAL_BATCH], onehots[i:i + EVAL_BATCH])
               - u_g[i:i + EVAL_BATCH]) ** 2).sum().item()
             for i in range(0, len(states), EVAL_BATCH))
    return sq / u_g.numel()


@torch.no_grad()
def expert_share(net: GuardMoE, states, onehots) -> np.ndarray:
    counts = torch.zeros(net.n_experts, dtype=torch.float64)
    for i in range(0, len(states), EVAL_BATCH):
        w = net.gate_weights(states[i:i + EVAL_BATCH], onehots[i:i + EVAL_BATCH])
        counts += (w > 0).sum(0).double().cpu()
    return (counts / counts.sum()).numpy()


def train(pairs: data.Pairs, cfg: TrainConfig, out: str,
          save_final: str | None = None, log=print) -> GuardMoE:
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    dev = torch.device(cfg.device)

    train_pairs, val_pairs = data.split_by_episode(pairs, cfg.val_frac, rng)
    sample_p = None
    if cfg.range_balance > 0:
        sample_p = data.range_balance_weights(train_pairs, cfg.range_balance)
        log(f"range balance {cfg.range_balance}: effective sample size "
            f"{1.0 / (sample_p ** 2).sum():,.0f} of {len(train_pairs):,}")
    tr = _to_device(train_pairs, dev)
    va = _to_device(val_pairs, dev)
    n = len(train_pairs)
    del train_pairs, val_pairs

    net = GuardMoE(**cfg.model).to(dev)
    total = sum(p.numel() for p in net.parameters())
    log(f"train {n:,} pairs, val {len(va[0]):,}; "
        f"{total:,} parameters, {net.active_params():,} active per sample")

    opt = torch.optim.AdamW(net.parameters(), lr=cfg.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs)
    best = float("inf")

    for epoch in range(cfg.epochs):
        net.train()
        order = (rng.permutation(n) if sample_p is None
                 else rng.choice(n, size=n, replace=True, p=sample_p))
        losses = []
        for i in range(0, n - cfg.batch_size + 1, cfg.batch_size):
            j = torch.as_tensor(order[i:i + cfg.batch_size], device=dev)
            pred, balance, _ = net.forward_with_aux(tr[0][j], tr[1][j])
            mse = torch.mean((pred - tr[2][j]) ** 2)
            loss = mse + cfg.balance_weight * balance
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(mse.item())
        sched.step()

        val = validation_mse(net, *va)
        log(f"epoch {epoch:3d}  train_mse {np.mean(losses):.3e}  val_mse {val:.3e}")
        if val < best:
            best = val
            model_lib.save(net, out, epoch=epoch, val_mse=val)
    log(f"best val_mse {best:.3e} -> {out}")
    if save_final:
        model_lib.save(net, save_final, epoch=cfg.epochs - 1)

    share = expert_share(net, va[0], va[1])
    live = int((share > 0).sum())
    verdict = "COLLAPSED" if share.max() > 0.60 or live < 4 else "ok"
    log(f"routing {verdict}: max expert share {100 * share.max():.1f}%, "
        f"{live}/{net.n_experts} experts live")
    return net


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help=".npz cache or JSONL directory")
    ap.add_argument("--out", required=True, help="best-validation checkpoint")
    ap.add_argument("--save-final", help="also save the last epoch here")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--range-balance", type=float, default=0.0, metavar="ALPHA")
    m = ap.add_argument_group("model")
    m.add_argument("--n-shared", type=int, default=1)
    m.add_argument("--n-routed", type=int, default=16)
    m.add_argument("--top-k", type=int, default=5)
    m.add_argument("--hidden", type=int, default=128)
    m.add_argument("--shared-hidden", type=int, default=192)
    m.add_argument("--depth", type=int, default=2)
    m.add_argument("--heads", nargs="+", default=list(model_lib.HEAD_KINDS))
    m.add_argument("--no-gate-geometry", action="store_true")
    m.add_argument("--range-steps", type=int, default=16)
    m.add_argument("--lookahead", type=int, default=4, metavar="K",
                   help="learned ballistic-lookahead horizons per craft pair")
    m.add_argument("--guidance", default="fixed", choices=("fixed", "init", "none"),
                   help="first two horizons: fixed at d/closing and sqrt(2d/u_max), "
                        "initialised there and learned, or all learned from scratch")
    args = ap.parse_args()

    cfg = TrainConfig(
        epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
        range_balance=args.range_balance, seed=args.seed, device=args.device,
        model=dict(n_shared=args.n_shared, n_routed=args.n_routed,
                   top_k=args.top_k, hidden=args.hidden,
                   shared_hidden=args.shared_hidden, depth=args.depth,
                   heads=tuple(args.heads),
                   gate_geometry=not args.no_gate_geometry,
                   range_steps=args.range_steps, lookahead=args.lookahead,
                   guidance=args.guidance))
    log = lambda msg: print(msg, flush=True)
    train(data.load(args.data), cfg, args.out, args.save_final, log=log)


if __name__ == "__main__":
    main()
