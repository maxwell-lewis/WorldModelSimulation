"""Train the v0 deterministic delta world model."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from dataset import load_transitions, train_val_split
from model import DeltaMLP


def batches(data: dict, batch_size: int, rng: np.random.Generator):
    n = len(data["state"])
    idx = rng.permutation(n)
    for i in range(0, n - batch_size + 1, batch_size):
        j = idx[i : i + batch_size]
        yield (
            torch.as_tensor(data["state"][j], dtype=torch.float32),
            torch.as_tensor(data["u_b"][j], dtype=torch.float32),
            torch.as_tensor(data["guard_onehot"][j], dtype=torch.float32),
            torch.as_tensor(data["delta"][j], dtype=torch.float32),
        )


def evaluate(model: DeltaMLP, data: dict) -> float:
    model.eval()
    with torch.no_grad():
        pred = model(
            torch.as_tensor(data["state"], dtype=torch.float32),
            torch.as_tensor(data["u_b"], dtype=torch.float32),
            torch.as_tensor(data["guard_onehot"], dtype=torch.float32),
        )
        target = torch.as_tensor(data["delta"], dtype=torch.float32)
        return torch.mean((pred - target) ** 2).item()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="train/checkpoints/v0.pt")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch-size", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    data = load_transitions(args.data)
    train, val = train_val_split(data, seed=args.seed)
    print(f"train {len(train['state'])} transitions, val {len(val['state'])}")

    model = DeltaMLP()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    best = float("inf")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(args.epochs):
        model.train()
        losses = []
        for state, u_b, guard, delta in batches(train, args.batch_size, rng):
            pred = model(state, u_b, guard)
            loss = torch.mean((pred - delta) ** 2)
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
        val_mse = evaluate(model, val)
        print(f"epoch {epoch:3d}  train_mse {np.mean(losses):.3e}  val_mse {val_mse:.3e}")
        if val_mse < best:
            best = val_mse
            torch.save(model.state_dict(), args.out)
    print(f"best val_mse {best:.3e} → {args.out}")


if __name__ == "__main__":
    main()
