"""One place that turns a checkpoint file into a guard network.

Checkpoints carry an `arch` key. Files written before the MoE existed do not,
and for those absence means "dense" -- `checkpoints/v2_guard6.pt` and every
earlier checkpoint must keep loading with their bytes unchanged.
"""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn


def load_guard_net(ckpt_path: str) -> nn.Module:
    """Return an eval-mode network with a forward(state, guard_onehot)."""
    from moe_guard import DeepSeekMoEGuardNet, MoEGuardNet
    from train_guard import GuardNet

    obj = torch.load(ckpt_path, map_location="cpu")
    if not (isinstance(obj, dict) and "state_dict" in obj):
        # Legacy raw state_dict checkpoints, dense at default width.
        net = GuardNet()
        net.load_state_dict(obj)
        net.eval()
        return net

    if "lookahead" in obj:
        # Written by the export package's GuardMoE (export/guard_moe), which
        # adds the CW lookahead features this module's DeepSeekMoEGuardNet
        # does not have. Its forward has the same (state, onehot) signature.
        return _load_export_guard_moe(ckpt_path)

    arch = obj.get("arch", "dense")
    if arch == "dense":
        net = GuardNet(hidden=obj["hidden"], depth=obj["depth"])
    elif arch == "moe":
        net = MoEGuardNet(
            n_experts=obj["n_experts"], top_k=obj["top_k"],
            hidden=obj["hidden"], depth=obj["depth"],
        )
    elif arch == "dsmoe":
        net = DeepSeekMoEGuardNet(
            n_shared=obj["n_shared"], n_routed=obj["n_routed"],
            top_k=obj["top_k"], hidden=obj["hidden"],
            shared_hidden=obj["shared_hidden"], depth=obj["depth"],
            heads=tuple(obj["heads"]),
            gate_geometry=obj.get("gate_geometry", False),
            range_steps=obj.get("range_steps", 0),
        )
    else:
        raise ValueError(
            f"{ckpt_path}: unknown arch {arch!r}; "
            "expected 'dense', 'moe' or 'dsmoe'"
        )
    net.load_state_dict(obj["state_dict"])
    net.eval()
    return net


def _load_export_guard_moe(ckpt_path: str) -> nn.Module:
    import sys

    export = Path(__file__).resolve().parent.parent / "export" / "guard_moe"
    if str(export) not in sys.path:
        sys.path.insert(0, str(export))
    import guard_moe

    return guard_moe.load(ckpt_path)


def _shape_of(mlp: nn.Sequential) -> dict:
    """(hidden, depth) of a `[Linear, SiLU] * depth + [Linear]` stack."""
    linears = [m for m in mlp if isinstance(m, nn.Linear)]
    return {"hidden": linears[0].out_features, "depth": len(linears) - 1}


def save_guard_net(model: nn.Module, path: str | Path, **meta) -> None:
    """Write a checkpoint that `load_guard_net` can read back.

    The keys `load_guard_net` needs to rebuild the model are read off the
    model itself, so a caller that passes no `**meta` -- or stale `**meta` --
    still gets a loadable file. Extra caller metadata is preserved.
    """
    from moe_guard import DeepSeekMoEGuardNet, MoEGuardNet

    if isinstance(model, DeepSeekMoEGuardNet):
        derived = {
            "arch": "dsmoe",
            "n_shared": len(model.shared),
            "n_routed": model.n_experts,
            "top_k": model.top_k,
            "heads": list(model.heads),
            "gate_geometry": model.gate_geometry,
            "range_steps": model.range_steps,
            "shared_hidden": _shape_of(model.shared[0])["hidden"],
            **_shape_of(model.routed[0]),
        }
    elif isinstance(model, MoEGuardNet):
        derived = {
            "arch": "moe",
            "n_experts": model.n_experts,
            "top_k": model.top_k,
            **_shape_of(model.experts[0]),
        }
    else:
        derived = {"arch": "dense", **_shape_of(model.net)}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({**meta, **derived, "state_dict": model.state_dict()}, path)
