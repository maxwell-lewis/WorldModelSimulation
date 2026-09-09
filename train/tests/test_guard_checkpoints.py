"""Checkpoint round-trips, and back-compat with the shipped dense checkpoint."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

torch = pytest.importorskip("torch")

from load_guard_net import load_guard_net, save_guard_net
from moe_guard import MoEGuardNet
from train_guard import GuardNet

CKPT_DIR = Path(__file__).resolve().parents[1] / "checkpoints"


def _batch(n=4, n_guards=6):
    return torch.randn(n, 18), torch.eye(n_guards)[torch.arange(n) % n_guards]


def test_moe_round_trips_through_the_loader(tmp_path):
    net = MoEGuardNet(n_experts=8, top_k=2, hidden=256, depth=2)
    net.eval()
    path = tmp_path / "moe.pt"
    save_guard_net(net, path, n_experts=8, top_k=2, hidden=256, depth=2)

    loaded = load_guard_net(str(path))
    assert isinstance(loaded, MoEGuardNet)
    state, onehot = _batch()
    with torch.no_grad():
        assert torch.allclose(net(state, onehot), loaded(state, onehot))


def test_dense_round_trips_through_the_loader(tmp_path):
    net = GuardNet(hidden=64, depth=2)
    net.eval()
    path = tmp_path / "dense.pt"
    save_guard_net(net, path, hidden=64, depth=2)

    loaded = load_guard_net(str(path))
    assert isinstance(loaded, GuardNet)
    state, onehot = _batch()
    with torch.no_grad():
        assert torch.allclose(net(state, onehot), loaded(state, onehot))


def test_a_checkpoint_without_an_arch_key_loads_as_dense(tmp_path):
    """v2_guard6.pt predates the arch key. Absence must mean dense."""
    net = GuardNet(hidden=64, depth=2)
    path = tmp_path / "legacy.pt"
    torch.save({"state_dict": net.state_dict(), "hidden": 64, "depth": 2}, path)
    assert isinstance(load_guard_net(str(path)), GuardNet)


def test_the_shipped_six_way_checkpoint_still_loads():
    ckpt = CKPT_DIR / "v2_guard6.pt"
    if not ckpt.exists():
        pytest.skip(f"no checkpoint at {ckpt}")
    net = load_guard_net(str(ckpt))
    assert isinstance(net, GuardNet)
    state, onehot = _batch()
    with torch.no_grad():
        assert net(state, onehot).shape == (4, 3)


def test_expert_bank_still_works_on_the_shipped_checkpoint():
    ckpt = CKPT_DIR / "v2_guard6.pt"
    if not ckpt.exists():
        pytest.skip(f"no checkpoint at {ckpt}")
    from dataset import GUARD_POLICIES
    from router import ExpertBank

    import numpy as np

    bank = ExpertBank(str(ckpt))
    state = np.concatenate([
        [500.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [200.0, 50.0, 0.0, 0.0, 0.0, 0.0],
    ])
    preds = bank.predict(state)
    assert preds.shape == (len(GUARD_POLICIES), 3)


def test_expert_bank_accepts_an_moe_checkpoint(tmp_path):
    from dataset import GUARD_POLICIES
    from router import ExpertBank

    import numpy as np

    net = MoEGuardNet(n_experts=4, top_k=2, hidden=32, depth=2)
    path = tmp_path / "moe.pt"
    save_guard_net(net, path, n_experts=4, top_k=2, hidden=32, depth=2)

    bank = ExpertBank(str(path))
    preds = bank.predict(np.zeros(18))
    assert preds.shape == (len(GUARD_POLICIES), 3)


def test_save_guard_net_with_no_meta_round_trips_for_both_archs(tmp_path):
    """`save_guard_net(net, p)` must write metadata describing the ACTUAL
    model. Trusting **meta let a bare call write a dense-looking file for an
    MoE net (KeyError: 'n_experts' at load) and let a stale `hidden` write a
    file whose state_dict does not fit the model it claims (RuntimeError)."""
    dense = GuardNet(hidden=17, depth=4)
    p = tmp_path / "dense.pt"
    save_guard_net(dense, p)
    back = load_guard_net(str(p))
    assert isinstance(back, GuardNet)
    for a, b in zip(dense.state_dict().values(), back.state_dict().values()):
        assert torch.equal(a, b)

    moe = MoEGuardNet(n_experts=3, top_k=1, hidden=11, depth=1)
    p = tmp_path / "moe.pt"
    save_guard_net(moe, p)
    back = load_guard_net(str(p))
    assert isinstance(back, MoEGuardNet)
    assert (back.n_experts, back.top_k) == (3, 1)
    for a, b in zip(moe.state_dict().values(), back.state_dict().values()):
        assert torch.equal(a, b)


def test_stale_caller_meta_does_not_override_the_real_model_shape(tmp_path):
    """A caller passing metadata that disagrees with the model must still
    get a loadable file -- the model wins."""
    net = GuardNet(hidden=13, depth=2)
    p = tmp_path / "stale.pt"
    save_guard_net(net, p, hidden=999, depth=7, note="kept")
    back = load_guard_net(str(p))
    assert isinstance(back, GuardNet)
    assert back.net[0].out_features == 13

    obj = torch.load(p, map_location="cpu")
    assert obj["hidden"] == 13 and obj["depth"] == 2
    assert obj["note"] == "kept"  # unrelated caller metadata preserved
