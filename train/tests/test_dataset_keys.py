"""The train/val split keys on episode identity, not on the guard name.

Once a guard can change mid-episode, keying on the guard name splits one
episode into several keys, and the by-episode split can then put the
pre-switch transitions in train and the post-switch ones in validation --
leakage across exactly the boundary being evaluated.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dataset import load_transitions


def _write(tmp_path, rows):
    p = tmp_path / "transitions_pd_pursuit.jsonl"
    with open(p, "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    return tmp_path


def _row(guard, episode_id, seed):
    return {
        "state": [0.0] * 18,
        "u_b": [0.0, 0.0, 0.0],
        "next_state": [0.0] * 18,
        "done": False,
        "outcome": None,
        "guard_policy": guard,
        "episode_id": episode_id,
        "episode_seed": seed,
    }


def test_switching_episode_is_one_key(tmp_path):
    d = _write(tmp_path, [
        _row("pd", "pd:1", 1),
        _row("lqdg", "pd:1", 1),
        _row("lqdg_defender", "pd:1", 1),
    ])
    out = load_transitions(d)
    assert len(set(out["episode"])) == 1, set(out["episode"])


def test_onehot_follows_the_per_transition_guard(tmp_path):
    from dataset import GUARD_POLICIES

    d = _write(tmp_path, [_row("pd", "pd:1", 1), _row("lqdg", "pd:1", 1)])
    out = load_transitions(d)
    assert out["guard_onehot"][0].argmax() == GUARD_POLICIES.index("pd")
    assert out["guard_onehot"][1].argmax() == GUARD_POLICIES.index("lqdg")
