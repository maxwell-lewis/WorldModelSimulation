"""Run one episode and see how well a model plays the Guard.

    python -m guard_moe.replay                          # random guard, Bandit, seed
    python -m guard_moe.replay --guard zem_dg --bandit evasive --seed 7

Simulates one episode with the real guard, then replays it twice through the
model and writes an HTML page (default replay.html, open it in a browser):

  one step     at every recorded state the model predicts the guard's thrust;
               compared with what the real guard did
  shadow guard a second Guard flown by the model alone from the starting
               state, with the recorded Bandit and Lady around it

The page plots positions and velocities relative to Lady, and positions in
ECI, taking the 400 km reference orbit as equatorial and starting on the +x
axis.

The shadow Bandit does not react to the shadow guard, so late divergence is
expected once the two guards part ways. lqdg_hybrid keeps a hidden mode the
model cannot see.
"""
from __future__ import annotations

import argparse
import json
import random
import tempfile
import webbrowser
from pathlib import Path

import numpy as np
import torch

from . import data, generate, model as model_lib
from .model import N_MEAN

DT = 0.2
R_INTERCEPT = 1.0
R_EARTH = 6378e3
R0 = R_EARTH + 400e3
DEFAULT_CKPT = Path(__file__).resolve().parent.parent / "checkpoints" / "guard_moe.pt"


def hcw_discretized(dt: float = DT) -> tuple[np.ndarray, np.ndarray]:
    n = N_MEAN
    m = torch.zeros(9, 9, dtype=torch.float64)
    m[:3, 3:6] = torch.eye(3)
    m[3, 0], m[5, 2] = 3 * n * n, -n * n
    m[3, 4], m[4, 3] = 2 * n, -2 * n
    m[3:6, 6:] = torch.eye(3)
    md = torch.linalg.matrix_exp(m * dt).numpy()
    return md[:6, :6], md[:6, 6:]


def simulate(guard: str, bandit: str, seed: int, preset: str) -> dict:
    binary = generate.build_simulator()
    with tempfile.TemporaryDirectory() as tmp:
        generate.run_guard(binary, guard, Path(tmp), episodes=1, seed=seed,
                           preset=preset, bandit=bandit)
        with open(next(Path(tmp).glob("episodes_*.jsonl"))) as fh:
            return json.loads(fh.readline())


@torch.no_grad()
def model_u(net, x_b, x_l, x_g, guards) -> np.ndarray:
    state = np.concatenate([x_b, x_l, x_g], -1) / data.STATE_SCALE
    onehot = np.zeros((len(state), data.N_GUARDS), dtype=np.float32)
    onehot[np.arange(len(state)), guards] = 1.0
    u = net(torch.as_tensor(state, dtype=torch.float32), torch.as_tensor(onehot))
    return u.numpy().astype(np.float64) * data.U_SCALE


def shadow(net, x_b, x_l, x_g0, guards) -> tuple[np.ndarray, np.ndarray, int | None]:
    a_d, b_d = hcw_discretized()
    xg = np.array(x_g0, dtype=np.float64)
    path, us, hit = [xg.copy()], [], None
    for i in range(len(x_b) - 1):
        u = model_u(net, x_b[i:i + 1], x_l[i:i + 1], xg[None], guards[i:i + 1])[0]
        xg = a_d @ xg + b_d @ u
        path.append(xg.copy())
        us.append(u)
        if hit is None and np.linalg.norm(xg[:3] - x_b[i + 1, :3]) < R_INTERCEPT:
            hit = i + 1
    return np.array(path), np.array(us), hit


def replay(ckpt: str | Path, guard: str, bandit: str, seed: int, preset: str) -> dict:
    ep = simulate(guard, bandit, seed, preset)
    steps = ep["steps"]
    get = lambda k: np.array([s[k] for s in steps], dtype=np.float64)
    x_b, x_l, x_g, u_true = get("x_b"), get("x_l"), get("x_g"), get("u_g")[1:]
    guards = np.array([data.GUARD_POLICIES.index(s.get("guard_policy") or guard)
                       for s in steps[1:]])
    net = model_lib.load(ckpt).eval()
    u_pred = model_u(net, x_b[:-1], x_l[:-1], x_g[:-1], guards)
    g_shadow, u_shadow, hit = shadow(net, x_b, x_l, x_g[0], guards)

    err = (u_pred - u_true) / data.U_SCALE
    d_true = np.linalg.norm(x_g[:, :3] - x_b[:, :3], axis=1)
    d_shadow = np.linalg.norm(g_shadow[:, :3] - x_b[:, :3], axis=1)
    summary = {
        "guard": guard, "bandit": bandit, "seed": seed, "preset": preset,
        "ckpt": Path(ckpt).name, "outcome": ep["outcome"],
        "t_end": round(len(steps) * DT - DT, 1),
        "rms_pct": round(100 * float(np.sqrt((err ** 2).mean())), 2),
        "max_pct": round(100 * float(np.abs(err).max()), 1),
        "min_gb_true": round(float(d_true.min()), 2),
        "min_gb_shadow": round(float(d_shadow.min()), 2),
        "shadow_intercept_t": None if hit is None else round(hit * DT, 1),
        "drift_end": round(float(np.linalg.norm(g_shadow[-1, :3] - x_g[-1, :3])), 1),
    }
    stride = max(1, len(steps) // 1500)
    pick = lambda a, nd=2: np.round(a[::stride], nd).tolist()
    return {
        "summary": summary, "n": N_MEAN, "r0": R0,
        "t": pick(np.arange(len(steps)) * DT, 1),
        "b": pick(x_b[:, :3]), "l": pick(x_l[:, :3]),
        "g": pick(x_g[:, :3]), "s": pick(g_shadow[:, :3]),
        "bv": pick(x_b[:, 3:], 4), "lv": pick(x_l[:, 3:], 4),
        "gv": pick(x_g[:, 3:], 4), "sv": pick(g_shadow[:, 3:], 4),
    }


def write_html(result: dict, out: Path) -> None:
    page = (Path(__file__).with_name("replay.html")).read_text()
    out.write_text(page.replace("__DATA__", json.dumps(result, separators=(",", ":"))))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", default=str(DEFAULT_CKPT))
    ap.add_argument("--guard", choices=data.GUARD_POLICIES)
    ap.add_argument("--bandit", choices=generate.BANDITS)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--preset", default="wide10k", choices=("default", "wide10k"))
    ap.add_argument("--out", default="replay.html")
    ap.add_argument("--open", action="store_true", help="open the page in a browser")
    args = ap.parse_args()

    rng = random.Random()
    guard = args.guard or rng.choice(data.GUARD_POLICIES)
    bandit = args.bandit or rng.choice(generate.BANDITS)
    seed = args.seed if args.seed is not None else rng.randrange(100_000, 1_000_000)

    result = replay(args.ckpt, guard, bandit, seed, args.preset)
    out = Path(args.out).resolve()
    write_html(result, out)
    for k, v in result["summary"].items():
        print(f"{k:>20}  {v}")
    print(f"wrote {out}")
    if args.open:
        webbrowser.open(out.as_uri())


if __name__ == "__main__":
    main()
