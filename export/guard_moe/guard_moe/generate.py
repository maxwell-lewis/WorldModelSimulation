"""Collect training data: run the simulator against every guard and cache it.

    python -m guard_moe.generate --out train.npz                     # training set
    python -m guard_moe.generate --out eval.npz --episodes 8 \\
        --seed 10000 --stride 1 --no-dense                          # held-out set

For each guard this builds and runs `gen-rollouts` from the bundled Rust
simulator (`sim/`), which plays the Bandit against that guard under three
Bandit behaviours (random, pursuit, evasive), then converts the JSONL to
pairs and deletes it before moving to the next guard. The raw JSONL of one
guard at the default settings is about 4 GB; the cache of all six is 1.2 GB.

Needs a Rust toolchain (`cargo`). Episode seeds run `seed, seed+1, ...`, so
the same arguments always produce the same data.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
from pathlib import Path

from . import data

SIM_DIR = Path(os.environ.get("GUARD_MOE_SIM",
                              Path(__file__).resolve().parent.parent / "sim"))
EXE = ".exe" if os.name == "nt" else ""
BANDITS = ("random", "pursuit", "evasive")


def _cargo() -> str:
    found = shutil.which("cargo")
    if found is None:
        cargo_home = Path(os.environ.get("CARGO_HOME", Path.home() / ".cargo"))
        candidate = cargo_home / "bin" / f"cargo{EXE}"
        found = str(candidate) if candidate.exists() else None
    if found is None:
        raise RuntimeError("cargo not found: install Rust from https://rustup.rs")
    return found


def build_simulator() -> Path:
    subprocess.run([_cargo(), "build", "--release", "--bin", "gen-rollouts"],
                   cwd=SIM_DIR, check=True)
    target = Path(os.environ.get("CARGO_TARGET_DIR", SIM_DIR / "target"))
    if not target.is_absolute():
        target = SIM_DIR / target
    return target / "release" / f"gen-rollouts{EXE}"


def run_guard(binary: Path, guard: str, out_dir: Path, *, episodes: int,
              seed: int, preset: str, bandit: str = "all",
              switch_interval: float = 0.0) -> None:
    cmd = [str(binary), "--guard", guard, "--bandit", bandit,
           "--episodes", str(episodes), "--seed", str(seed),
           "--preset", preset, "--out", str(out_dir)]
    if switch_interval > 0:
        cmd += ["--switch-interval", str(switch_interval)]
    subprocess.run(cmd, check=True)


def generate(out: str | Path, *, guards=data.GUARD_POLICIES, episodes: int = 300,
             seed: int = 0, preset: str = "wide10k", bandit: str = "all",
             stride: int = 10, dense_within: float | None = 100.0,
             work_dir: str | Path | None = None, keep_jsonl: bool = False,
             switch_interval: float = 0.0, log=print) -> data.Pairs:
    binary = build_simulator()
    work = Path(work_dir or f"{out}.rollouts")
    parts = []
    for guard in guards:
        guard_dir = work / guard
        log(f"{guard}: simulating {episodes} episodes x {bandit} bandit(s)")
        run_guard(binary, guard, guard_dir, episodes=episodes, seed=seed,
                  preset=preset, bandit=bandit, switch_interval=switch_interval)
        pairs = data.convert([guard_dir], stride, dense_within)
        log(f"{guard}: {len(pairs):,} pairs")
        parts.append(pairs)
        if not keep_jsonl:
            shutil.rmtree(guard_dir)
    if not keep_jsonl:
        shutil.rmtree(work, ignore_errors=True)
    merged = data.concat(parts)
    merged.save(out)
    log(f"{out}: {len(merged):,} pairs")
    return merged


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="output .npz")
    ap.add_argument("--guards", nargs="+", default=list(data.GUARD_POLICIES),
                    choices=data.GUARD_POLICIES)
    ap.add_argument("--bandit", default="all", choices=("all",) + BANDITS)
    ap.add_argument("--episodes", type=int, default=300,
                    help="per guard and per Bandit behaviour")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--preset", default="wide10k", choices=("default", "wide10k"),
                    help="wide10k: Bandit spawns 300 m - 10 km out; "
                         "default: the original 2 km box")
    ap.add_argument("--stride", type=int, default=10)
    ap.add_argument("--dense-within", type=float, default=100.0, metavar="R")
    ap.add_argument("--no-dense", action="store_true",
                    help="thin close-range steps like all others")
    ap.add_argument("--switch-interval", type=float, default=0.0, metavar="S",
                    help="mean seconds between mid-episode guard switches "
                         "(0 = one guard per episode)")
    ap.add_argument("--work-dir", help="where JSONL goes (default: <out>.rollouts)")
    ap.add_argument("--keep-jsonl", action="store_true")
    args = ap.parse_args()

    generate(args.out, guards=args.guards, episodes=args.episodes, seed=args.seed,
             preset=args.preset, bandit=args.bandit, stride=args.stride,
             dense_within=None if args.no_dense else args.dense_within,
             work_dir=args.work_dir, keep_jsonl=args.keep_jsonl,
             switch_interval=args.switch_interval,
             log=lambda m: print(m, flush=True))


if __name__ == "__main__":
    main()
