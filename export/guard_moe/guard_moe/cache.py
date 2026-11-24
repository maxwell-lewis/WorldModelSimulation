"""Convert rollout JSONL to an `.npz` pair cache.

    python -m guard_moe.cache --data rollouts/sentinel --out sentinel.npz \
        --stride 10 --dense-within 100

`--stride N` keeps every N-th step: consecutive steps are 0.2 s apart and
nearly identical, so many thinned episodes cover more of the state space than
a few dense ones. `--dense-within R` keeps every step with the Bandit inside
R metres of Lady or the Guard regardless of stride, where the guards switch
law. Several `--data` directories are merged into one cache.
"""
from __future__ import annotations

import argparse

import numpy as np

from . import data


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", nargs="+", required=True, help="JSONL directories")
    ap.add_argument("--out", required=True)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--dense-within", type=float, default=None, metavar="R")
    args = ap.parse_args()

    pairs = data.convert(args.data, args.stride, args.dense_within)
    pairs.save(args.out)
    print(f"{args.out}: {len(pairs):,} pairs from "
          f"{len(np.unique(pairs.episode)):,} episodes")


if __name__ == "__main__":
    main()
