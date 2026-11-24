guard_moe
=========

Learns the Guard's control law in the Lady-Bandit-Guard game. Includes the
simulator and all six guards (sim/), data collection, training, evaluation,
and a pretrained model (checkpoints/guard_moe.pt).

Pretrained model, error on the held-out set (RMS, % of max thrust):
  all guards 2.3%   pd 0.8%   lqdg 0.8%   lqdg_defender 0.4%
  sentinel 3.6%     lqdg_hybrid 3.7%      zem_dg 0.7%
checkpoints/guard_moe_v1.pt is the previous model (11.0%), without lookahead.


REQUIREMENTS

  Python 3.10+ with numpy and torch
  Rust (cargo, from https://rustup.rs) - only needed to collect new data


INSTALL AND TEST

  pip install -e .
  (With a non-editable install, set GUARD_MOE_SIM to the path of sim/.)
  pytest tests
  cd sim && cargo test --release


COLLECT DATA

  Training set (300 episodes per guard and Bandit behaviour):
    python -m guard_moe.generate --out data/train.npz

  Evaluation set (different seeds, every step kept):
    python -m guard_moe.generate --out data/eval.npz --episodes 8 --seed 10000 --stride 1 --no-dense

  Options:
    --guards pd lqdg ...   only these guards
                           (pd, lqdg, lqdg_defender, sentinel, lqdg_hybrid, zem_dg)
    --preset default       2 km start instead of 10 km
    --switch-interval 60   guard changes policy mid-episode, about once a minute


TRAIN

  python -m guard_moe.train --data data/train.npz --out checkpoints/mine.pt --device cuda

  Use --device cpu without a GPU (much slower). Peak RAM is about 3 GB.
  Run one training at a time. 40 epochs on a 10M-pair set take about an
  hour on a GPU.
  --lookahead 0 trains the previous architecture.


EVALUATE

  python -m guard_moe.evaluate --ckpt checkpoints/guard_moe.pt --data data/eval.npz


WATCH ONE EPISODE

  python -m guard_moe.replay --open

  Runs one episode (random guard, Bandit and seed unless --guard, --bandit,
  --seed are given) and writes replay.html: the paths, the real guard's
  thrust against the model's, and a shadow guard flown by the model alone.
  Needs cargo.


USE A MODEL IN PYTHON

  import torch, guard_moe
  net = guard_moe.load("checkpoints/guard_moe.pt")
  state = torch.zeros(1, 18)     # [Bandit, Lady, Guard] x [rx ry rz vx vy vz]
                                 # positions / 1000 m, velocities / 1 m/s
  onehot = torch.zeros(1, 6)
  onehot[0, guard_moe.GUARD_POLICIES.index("sentinel")] = 1
  u_g = net(state, onehot) * 0.05   # guard acceleration, m/s^2


Every command accepts --help.
