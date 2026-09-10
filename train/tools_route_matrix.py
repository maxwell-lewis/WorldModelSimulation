"""Routing matrix for the depth-2 MoE guard: expert usage per guard policy.

Loads `checkpoints/v2_moe8_best.pt` (the depth-2 best-val checkpoint), runs the
gate over a 200 000-sample subsample of `../data_wide10k_eval` drawn with
`np.random.default_rng(0).choice`, and prints, per guard policy, the percent of
that guard's samples routed to each expert, plus the overall expert share and
the collapse verdict.

This script produced the routing-matrix block in `README.md` ("Capacity, not
routing, was the wide10k ceiling"). Run it as
`cd train && ../.venv/bin/python tools_route_matrix.py` to reproduce that block.
Distinct from the matrix `train_guard.py` prints at the end of a run, which uses
the training corpus's validation split and the final-epoch model.
"""
import sys, numpy as np, torch
sys.path.insert(0, '.')
from train_guard import load_pairs, GUARD_POLICIES
from load_guard_net import load_guard_net

net = load_guard_net('checkpoints/v2_moe8_best.pt')
states, onehots, u_gs, eps = load_pairs('../data_wide10k_eval')
rng = np.random.default_rng(0)
idx = rng.choice(len(states), size=min(200000, len(states)), replace=False)
counts = torch.zeros(len(GUARD_POLICIES), net.n_experts, dtype=torch.long)
with torch.no_grad():
    for i in range(0, len(idx), 8192):
        j = idx[i:i+8192]
        s = torch.as_tensor(states[j]); o = torch.as_tensor(onehots[j])
        w = net.gate_weights(s, o)
        g = o.argmax(dim=-1)
        for gi in range(len(GUARD_POLICIES)):
            m = g == gi
            if m.any():
                counts[gi] += (w[m] > 0).sum(dim=0)
tot = counts.sum(dim=1, keepdim=True).clamp(min=1)
pct = (100.0 * counts / tot).numpy()
print("routing matrix (BEST-val/epoch-2 model), % of each guard's samples per expert:")
print("                 " + "".join(f"{'e'+str(e):>5}" for e in range(net.n_experts)))
for gi, g in enumerate(GUARD_POLICIES):
    print(f"{g:<16}" + "".join(f"{pct[gi,e]:5.0f}" for e in range(net.n_experts)))
share = counts.sum(dim=0).double(); share = (share/share.sum()).numpy()
print("\nexpert share: " + " ".join(f"{100*s:.1f}%" for s in share))
mx = share.max()*100; live = int((share > 0.01).sum())
print(f"{'COLLAPSE' if (mx>60 or live<4) else 'no collapse'}: max share {mx:.1f}%, {live} experts live")
