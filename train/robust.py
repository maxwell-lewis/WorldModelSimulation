"""Plan against the worst plausible guard, not the most likely one.

A posterior-weighted mixture was the obvious alternative and is wrong: the
mean of two guards' actions is a guard that exists in no episode, and the
planner can route into a trajectory neither real guard permits. Committing to
the MAP is best-case optimal and worst-case exactly the failure this system
exists to remove.

Once the posterior converges the plausible set is a singleton and this class
is a pure pass-through, so robustness costs nothing in steady state. It is
paid for only while identity is genuinely uncertain -- the early episode and
the window after a switch.
"""
from __future__ import annotations


class RobustRollout:
    """Wraps a rollout object, scoring each candidate by its worst guard."""

    def __init__(self, inner, indices):
        if not indices:
            raise ValueError("the plausible set must never be empty")
        self.inner = inner
        self.indices = list(indices)

    def eval_batch(self, x_b, x_l, x_g, cand):
        from eval_task import score_summary

        per_guard = [
            self.inner.eval_batch(x_b, x_l, x_g, cand, guard_index=i)
            for i in self.indices
        ]
        if len(per_guard) == 1:
            return per_guard[0]
        return [
            min((g[j] for g in per_guard), key=score_summary)
            for j in range(len(per_guard[0]))
        ]
