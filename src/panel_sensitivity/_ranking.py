"""Shared rank sums and exact macro-AUROC comparisons."""
from math import lcm
import numpy as np
from scipy.stats import rankdata
def _table(mapping, name):
    if (
        not isinstance(mapping, dict)
        or not mapping
        or any(not isinstance(k, str) or not k.strip() for k in mapping)
    ):
        raise ValueError(f"{name} needs a nonempty mapping with named entries")
    names = sorted(mapping)
    a = np.asarray([mapping[k] for k in names], dtype=float)
    if a.ndim != 3 or a.shape[1] < 2 or not a.shape[2] or not np.isfinite(a).all():
        raise ValueError(f"{name} entries must be finite study-by-task matrices")
    return names, a
class Board:
    def __init__(self, scores, votes, panel, *, include_others=False):
        if not isinstance(votes, dict):
            raise ValueError("votes must map reader names to matrices")
        if panel is None and not include_others:
            panel = list(votes)
        if (
            not isinstance(panel, (list, tuple))
            or not all(isinstance(r, str) and r.strip() for r in panel)
            or len(panel) % 2 != 1
            or len(set(panel)) != len(panel)
            or not all(r in votes for r in panel)
        ):
            raise ValueError("Choose an odd panel of distinct named readers")
        self.panel = sorted(panel)
        self.models, x = _table(scores, "scores")
        readers, v = _table(votes if include_others else {r: votes[r] for r in self.panel}, "votes")
        if include_others and len(readers) == len(panel):
            raise ValueError("Leave at least one reader outside the reference panel")
        if len(self.models) < 2 or x.shape[1:] != v.shape[1:] or not np.isin(v, [0, 1]).all():
            raise ValueError("Need at least two models and aligned binary reader votes")
        self.n, self.k = x.shape[1:]
        self.ranks = (2 * rankdata(x, axis=1)).astype(np.int64)
        self.ballots = dict(zip(readers, v.astype(np.int64)))
        self.threshold = len(panel) // 2 + 1
        self.tally = sum(self.ballots[r] for r in self.panel)
        self.labels = (self.tally >= self.threshold).astype(np.int64)
        self.p, self.sums = self.stats(self.labels)
        self.top, self.means = self.evaluate(self.p, self.sums)
        if not self.top:
            raise ValueError("A reference task has only one class. AUROC is undefined")
    def stats(self, y):
        return y.sum(0), np.einsum("mst,st->mt", self.ranks, y)
    def evaluate(self, positives, sums):
        if np.any((positives == 0) | (positives == self.n)):
            return [], {}
        den = [2 * int(p) * (self.n - int(p)) for p in positives]
        scale = lcm(*den)
        num = sums - positives * (positives + 1)
        totals = [sum(int(u) * (scale // d) for u, d in zip(row, den)) for row in num]
        best = max(totals)
        return [m for m, t in zip(self.models, totals) if t == best], {
            m: t / (scale * self.k) for m, t in zip(self.models, totals)
        }
    def replace(self, i, outgoing, incoming):
        tally = self.tally[i] - self.ballots[outgoing][i] + incoming
        delta = (tally >= self.threshold).astype(np.int64) - self.labels[i]
        changed = np.flatnonzero(delta).tolist()
        leaders = (
            self.evaluate(self.p + delta, self.sums + self.ranks[:, i, :] * delta)[0]
            if changed
            else self.top
        )
        return {"study": int(i), "out": outgoing, "tasks": changed, "winners": leaders}
