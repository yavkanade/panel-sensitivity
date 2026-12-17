"""Exact macro-AUROC winner changes under reader substitutions."""
from collections import Counter
from itertools import combinations
from math import comb, lcm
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
def analyze(scores, votes, panel, *, all_panels=False, max_panels=10000):
    """Swap one reader globally and within each study. Preserve all exact ties."""
    models, x = _table(scores, "scores")
    readers, v = _table(votes, "votes")
    if len(models) < 2 or x.shape[1:] != v.shape[1:] or not np.isin(v, [0, 1]).all():
        raise ValueError("Need at least two models and aligned binary reader votes")
    if (
        not isinstance(panel, (list, tuple))
        or not all(isinstance(k, str) for k in panel)
        or len(panel) % 2 != 1
        or len(set(panel)) != len(panel)
        or not set(panel) < set(readers)
    ):
        raise ValueError("Choose an odd panel of distinct readers and leave at least one outside")
    n, k = x.shape[1:]
    count = comb(len(readers), len(panel))
    if all_panels and count > max_panels:
        raise ValueError(f"{count} panels exceed max_panels={max_panels}")
    ranks = (2 * rankdata(x, axis=1)).astype(np.int64)
    ballots = dict(zip(readers, v.astype(np.int64)))
    threshold = len(panel) // 2 + 1
    def evaluate(positives, sums):
        if np.any((positives == 0) | (positives == n)):
            return [], {}
        den = [2 * int(p) * (n - int(p)) for p in positives]
        scale = lcm(*den)
        num = sums - positives * (positives + 1)
        totals = [sum(int(u) * (scale // d) for u, d in zip(row, den)) for row in num]
        best = max(totals)
        return [m for m, t in zip(models, totals) if t == best], {
            m: t / (scale * k) for m, t in zip(models, totals)
        }
    def stats(y):
        return y.sum(0), np.einsum("mst,st->mt", ranks, y)
    tally = sum(ballots[r] for r in panel)
    original = (tally >= threshold).astype(np.int64)
    p, s = stats(original)
    top, means = evaluate(p, s)
    if not top:
        raise ValueError("A reference task has only one class. AUROC is undefined")
    outsider = sorted(set(readers) - set(panel))
    swaps = []
    reversals = []
    invalid = []
    label_changes = 0
    for old in sorted(panel):
        for new in outsider:
            keys = {"out": old, "in": new}
            modified = (tally - ballots[old] + ballots[new] >= threshold).astype(np.int64)
            winners, _ = evaluate(*stats(modified))
            delta = modified - original
            touched = np.flatnonzero(delta.any(1))
            swaps.append({**keys, "winners": winners, "changed_studies": len(touched)})
            label_changes += len(touched)
            for i in touched:
                win, _ = evaluate(p + delta[i], s + ranks[:, i, :] * delta[i])
                if win == top:
                    continue
                detail = {
                    **keys,
                    "study": int(i),
                    "tasks": np.flatnonzero(delta[i]).tolist(),
                    "winners": win,
                }
                (reversals if win else invalid).append(detail)
    result = {
        "studies": n,
        "tasks": k,
        "winners": top,
        "macro_auc": means,
        "panel_swaps": {
            "total": len(swaps),
            "changed": sum(bool(r["winners"]) and r["winners"] != top for r in swaps),
            "undefined": sum(not r["winners"] for r in swaps),
            "details": swaps,
        },
        "study_swaps": {
            "total": n * len(swaps),
            "labels_changed": label_changes,
            "changed": len(reversals),
            "undefined": len(invalid),
            "pivotal_studies": sorted({r["study"] for r in reversals}),
            "details": reversals,
            "undefined_details": invalid,
        },
    }
    if all_panels:
        histogram = Counter()
        for group in combinations(readers, len(panel)):
            y = (sum(ballots[r] for r in group) >= threshold).astype(np.int64)
            leaders, _ = evaluate(*stats(y))
            histogram[tuple(leaders)] += 1
        result["all_panels"] = {
            "total": count,
            "undefined": histogram.pop((), 0),
            "outcomes": [
                {"winners": list(m), "count": c}
                for m, c in sorted(histogram.items(), key=lambda t: (-t[1], t[0]))
            ],
        }
    return result
