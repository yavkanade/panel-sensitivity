"""Exact macro-AUROC comparisons under reader substitutions."""
from collections import Counter
from itertools import combinations
from math import comb
import numpy as np
from ._ranking import Board
from .screening import screen, review
__all__ = ["analyze", "screen", "review"]
def analyze(scores, votes, panel, *, all_panels=False, max_panels=10000):
    """Swap one reader globally and within each study. Preserve all exact ties."""
    board = Board(scores, votes, panel, include_others=True)
    ballots = board.ballots
    threshold = board.threshold
    n, k = board.n, board.k
    original, tally = board.labels, board.tally
    top, means = board.top, board.means
    count = comb(len(ballots), len(panel))
    if all_panels and count > max_panels:
        raise ValueError(f"{count} panels exceed max_panels={max_panels}")
    readers = sorted(ballots)
    outsider = sorted(set(readers) - set(panel))
    swaps = []
    reversals = []
    invalid = []
    label_changes = 0
    for old in sorted(panel):
        for new in outsider:
            keys = {"out": old, "in": new}
            modified = (tally - ballots[old] + ballots[new] >= threshold).astype(np.int64)
            winners, _ = board.evaluate(*board.stats(modified))
            delta = modified - original
            touched = np.flatnonzero(delta.any(1))
            swaps.append({**keys, "winners": winners, "changed_studies": len(touched)})
            label_changes += len(touched)
            for i in touched:
                detail = {**board.replace(i, old, ballots[new][i]), "in": new}
                if detail["winners"] != top:
                    (reversals if detail["winners"] else invalid).append(detail)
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
            leaders, _ = board.evaluate(*board.stats(y))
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
