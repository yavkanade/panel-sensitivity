"""Plan a one-study audit without inspecting outside votes, then check the requested rows."""
from fractions import Fraction
from numbers import Integral
import numpy as np
from ._ranking import Board
def _gap(board, m, b, j, i=None):
    p = int(board.p[j])
    diff = int(board.sums[m, j]) - int(board.sums[b, j])
    if i is not None:
        sign = 1 - 2 * int(board.labels[i, j])
        p += sign
        diff += sign * (int(board.ranks[m, i, j]) - int(board.ranks[b, i, j]))
    return Fraction(diff, 2 * p * (board.n - p))
def _witness(board, i, out, tasks):
    replacement = board.ballots[out][i].copy()
    replacement[tasks] = 1 - replacement[tasks]
    return {**board.replace(i, out, replacement), "replacement_votes": replacement.tolist()}
def _plan(board):
    b = board.models.index(board.top[0])
    base = {
        m: [_gap(board, m, b, j) for j in range(board.k)]
        for m in range(len(board.models))
        if m != b
    }
    totals = {m: sum(row) for m, row in base.items()}
    possible, undefined = [], []
    for i in range(board.n):
        if not np.any(abs(2 * board.tally[i] - len(board.panel)) == 1):
            continue
        flip_counts = board.p + 1 - 2 * board.labels[i]
        valid = (flip_counts > 0) & (flip_counts < board.n)
        gains = {}
        change = invalid = None
        for out in board.panel:
            can_flip = board.tally[i] - board.ballots[out][i] == board.threshold - 1
            bad = np.flatnonzero(can_flip & ~valid)
            if len(bad) and invalid is None:
                invalid = _witness(board, i, out, [int(bad[0])])
                if invalid["winners"]:
                    raise ArithmeticError("Undefined witness failed to replay")
            if change is not None:
                continue
            tasks = np.flatnonzero(can_flip & valid).tolist()
            if not tasks:
                continue
            for m, row in base.items():
                for j in tasks:
                    if (m, j) not in gains:
                        gains[m, j] = _gap(board, m, b, j, i) - row[j]
                if totals[m] == 0:
                    chosen = [j for j in tasks if gains[m, j] != 0][:1]
                else:
                    chosen = [j for j in tasks if gains[m, j] > 0]
                    if totals[m] + sum(gains[m, j] for j in chosen) < 0:
                        continue
                if chosen:
                    change = _witness(board, i, out, chosen)
                    if not change["winners"] or change["winners"] == board.top:
                        raise ArithmeticError("Leader-change witness failed to replay")
                    break
        if change is not None:
            possible.append(change)
        if invalid is not None:
            undefined.append(invalid)
    ids = sorted({d["study"] for d in possible + undefined})
    return {
        "studies": board.n,
        "tasks": board.k,
        "panel": board.panel,
        "winners": board.top,
        "macro_auc": board.means,
        "flagged_studies": ids,
        "change_witnesses": possible,
        "undefined_witnesses": undefined,
    }
def screen(scores, votes, panel=None, *, outside_readers=1):
    """List every study where one replacement can change the leaders or invalidate AUROC."""
    if (
        isinstance(outside_readers, bool)
        or not isinstance(outside_readers, Integral)
        or outside_readers < 1
    ):
        raise ValueError("outside_readers must be a positive integer")
    plan = _plan(Board(scores, votes, panel))
    r = int(outside_readers)
    plan["outside_reads"] = {
        "readers": r,
        "requested": r * len(plan["flagged_studies"]),
        "full": r * plan["studies"],
    }
    return plan
def _responses(rows, ids, k):
    if not isinstance(rows, dict):
        raise ValueError("Each outside reader needs a mapping from study indices to votes")
    responses = {}
    for key, row in rows.items():
        if isinstance(key, bool) or not (
            isinstance(key, Integral) or isinstance(key, str) and key.isascii() and key.isdecimal()
        ):
            raise ValueError("Use nonnegative integer study indices")
        i = int(key)
        if i in responses or str(i) != str(key):
            raise ValueError("Use one canonical index per study")
        raw = np.asarray(row)
        if raw.shape != (k,) or raw.dtype.kind not in "fiub" or not np.isin(raw, [0, 1]).all():
            raise ValueError(f"Study {i} needs {k} binary votes in the original task order")
        responses[i] = raw.astype(np.int64)
    if set(responses) != set(ids):
        raise ValueError(
            f"Supply exactly the flagged studies. Missing {sorted(set(ids) - set(responses))}, unexpected {sorted(set(responses) - set(ids))}"
        )
    return responses
def review(scores, votes, panel=None, *, outside_votes):
    """Check all single-study leader changes using just the outside votes on flagged rows."""
    board = Board(scores, votes, panel)
    if (
        not isinstance(outside_votes, dict)
        or not outside_votes
        or any(not isinstance(k, str) or not k.strip() or k in board.panel for k in outside_votes)
    ):
        raise ValueError("Provide named outside readers distinct from the reference readers")
    ids = _plan(board)["flagged_studies"]
    answers = {
        person: _responses(outside_votes[person], ids, board.k) for person in sorted(outside_votes)
    }
    reversals, invalid = [], []
    for old in board.panel:
        for new, rows in answers.items():
            for i in ids:
                event = board.replace(i, old, rows[i])
                if event["winners"] != board.top:
                    (reversals if event["winners"] else invalid).append({**event, "in": new})
    return {
        "studies": board.n,
        "tasks": board.k,
        "winners": board.top,
        "panel": board.panel,
        "flagged_studies": ids,
        "outside_reads": len(answers) * len(ids),
        "study_swaps": {
            "total": board.n * len(board.panel) * len(answers),
            "evaluated": len(ids) * len(board.panel) * len(answers),
            "changed": len(reversals),
            "undefined": len(invalid),
            "pivotal_studies": sorted({r["study"] for r in reversals}),
            "details": reversals,
            "undefined_details": invalid,
        },
    }
