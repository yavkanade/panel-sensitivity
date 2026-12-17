"""Replay from a local ZIP of the public CheXpert labels repository."""
import argparse
import csv
import io
from pathlib import Path
from zipfile import ZipFile
import numpy as np
from panel_sensitivity import analyze, screen, review
from panel_sensitivity.__main__ import render
TASKS = ("Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Pleural Effusion")
PANEL = ["bc1_gt", "bc2_gt", "bc3_gt", "bc5_gt", "bc7_gt"]
OTHERS = ["bc4", "bc6", "bc8"]
MODELS = "desmond drnet hieupham ihil jfaboy ngango2 ngango3 sensexdr uestc yww211".split()
def load(path, *, reference_only=False):
    with ZipFile(path) as z:
        def table(suffix):
            matches = [k for k in z.namelist() if k.split("/", 1)[-1] == suffix]
            if len(matches) != 1:
                raise ValueError(f"Expected one {suffix}")
            with z.open(matches[0]) as file:
                reader = csv.DictReader(io.TextIOWrapper(file, encoding="utf-8-sig"))
                rows = list(reader)
            data = {row["Study"]: row for row in rows}
            if len(data) != len(rows) or len(rows) != 500:
                raise ValueError("Expected 500 distinct studies")
            return data
        ref = table("groundtruth.csv")
        labels = [k for k in next(iter(ref.values())) if k != "Study"]
        def aligned(rows, cols):
            if rows.keys() != ref.keys():
                raise ValueError("Study IDs differ")
            return np.array([[float(rows[k][c]) for c in cols] for k in ref])
        votes = {}
        for r in PANEL if reference_only else PANEL + OTHERS:
            folder = "groundtruth" if r in PANEL else "benchmark_radiologists"
            votes[r] = aligned(table(f"radiologists/{folder}/{r}.csv"), labels)
        if not np.array_equal(sum(votes[r] for r in PANEL) >= 3, aligned(ref, labels)):
            raise ValueError("Reference majority disagrees with the published labels")
        cols = [labels.index(c) for c in TASKS]
        scores = {
            m: aligned(table(f"example_models/predictions/standard/{m}_predictions.csv"), TASKS)
            for m in MODELS
        }
        return dict(scores=scores, votes={r: a[:, cols] for r, a in votes.items()}, panel=PANEL)
def verify(data, reference=None):
    ref = data["panel"]
    base = (
        reference
        if reference is not None
        else dict(scores=data["scores"], votes={r: data["votes"][r] for r in ref}, panel=ref)
    )
    readers = sorted(set(data["votes"]) - set(ref))
    plan = screen(**base, outside_readers=len(readers))
    outside = {r: {i: data["votes"][r][i] for i in plan["flagged_studies"]} for r in readers}
    subset = review(**base, outside_votes=outside)
    full = analyze(**data)
    for k, v in subset["study_swaps"].items():
        if k != "evaluated" and v != full["study_swaps"][k]:
            raise ArithmeticError(f"Screened and complete audit differ on {k}")
    return plan, subset
def stress(data):
    counts = []
    for old in PANEL:
        for new in OTHERS:
            panel = [new if r == old else r for r in PANEL]
            plan, _ = verify({**data, "panel": panel})
            counts.append(len(plan["flagged_studies"]))
    return counts
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--screen",
        action="store_true",
        help="Load only the five reference readers and plan outside reads",
    )
    modes.add_argument(
        "--check-screen",
        action="store_true",
        help="Compare the screened audit to the full archive, including 15 alternative panels",
    )
    args = parser.parse_args()
    if args.screen or args.check_screen:
        ref = load(args.archive, reference_only=True)
        plan = screen(**ref, outside_readers=len(OTHERS))
        print(render(plan))
        if args.check_screen:
            data = load(args.archive)
            replay, subset = verify(data, ref)
            if replay != plan:
                raise ArithmeticError("Reference-only screen changed during replay")
            print(render(subset))
            counts = stress(data)
            print(
                f"All {len(counts)} alternative panels matched the full audits. Studies flagged per panel: {min(counts)} to {max(counts)}."
            )
    else:
        print(render(analyze(**load(args.archive), all_panels=True)))
