"""Replay from a local ZIP of the public CheXpert labels repository."""
import argparse
import csv
import io
from pathlib import Path
from zipfile import ZipFile
import numpy as np
from panel_sensitivity import analyze
from panel_sensitivity.__main__ import render
TASKS = ("Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Pleural Effusion")
PANEL = ["bc1_gt", "bc2_gt", "bc3_gt", "bc5_gt", "bc7_gt"]
OTHERS = ["bc4", "bc6", "bc8"]
MODELS = "desmond drnet hieupham ihil jfaboy ngango2 ngango3 sensexdr uestc yww211".split()
def load(path):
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
        for r in PANEL + OTHERS:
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
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    print(render(analyze(**load(parser.parse_args().archive), all_panels=True)))
