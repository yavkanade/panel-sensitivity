import io
import json
import unittest
from contextlib import redirect_stdout, redirect_stderr
from itertools import product
from pathlib import Path
import numpy as np
from panel_sensitivity import analyze, screen, review
from panel_sensitivity.__main__ import main
from test_panel import direct
EXAMPLES = Path(__file__).parents[1] / "examples"
def fixture(name):
    return json.loads((EXAMPLES / f"{name}.json").read_text(encoding="utf-8"))
def brute(scores, votes, panel):
    tab = {r: np.asarray(votes[r]) for r in panel}
    tally = sum(tab.values())
    labels = tally > len(panel) // 2
    leaders = direct(scores, labels)[0]
    outcomes = set()
    for i in range(len(labels)):
        for out in panel:
            for row in product((0, 1), repeat=labels.shape[1]):
                changed = labels.copy()
                changed[i] = tally[i] - tab[out][i] + row > len(panel) // 2
                win = direct(scores, changed)[0]
                if win != leaders:
                    outcomes.add((i, bool(win)))
    return outcomes
class TestScreen(unittest.TestCase):
    def validate(self, data):
        plan = screen(**data)
        observed = set()
        panel = data["panel"]
        for category, defined in (("change_witnesses", True), ("undefined_witnesses", False)):
            for case in plan[category]:
                out = case["out"]
                i = case["study"]
                actual = sum(np.array(data["votes"][r]) for r in panel)
                actual[i] += np.asarray(case["replacement_votes"]) - np.asarray(
                    data["votes"][out][i]
                )
                winners = direct(data["scores"], actual > len(panel) // 2)[0]
                self.assertEqual(winners, case["winners"])
                self.assertNotEqual(winners, plan["winners"])
                self.assertEqual(bool(winners), defined)
                observed.add((i, defined))
        self.assertEqual(observed, brute(**data))
        self.assertEqual(plan["flagged_studies"], sorted({i for i, _ in observed}))
    def test_all_possible_binary_rows(self):
        self.validate(fixture("reference"))
        self.validate(fixture("panel"))
    def test_no_access_to_outside_votes(self):
        data = fixture("reference")
        expected = screen(**data, outside_readers=2)
        data["votes"]["hidden"] = object()
        self.assertEqual(expected, screen(**data, outside_readers=2))
        self.assertEqual(expected["flagged_studies"], [1, 2, 4, 5, 7])
        self.assertEqual(expected["outside_reads"], {"readers": 2, "requested": 10, "full": 16})
    def test_partial_review_matches_all_events(self):
        full = analyze(**fixture("panel"))["study_swaps"]
        partial = review(**fixture("reference"), outside_votes=fixture("outside"))["study_swaps"]
        self.assertEqual(partial.pop("evaluated"), 30)
        full.pop("labels_changed")
        self.assertEqual(partial, full)
    def test_two_flips_needed(self):
        scores = {"a": [[k, k] for k in [1, 2, 3, 4, 5]], "b": [[k, k] for k in [4, 1, 2, 3, 5]]}
        base = [[k, k] for k in [0, 0, 1, 1, 1]]
        data = dict(
            scores=scores,
            votes={"r": base, "s": base, "t": [[1, 1], *base[1:]]},
            panel=["r", "s", "t"],
        )
        self.validate(data)
        plan = screen(**data)
        self.assertEqual(plan["flagged_studies"], [0])
        self.assertEqual(plan["change_witnesses"][0]["tasks"], [0, 1])
        for row in [[0, 1], [1, 0], [1, 1]]:
            result = review(**data, outside_votes={"u": {0: row}})
            self.assertEqual(result["study_swaps"]["changed"], 2 if row == [1, 1] else 0)
    def test_split_co_leaders_and_undefined(self):
        data = {
            "scores": {"a": [[0], [1], [3], [2]], "b": [[1], [0], [2], [3]]},
            "votes": {"r": [[0], [0], [1], [1]]},
            "panel": ["r"],
        }
        self.validate(data)
        self.assertEqual(screen(**data)["winners"], ["a", "b"])
        self.assertEqual(len(screen(**data)["change_witnesses"]), 4)
        data = {
            "scores": {"a": [[1], [0]], "b": [[0], [1]]},
            "votes": {"r": [[1], [0]]},
            "panel": ["r"],
        }
        self.validate(data)
        plan = screen(**data)
        self.assertFalse(plan["change_witnesses"])
        self.assertEqual(len(plan["undefined_witnesses"]), 2)
        actual = review(**data, outside_votes={"s": {0: [0], 1: [1]}})
        self.assertEqual(actual["study_swaps"]["undefined"], 2)
    def test_no_possible_change(self):
        data = fixture("reference")
        data["votes"] = {r: data["votes"]["a"] for r in data["panel"]}
        plan = screen(**data)
        self.assertEqual(plan["flagged_studies"], [])
        self.assertEqual(review(**data, outside_votes={"d": {}})["study_swaps"]["evaluated"], 0)
    def test_random_small_panels_against_direct_pair_count(self):
        rng = np.random.default_rng(412)
        for k in (1, 2, 3):
            for size in (1, 3, 5):
                votes = {str(i): rng.integers(0, 2, (6, k)) for i in range(size)}
                for r in votes.values():
                    r[0] = 0
                    r[-1] = 1
                scores = {m: rng.integers(0, 4, (6, k)) for m in "abc"}
                self.validate(dict(scores=scores, votes=votes, panel=list(votes)))
    def test_bad_input(self):
        ref = fixture("reference")
        for n in [0, -1, 2.2, True]:
            with self.assertRaises(ValueError):
                screen(**ref, outside_readers=n)
        rows = fixture("outside")["d"]
        for outside in (
            {},
            {"a": rows},
            {"z": {}},
            {"z": dict(rows, extra=[0, 1])},
            {"z": {**rows, "1": [0, 2]}},
            {"z": {**rows, "1": [1]}},
            {"z": {**rows, "1": [0, 1], 1: [1, 0]}},
            {"z": {**rows, "0": [0, 1]}},
        ):
            with self.assertRaises(ValueError):
                review(**ref, outside_votes=outside)
    def test_wide_panel(self):
        k = 40
        x = {"a": [[i] * k for i in [1, 2, 3, 4, 5]], "b": [[i] * k for i in [4, 1, 2, 3, 5]]}
        v = {"r": [[i] * k for i in [0, 0, 1, 1, 1]]}
        self.assertIn(0, screen(x, v)["flagged_studies"])
    def test_cli(self):
        ref = str(EXAMPLES / "reference.json")
        for argv, key in (
            (["--screen", "--outside-readers", "2"], "flagged_studies"),
            (["--review", str(EXAMPLES / "outside.json")], "study_swaps"),
        ):
            output = io.StringIO()
            with redirect_stdout(output):
                main([ref, *argv, "--json"])
            self.assertIn(key, json.loads(output.getvalue()))
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            main([ref, "--screen", "--all-panels"])
