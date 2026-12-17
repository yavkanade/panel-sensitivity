import json
import unittest
from fractions import Fraction
from itertools import combinations
from pathlib import Path
import numpy as np
from panel_sensitivity import analyze
def direct(scores, y):
    values = {}
    for name, x in scores.items():
        total = Fraction()
        for labels, ranks in zip(y.T, np.asarray(x).T):
            pairs = [
                (int(ranks[i] > ranks[j]) * 2 + int(ranks[i] == ranks[j]))
                for i in np.where(labels)[0]
                for j in np.where(~labels)[0]
            ]
            if not pairs:
                return [], {}
            total += Fraction(sum(pairs), 2 * len(pairs))
        values[name] = total / y.shape[1]
    return sorted(k for k, v in values.items() if v == max(values.values())), values
class TestPanel(unittest.TestCase):
    def setUp(self):
        self.data = json.loads(
            (Path(__file__).parents[1] / "examples/panel.json").read_text(encoding="utf8")
        )
        self.v = {k: np.array(v) for k, v in self.data["votes"].items()}
        self.x = self.data["scores"]
        self.y = sum(self.v[k] for k in self.data["panel"]) >= 2
    def test_direct_for_every_substitution(self):
        result = analyze(**self.data, all_panels=True)
        top, values = direct(self.x, self.y)
        self.assertEqual(top, result["winners"])
        self.assertEqual(result["macro_auc"], {m: float(s) for m, s in values.items()})
        changed = []
        for row in result["panel_swaps"]["details"]:
            a, b = row["out"], row["in"]
            alt = sum(self.v[r] for r in set("abc") - {a} | {b}) >= 2
            self.assertEqual(row["winners"], direct(self.x, alt)[0])
            for i in range(len(self.y)):
                y = self.y.copy()
                y[i] = alt[i]
                leaders = direct(self.x, y)[0]
                if leaders != top:
                    changed.append((a, b, i, leaders))
        self.assertEqual(
            changed,
            [
                (r["out"], r["in"], r["study"], r["winners"])
                for r in result["study_swaps"]["details"]
            ],
        )
        self.assertEqual(len(changed), 13)
        self.assertEqual(result["panel_swaps"]["changed"], 4)
        self.assertEqual(result["study_swaps"]["pivotal_studies"], [1, 2, 5, 7])
    def test_all_panels(self):
        result = analyze(**self.data, all_panels=True)
        expected = {}
        for panel in combinations(self.v, 3):
            winners = tuple(direct(self.x, sum(self.v[k] for k in panel) >= 2)[0])
            expected[winners] = expected.get(winners, 0) + 1
        self.assertEqual(
            expected, {tuple(r["winners"]): r["count"] for r in result["all_panels"]["outcomes"]}
        )
        with self.assertRaises(ValueError):
            analyze(**self.data, all_panels=True, max_panels=9)
    def test_tied_scores_and_tied_leaders(self):
        r = analyze(
            {"b": [[1], [1]], "a": [[0], [0]]},
            {"x": [[1], [0]], "y": [[0], [1]]},
            ["x"],
            all_panels=True,
        )
        self.assertEqual(r["winners"], ["a", "b"])
        self.assertEqual(r["macro_auc"], {"a": 0.5, "b": 0.5})
        self.assertEqual(r["panel_swaps"]["changed"], 0)
        self.assertEqual(r["study_swaps"]["undefined"], 2)
    def test_undefined_is_separate(self):
        x = {"a": [[1], [0]], "b": [[0], [1]]}
        v = {"r": [[1], [0]], "s": [[0], [0]]}
        r = analyze(x, v, ["r"], all_panels=True)
        self.assertEqual(r["panel_swaps"]["undefined"], 1)
        self.assertEqual(r["all_panels"]["undefined"], 1)
        self.assertEqual(r["study_swaps"]["changed"], 0)
        self.assertEqual(r["study_swaps"]["undefined"], 1)
        with self.assertRaises(ValueError):
            analyze(x, v, ["s"])
    def test_bad_panels(self):
        for panel in ([], list("aa"), list("ab"), list("aac"), list("abz"), list("abcde")):
            with self.assertRaises(ValueError):
                analyze(self.x, self.v, panel)
    def test_invalid_values(self):
        for bad in (float("nan"), float("inf")):
            x = {m: np.array(v, dtype=float) for m, v in self.x.items()}
            x["blue"][0, 0] = bad
            with self.assertRaises(ValueError):
                analyze(x, self.v, ["a"])
        self.v["d"][0, 0] = 2
        with self.assertRaises(ValueError):
            analyze(self.x, self.v, ["a"])
    def test_order_invariance(self):
        changed = analyze({k: np.asarray(v) ** 3 for k, v in self.x.items()}, self.v, list("cba"))
        self.assertEqual(changed, analyze(**self.data))
