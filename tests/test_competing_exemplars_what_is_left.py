"""What is left of the average text after the competition (src/competing_exemplars_what_is_left.py). Invented texts only."""
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tests")]

import competing_exemplars_next_poets as poets  # noqa: E402
import competing_exemplars_what_is_left as left  # noqa: E402
from competing_exemplars import compete_with_crowd, scores_of_the_known  # noqa: E402
from test_competing_exemplars_next_poets import invented  # noqa: E402


class LeftTests(unittest.TestCase):
    def setUp(self):
        self.X, self.d = invented()
        self.labels, self.groups, self.weights, self.L, self.fold = (self.d[k] for k in ("labels", "groups", "weights", "label_count", "fold"))
        self.K = self.X @ self.X.T

    def seen(self, k, first):
        known, count = np.flatnonzero(self.fold != k), np.ones(len(self.labels))
        count[known] = poets.counts(poets.CROWDS[poets.EVEN], self.labels[known], 0.0)
        return np.flatnonzero(self.fold == k), known, poets.as_the_crowd_sees_them(self.K, known, count, first)

    def test_the_scores_of_the_method(self):
        for k in left.FOLDS:
            for first in (False, True):
                at, known, A = self.seen(k, first)
                mine, _ = left.credits_and_scores(A, known, self.labels, self.groups, self.weights, self.L, at)
                np.testing.assert_allclose(mine, scores_of_the_known(A, known, self.labels, self.groups, self.weights, self.L, at), atol=1e-10)

    def test_the_credits_from_the_definition(self):
        at, known, A = self.seen(1, False)
        S = compete_with_crowd(A, known)
        _, found = left.credits_and_scores(A, known, self.labels, self.groups, self.weights, self.L, at)
        between, within = [], []
        for i in at:
            for j in known:
                if self.groups[i] != self.groups[j]:
                    (within if self.labels[i] == self.labels[j] else between).append(S[i, j])
        for kind, values in (("between", between), ("within", within)):
            self.assertEqual(found[kind][1], len(values))
            self.assertAlmostEqual(found[kind][0], sum(values), places=9)

    def test_wrong_authors(self):
        z = np.array([[1.0, 2.0, -3.0], [0.5, -0.5, -np.inf], [4.0, 0.0, 1.0]])
        out = left.wrong_authors(z, np.array([0, 1, 2]), np.array([5, 12, 300]))
        self.assertEqual((out["5-9"]["average"], out["5-9"]["standard_deviation"]), (2.25, 1.75))           # 0.5 and 4.0; the first text is the author's own
        self.assertEqual(out["10-19"]["average"], 1.0)                                                      # 2.0 and 0.0
        self.assertEqual((out["100 or more"]["authors"], out["100 or more"]["average"]), (1, -3.0))          # an author without a known text has no score
        self.assertNotIn("20-49", out)

    def test_a_whole_collection_and_the_reading(self):
        made = {s: invented(seed=i)[0] for i, s in enumerate(left.SPACES)}
        b = left.study(lambda s: made[s] @ made[s].T, self.d, lambda what: None, "toy")
        there = poets.study(lambda s: made[s] @ made[s].T, self.d, lambda what: None, "toy")
        for k, x in b["systems"].items():
            self.assertAlmostEqual(x["mrr"], there["systems"][k]["mrr"], places=4)
        self.assertEqual(len(b["systems"]), 4 * len(left.WAYS))
        self.assertNotIn("average_credit_between_texts_of_different_authors", b["systems"]["joined/" + left.EVEN])

        def one(plain, even, first, leads):
            systems = {}
            for w, rest, lead in zip((left.PLAIN, left.EVEN, left.EVEN + left.FIRST), (plain, even, first), leads):
                x = {"wrong_authors_standardised_scores": {left.FEW: {"average": -0.1}, left.MANY: {"average": lead - 0.1}}}
                systems |= {f"{s}/{w}": x | {"average_credit_between_texts_of_different_authors": rest} for s in left.SPACES} | {f"joined/{w}": x}
            return left.reading({"systems": systems})
        first, second = ("X1_an_even_crowd_leaves_more_and_the_subtraction_less", "X2_so_do_the_leads_of_wrong_authors_with_many_texts")
        good = one(0.0001, 0.0004, 0.0002, (0.1, 0.5, 0.3))
        self.assertTrue(all(good[first].values()) and all(good[second].values()) and len(good[second]) == 4)
        self.assertFalse(any(one(0.0005, 0.0004, 0.0002, (0.1, 0.5, 0.3))[first].values()))
        self.assertFalse(any(one(0.0001, 0.0004, 0.0005, (0.1, 0.5, 0.3))[first].values()))
        self.assertFalse(any(one(0.0001, 0.0004, 0.0002, (0.1, 0.5, 0.6))[second].values()))


if __name__ == "__main__":
    unittest.main()
