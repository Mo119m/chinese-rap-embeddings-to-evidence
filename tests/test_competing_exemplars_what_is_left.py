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

    def test_what_the_account_expects(self):
        """Similarities that follow the account to the letter: then it has to give the measured average to the last digit."""
        rng = np.random.default_rng(4)
        c, a, e = 0.04, 0.03, 0.93
        labels = np.repeat(np.arange(7), [4, 5, 9, 14, 30, 80, 250])
        fold, n = rng.integers(0, 5, len(labels)), len(labels)
        K = c + a * (labels[:, None] == labels[None, :]) + e * np.eye(n)
        at, known = np.flatnonzero(fold == 1), np.flatnonzero(fold != 1)
        size = np.bincount(labels[known], minlength=7)
        for crowd in (poets.PLAIN, poets.EVEN):
            count = np.ones(n)
            count[known] = poets.counts(poets.CROWDS[crowd], labels[known], 0.0)
            A = poets.as_the_crowd_sees_them(K, known, count, False)
            _, found = left.credits_and_scores(A, known, labels, np.arange(n), np.ones(n), 7, at)
            each = np.array([count[known][labels[known] == l].mean() for l in range(7)])
            expected = left.expected_credit(c, a, e, size, np.bincount(labels[at], minlength=7), each)
            self.assertAlmostEqual(found["between"][0] / found["between"][1], expected, places=12)
        self.assertLess(left.expected_credit(c, a, e, size, size, np.ones(7)), left.expected_credit(c, a, e, size, size, each))       # a lighter crowd leaves more
        strong, weak = (left.expected_credit(x, a, 1 - a - x, 50 * size, size, np.ones(7)) for x in (0.08, 0.04))
        self.assertLess(abs(strong / weak - 1), 0.1)                                     # a shared part twice as strong leaves hardly more

    def test_many_texts_in_few_columns(self):
        rng = np.random.default_rng(6)
        c, a, e, D, L = 0.55, 0.03, 0.42, 300, 60
        size = np.clip(np.round(np.exp(rng.normal(3.0, 1.0, L))), 4, 300).astype(int)
        labels = np.repeat(np.arange(L), size)
        n = len(labels)
        X = (c ** 0.5 * rng.normal(size=(1, D)) + a ** 0.5 * rng.normal(size=(L, D))[labels] + e ** 0.5 * rng.normal(size=(n, D))) / D ** 0.5
        fold = rng.integers(0, 5, n)
        at, known = np.flatnonzero(fold == 1), np.flatnonzero(fold != 1)
        k, asked = np.bincount(labels[known], minlength=L), np.bincount(labels[at], minlength=L)
        for w in (np.ones(L), np.minimum(1.0, np.median(k) / k)):
            x = left.larger_ridge(a, e, k, w, D)
            T = (a * (labels[known][:, None] == labels[known][None, :]) + e * np.eye(len(known))) * np.sqrt(w[labels[known]][:, None] * w[labels[known]][None, :])
            self.assertAlmostEqual(x, 1.0 + np.trace(T @ np.linalg.inv(np.eye(len(known)) + T / x)) / D, places=8)        # the definition
            count = np.ones(n)
            count[known] = w[labels[known]]
            _, found = left.credits_and_scores(poets.as_the_crowd_sees_them(X @ X.T, known, count, False), known, labels, np.arange(n), np.ones(n), L, at)
            measured = found["between"][0] / found["between"][1]
            self.assertLess(abs(measured / left.expected_credit(c, a, e, k, asked, w, x) - 1), 0.15)
            self.assertGreater(measured, 1.5 * left.expected_credit(c, a, e, k, asked, w))                                  # the ridge itself expects too little
            self.assertAlmostEqual(left.larger_ridge(a, e, k, w, 1e12), 1.0, places=6)                                      # room enough for everybody

    def test_wrong_authors(self):
        z = np.array([[1.0, 2.0, -3.0], [0.5, -0.5, -np.inf], [4.0, 0.0, 1.0]])
        out = left.wrong_authors(z, np.array([0, 1, 2]), np.array([5, 12, 300]))
        self.assertEqual((out["5-9"]["average"], out["5-9"]["standard_deviation"]), (2.25, 1.75))           # 0.5 and 4.0; the first text is the author's own
        self.assertEqual(out["10-19"]["average"], 1.0)                                                      # 2.0 and 0.0
        self.assertEqual((out["100 or more"]["authors"], out["100 or more"]["average"]), (1, -3.0))          # an author without a known text has no score
        self.assertNotIn("20-49", out)

    def test_a_whole_collection_and_the_reading(self):
        made = {s: invented(seed=i)[0] for i, s in enumerate(left.SPACES)}
        b = left.study(lambda s: made[s] @ made[s].T, self.d, lambda what: None, "toy", {s: made[s].shape[1] for s in left.SPACES})
        there = poets.study(lambda s: made[s] @ made[s].T, self.d, lambda what: None, "toy")
        for k, x in b["systems"].items():
            self.assertAlmostEqual(x["mrr"], there["systems"][k]["mrr"], places=4)
        self.assertEqual(len(b["systems"]), 4 * len(left.WAYS))
        self.assertNotIn("average_credit_between_texts_of_different_authors", b["systems"]["joined/" + left.EVEN])
        self.assertEqual({k for k, x in b["systems"].items() if "expected_by_the_account" in x}, {f"{s}/{w}" for s in left.SPACES for w in (left.PLAIN, left.EVEN)})
        self.assertLess(b["weight_of_the_crowd"][left.EVEN], b["weight_of_the_crowd"][left.PLAIN])
        self.assertTrue(all(v["columns"] == self.X.shape[1] and v[left.PLAIN] > v[left.EVEN] > 1 for v in b["ridge_of_the_account"].values()))
        for v in b["account"].values():
            self.assertAlmostEqual(sum(v.values()), 1.0, places=4)

        def one(plain, even, first, leads, expected=0.0003):
            systems = {}
            for w, rest, lead in zip((left.PLAIN, left.EVEN, left.EVEN + left.FIRST), (plain, even, first), leads):
                x = {"wrong_authors_standardised_scores": {left.FEW: {"average": -0.1}, left.MANY: {"average": lead - 0.1}}}
                more = {"average_credit_between_texts_of_different_authors": rest, "expected_by_the_account": expected}
                systems |= {f"{s}/{w}": x | more for s in left.SPACES} | {f"joined/{w}": x}
            return left.reading({"systems": systems})
        first, second, third = ("X1_an_even_crowd_leaves_more_and_the_subtraction_less", "X2_so_do_the_leads_of_wrong_authors_with_many_texts", "X3_about_as_much_as_the_account_expects")
        good = one(0.0001, 0.0004, 0.0002, (0.1, 0.5, 0.3))
        self.assertTrue(all(good[first].values()) and all(good[second].values()) and len(good[second]) == 4)
        self.assertFalse(any(one(0.0005, 0.0004, 0.0002, (0.1, 0.5, 0.3))[first].values()))
        self.assertFalse(any(one(0.0001, 0.0004, 0.0005, (0.1, 0.5, 0.3))[first].values()))
        self.assertFalse(any(one(0.0001, 0.0004, 0.0002, (0.1, 0.5, 0.6))[second].values()))
        self.assertFalse(any(good[third].values()))                                                         # 0.0001 is less than half of 0.0003
        self.assertTrue(all(one(0.0002, 0.0005, 0.0002, (0.1, 0.5, 0.3))[third].values()))
        self.assertFalse(any(one(0.0002, 0.0007, 0.0002, (0.1, 0.5, 0.3))[third].values()))


if __name__ == "__main__":
    unittest.main()
