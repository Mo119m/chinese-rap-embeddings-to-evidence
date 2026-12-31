"""Which crowd, the fair average, and one classifier for all descriptions. Invented texts only."""
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import competing_exemplars_trained_together_v3 as together  # noqa: E402
import competing_exemplars_which_crowd as crowd  # noqa: E402
from competing_exemplars_public import EVEN, subtracted  # noqa: E402


def unit(X):
    return X / np.linalg.norm(X, axis=1, keepdims=True)


class FairAverageTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(5)
        self.labels = np.repeat([0, 1, 2, 3], [2, 3, 7, 20])
        self.X = unit(rng.normal(size=(32, 12)) + 0.6)
        self.K, self.weights = self.X @ self.X.T, np.where(self.labels == 2, 0.5, 1.0)

    def test_every_author_counts_the_same(self):
        support = np.arange(32) != 0                                                       # one text of the first author is silent
        means = [np.average(self.X[(self.labels == l) & support], axis=0, weights=self.weights[(self.labels == l) & support]) for l in range(4)]
        Z = unit(self.X - np.mean(means, 0))
        np.testing.assert_allclose(crowd.fair_average(self.K, self.labels, self.weights, support), Z @ Z.T, atol=1e-10)

    def test_equal_catalogues_change_nothing(self):
        labels = np.repeat(np.arange(8), 4)
        np.testing.assert_allclose(crowd.fair_average(self.K, labels, np.ones(32), np.ones(32, bool)), subtracted(self.K), atol=1e-10)

    def test_an_author_without_a_known_text_is_no_part_of_the_average(self):
        support = self.labels != 1
        Z = unit(self.X - np.mean([np.average(self.X[self.labels == l], axis=0) for l in (0, 2, 3)], 0))
        np.testing.assert_allclose(crowd.fair_average(self.K, self.labels, self.weights, support), Z @ Z.T, atol=1e-10)


class ChoiceTests(unittest.TestCase):
    def read(self, plain, even):
        """plain, even: MRR on the first fifth and on the rest; every text of a part has the same reciprocal rank up to a small spread."""
        truth, groups, develop = np.tile(np.arange(10), 20), np.arange(200), np.arange(200) < 40
        spread = np.where(np.arange(200) // 10 % 2 == 0, 0.01, -0.01)
        rr = {}
        for s in crowd.EVERYTHING:
            for name, (first, rest) in ((crowd.PLAIN, plain), (EVEN, even)):
                rr[f"{s}/{name}"] = np.where(develop, first, rest) + spread * (1 if name == EVEN else 0.5)
        return crowd.chosen(rr, truth, groups, develop, 10)["joined, mean over texts"]

    def test_the_first_fifth_decides_and_the_rest_judges(self):
        right, wrong, open_ = self.read((0.3, 0.3), (0.5, 0.5)), self.read((0.3, 0.5), (0.5, 0.3)), self.read((0.4, 0.4), (0.41, 0.4))
        self.assertEqual((right["take"], right["choice"]), (EVEN, "right"))
        self.assertEqual((wrong["take"], wrong["choice"]), (EVEN, "wrong"))
        self.assertEqual(open_["choice"], "no matter")
        other = self.read((0.6, 0.6), (0.5, 0.5))
        self.assertEqual((other["take"], other["choice"]), (crowd.PLAIN, "right"))
        self.assertGreater(other["chosen_minus_other_on_the_rest"][0], 0)


class OneClassifierTests(unittest.TestCase):
    def test_side_by_side(self):
        rng = np.random.default_rng(2)
        X = {s: unit(rng.normal(size=(9, d))) for s, d in (("words", 30), ("characters", 50), ("meaning", 6))}
        both = np.hstack([X["words"], X["characters"], np.sqrt(3.0) * X["meaning"]]) / np.sqrt(5.0)
        got = together.side_by_side({s: x @ x.T for s, x in X.items()}, 3.0)
        np.testing.assert_allclose(got, both @ both.T, atol=1e-6)
        np.testing.assert_allclose(np.diag(got), 1.0, atol=1e-6)

    def test_the_search_goes_on_as_long_as_an_end_is_best(self):
        def peak(songs, artists):
            seen = []

            def figure(C):
                seen.append(C)
                return {"songs": -abs(np.log10(C) - songs), "artists": -abs(np.log10(C) - artists)}
            return sorted(round(float(C), 6) for C in together.tried_costs(figure)), seen
        self.assertEqual(peak(0, 0)[0], [0.1, 1, 10])
        self.assertEqual(peak(0, 2)[0], [0.1, 1, 10, 100, 1000])
        self.assertEqual(peak(9, 9)[0], [1, 10, 100, 1000])                                # stops at the dearest value
        self.assertEqual(peak(-9, -9)[0], [0.01, 0.1, 1, 10])
        self.assertEqual(len(peak(0, 2)[1]), len(set(peak(0, 2)[1])))                      # nothing twice


if __name__ == "__main__":
    unittest.main()
