"""Which crowd, the fair average, and one classifier for all descriptions. Invented texts only."""
import sys
import tempfile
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


class TheTextInQuestionTests(unittest.TestCase):
    """Every text is attributed in turn. The average that is subtracted must not know who wrote the text in question."""
    def setUp(self):
        rng = np.random.default_rng(8)
        self.labels = np.repeat(np.arange(6), [3, 4, 5, 6, 10, 12])
        self.n, self.groups = len(self.labels), np.arange(len(self.labels))
        self.fold = np.concatenate([np.arange(k) % 3 for k in (3, 4, 5, 6, 10, 12)])
        self.X, self.weights = unit(rng.normal(size=(self.n, 9)) + 0.4), np.ones(self.n)

    def scores(self, labels, fold):
        K = self.X @ self.X.T
        return crowd.scores_after_the_fair_average(K, labels, self.groups, self.weights, 6, np.arange(self.n), np.ones(self.n, bool), fold)

    def test_the_average_is_made_from_the_other_folds(self):
        got = self.scores(self.labels, self.fold)
        for k in range(3):
            means = [self.X[(self.labels == l) & (self.fold != k)].mean(0) for l in range(6)]
            Z = unit(self.X - np.mean(means, 0))
            for i in np.flatnonzero(self.fold == k):
                for l in range(6):
                    mine = (self.labels == l) & (np.arange(self.n) != i)
                    total = Z[mine].sum(0)
                    self.assertAlmostEqual(got[i, l], Z[i] @ total / np.linalg.norm(total), places=9)

    def test_a_text_gets_the_same_scores_whoever_is_said_to_have_written_it(self):
        # The text in question moves to another author; the scores of all authors who are neither the old nor the new one stay as they are.
        i, moved = 0, self.labels.copy()
        moved[i] = 5
        others = [1, 2, 3, 4]
        np.testing.assert_allclose(self.scores(self.labels, self.fold)[i, others], self.scores(moved, self.fold)[i, others], atol=1e-12)
        leaking = [self.scores(l, None)[i, others] for l in (self.labels, moved)]
        self.assertGreater(np.abs(leaking[0] - leaking[1]).max(), 1e-3)                    # what the first version did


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
            return sorted(round(float(C), 6) for C in together.going_on(figure, together.COSTS, together.FIRST_COSTS)), seen
        self.assertEqual(peak(0, 0)[0], [0.1, 1, 10])
        self.assertEqual(peak(0, 2)[0], [0.1, 1, 10, 100, 1000])
        self.assertEqual(peak(9, 9)[0], [1, 10, 100, 1000])                                # stops at the dearest value
        self.assertEqual(peak(-9, -9)[0], [0.01, 0.1, 1, 10])
        self.assertEqual(len(peak(0, 2)[1]), len(set(peak(0, 2)[1])))                      # nothing twice

    def test_a_setting_at_the_end_of_its_range_is_named(self):
        tried = {(u, C, b): 0 for u in (0.3, 1.0, 3.0) for C in (1.0, 10.0, 100.0) for b in (False, True)}
        self.assertEqual(together.at_an_end(tried, (1.0, 10.0, True)), [])
        self.assertEqual(together.at_an_end(tried, (0.3, 10.0, False)), ["u"])
        self.assertEqual(together.at_an_end(tried, (3.0, 1.0, False)), ["u", "C or ridge"])

    def test_the_search_over_u_goes_below_one(self):
        def settings_of(u):                                                                # the second setting is the better one; songs want u = 0.1
            return {(u, a): {"songs": a - abs(np.log10(u) + 1), "artists": a - abs(np.log10(u))} for a in (0.0, 1.0)}
        tried = together.searched(settings_of)
        self.assertEqual(sorted({u for u, _ in tried}), [0.03, 0.1, 0.3, 1.0, 3.0])
        self.assertEqual(max(tried, key=lambda o: tried[o]["songs"]), (0.1, 1.0))
        self.assertEqual(max(tried, key=lambda o: tried[o]["artists"]), (1.0, 1.0))

    def test_a_fit_is_remembered(self):
        with tempfile.TemporaryDirectory() as folder:
            file, calls = Path(folder) / "fit_0.3_10.npy", []
            for _ in range(2):
                got = together.remembered(file, lambda: calls.append(1) or np.arange(6.0).reshape(2, 3))
            np.testing.assert_array_equal(got, np.arange(6.0).reshape(2, 3))
            self.assertEqual((len(calls), [p.name for p in Path(folder).iterdir()]), (1, ["fit_0.3_10.npy"]))


if __name__ == "__main__":
    unittest.main()
