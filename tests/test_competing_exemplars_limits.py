"""Other limits for the weight of prolific authors in the crowd. Invented texts only."""
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import competing_exemplars_limits as study  # noqa: E402
from competing_exemplars import author_scores, compete_with_crowd, even_weights, scores_of_the_known  # noqa: E402


def invented(sizes, seed=3, width=40):
    rng = np.random.default_rng(seed)
    labels = np.repeat(np.arange(len(sizes)), sizes)
    X = rng.normal(size=(len(labels), width)) + 0.7 * rng.normal(size=(len(sizes), width))[labels] + 0.8
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    return labels, X


class RuleTests(unittest.TestCase):
    def setUp(self):
        self.labels, X = invented([4, 6, 9, 30, 61])
        self.K, self.n, self.L = X @ X.T, len(X), 5
        self.queries = np.asarray([0, 5, 12, 20, 60, 61])
        self.known = np.setdiff1d(np.arange(self.n), self.queries)
        self.groups = np.arange(self.n)
        self.groups[1], self.groups[62] = self.groups[0], self.groups[61]                 # two known texts are near-copies of queries
        self.weights = np.where(self.labels == 2, 0.5, 1.0)

    def test_how_much_a_text_counts(self):
        labels = np.repeat([0, 1, 2, 3], [2, 4, 8, 32])
        self.assertTrue((study.counts("no limit", labels) == 1).all())
        np.testing.assert_allclose(study.counts("median", labels), even_weights(labels))
        for rule, limit in (("first quartile", 3.5), ("median", 6.0), ("mean", 11.5), ("third quartile", 14.0)):
            np.testing.assert_allclose(study.counts(rule, labels), np.minimum(1.0, limit / np.asarray([2, 4, 8, 32]))[labels])
        together = np.bincount(labels, weights=study.counts(study.SAME, labels))
        np.testing.assert_allclose(together, 6.0)                                         # every author weighs as much as the median one

    def test_what_texts_are_worth(self):
        labels = np.repeat([0, 1, 2], [1, 5, 50])
        together = np.bincount(labels, weights=study.counts(study.WORTH, labels, 0.1))
        np.testing.assert_allclose(together, [1.0, 5 / 1.4, 50 / 5.9])
        np.testing.assert_allclose(study.counts(study.WORTH, labels, 0.0), 1.0)           # independent texts: the crowd as it is
        rng, D, a, e = np.random.default_rng(1), 3000, 0.05, 0.95                         # wrong authors scatter equally whatever their number of texts
        sizes = np.repeat([4, 60, 240], [20, 6, 3])
        labels, L = np.repeat(np.arange(len(sizes)), sizes), len(sizes)
        unit = lambda x: x / np.linalg.norm(x, axis=1, keepdims=True)
        X = np.sqrt(a) * unit(rng.normal(size=(L, D)))[labels] + np.sqrt(e) * unit(rng.normal(size=(len(labels), D)))
        everything = unit(np.concatenate([unit(rng.normal(size=(300, D))), X]))
        K, who = everything @ everything.T, np.concatenate([np.zeros(300, int), labels])
        known, queries, groups = np.arange(300, len(K)), np.arange(300), np.arange(len(K))
        self.assertAlmostEqual(study.alike(K, who, groups, known), a, delta=0.005)
        apart = np.array([[1, 0.1, 0.3, 0.3], [0.1, 1, 0.3, 0.3], [0.3, 0.3, 1, 0.1], [0.3, 0.3, 0.1, 1]])   # texts by one author agree less than others
        self.assertEqual(study.alike(apart, np.array([0, 0, 1, 1]), np.arange(4), np.arange(4)), 0.0)
        spread = {}
        for rule in ("no limit", study.WORTH):
            x = study.scored(rule, K, known, who, groups, np.ones(len(K)), L, queries, rng, a / (a + e))
            spread[rule] = [x[:, sizes == m].std() for m in (4, 60, 240)]
        self.assertLess(spread["no limit"][2], 0.6 * spread["no limit"][0])
        self.assertLess(max(spread[study.WORTH]) / min(spread[study.WORTH]), 1.1)

    def test_own_texts_that_stand_aside(self):
        got = study.aside(self.K, self.known, self.labels, self.groups, self.weights, self.L, self.queries)
        support = np.isin(np.arange(self.n), self.known)
        for l in range(self.L):
            crowd = self.known[self.labels[self.known] != l]
            by_hand = author_scores(compete_with_crowd(self.K, crowd), self.labels, self.groups, self.weights, self.L, self.queries, support)
            np.testing.assert_allclose(got[:, l], by_hand[:, l], atol=1e-10)

    def test_a_crowd_that_is_cut(self):
        crowd = study.cut_crowd(self.labels, self.known, np.random.default_rng(0))
        size = np.bincount(self.labels[self.known])
        np.testing.assert_array_equal(np.bincount(self.labels[crowd]), np.minimum(size, int(np.median(size))))
        got = study.scored(study.CUT, self.K, self.known, self.labels, self.groups, self.weights, self.L, self.queries, np.random.default_rng(0))
        support = np.isin(np.arange(self.n), self.known)
        by_hand = author_scores(compete_with_crowd(self.K, crowd), self.labels, self.groups, self.weights, self.L, self.queries, support)
        np.testing.assert_allclose(got, by_hand, atol=1e-10)

    def test_limits_that_are_in_the_library(self):
        for rule, even in (("no limit", False), ("median", True)):
            got = study.scored(rule, self.K, self.known, self.labels, self.groups, self.weights, self.L, self.queries, None)
            np.testing.assert_allclose(got, scores_of_the_known(self.K, self.known, self.labels, self.groups, self.weights, self.L, self.queries, even=even), atol=1e-10)


class ExperimentTests(unittest.TestCase):
    def setUp(self):
        self.before = {k: getattr(study, k) for k in ("collection", "describe", "SIZES")}

    def tearDown(self):
        for k, v in self.before.items():
            setattr(study, k, v)

    def test_catalogues_as_they_are(self):
        labels, X = invented([5, 6, 7, 25, 60])
        c = dict(texts=[""] * len(X), labels=labels, groups=np.arange(len(X)), weights=np.ones(len(X)), label_count=5, fold=np.arange(len(X)) % 5)
        study.collection, study.describe = lambda root, name: c, lambda root, name, texts: dict.fromkeys(study.SPACES, X)
        block = study.with_catalogues_as_they_are(None, "invented", lambda what: None)
        self.assertEqual((block["attributed"], block["authors"], block["limits_when_fold_1_is_attributed"]["median"]),
                         (int((np.arange(len(X)) % 5 != 0).sum()), 5, float(np.median(np.bincount(labels[np.arange(len(X)) % 5 != 1])))))
        self.assertEqual(set(block["systems"]), {f"{s}/{r}" for s in (*study.SPACES, "joined") for r in study.RULES})
        self.assertEqual(len(block["median_minus"]), 4 * (len(study.RULES) - 1))
        for r in study.RULES:                                                             # three times the same description joined is that description
            self.assertAlmostEqual(block["systems"][f"joined/{r}"]["mrr"], block["systems"][f"words/{r}"]["mrr"], places=3)

    def test_what_had_been_tried_before(self):
        labels, X = invented([5, 6, 7, 25, 60])
        fold = np.arange(len(X)) % 5
        c = dict(texts=[""] * len(X), labels=labels, groups=np.arange(len(X)), weights=np.ones(len(X)), label_count=5, fold=fold)
        study.collection, study.describe = lambda root, name: c, lambda root, name, texts: dict.fromkeys(study.SPACES, X)
        block, size = study.tried_before(None, lambda what: None), np.bincount(labels[fold != 0])
        self.assertEqual((block["attributed"], block["limits"]), (int((fold == 0).sum()), {"5 texts": 5.0, "20 texts": 20.0, "median": float(np.median(size)), "mean": round(float(size.mean()), 1)}))
        at, known = np.flatnonzero(fold == 0), np.flatnonzero(fold != 0)
        for t, even in (("no limit", False), ("median", True)):                           # the two that are in the library
            by_hand = scores_of_the_known(study.cosines(X), known, labels, c["groups"], c["weights"], 5, at, even=even)
            self.assertAlmostEqual(block["systems"][f"words/{t}"]["mrr"], float(study.reciprocal_ranks(by_hand, labels[at]).mean()), delta=6e-5)

    def test_numbers_set_by_us(self):
        labels, X = invented([20] * 12)
        use = np.tile(["asked"] * 5 + ["known"] * 15, 12)
        c = dict(texts=[""] * len(X), labels=labels, groups=np.arange(len(X)), use=use, label_count=12)
        study.collection, study.describe, study.SIZES = lambda root, name: c, lambda root, name, texts: dict.fromkeys(study.SPACES, X), (2, 6, 15)
        block = study.with_numbers_set_by_us(None, lambda what: None)
        self.assertEqual((block["attributed"], block["times"], block["authors"]), (48, 3, 12))
        for x in block["systems"].values():
            self.assertAlmostEqual(x["mrr"], np.mean(list(x["known_posts"].values())), places=3)
        self.assertGreater(block["systems"]["words/median"]["mrr"], 0.4)


if __name__ == "__main__":
    unittest.main()
