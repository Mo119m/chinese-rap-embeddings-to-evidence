"""Everyday remedies and simple rules (src/competing_exemplars_simple_rules.py). Invented texts only."""
import sys
import unittest
from pathlib import Path

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import competing_exemplars_simple_rules as study  # noqa: E402
from competing_exemplars import author_scores, compete, even_weights, scores_of_the_known, shortened, unit_diagonal  # noqa: E402


def invented(sizes, seed=5, width=30):
    rng = np.random.default_rng(seed)
    labels = np.repeat(np.arange(len(sizes)), sizes)
    X = rng.normal(size=(len(labels), width)) + 0.7 * rng.normal(size=(len(sizes), width))[labels] + 0.8
    return labels, X / np.linalg.norm(X, axis=1, keepdims=True)


class PatternTests(unittest.TestCase):
    def setUp(self):
        self.labels, self.X = invented([1, 4, 6, 9, 40])
        self.K, self.n, self.L = self.X @ self.X.T, len(self.X), 5
        self.groups = np.arange(self.n)
        self.groups[[1, 2]], self.groups[[8, 15]] = 1, 8                      # near-copies by one author, and by two authors
        self.weights = np.where(self.labels == 3, 0.5, 1.0)

    def by_hand(self, K, rule, setting):
        v, U = study.patterns_of(K.copy())
        return author_scores(unit_diagonal((U * study.strengths(rule, setting, v)) @ U.T), self.labels, self.groups, self.weights, self.L)

    def test_scores_without_writing_the_matrix_down(self):
        v, U = study.patterns_of(self.K.copy())
        for rule, setting in ((study.DROPPED, 0), (study.DROPPED, 3), (study.FLAT, 0.1), (study.FLAT, 1.0), (study.OURS, 1.0), (study.OURS, 0.3)):
            got = study.scores_from_patterns(v, U, study.strengths(rule, setting, v), self.labels, self.groups, self.weights, self.L)
            np.testing.assert_allclose(got, self.by_hand(self.K, rule, setting), atol=1e-9)

    def test_the_method_and_the_cosine_are_among_the_rules(self):
        v, U = study.patterns_of(self.K.copy())
        args = self.labels, self.groups, self.weights, self.L
        np.testing.assert_allclose(study.scores_from_patterns(v, U, study.strengths(study.OURS, 1.0, v), *args), author_scores(compete(self.K), *args), atol=1e-9)
        for rule, setting in ((study.DROPPED, 0), (study.FLAT, 1.0)):
            np.testing.assert_allclose(study.scores_from_patterns(v, U, study.strengths(rule, setting, v), *args), author_scores(self.K, *args), atol=1e-7)
        count = even_weights(self.labels)
        v, U = study.patterns_of(shortened(self.K, count))
        np.testing.assert_allclose(study.scores_from_patterns(v, U, study.strengths(study.OURS, 1.0, v), *args),
                                   author_scores(compete(shortened(self.K, count)), *args), atol=1e-9)

    def test_patterns_from_vectors(self):
        a, b = study.patterns_of(self.K.copy()), study.patterns_of(X=self.X.copy())
        np.testing.assert_allclose(a[0][:len(b[0])], b[0], atol=1e-9)
        for rule, setting in ((study.DROPPED, 2), (study.FLAT, 0.25), (study.OURS, 1.0)):
            got = [study.scores_from_patterns(v, U, study.strengths(rule, setting, v), self.labels, self.groups, self.weights, self.L) for v, U in (a, b)]
            np.testing.assert_allclose(*got, atol=1e-7)

    def test_texts_outside_the_crowd(self):
        queries = np.asarray([1, 5, 8, 12, 30, 31])
        known = np.setdiff1d(np.arange(self.n), queries)
        support = np.isin(np.arange(self.n), known)
        for even in (False, True):
            root = np.sqrt(even_weights(self.labels[known])) if even else np.ones(len(known))
            v, U = study.patterns_of(self.K[np.ix_(known, known)] * root[:, None] * root[None, :])
            got = study.scores_of_strangers(v, U, study.strengths(study.OURS, 1.0, v), self.K[np.ix_(queries, known)] * root, self.labels, self.groups,
                                            self.weights, self.L, queries, known)
            ours = scores_of_the_known(self.K, known, self.labels, self.groups, self.weights, self.L, queries, even=even)
            for x, y in zip(got, ours):                                        # the same up to the length of the query
                ok = np.isfinite(y)
                np.testing.assert_array_equal(np.isfinite(x), ok)
                np.testing.assert_allclose(x[ok] / x[ok][0], y[ok] / y[ok][0], atol=1e-8)
        v, U = study.patterns_of(self.K[np.ix_(known, known)])                  # nothing dropped: the cosine
        got = study.scores_of_strangers(v, U, study.strengths(study.DROPPED, 0, v), self.K[np.ix_(queries, known)], self.labels, self.groups, self.weights, self.L, queries, known)
        np.testing.assert_allclose(got, author_scores(self.K, self.labels, self.groups, self.weights, self.L, queries, support), atol=1e-7)


class CommonWordTests(unittest.TestCase):
    TEXTS = ["a b c", "a b d d", "a c e", "a e f f", "a b f g", "a g h h", "a h c"]

    def setUp(self):
        self.v = TfidfVectorizer(analyzer="word", token_pattern=r"(?u)\S+", min_df=2, sublinear_tf=True)
        self.X = self.v.fit_transform(self.TEXTS).tocsr()
        self.words = list(self.v.get_feature_names_out())
        self.tf = np.asarray([[1 + np.log(t.split().count(w)) if w in t.split() else 0.0 for w in self.words] for t in self.TEXTS])
        self.there = (self.tf > 0).sum(0)

    def same(self, got, weight):
        want = self.tf * weight
        want = want / np.maximum(np.linalg.norm(want, axis=1, keepdims=True), 1e-12)
        np.testing.assert_allclose(got.toarray(), want, atol=1e-12)

    def test_the_weight_of_the_main_run(self):
        n, there, now = study.rarity(self.X)
        self.assertEqual(n, len(self.TEXTS))
        np.testing.assert_array_equal(there, self.there)
        self.same(self.X, now)

    def test_no_floor(self):
        got = study.no_floor(self.X)
        self.same(got, np.log(len(self.TEXTS) / self.there))
        self.assertEqual(got[:, self.words.index("a")].nnz, 0)                  # it stands in every text

    def test_common_words_dropped(self):
        got = study.common_dropped(self.X, 0.5)
        _, _, now = study.rarity(self.X)
        self.same(got, now * (self.there <= 0.5 * len(self.TEXTS)))


class SettingTests(unittest.TestCase):
    def test_settings_come_from_the_published_file(self):
        got = study.settings_of_the_lyrics()
        self.assertEqual({k: got[k, "words"] for k in study.RULES}, {study.DROPPED: 3, study.FLAT: 0.1, study.OURS: 1.0})
        for s in study.SPACES:
            self.assertIn(got[study.DROPPED, s], study.DROP)
            self.assertIn(got[study.FLAT, s], study.POWER)

    def test_crowds(self):
        labels = np.repeat([0, 1, 2], [2, 4, 8])
        self.assertEqual(list(study.crowds_of(np.repeat([0, 1], 5), np.arange(10))), ["as it is"])
        np.testing.assert_allclose(study.crowds_of(labels, np.arange(14))["even"], even_weights(labels))

    def test_reading(self):
        row = {"ci95": [0.001, 0.02], "artist_mean_ci95": [0.002, 0.03]}
        self.assertEqual(study.side(row), "better")
        self.assertEqual(study.side({"ci95": [-0.02, -0.001], "artist_mean_ci95": [-0.03, -0.002]}), "worse")
        self.assertEqual(study.side({"ci95": [-0.004, 0.003], "artist_mean_ci95": [-0.009, 0.002]}), "level")
        self.assertEqual(study.side({"ci95": [-0.004, 0.013], "artist_mean_ci95": [-0.009, 0.002]}), "not separated")


if __name__ == "__main__":
    unittest.main()
