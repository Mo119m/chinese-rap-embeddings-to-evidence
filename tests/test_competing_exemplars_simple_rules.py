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

    def test_a_power_with_the_text_in_question_in_the_crowd(self):
        rng = np.random.default_rng(8)
        wide = rng.gamma(0.5, size=(self.n, 150))
        wide[40] = wide[3]                                                      # a text in question that is a copy of a known one
        wide /= np.linalg.norm(wide, axis=1, keepdims=True)
        queries = np.asarray([1, 5, 8, 12, 40, 41])
        known = np.setdiff1d(np.arange(self.n), queries)
        for K in (self.K, wide @ wide.T):                                       # fewer columns than texts, and more
            for root in (np.ones(len(known)), np.sqrt(even_weights(self.labels[known]))):
                v, U = study.patterns_of(K[np.ix_(known, known)] * root[:, None] * root[None, :])
                near = K[np.ix_(queries, known)] * root
                for p in study.POWER[:-1]:
                    got = study.with_the_text_in_the_crowd(v, near @ U, p) @ U.T
                    f = study.strengths(study.FLAT, p, v)
                    among = (U * f) @ U.T
                    scores = study.scores_of_strangers(v, U, f, near, self.labels, np.arange(self.n), self.weights, self.L, queries, known, p)
                    for i, q in enumerate(queries):
                        everyone, r = np.r_[known, q], np.r_[root, 1.0]
                        b, V = study.patterns_of(K[np.ix_(everyone, everyone)] * r[:, None] * r[None, :])
                        credit = (V * study.strengths(study.FLAT, p, b)) @ V[-1]
                        np.testing.assert_allclose(got[i], credit[:-1], atol=1e-6)
                        for l in np.unique(self.labels[known]):
                            w = np.where(self.labels[known] == l, self.weights[known], 0.0) / np.sqrt(np.diag(among))
                            self.assertAlmostEqual(scores[i, l], credit[:-1] @ w / np.sqrt(w @ among @ w), places=5)
                # with a ridge the text in the crowd only multiplies its own row
                for i, q in enumerate(queries):
                    everyone, r = np.r_[known, q], np.r_[root, 1.0]
                    b, V = study.patterns_of(K[np.ix_(everyone, everyone)] * r[:, None] * r[None, :])
                    inside, outside = ((V * study.strengths(study.OURS, 1.0, b)) @ V[-1])[:-1], U @ ((near @ U)[i] / (v + 1.0))
                    np.testing.assert_allclose(inside / np.linalg.norm(inside), outside / np.linalg.norm(outside), atol=1e-8)

    def test_portions_and_products_at_hand(self):
        queries, known = np.arange(0, self.n, 4), np.setdiff1d(np.arange(self.n), np.arange(0, self.n, 4))
        v, U = study.patterns_of(self.K[np.ix_(known, known)])
        near, f, before = self.K[np.ix_(queries, known)], study.strengths(study.FLAT, 0.1, v), study.PORTION
        rest = (self.labels, self.groups, self.weights, self.L, queries, known, 0.1)
        want = study.scores_of_strangers(v, U, f, near, *rest)
        try:
            for study.PORTION in (1, 4):
                np.testing.assert_allclose(study.scores_of_strangers(v, U, f, None, *rest, Z=near @ U), want, atol=1e-12)
        finally:
            study.PORTION = before


class TaskTests(unittest.TestCase):
    """One whole question, in the two designs."""
    SIZES = (5, 6, 8, 30, 45)

    def made(self, sizes):
        rng, X = np.random.default_rng(2), {}
        labels = np.repeat(np.arange(len(sizes)), sizes)
        for s, width in (("words", 160), ("characters", 190), ("meaning", 20)):
            x = np.abs(rng.normal(size=(len(labels), width)) + 0.9 * rng.normal(size=(len(sizes), width))[labels])
            x /= np.linalg.norm(x, axis=1, keepdims=True)
            X[s] = x if s == "meaning" else sparse.csr_matrix(x)
        groups = np.arange(len(labels))
        groups[[6, 7]] = 6                                                      # near-copies lie in one fold
        fold = groups % 5
        return X, {"labels": labels, "groups": groups, "weights": np.where(np.isin(np.arange(len(labels)), (6, 7)), 0.5, 1.0), "label_count": len(sizes), "fold": fold}

    def run_it(self, sizes):
        X, c = self.made(sizes)
        everything = np.arange(len(c["labels"]))
        lyrics = {(study.OURS, s): 1.0 for s in study.SPACES} | {(study.DROPPED, s): 3 for s in study.SPACES} | {(study.FLAT, s): 0.1 for s in study.SPACES}
        return X, c, study.task(X, c, everything, np.ones(len(everything), bool), c["fold"] == 0, lyrics, lambda what: None, "toy")

    def test_four_folds_known_where_the_numbers_differ(self):
        X, c, b = self.run_it(self.SIZES)
        self.assertEqual(b["known"], "four folds, the fifth attributed")
        labels, fold, parts = c["labels"], c["fold"], {}
        for s in study.SPACES:
            K = study.cosines(X[s])
            for crowd in ("as it is", "even"):
                x = np.zeros((len(labels), 5))
                for k in range(5):
                    x[fold == k] = scores_of_the_known(K, np.flatnonzero(fold != k), labels, c["groups"], c["weights"], 5, np.flatnonzero(fold == k), even=crowd == "even")
                parts[s, crowd] = x
                want = study.reciprocal_ranks(x, labels)[fold > 0].mean()
                self.assertAlmostEqual(b["systems"][f"{s}/{study.OURS}/{crowd}"]["mrr"], want, places=3)
        for crowd in ("as it is", "even"):
            x = sum(study.zscore_rows(parts[s, crowd]) for s in study.SPACES)
            self.assertAlmostEqual(b["systems"][f"joined/{study.OURS}/{crowd}"]["mrr"], study.reciprocal_ranks(x, labels)[fold > 0].mean(), places=3)
        self.assertIn("competition_in_an_even_crowd_minus_simple_rule_with_the_crowd_as_it_is", b)
        self.assertEqual(sum(x["attributed"] for x in b["by_number_of_texts"].values()), int((fold > 0).sum()))
        got = study.reading(None, {"toy": b})                                  # a file without the lyrics
        self.assertEqual(set(got), {"S2_setting_of_the_lyrics_travels", "S3_competition_is", "S3_competition_in_an_even_crowd_against_rules_with_the_crowd_as_it_is",
                                    "S4_ridge_of_an_even_crowd_makes_no_difference"})
        self.assertEqual(len(got["S3_competition_in_an_even_crowd_against_rules_with_the_crowd_as_it_is"]["toy"]), 16)   # two rules, two settings, four descriptions
        self.assertTrue(all(k.startswith("even, ") for k in got["S3_competition_in_an_even_crowd_against_rules_with_the_crowd_as_it_is"]["toy"]))
        there = study.json.loads(study.LIMITS.read_text(encoding="utf-8"))["collections"]["ci"]["systems"]
        fake = {"known": b["known"], "systems": {f"{s}/{study.OURS}/{crowd}": dict(there[f"{s}/{rule}"]) for s in (*study.SPACES, "joined")
                                                 for crowd, rule in (("as it is", "no limit"), ("even", "median"))}}
        fake["systems"][f"words/{study.OURS}/even"]["mrr"] += 0.002
        self.assertEqual(study.same_as_elsewhere({"ci": fake, "toy": b}), {"ci": 0.002})

    def test_all_others_known_where_they_do_not(self):
        _, c, b = self.run_it((10, 10, 10, 10))
        self.assertEqual(b["known"], "all other texts")
        self.assertEqual({k.split("/")[2] for k in b["systems"]}, {"as it is"})
        self.assertNotIn("ridge_at_the_average_of_an_even_crowd", b)

    def test_who_is_known(self):
        _, c = self.made(self.SIZES)
        n = len(c["labels"])
        rounds = study.rounds_of(c, np.arange(n), np.ones(n, bool))
        np.testing.assert_array_equal(np.sort(np.concatenate([at for at, _ in rounds])), np.arange(n))
        for at, known in rounds:
            self.assertFalse(np.isin(c["groups"][at], c["groups"][known]).any())
        some = np.arange(n) % 2 == 0                                           # only some texts may speak: one round, whatever their numbers
        (at, known), = study.rounds_of(c, np.flatnonzero(~some), some)
        np.testing.assert_array_equal(at, np.arange(int((~some).sum())))
        np.testing.assert_array_equal(known, np.flatnonzero(some))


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
