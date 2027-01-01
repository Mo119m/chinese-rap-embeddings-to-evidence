"""The limit for prolific authors with the average subtracted first (src/competing_exemplars_next_poets.py). Invented texts only."""
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import competing_exemplars_average_first as before  # noqa: E402
import competing_exemplars_limits as limits  # noqa: E402
import competing_exemplars_next_poets as study  # noqa: E402
from competing_exemplars import author_scores, compete_with_crowd, shortened  # noqa: E402


def unit(X):
    return X / np.linalg.norm(X, axis=1, keepdims=True)


def invented(columns=40, seed=3):
    """Nine authors with 5 to 40 texts, a pattern that all texts share, one that an author's texts share, a few near-copies; five folds by group."""
    rng, sizes = np.random.default_rng(seed), [5, 5, 6, 7, 8, 12, 18, 30, 40]
    labels = np.repeat(np.arange(len(sizes)), sizes)
    own = rng.normal(size=(len(sizes), columns))
    X = unit(rng.normal(size=(len(labels), columns)) + 0.6 * own[labels] + 0.8)
    groups = np.arange(len(labels))
    groups[[1, 60, 100]] = [0, 59, 99]                                                     # two texts by one author each
    groups = np.unique(groups, return_inverse=True)[1]
    same = np.unique(np.stack([groups, labels]), axis=1, return_inverse=True, return_counts=True)
    fold = rng.permutation(groups.max() + 1)[groups] % 5
    return X, {"labels": labels, "groups": groups, "weights": 1.0 / same[2][same[1].ravel()], "label_count": len(sizes), "fold": fold}


class WaysTests(unittest.TestCase):
    def setUp(self):
        self.X, d = invented()
        self.labels, self.groups, self.weights, self.L, self.fold = (d[k] for k in ("labels", "groups", "weights", "label_count", "fold"))
        self.K, self.r = self.X @ self.X.T, 0.13
        self.all = study.four_folds_known(self.K, self.labels, self.groups, self.weights, self.L, self.fold, self.r)

    def test_one_matrix_at_a_time_gives_what_the_earlier_program_gives(self):
        known = np.flatnonzero(self.fold != 2)
        count = np.ones(len(self.labels))
        count[known] = limits.counts("median", self.labels[known])
        np.testing.assert_allclose(study.as_the_crowd_sees_them(self.K, known, count, True), shortened(before.without_the_average(self.K, known, count), count), atol=1e-12)
        np.testing.assert_allclose(study.as_the_crowd_sees_them(self.K, known, count, False), shortened(self.K, count), atol=1e-12)
        held = self.K.copy()
        study.as_the_crowd_sees_them(self.K, known, count, True)
        np.testing.assert_array_equal(self.K, held)                                         # the similarities themselves stay as they are

    def test_the_same_ways_as_in_the_two_earlier_programs(self):
        for k in study.FOLDS:
            at, support = np.flatnonzero(self.fold == k), self.fold != k
            there = before.ways(self.K, self.labels, self.groups, self.weights, self.L, at, support)
            for mine, theirs in ((study.PLAIN, before.OURS), (study.EVEN, before.OURS + before.EVEN), (study.PLAIN + study.FIRST, before.FIRST),
                                 (study.EVEN + study.FIRST, before.FIRST + before.EVEN)):
                np.testing.assert_allclose(self.all[mine][at], there[theirs], atol=2e-5)
            np.testing.assert_allclose(self.all[study.SOFT][at], limits.scored(limits.WORTH, self.K, np.flatnonzero(support), self.labels, self.groups, self.weights, self.L, at, None, self.r), atol=1e-5)

    def test_every_way_from_the_vectors(self):
        for k in (1, 3):
            at, support = np.flatnonzero(self.fold == k), self.fold != k
            known = np.flatnonzero(support)
            m = np.bincount(self.labels[known], minlength=self.L)
            weight = {study.PLAIN: np.ones(self.L), study.EVEN: np.minimum(1, np.median(m) / m), study.SOFT: 1 / (1 + (m - 1) * self.r)}
            for crowd, w in weight.items():
                w = np.where(support, w[self.labels], 1.0)
                for tail in ("", study.FIRST):
                    Z = self.X - (np.average(self.X[known], axis=0, weights=w[known]) if tail else 0)
                    Z = Z * np.sqrt(w)[:, None]
                    wanted = author_scores(compete_with_crowd(Z @ Z.T, known), self.labels, self.groups, self.weights, self.L, at, support)
                    np.testing.assert_allclose(self.all[crowd + tail][at], wanted, atol=1e-5)
            means = np.stack([np.average(self.X[support & (self.labels == l)], axis=0, weights=self.weights[support & (self.labels == l)]) for l in range(self.L)])
            alone = at[~np.isin(self.groups[at], self.groups[known])]
            np.testing.assert_allclose(self.all[study.COSINE][alone], self.X[alone] @ unit(means).T, atol=1e-5)

    def test_who_wrote_the_texts_in_question_changes_nothing(self):
        at = np.flatnonzero(self.fold == 1)
        labels = self.labels.copy()
        labels[at] = np.random.default_rng(0).integers(0, self.L, len(at))
        again = study.four_folds_known(self.K, labels, self.groups, self.weights, self.L, self.fold, self.r)
        for way, x in self.all.items():
            np.testing.assert_allclose(again[way][at], x[at], atol=1e-6)

    def test_the_first_fold_is_not_attributed(self):
        self.assertTrue(all((x[self.fold == 0] == 0).all() and np.isfinite(x).all() for x in self.all.values()))


class PowerTests(unittest.TestCase):
    def test_from_the_vectors_from_the_similarities_and_written_out(self):
        X, d = invented(columns=12)
        labels, groups, weights, L, fold = (d[k] for k in ("labels", "groups", "weights", "label_count", "fold"))
        K = X @ X.T
        for crowd in (study.EVEN, study.PLAIN):
            a = study.power_of_the_patterns(K, None, labels, groups, weights, L, fold, 0.3, crowd)
            b = study.power_of_the_patterns(K, X, labels, groups, weights, L, fold, 0.3, crowd)
            for k in (1, 4):
                at, known = np.flatnonzero((fold == k) & ~np.isin(groups, groups[fold != k])), np.flatnonzero(fold != k)
                np.testing.assert_allclose(a[at], b[at], atol=1e-4)
                m = np.bincount(labels[known], minlength=L)
                root = np.sqrt(np.minimum(1, np.median(m) / m))[labels[known]] if crowd == study.EVEN else np.ones(len(known))
                v, V = np.linalg.eigh(K[np.ix_(known, known)] * root[:, None] * root[None, :])
                there = v > 1e-6 * v.max()
                among = (V[:, there] * v[there] ** 0.3) @ V[:, there].T                      # the strength v of a pattern becomes v to the power 0.3
                W = np.zeros((len(known), L))
                W[np.arange(len(known)), labels[known]] = weights[known] / np.sqrt(np.diag(among))
                mean = (root ** 2).mean()
                self.assertEqual(mean == 1, crowd == study.PLAIN)
                for q in at:                                                                 # the text in question joins the crowd with the mean weight of the others
                    everyone, r = np.r_[known, q], np.r_[root, np.sqrt(mean)]
                    v, V = np.linalg.eigh(K[np.ix_(everyone, everyone)] * r[:, None] * r[None, :])
                    there = v > 1e-6 * v.max()
                    credit = (V[:, there] * v[there] ** 0.3) @ V[-1, there]
                    np.testing.assert_allclose(a[q] * mean ** 0.3, credit[:-1] @ W / np.sqrt(np.einsum("ia,ij,ja->a", W, among, W)), atol=1e-4)


class ReadingTests(unittest.TestCase):
    def rows(self, ways, minus, texts, authors):
        return [{"system": f"{s}/{w}", "minus": f"{s}/{minus}", "ci95": texts[w], "artist_mean_ci95": authors[w]} for w in ways for s in study.EVERYTHING]

    def test_the_rules(self):
        both = study.EVEN + study.FIRST
        first = self.rows((study.EVEN, both, study.SOFT), study.PLAIN, {study.EVEN: [0.01, 0.02], both: [0.01, 0.02], study.SOFT: [-0.001, 0.02]},
                          {study.EVEN: [-0.012, 0.0], both: [-0.009, 0.01], study.SOFT: [0.001, 0.01]})
        few = self.rows((both, study.SOFT), study.PLAIN, {both: [0, 0], study.SOFT: [0, 0]}, {both: [-0.02, 0.1], study.SOFT: [-0.009, 0.1]})
        others = [r for minus, texts, authors in ((study.SOFT, [0.001, 0.02], [-0.02, 0.01]), (study.COSINE, [0.001, 0.1], [0.001, 0.1]), (study.POWER, [-0.02, -0.01], [-0.005, 0.01]),
                                                  (study.POWER_PLAIN, [-0.02, 0.01], [0.005, 0.01]))
                  for r in self.rows((both,), minus, {both: texts}, {both: authors})]
        got = study.reading({"minus_the_crowd_as_it_is": first, "authors_with_fewer_than_20_texts_minus_the_crowd_as_it_is": few, "other_differences": others,
                             "systems": {f"joined/{study.POWER}": {}}})
        self.assertFalse(any(got["N1_even_crowd_repairs"].values()) or any(got["N3_softer_limit_repairs"].values()))
        self.assertTrue(all(got["N2_even_crowd_after_the_average_repairs"].values()) and all(got["N5_more_than_the_cosine"].values()))
        self.assertEqual({w: set(x.values()) for w, x in got["N4_authors_with_few_texts_pay_nothing"].items()}, {both: {False}, study.SOFT: {True}})
        self.assertEqual(got["N6_average_first_against_the_softer_limit"]["joined"], {"texts": "better", "authors": "open"})
        self.assertEqual(got["N7_average_first_against_the_power"]["words"], {"texts": "worse", "authors": "as good"})
        self.assertEqual(got["N7_average_first_against_the_power_with_the_crowd_as_it_is"]["meaning"], {"texts": "open", "authors": "better"})

    def test_a_whole_collection(self):
        made = {s: invented(seed=i) for i, s in enumerate(study.SPACES)}
        d = made["words"][1]
        b = study.study(lambda s: made[s][0] @ made[s][0].T, d, lambda what: None, "toy", made["meaning"][0], dict.fromkeys(study.SPACES, 0.2))
        self.assertEqual((b["attributed"], b["authors"], b["authors_with_fewer_than_20_texts"]), (int((d["fold"] > 0).sum()), 9, 7))
        self.assertEqual(sum(x["attributed"] for x in b["by_number_of_texts"].values()), b["attributed"])
        self.assertIn("joined/" + study.POWER, b["systems"])
        self.assertIn("joined/" + study.POWER_PLAIN, b["systems"])
        self.assertEqual(set(study.reading(b)), {"N1_even_crowd_repairs", "N2_even_crowd_after_the_average_repairs", "N3_softer_limit_repairs", "N4_authors_with_few_texts_pay_nothing",
                                                 "N5_more_than_the_cosine", "N6_average_first_against_the_softer_limit", "N7_average_first_against_the_power",
                                                 "N7_average_first_against_the_power_with_the_crowd_as_it_is"})
        lyrics = study.study(lambda s: made[s][0] @ made[s][0].T, d, lambda what: None, "lyrics")
        self.assertNotIn("by_number_of_texts", lyrics)                                      # not to be published for the artists
        self.assertNotIn("joined/" + study.POWER, lyrics["systems"])


if __name__ == "__main__":
    unittest.main()
