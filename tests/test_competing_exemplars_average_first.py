"""The average text subtracted before the rebuild. Invented texts only."""
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

import competing_exemplars_average_first as study  # noqa: E402
import competing_exemplars_fresh as fresh  # noqa: E402
import competing_exemplars_public as public  # noqa: E402
from competing_exemplars import even_weights  # noqa: E402
from test_competing_exemplars import one_inversion_for_every_text, uneven  # noqa: E402


def invented(sizes, seed=3, width=40):
    rng = np.random.default_rng(seed)
    labels = np.repeat(np.arange(len(sizes)), sizes)
    X = rng.normal(size=(len(labels), width)) + 0.7 * rng.normal(size=(len(sizes), width))[labels] + 0.8
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    return labels, X


def whitened_scores(X, labels, L, queries, known, length_one, even):
    """The textbook way, written down with vectors: subtract the (weighted) average, whiten with a ridge of 1, cosine with the author's average.
    In an even crowd the text in question, where all others are known, counts one and not for its author. Where the vectors are brought
    back to length one, the average is then that of the texts in the other four fifths."""
    def weights_without(left_out):
        n = np.bincount(labels[np.setdiff1d(known, left_out)], minlength=L)
        w = np.where(np.isin(np.arange(len(X)), left_out), 1.0, np.minimum(1.0, np.median(n[n > 0]) / np.maximum(n, 1))[labels])
        return w if even else np.ones(len(X))
    out = np.zeros((len(queries), L))
    for r, q in enumerate(queries):
        w = weights_without([q])
        c, those = w, known
        if even and length_one and q in known:
            those = known[known % study.FIFTHS != q % study.FIFTHS]                        # every text is its own leakage group here
            c = weights_without(np.setdiff1d(known, those))
        Y = X - (c[those] @ X[those]) / c[those].sum()
        if length_one:
            Y = Y / np.linalg.norm(Y, axis=1, keepdims=True)
        v, U = np.linalg.eigh((Y[known] * w[known, None]).T @ Y[known] + np.eye(X.shape[1]))
        Z = Y @ U / np.sqrt(v)
        Z /= np.linalg.norm(Z, axis=1, keepdims=True)
        for l in range(L):
            own = [j for j in known if labels[j] == l and j != q]
            out[r, l] = Z[q] @ Z[own].sum(0) / np.linalg.norm(Z[own].sum(0))
    return out


class WayTests(unittest.TestCase):
    def check(self, queries, support):
        labels, X = self.labels, self.X
        known = np.flatnonzero(support)
        got = study.ways(X @ X.T, labels, np.arange(len(X)), np.ones(len(X)), 5, queries, support)
        even = np.ones(len(X))
        even[known] = even_weights(labels[known])
        self.assertLess(even.min(), 1.0)
        for tail in ("", study.EVEN):
            for way, length_one in ((study.FIRST, False), (study.LENGTH, True)):
                np.testing.assert_allclose(got[way + tail], whitened_scores(X, labels, 5, queries, known, length_one, bool(tail)), atol=1e-5)
        Y = X - X[known].mean(0)
        Y /= np.linalg.norm(Y, axis=1, keepdims=True)
        by_hand = np.stack([[Y[q] @ m / np.linalg.norm(m) for l in range(5) for m in [Y[[j for j in known if labels[j] == l and j != q]].sum(0)]] for q in queries])
        np.testing.assert_allclose(got[study.ALONE], by_hand, atol=1e-5)

    def setUp(self):
        self.labels, self.X = invented([4, 6, 9, 30, 61])

    def test_every_other_text_known_with_near_copies_and_only_some_asked(self):
        K, labels, groups, weights = uneven([4, 6, 9, 30, 41])
        asked, everything = np.arange(len(K) - 1, 0, -3), np.ones(len(K), bool)
        got = study.ways(K, labels, groups, weights, 5, asked, everything)
        for way, first in ((study.OURS, False), (study.FIRST, True)):
            want = one_inversion_for_every_text(K, labels, groups, weights, 5, average_first=first, queries=asked)
            np.testing.assert_allclose(got[way + study.EVEN], want, atol=1e-6)
        np.testing.assert_allclose(public.competitions(K, labels, groups, weights, 5, asked, everything)[1],
                                   one_inversion_for_every_text(K, labels, groups, weights, 5, queries=asked), atol=1e-9)

    def test_every_text_takes_part(self):
        self.check(np.arange(len(self.X)), np.ones(len(self.X), bool))

    def test_texts_to_attribute_stay_outside(self):
        queries = np.asarray([0, 5, 12, 20, 60, 61])
        self.check(queries, ~np.isin(np.arange(len(self.X)), queries))

    def test_no_even_crowd_where_everybody_has_the_same_number(self):
        labels, X = invented([6] * 4)
        got = study.ways(X @ X.T, labels, np.arange(24), np.ones(24), 4, np.arange(24), np.ones(24, bool))
        self.assertEqual(set(got), {study.OURS, study.FIRST, study.LENGTH, study.ALONE})
        self.assertEqual(len(study.pairs_of(got)), 8)
        self.assertEqual(len(study.pairs_of([*got, *(k + study.EVEN for k in got)])), 16)

    def test_nothing_shared_nothing_changed(self):
        rng = np.random.default_rng(0)                                                    # texts without a common part: the average is close to zero
        X = rng.normal(size=(400, 3000)) + 0.8 * rng.normal(size=(20, 3000))[np.arange(400) % 20]
        X /= np.linalg.norm(X, axis=1, keepdims=True)
        labels = np.arange(400) % 20
        got = study.ways(X @ X.T, labels, np.arange(400), np.ones(400), 20, np.arange(400), np.ones(400, bool))
        gap = got[study.FIRST] - got[study.OURS]                                          # every author of a text is moved by about the same amount
        self.assertLess(gap.std(1).max(), 0.005)
        np.testing.assert_array_equal(got[study.FIRST].argmax(1), got[study.OURS].argmax(1))


class ReadingTests(unittest.TestCase):
    def test_side(self):
        for over_texts, over_authors, said in (([0.001, 0.02], [0.002, 0.03], "helps"), ([-0.02, -0.001], [-0.03, -0.002], "hurts"),
                                               ([-0.004, 0.006], [-0.009, 0.001], "changes nothing"), ([-0.004, 0.006], [-0.012, 0.001], "not separated"),
                                               ([0.001, 0.002], [-0.001, 0.001], "changes nothing")):
            self.assertEqual(study.side({"ci95": over_texts, "artist_mean_ci95": over_authors}), said)


class ExperimentTests(unittest.TestCase):
    def setUp(self):
        self.before = [(m, k, getattr(m, k)) for m in (study, fresh) for k in ("collection", "describe", "SIZES")] + [(fresh, "ENOUGH", fresh.ENOUGH)]

    def tearDown(self):
        for m, k, v in self.before:
            setattr(m, k, v)

    def test_catalogues_as_they_are(self):
        labels, X = invented([5, 6, 7, 25, 60])
        d = dict(labels=labels, groups=np.arange(len(X)), weights=np.ones(len(X)), label_count=5, fold=np.arange(len(X)) % 5)
        block = study.catalogues_as_they_are(lambda s: X @ X.T, d, lambda what: None, "ci")["ci"]
        self.assertEqual(block["attributed"], int((np.arange(len(X)) % 5 != 0).sum()))
        self.assertEqual(len(block["systems"]), 4 * 7)
        self.assertEqual(len(block["minus_the_competition"]), 16)
        for r in (study.OURS, study.FIRST, study.LENGTH + study.EVEN):                    # three times the same description joined is that description
            self.assertAlmostEqual(block["systems"][f"joined/{r}"]["mrr"], block["systems"][f"words/{r}"]["mrr"], places=3)
        self.assertEqual(set(block["by_number_of_texts"]), {"5-9", "20-49", "50-99"})

    def test_numbers_set_by_us(self):
        labels, X = invented([20] * 12)
        c = dict(texts=[""] * len(X), labels=labels, groups=np.arange(len(X)), use=np.tile(["asked"] * 5 + ["known"] * 15, 12), label_count=12, about="invented")
        for m in (study, fresh):
            m.collection, m.describe, m.SIZES = lambda root, name: c, lambda root, name, texts: dict.fromkeys(study.SPACES, X), (2, 6, 15)
        fresh.ENOUGH = 6
        block = study.numbers_set_by_us(None, lambda what: None)["members"]
        self.assertEqual((block["attributed"], block["times"], block["authors"]), (48, 3, 12))
        self.assertGreater(block["systems"]["words/competition"]["mrr"], 0.4)
        self.assertEqual(len(block["minus_the_competition"]), 16)
        there = fresh.part_2(None, lambda what: None)[0]["systems"]                       # the other program gives the same figures
        for k in ("words/competition", "joined/competition, even crowd"):
            for figure in ("mrr", "recall_at_1"):
                self.assertAlmostEqual(block["systems"][k][figure], there[k][figure], places=3)


if __name__ == "__main__":
    unittest.main()
