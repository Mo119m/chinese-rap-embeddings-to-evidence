"""The index of misattribution. Invented scores only."""
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import competing_exemplars_misattribution as m  # noqa: E402
from competing_exemplars_public import EVEN, UNTRAINED  # noqa: E402


class IndexTests(unittest.TestCase):
    def test_the_right_author_is_taken_out(self):
        scores = np.array([[9.0, 1.0, 2.0, 3.0], [1.0, 9.0, 3.0, 2.0]])
        hit = m.named(scores, np.array([0, 1]), (1, 2))
        np.testing.assert_array_equal(hit[1], [[0, 0, 0, 1], [0, 0, 1, 0]])
        np.testing.assert_array_equal(hit[2], [[0, 0, 1, 1], [0, 0, 1, 1]])

    def test_an_author_without_a_known_text_comes_last(self):
        hit = m.named(np.array([[0.5, -np.inf, 0.1, 0.2]]), np.array([0]), (2,))
        np.testing.assert_array_equal(hit[2], [[0, 0, 1, 1]])

    def test_against_a_calculation_by_hand(self):
        truth, L, k = np.array([0, 0, 1, 2, 3, 3]), 5, 2
        scores = np.random.default_rng(3).normal(size=(6, 5))
        counts, written = np.zeros(L), np.bincount(truth, minlength=L)
        for i, t in enumerate(truth):
            others = sorted((j for j in range(L) if j != t), key=lambda j: -scores[i, j])
            counts[others[:k]] += 1
        beyond = sum(max(0.0, counts[j] - k * (6 - written[j]) / (L - 1)) for j in range(L))
        hit = m.named(scores, truth, (k,))[k].sum(0)
        np.testing.assert_array_equal(hit, counts)
        self.assertAlmostEqual(float(m.index(hit, written, k)), beyond / (k * 6 * (1 - k / (L - 1))), places=12)

    def test_even_and_worst(self):
        L, written = 21, np.r_[np.zeros(1), np.full(20, 5.0)]                              # author 0 is a candidate and wrote none of the texts
        texts = written.sum()
        self.assertAlmostEqual(float(m.index(m.expected(written, texts, 1), written, 1)), 0.0, places=12)
        always_the_same = np.r_[texts, np.zeros(20)]
        self.assertAlmostEqual(float(m.index(always_the_same, written, 1)), 1.0, places=12)

    def test_a_random_order(self):
        rng, written = np.random.default_rng(1), np.array([0, 3, 5, 10, 40, 2, 6, 14])
        truth = np.repeat(np.arange(8), written)
        for k in (1, 3):
            got = [m.index(m.named(rng.random((80, 8)), truth, (k,))[k].sum(0), written, k) for _ in range(3000)]
            self.assertAlmostEqual(m.of_a_random_order(written, k), float(np.mean(got)), delta=4 * np.std(got) / 3000 ** 0.5)


class ReasonTests(unittest.TestCase):
    def test_closeness_to_the_centre(self):
        rng, labels = np.random.default_rng(4), np.repeat(np.arange(5), [2, 3, 4, 5, 6])
        X = rng.normal(size=(20, 7)) + 0.5
        X /= np.linalg.norm(X, axis=1, keepdims=True)
        w, support = rng.random(20) + 0.2, np.arange(20) != 3
        A = np.stack([(X * (w * support)[:, None])[labels == l].sum(0) for l in range(5)])
        A /= np.linalg.norm(A, axis=1, keepdims=True)
        centre = A.mean(0) / np.linalg.norm(A.mean(0))
        np.testing.assert_allclose(m.closeness_to_the_centre(X @ X.T, labels, w, 5, support), A @ centre, atol=1e-12)

    def test_rank_correlation(self):
        x = np.arange(40.0)
        up, none = m.rank_correlation(x, x ** 3), m.rank_correlation(x, np.random.default_rng(0).random(40))
        self.assertEqual((up["rank_correlation"], up["ci95"]), (1.0, [1.0, 1.0]))
        self.assertTrue(none["ci95"][0] < 0 < none["ci95"][1])

    def test_the_turns_of_an_author_stay_together(self):
        rng = np.random.default_rng(5)
        x = rng.random(60)
        y = x + rng.random(60)
        once, thrice = m.rank_correlation(x, y), m.rank_correlation([x] * 3, [y] * 3)
        self.assertAlmostEqual(once["rank_correlation"], thrice["rank_correlation"], places=3)
        np.testing.assert_allclose(once["ci95"], thrice["ci95"], atol=0.002)                # three times the same says no more than once


class CollectionTests(unittest.TestCase):
    def turn(self, seed, hub):
        """Eight authors, 160 texts. Under the cosine author 7 is among the first for every text; the other rules are random."""
        rng, truth = np.random.default_rng(seed), np.tile(np.arange(8), 20)
        scores = {(s, r): rng.random((160, 8)) for s in m.EVERYTHING for r in UNTRAINED}
        for s in m.EVERYTHING:
            scores[s, "cosine"][:, 7] += hub
            scores[s, EVEN] = scores[s, m.PLAIN]
        return {"scores": scores, "known": np.array([5, 5, 5, 5, 5, 5, 5, 100]), "close": {s: np.arange(8.0) for s in m.SPACES}}, truth

    def test_a_rule_that_always_names_the_same_author(self):
        turn, truth = self.turn(2, 5.0)
        b = m.risks([turn, turn], truth, np.arange(160), 8, first=(1, 2), read=2)
        self.assertGreater(b["systems"]["words/cosine"]["index"]["1"], 0.8)
        self.assertLess(b["systems"][f"words/{m.PLAIN}"]["index"]["1"], 0.2)
        rows = {(r["system"], r["minus"]): r for r in b["differences"]}
        self.assertLess(rows[f"joined/{m.PLAIN}", "joined/cosine"]["ci95"][1], 0)
        same = rows[f"joined/{EVEN}", f"joined/{m.PLAIN}"]
        self.assertEqual((same["index_difference"], same["ci95"]), (0.0, [0.0, 0.0]))
        self.assertIn("number of known texts", b["systems"]["joined/cosine"]["risk_goes_with"])
        self.assertNotIn("closeness to the centre", b["systems"]["joined/cosine"]["risk_goes_with"])


if __name__ == "__main__":
    unittest.main()
