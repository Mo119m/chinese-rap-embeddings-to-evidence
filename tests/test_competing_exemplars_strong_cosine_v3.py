"""The cosine at its best (src/competing_exemplars_strong_cosine_v3.py). Invented texts only."""
import sys
import unittest
from pathlib import Path

import numpy as np
from scipy import sparse

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import competing_exemplars_strong_cosine_v3 as program  # noqa: E402
from competing_exemplars import author_scores, compete, reciprocal_ranks, zscore_rows  # noqa: E402
from competing_exemplars_simple_rules import common_dropped, no_floor  # noqa: E402


def invented(seed=3, texts=90, authors=6, width=60):
    rng = np.random.default_rng(seed)
    labels = np.concatenate([np.arange(authors), rng.integers(0, authors, texts - authors)])
    taste = rng.dirichlet(np.full(width, 0.3), size=authors)
    common = np.r_[np.full(6, 5.0), np.full(width - 6, 0.5)]

    def space(extra):
        rate = (common + extra * taste[labels] * width / 4) * 0.5
        counts = rng.poisson(rate).astype(np.float64)
        counts[:, :3] += 1                                                  # three features stand in every text
        x = np.log1p(counts)
        return sparse.csr_matrix(x / np.linalg.norm(x, axis=1, keepdims=True))
    X = {"words": space(1.0), "characters": space(0.5)}
    dense = rng.normal(size=(texts, 12)) + 0.8 * rng.normal(size=(authors, 12))[labels] + 1.5
    dense /= np.linalg.norm(dense, axis=1, keepdims=True)
    K = {s: np.asarray((x @ x.T).todense()) for s, x in X.items()} | {"meaning": dense @ dense.T}
    return K, X, dense, labels, np.arange(texts), np.ones(texts), authors, np.arange(texts) % 5


class StrongCosineTests(unittest.TestCase):
    def setUp(self):
        self.K, self.X, self.dense, self.labels, self.groups, self.weights, self.L, self.fold = invented()

    def scores(self, K):
        return author_scores(K, self.labels, self.groups, self.weights, self.L)

    def test_ways(self):
        made = program.ways("words", self.K["words"], self.X["words"])
        self.assertEqual(len(made), 8)
        for name, other in ((program.MAIN, self.X["words"]), (program.RARE, no_floor(self.X["words"])), ("common dropped, 0.5", common_dropped(self.X["words"], 0.5))):
            np.testing.assert_allclose(made[name](), np.asarray((other @ other.T).todense()), atol=1e-9)
        centred = self.dense - self.dense.mean(0)
        centred /= np.linalg.norm(centred, axis=1, keepdims=True)
        np.testing.assert_allclose(program.ways("meaning", self.K["meaning"])[program.CENTRED](), centred @ centred.T, atol=1e-9)

    def test_the_best_combination_is_found_on_the_development_songs_only(self):
        rng, truth = np.random.default_rng(0), np.arange(8) % 4
        right = np.eye(4)[truth]
        z = {s: {"a": rng.normal(size=(8, 4)), "b": rng.normal(size=(8, 4))} for s in program.SPACES}
        z["words"]["b"], z["characters"]["a"], z["meaning"]["b"] = 9 * right, 9 * right, 9 * right
        best, tried = program.best_combination(z, truth)
        self.assertEqual(len(tried), 8)
        self.assertEqual(tried[("b", "a", "b")], 1.0)
        self.assertEqual(tried[best], max(tried.values()))
        by_hand = reciprocal_ranks(z["words"]["a"] + z["characters"]["a"] + z["meaning"]["a"], truth).mean()
        self.assertAlmostEqual(tried[("a", "a", "a")], by_hand)

    def test_a_song_with_nothing_left(self):
        got = program.standardised(np.asarray([[1.0, 2.0, 3.0], [0.0, 0.0, 0.0]]))
        np.testing.assert_allclose(got, [[-1.5 ** 0.5, 0, 1.5 ** 0.5], [0, 0, 0]])

    def test_the_whole_study(self):
        got = program.study(self.K, self.X, self.labels, self.groups, self.weights, self.L, self.fold)
        test, develop = self.fold != 0, self.fold == 0
        ours = sum(zscore_rows(self.scores(compete(self.K[s]))) for s in program.SPACES)
        plain = sum(zscore_rows(self.scores(self.K[s])) for s in program.SPACES)
        systems = got["joined"]["systems"]
        self.assertAlmostEqual(systems[program.OURS]["mrr"], reciprocal_ranks(ours, self.labels)[test].mean(), places=4)
        self.assertAlmostEqual(systems[program.COSINE]["mrr"], reciprocal_ranks(plain, self.labels)[test].mean(), places=3)
        self.assertEqual(got["joined"]["combinations_tried"], 128)
        self.assertGreaterEqual(got["joined"]["development_mrr"]["the best"], got["joined"]["development_mrr"][program.MAIN])
        prepared = {s: program.ways(s, self.K[s], self.X.get(s))[got["joined"]["ways"][s]]() for s in program.SPACES}
        same = sum(program.standardised(self.scores(compete(A))) for A in prepared.values())
        self.assertAlmostEqual(systems[program.SAME]["mrr"], reciprocal_ranks(same, self.labels)[test].mean(), places=4)
        for s in program.SPACES:
            seen = got["alone"][s]["development_mrr"]
            self.assertEqual(seen[got["alone"][s]["way"]], max(seen.values()))
            x = program.ways(s, self.K[s], self.X.get(s))[got["alone"][s]["way"]]()
            self.assertAlmostEqual(got["alone"][s]["system"]["mrr"], reciprocal_ranks(self.scores(x), self.labels)[test].mean(), places=4)
            self.assertAlmostEqual(seen[got["alone"][s]["way"]], reciprocal_ranks(self.scores(x), self.labels)[develop].mean(), places=4)
        self.assertEqual({(r["system"], r["minus"]) for r in got["joined"]["differences"]},
                         {(program.OURS, program.BEST), (program.BEST, program.COSINE), (program.SAME, program.BEST), (program.SAME, program.OURS)})


if __name__ == "__main__":
    unittest.main()
