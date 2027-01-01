"""The language model trained to name the artist. A tiny model and invented texts only."""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from transformers import BertConfig, BertModel

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import competing_exemplars_language_model_v3 as study  # noqa: E402

CONFIG = BertConfig(vocab_size=60, hidden_size=32, num_hidden_layers=1, num_attention_heads=2, intermediate_size=64, max_position_embeddings=32)


def body():
    torch.manual_seed(5)
    return BertModel(CONFIG)


def invented(seed=0, artists=6, songs=14):
    """Every artist prefers a few of the 50 words."""
    rng = np.random.default_rng(seed)
    labels = np.repeat(np.arange(artists), songs)
    taste = rng.dirichlet(np.full(50, 0.15), size=artists)
    tokens = [(5 + rng.choice(50, size=rng.integers(8, 60), p=0.75 * taste[l] + 0.25 / 50)).tolist() for l in labels]
    return labels, tokens


class TextTests(unittest.TestCase):
    def test_pauses(self):
        """Invented signs, no lyrics: only a space between two Chinese characters marks the end of a line for certain."""
        self.assertEqual(study.with_pauses("甲乙 丙丁 ab cd 戊 己 庚"), "甲乙，丙丁 ab cd 戊，己，庚")
        self.assertEqual(study.with_pauses("ab cd"), "ab cd")

    def test_pieces(self):
        self.assertEqual([len(p) for p in study.cut(range(1021), 510)], [341, 340, 340])
        self.assertEqual([len(p) for p in study.cut(range(510), 510)], [510])
        self.assertEqual(np.concatenate(study.cut(range(77), 20)).tolist(), list(range(77)))
        t = study.Texts([[7, 8, 9], list(range(5, 30))], 1, 2, 0, room=10)
        self.assertEqual((t.owner.tolist(), t.number.tolist(), t.lengths.tolist()), ([0, 1, 1, 1], [1, 3], [5, 11, 10, 10]))
        ids, mask = t.batch(np.asarray([0, 1]), "cpu")
        self.assertEqual((ids[0].tolist(), mask[0].tolist()), ([1, 7, 8, 9, 2] + [0] * 6, [1] * 5 + [0] * 6))

    def test_every_piece_once(self):
        lengths = np.random.default_rng(0).integers(5, 100, 333)
        for rng in (None, np.random.default_rng(1)):
            self.assertEqual(sorted(np.concatenate(study.batches(lengths, 16, rng)).tolist()), list(range(333)))

    def test_what_a_piece_counts(self):
        t = study.Texts([[7] * 8, [7] * 25, [7] * 9, [7] * 9], 1, 2, 0, room=10)                      # one, three, one and one piece
        labels, weights = np.asarray([0, 0, 1, 1]), np.asarray([1.0, 1.0, 0.5, 0.5])
        w = study.weights_of_pieces(t, labels, weights, 2, np.asarray([0, 1, 2]), False)
        np.testing.assert_allclose(w, np.asarray([1, 1 / 3, 1 / 3, 1 / 3, 0.5, 0]) / 0.5)              # the last song is not known
        w = study.weights_of_pieces(t, labels, weights, 2, np.arange(4), True)
        np.testing.assert_allclose([w[:4].sum(), w[4:].sum()], [3.0, 3.0])                               # both artists the same


class TrainingTests(unittest.TestCase):
    def setUp(self):
        self.labels, tokens = invented()
        self.texts = study.Texts(tokens, 1, 2, 0, room=20)
        self.asked = np.flatnonzero(np.arange(len(tokens)) % 7 == 0)
        self.known = np.setdiff1d(np.arange(len(tokens)), self.asked)
        self.folder = tempfile.TemporaryDirectory()
        self.at = Path(self.folder.name)

    def tearDown(self):
        self.folder.cleanup()

    def run_fit(self, name, **more):
        more = {"rate": 3e-3, "balanced": False, "passes": 6} | more
        return study.fit(body, self.texts, self.labels, np.ones(len(self.labels)), 6, self.known, self.asked, file=self.at / name, device="cpu", **more)[0]

    def test_it_learns(self):
        x = self.run_fit("a", passes=20)
        self.assertEqual(x.shape, (20, 2, len(self.asked), 6))
        by_chance = np.mean([1 / r for r in range(1, 7)])                                                # 0.41
        for way in (0, 1):
            self.assertGreater(study.reciprocal_ranks(x[-1, way], self.labels[self.asked]).mean(), by_chance + 0.2)
        self.assertEqual([f.name for f in self.at.iterdir()], ["a.npz"])
        np.testing.assert_array_equal(x, self.run_fit("a", passes=20))                                   # read again, not trained again
        with np.load(self.at / "a.npz") as kept:
            self.assertEqual(len(kept["loss"]), 20)
            self.assertLess(kept["loss"][-1], kept["loss"][0])

    def test_a_point_in_the_name(self):
        """Settings are kept under names like 0.0001_alike: what comes after the point must count."""
        a, b = self.run_fit("fold0_0.0001_alike", passes=2), self.run_fit("fold0_0.0002_alike", passes=2, rate=1e-2)
        self.assertGreater(np.abs(a - b).max(), 1e-3)
        self.assertEqual(sorted(f.name for f in self.at.iterdir()), ["fold0_0.0001_alike.npz", "fold0_0.0002_alike.npz"])

    def test_a_file_of_another_setting_is_refused(self):
        self.run_fit("a", passes=2)
        (self.at / "a.npz").rename(self.at / "b.npz")
        with self.assertRaises(SystemExit):
            self.run_fit("b", passes=2)
        self.run_fit("c", until=2)
        (self.at / "c.npz").unlink()
        (self.at / "c.state").rename(self.at / "d.state")
        with self.assertRaises(SystemExit):
            self.run_fit("d")

    def test_a_training_that_diverges(self):
        says, calls = study.says, []

        def breaks(*a):
            calls.append(1)
            x = says(*a)
            return x * np.nan if len(calls) == 3 else x
        study.says = breaks
        try:
            with self.assertRaises(study.Diverged):
                self.run_fit("stops")
            calls.clear()
            x = self.run_fit("goes_on", go_on=True)
        finally:
            study.says = says
        self.assertEqual(x.shape, (6, 2, len(self.asked), 6))
        self.assertTrue(np.abs(x[1]).max() > 0 and (x[2:] == 0).all())                                   # equal scores for all: as bad as chance
        rr = study.reciprocal_ranks(x[2, 0], self.labels[self.asked])
        np.testing.assert_allclose(rr, 1 / 3.5)
        np.testing.assert_array_equal(x, self.run_fit("goes_on", go_on=True))

    def test_scores_are_means_over_pieces(self):
        torch.manual_seed(1)
        model = study.Namer(body(), 6).eval()
        got = study.says(model, self.texts, self.asked, "cpu")
        for r, song in enumerate(self.asked):
            each = []
            for p in np.flatnonzero(self.texts.owner == song):
                with torch.no_grad():
                    h = model.summary(*self.texts.batch(np.asarray([p]), "cpu"))
                    each.append(np.stack([torch.log_softmax(model.head(h), 1)[0].numpy(), ((h @ model.head.weight.T) / model.head.weight.norm(dim=1))[0].numpy()]))
            np.testing.assert_allclose(got[:, r], np.mean(each, 0), atol=1e-5)

    def test_a_run_that_was_broken_off(self):
        whole, says = self.run_fit("whole", balanced=True), study.says
        calls = []

        def breaks(*a):
            calls.append(1)
            if len(calls) == 4:
                raise KeyboardInterrupt
            return says(*a)
        study.says = breaks
        try:
            with self.assertRaises(KeyboardInterrupt):
                self.run_fit("broken", balanced=True)
        finally:
            study.says = says
        self.assertTrue((self.at / "broken.state").exists())
        np.testing.assert_allclose(self.run_fit("broken", balanced=True), whole, atol=1e-6)

    def test_fewer_passes_are_the_first_ones(self):
        np.testing.assert_allclose(self.run_fit("short", until=3), self.run_fit("long")[:3], atol=1e-6)
        np.testing.assert_allclose(self.run_fit("short"), self.run_fit("long"), atol=1e-6)               # and it can be taken up again


class SettingTests(unittest.TestCase):
    def ask(self, good_at):
        """A search over invented scores. good_at(rate, balanced, pauses, passes) -> {(pass, way of scoring): how many of the four songs are right}."""
        truth, L, asked = np.arange(4), 4, []

        def run(*recipe):
            asked.append(recipe)
            x = np.stack([np.stack([-np.eye(4), -np.eye(4)])] * recipe[3])
            for (turn, way), right in good_at(*recipe).items():
                x[turn - 1, way, :right] = np.eye(4)[:right]
            return x
        tried = study.searched(run, truth, L, ladder=(1, 2, 3, 4, 5), first=(2, 3), passes=6, more=12)
        self.assertEqual(len(asked), len(set(asked)))
        return max(tried, key=lambda s: tried[s]["songs"]), asked

    def test_it_goes_on_at_an_end(self):
        best, asked = self.ask(lambda rate, balanced, pauses, passes: {(2, 1): {3: 2, 4: 4}.get(rate, 0)} if not (balanced or pauses) else {})
        self.assertEqual(best, (4, False, False, 6, 2, "over its length"))
        self.assertEqual([r[0] for r in asked if r[1:] == (False, False, 6)], [2, 3, 4, 5])
        self.assertIn((4, True, False, 6), asked)                                                        # every artist alike, from the best rate on
        self.assertNotIn((2, True, False, 6), asked)
        self.assertIn((4, False, True, 6), asked)                                                        # pauses with the best settings only
        self.assertEqual([r for r in asked if r[3] == 12], [(4, False, False, 12)])                       # the longer training always, with the best settings only

    def test_neighbours_when_every_artist_counts_the_same(self):
        best, asked = self.ask(lambda rate, balanced, pauses, passes: {(1, 0): {(3, False): 1, (3, True): 2, (4, True): 3}.get((rate, balanced), 0)})
        self.assertEqual(best[:2], (4, True))
        self.assertIn((5, True, False, 6), asked)

    def test_a_longer_training(self):
        def good(rate, balanced, pauses, passes):
            if rate != 3 or balanced:
                return {}
            return {(11, 1): 4} if passes == 12 else {(5, 1): 3 if pauses else 2}
        best, asked = self.ask(good)
        self.assertEqual(best, (3, False, True, 12, 11, "over its length"))
        self.assertEqual([r for r in asked if r[3] == 12], [(3, False, True, 12)])


    def test_narrow(self):
        self.assertTrue(study.narrow([-0.0120], (-0.01, 0)))
        self.assertTrue(study.narrow([0.0030], (-0.01, 0)))
        self.assertFalse(study.narrow([-0.0160], (-0.01, 0)))
        self.assertFalse(study.narrow([0.0060], (-0.01, 0)))
        self.assertTrue(study.narrow([-0.0300, -0.0040], (0,)))
        self.assertFalse(study.narrow([-0.0300, 0.0100], (0,)))


class JoinedTests(unittest.TestCase):
    def test_with_trained_classifiers(self):
        """The settings and the kind are those that are best on the development songs together with the language model."""
        rng = np.random.default_rng(3)
        labels, L = rng.integers(0, 5, 60), 5
        fold = np.arange(60) % 3
        rounds = [(np.flatnonzero(fold == k), np.flatnonzero(fold != k)) for k in range(3)]
        noise = {key: rng.normal(size=(60, L)) for key in [(system, s, o) for system in (study.SVM, study.RIDGE) for s in ("words", "characters") for o in ((1.0, "a"), (2.0, "a"))]}
        right = np.eye(L)[labels]

        class Kept:
            K = {"words": None, "characters": None}
            settings = {study.SVM: [(1.0, "a"), (2.0, "a")], study.RIDGE: [(1.0, "a"), (2.0, "a")]}

            def __init__(self):
                self.rounds = rounds

            def everywhere(self, system, s, o):
                good = {(study.RIDGE, "words", (2.0, "a")): 3.0, (study.RIDGE, "characters", (1.0, "a")): 3.0}.get((system, s, o), 0.3)
                return noise[system, s, o] + good * right

            def scores(self, system, s, o, r):
                return self.everywhere(system, s, o)[rounds[r][0]]
        kept = Kept()
        model = {aim: rng.normal(size=(60, L)) + right for aim in study.AIMS}
        out, notes = study.with_trained_classifiers(kept, model, labels, L)
        for aim in study.AIMS:
            self.assertEqual(notes[aim]["kind"], study.RIDGE)
            self.assertEqual((notes[aim]["words"][:7], notes[aim]["characters"][:7]), ("ridge 2", "ridge 1"))
            np.testing.assert_allclose(out[aim], study.zscore_rows(kept.everywhere(study.RIDGE, "words", (2.0, "a")))
                                       + study.zscore_rows(kept.everywhere(study.RIDGE, "characters", (1.0, "a"))) + study.zscore_rows(model[aim]))


if __name__ == "__main__":
    unittest.main()
