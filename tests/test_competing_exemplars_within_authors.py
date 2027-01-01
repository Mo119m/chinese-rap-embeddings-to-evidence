"""Whitening within authors. Invented texts only."""
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import competing_exemplars_within_authors as study  # noqa: E402
from competing_exemplars import reciprocal_ranks, scores_of_the_known  # noqa: E402
from competing_exemplars_trained_v3 import within_artist_whitening  # noqa: E402
from competing_exemplars import author_scores  # noqa: E402


def invented(sizes, seed=3, width=40, own=0.7):
    rng = np.random.default_rng(seed)
    labels = np.repeat(np.arange(len(sizes)), sizes)
    X = rng.normal(size=(len(labels), width)) + own * rng.normal(size=(len(sizes), width))[labels] + 0.8
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    return labels, X


def by_hand(X, known, labels, groups, weights, L, queries, lam, count, subtracted):
    """The same written down with vectors: differences from the author's average, whitening, cosine with the author's sum."""
    average = {l: np.average(X[[i for i in known if labels[i] == l]], axis=0, weights=[weights[i] for i in known if labels[i] == l]) for l in set(labels[known])}
    mass = {l: sum(weights[i] for i in known if labels[i] == l) for l in average}
    total = sum(mass.values())
    v = {i: weights[i] if count == "every text" else weights[i] / mass[labels[i]] * total / len(mass) for i in known}
    C = lam * np.eye(X.shape[1]) + sum(v[i] * np.outer(X[i] - average[labels[i]], X[i] - average[labels[i]]) for i in known)
    mean = sum(v[i] * X[i] for i in known) / sum(v.values()) if subtracted else 0.0
    values, U = np.linalg.eigh(C)
    Z = (X - mean) @ U / np.sqrt(values)
    Z /= np.linalg.norm(Z, axis=1, keepdims=True)
    out = np.full((len(queries), L), -np.inf)
    for r, q in enumerate(queries):
        for l in range(L):
            own = [i for i in known if labels[i] == l and groups[i] != groups[q]]
            if own:
                s = sum(weights[i] * Z[i] for i in own)
                out[r, l] = Z[q] @ s / np.linalg.norm(s)
    return out


class RivalTests(unittest.TestCase):
    def setUp(self):
        self.labels, self.X = invented([4, 6, 9, 15, 31])
        n = len(self.X)
        self.queries = np.asarray([0, 5, 12, 20, 40, 64])
        self.known = np.setdiff1d(np.arange(n), self.queries)
        self.weights = np.random.default_rng(1).choice([0.5, 1.0], n)
        self.groups = np.arange(n)

    def check(self):
        for lam in (0.3, 2.0):
            for count in study.COUNTS:
                got = study.within_scores(self.X @ self.X.T, self.known, self.labels, self.groups, self.weights, 5, self.queries, lam, count)
                self.assertEqual(set(got), {False, True})
                for subtracted, x in got.items():
                    np.testing.assert_allclose(x, by_hand(self.X, self.known, self.labels, self.groups, self.weights, 5, self.queries, lam, count, subtracted), atol=1e-9)

    def test_against_vectors(self):
        self.check()

    def test_a_known_text_of_the_same_leakage_group_does_not_speak(self):
        self.groups[[1, 0]] = 100                                                         # known text 1 belongs to query 0, both by author 0
        self.groups[[30, 41, 40, 64]] = 200                                               # two known texts by two authors, two queries
        self.check()

    def test_an_author_without_a_text(self):
        self.groups[[1, 2, 3, 0]] = 100                                                   # all known texts of author 0 belong to query 0
        self.check()
        x = study.within_scores(self.X @ self.X.T, self.known, self.labels, self.groups, self.weights, 5, self.queries, 1.0, "every text")[True]
        self.assertEqual(x[0, 0], -np.inf)
        self.assertTrue(np.isfinite(x[1:]).all())

    def test_the_earlier_program_had_the_same_rival(self):
        K = self.X @ self.X.T
        support = np.isin(np.arange(len(K)), self.known)
        there = author_scores(within_artist_whitening(K, self.labels, self.weights, self.known, 3.0), self.labels, self.groups, self.weights, 5, self.queries, support)
        here = study.within_scores(K, self.known, self.labels, self.groups, self.weights, 5, self.queries, 3.0, "every text")[False]
        np.testing.assert_allclose(here, there, atol=1e-9)

    def test_equal_numbers_equal_counts(self):
        labels, X = invented([8] * 4)
        known, queries = np.flatnonzero(np.arange(32) % 8 > 1), np.flatnonzero(np.arange(32) % 8 <= 1)
        a, b = (study.within_scores(X @ X.T, known, labels, np.arange(32), np.ones(32), 4, queries, 1.0, count) for count in study.COUNTS)
        for subtracted in a:
            np.testing.assert_allclose(a[subtracted], b[subtracted], atol=1e-10)

    def test_what_it_is_for(self):
        """An author with very many texts: the competition names this author too rarely, whitening within authors does not."""
        sizes = [12] * 30 + [1500]
        labels, X = invented(sizes, seed=8, width=60, own=0.35)
        queries = np.flatnonzero(np.r_[np.arange(360) % 12 < 2, np.arange(1500) < 60])
        known = np.setdiff1d(np.arange(len(X)), queries)
        K, one, groups = X @ X.T, np.ones(len(X)), np.arange(len(X))
        ours = scores_of_the_known(K, known, labels, groups, one, 31, queries)
        within = study.within_scores(K, known, labels, groups, one, 31, queries, 1.0, "every text")[True]
        prolific = labels[queries] == 30
        self.assertGreater(reciprocal_ranks(within, labels[queries])[prolific].mean(), reciprocal_ranks(ours, labels[queries])[prolific].mean() + 0.1)


class ExperimentTests(unittest.TestCase):
    def test_four_folds_known(self):
        labels, X = invented([5, 6, 7, 25, 110])
        fold = np.concatenate([np.arange(n) % 5 for n in (5, 6, 7, 25, 110)])
        d = dict(labels=labels, groups=np.arange(len(X)), weights=np.ones(len(X)), label_count=5, fold=fold)
        block = study.one_collection(lambda s: X @ X.T, d, lambda what: None, "ci")["ci"]
        self.assertEqual(block["attributed"], int((fold != 0).sum()))
        for t in block["same_texts_known"].values():
            self.assertEqual(len(t["systems"]), 4 * 3 + 1)
            self.assertEqual(len(t["competition_minus"]), 8 + 3)
            self.assertEqual(set(t["by_number_of_texts"]), {"5-9", "20-49", "100 or more"})
            for joined, alone in ((study.OURS, study.OURS), (study.EVEN, study.EVEN), (study.ONE_BY_ONE, study.WITHIN)):       # three times the same description joined is that description
                self.assertAlmostEqual(t["systems"][f"joined/{joined}"]["mrr"], t["systems"][f"words/{alone}"]["mrr"], places=3)
        self.assertEqual(set(block["G2"]), {*study.SPACES, "joined"})
        # the chosen setting, done again without the program around it
        setting = block["settings"]["words"]["songs"]
        lam, count, subtracted = eval(setting)                                            # a tuple written by choose()
        rr = np.zeros(len(X))
        for k in range(5):
            q = np.flatnonzero(fold == k)
            rr[q] = reciprocal_ranks(study.within_scores(X @ X.T, np.flatnonzero(fold != k), labels, d["groups"], d["weights"], 5, q, lam, count)[subtracted], labels[q])
        self.assertAlmostEqual(block["same_texts_known"]["settings chosen for the mean over texts"]["systems"]["words/" + study.WITHIN]["mrr"], rr[fold != 0].mean(), places=4)
        self.assertAlmostEqual(block["settings"]["words"]["development_mrr"][setting]["songs"], rr[fold == 0].mean(), places=4)
        tried = {eval(x)[0] for x in block["settings"]["words"]["development_mrr"]}
        self.assertTrue({1.0, 3.0, 10.0} <= tried)

    def test_settings_chosen_together(self):
        """Every combination of the settings tried is scored; the joined scores are those of the best one, found again here without the program."""
        labels = invented([5, 6, 7, 25, 60])[0]
        made = {s: invented([5, 6, 7, 25, 60], seed=i, width=20 + 10 * i, own=0.5)[1] for i, s in enumerate(study.SPACES, 1)}
        fold, one = np.concatenate([np.arange(n) % 5 for n in (5, 6, 7, 25, 60)]), np.ones(len(labels))
        d = dict(labels=labels, groups=np.arange(len(labels)), weights=one, label_count=5, fold=fold)
        block = study.one_collection(lambda s: made[s] @ made[s].T, d, lambda what: None, "news")["news"]
        about, settings = block["settings_chosen_together"], block["settings"]

        def scored(s, setting, k):
            lam, count, subtracted = eval(setting)
            return study.zscore_rows(study.within_scores(made[s] @ made[s].T, np.flatnonzero(fold != k), labels, d["groups"], one, 5, np.flatnonzero(fold == k), lam, count)[subtracted])
        truth = labels[fold == 0]
        names = {s: [str((lam, count, first)) for lam in about["ridges_tried"][s] for count in study.COUNTS for first in (False, True)] for s in study.SPACES}
        for s in study.SPACES:
            self.assertLessEqual(set(settings[s]["development_mrr"]), set(names[s]))
        Z = {s: {o: scored(s, o, 0) for o in names[s]} for s in study.SPACES}
        every = {(a, b, c): study.by_aim(reciprocal_ranks(x + y + z, truth), truth, 5) for a, x in Z["words"].items() for b, y in Z["characters"].items() for c, z in Z["meaning"].items()}
        self.assertEqual(about["combinations_tried"], len(every))
        for aim, worth in (("songs", lambda v: v["songs"]), ("artists", lambda v: v["artists"]), (study.BOTH, lambda v: v["songs"] + v["artists"])):
            here = every[tuple(about[aim][s] for s in study.SPACES)]
            self.assertEqual(here, about["development_mrr"][aim])
            self.assertAlmostEqual(worth(here), max(map(worth, every.values())), places=9)
        for aim, over in study.MEAN_OVER.items():
            self.assertGreaterEqual(about["development_mrr"][aim][aim], every[tuple(settings[s][aim] for s in study.SPACES)][aim])
            for system, chosen in ((study.WITHIN, about[aim]), (study.ONE_BY_ONE, {s: settings[s][aim] for s in study.SPACES})):
                rr = np.concatenate([reciprocal_ranks(sum(scored(s, chosen[s], k) for s in study.SPACES), labels[fold == k]) for k in range(1, 5)])
                table = block["same_texts_known"][f"settings chosen for the mean over {over}"]
                self.assertAlmostEqual(table["systems"][f"joined/{system}"]["mrr"], rr.mean(), places=4)
            rows = {(r["system"], r["minus"]): r for r in table["competition_minus"]}
            for ours in (study.OURS, study.EVEN):                                         # the verdict reads the row against the settings chosen together
                self.assertEqual(block["G1"][f"{ours}, mean over {over}"], study.reading(rows[f"joined/{ours}", f"joined/{study.WITHIN}"], study.LOW[aim]))

    def test_the_search_together_goes_on(self):
        """A combination may want a ridge that no description had tried alone."""
        labels, truth = np.repeat(np.arange(4), 6), np.repeat(np.arange(4), 6)
        d, asked = dict(labels=labels, groups=np.arange(24), weights=np.ones(24), label_count=4), []

        class Invented(study.Search):
            def with_ridge(self, K, s, lam):
                asked.append((s, lam))
                good = lam if s == "words" else 1.0 / (1.0 + abs(np.log10(lam)))           # words: the larger the ridge the better, but only together
                x = np.random.default_rng(1).normal(size=(24, 4)).astype(np.float32)
                x[np.arange(24), truth] += 0.5 * np.log10(1 + good)
                found = {}
                for o in [(lam, count, first) for count in study.COUNTS for first in (False, True)]:
                    self.scores.setdefault(s, {})[o] = x
                    found[o] = {"songs": 1.0 / (1.0 + abs(np.log10(lam / 3.0))), "artists": 1.0 / (1.0 + abs(np.log10(lam / 3.0)))}       # alone: 3 is the best
                return found
        search = Invented(d, np.arange(24), np.arange(24), np.arange(24), np.ones(24, bool))
        for s in study.SPACES:
            self.assertEqual({o[0] for o in search.alone(None, s)}, {1.0, 3.0, 10.0})
        best = search.together(lambda s: None)
        tried = {s: sorted({lam for x, lam in asked if x == s}) for s in study.SPACES}
        self.assertGreater(max(tried["words"]), 10.0)
        for aim, x in best.items():                                                       # it ends only where the best does not lie at an end, or the ladder does
            for s, o in x.items():
                self.assertTrue(tried[s][0] < o[0] < tried[s][-1] or o[0] in (study.LADDER[0], study.LADDER[-1]))
        self.assertEqual(len(asked), len(set(asked)))                                      # nothing is calculated twice
        self.assertEqual(search.notes(best)["ridges_tried"], tried)

    def test_two_tasks_with_ten_known_posts(self):
        labels, X = invented([30] * 6, own=1.0)
        use = np.tile(np.repeat(["asked", "same topic", "other topic"], 10), 6)
        d = dict(labels=labels, groups=np.arange(len(X)), weights=np.ones(len(X)), label_count=6, use=use)
        blocks = study.one_collection(lambda s: X @ X.T, d, lambda what: None, "forum")
        self.assertEqual(set(blocks), {"forum, same topic", "forum, other topic"})
        for b in blocks.values():
            self.assertEqual(b["attributed"], 48)
            self.assertNotIn("G2", b)
            for t in b["same_texts_known"].values():
                self.assertEqual(t["systems"]["words/competition"], t["systems"]["words/" + study.EVEN])
                self.assertGreater(t["systems"]["words/" + study.WITHIN]["mrr"], 0.5)


class ReadingTests(unittest.TestCase):
    def test_reading(self):
        for interval, said in (([0.001, 0.02], "better"), ([-0.009, 0.02], "as good"), ([-0.009, -0.001], "as good"), ([-0.03, -0.011], "worse"), ([-0.02, 0.01], "open")):
            self.assertEqual(study.reading({"ci95": interval}, "ci95"), said)

    def test_same_as_elsewhere(self):
        three = {"mrr": 0.5, "recall_at_1": 0.4, "author_mean_mrr": 0.3}
        block = {"same_texts_known": {"settings chosen for the mean over texts": {"systems": {f"{s}/{r}": three for s in (*study.SPACES, "joined") for r in (study.OURS, study.EVEN)}}},
                 "settings": {s: {"development_mrr": {str((1.0, "every text", False)): {"songs": 0.2, "artists": 0.1}}} for s in study.SPACES}}
        lyrics = {"mrr": 0.5, "recall_at_1": 0.4, "artist_mean_mrr": 0.3}
        trained = {"same_information": {s: {"settings chosen for the mean over songs": {"systems": {study.OURS: lyrics}}} for s in (*study.SPACES, "joined")},
                   "settings": {f"{s}/within-artist whitening": {"development_mrr": {"0.3": {"songs": 9, "artists": 9}, "1.0": {"songs": 0.2, "artists": 0.1}}} for s in study.SPACES}}
        public = {"part_1": {"poems": {"same_texts_known": {f"{s}/{r}": three | {"mrr": 0.502} for s in study.SPACES for r in (study.OURS, study.EVEN)}}}}
        got = study.same_as_elsewhere({"lyrics": block, "poems": block}, (trained, public, None))
        self.assertEqual(got, {"lyrics": {"figures_compared": 18, "largest_difference": 0.0}, "poems": {"figures_compared": 18, "largest_difference": 0.002}})

    def test_the_published_files_are_read_rightly(self):
        """A run that gave exactly the published figures would show no difference, for any collection."""
        trained, public, fresh = earlier = study.earlier_results()
        for name in (*public["part_1"], "songshi"):
            there = (fresh["part_1_song_poems"] if name == "songshi" else public["part_1"][name])["same_texts_known"]
            got = study.same_as_elsewhere({name: {"same_texts_known": {"settings chosen for the mean over texts": {"systems": there}}}}, earlier)
            self.assertEqual(got, {name: {"figures_compared": 18, "largest_difference": 0.0}})
        systems = {f"{s}/{study.OURS}": x | {"author_mean_mrr": x["artist_mean_mrr"]} for s in (*study.SPACES, "joined")
                   for x in [trained["same_information"][s]["settings chosen for the mean over songs"]["systems"][study.OURS]]}
        settings = {s: {"development_mrr": {str((float(lam), "every text", False)): x for lam, x in trained["settings"][f"{s}/within-artist whitening"]["development_mrr"].items()}} for s in study.SPACES}
        block = {"same_texts_known": {"settings chosen for the mean over texts": {"systems": systems}}, "settings": settings}
        self.assertEqual(study.same_as_elsewhere({"lyrics": block}, earlier), {"lyrics": {"figures_compared": 12 + 3 * 7 * 2, "largest_difference": 0.0}})


if __name__ == "__main__":
    unittest.main()
