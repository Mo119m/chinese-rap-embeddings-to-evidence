"""Which crowd, the level rules, the fair average, what two scores are divided by, the classifier behind an even crowd, the credits without their
scaling, and one classifier for all descriptions. Invented texts only."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from scipy import sparse

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import competing_exemplars_level_field as level  # noqa: E402
import competing_exemplars_public_trained as public_trained  # noqa: E402
import competing_exemplars_trained_together_v3 as together  # noqa: E402
import competing_exemplars_which_crowd as crowd  # noqa: E402
import competing_exemplars_without_scaling_v3 as without  # noqa: E402
import trained_on_a_card  # noqa: E402
from competing_exemplars import author_scores, even_weights, reciprocal_ranks, shortened  # noqa: E402
from competing_exemplars_public import EVEN, SPACES, subtracted  # noqa: E402
from competing_exemplars_trained_v3 import AIMS, by_aim, fit_svm_on_similarities, ridge_classifier  # noqa: E402
from competing_exemplars_v3 import cosines  # noqa: E402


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
        self.assertEqual(peak(0, 0)[0], [0.3, 1, 3, 10])
        self.assertEqual(peak(0, 2)[0], [0.3, 1, 3, 10, 30, 100, 300])
        self.assertEqual(peak(9, 9)[0], [1, 3, 10, 30, 100, 300, 1000])                    # stops at the dearest value
        self.assertEqual(peak(-9, -9)[0], [0.01, 0.03, 0.1, 0.3, 1, 3, 10])
        self.assertEqual(len(peak(0, 2)[1]), len(set(peak(0, 2)[1])))                      # nothing twice

    def test_a_setting_at_the_end_of_its_range_is_named(self):
        tried = {(u, C, kind): 0 for u in (0.3, 1.0, 3.0) for C in (1.0, 10.0, 100.0) for kind in together.KINDS}
        self.assertEqual(together.at_an_end(tried, (1.0, 10.0, "balanced")), [])
        self.assertEqual(together.at_an_end(tried, (0.3, 10.0, "plain")), ["u"])
        self.assertEqual(together.at_an_end(tried, (3.0, 1.0, "plain")), ["u", "C or ridge"])
        alone = {(C, kind): 0 for C in (1.0, 10.0, 100.0) for kind in together.KINDS}
        self.assertEqual(together.at_an_end(alone, (10.0, "plain")), [])
        self.assertEqual(together.at_an_end(alone, (100.0, "plain")), ["C or ridge"])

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

    def test_every_combination_of_settings_is_tried(self):
        rng = np.random.default_rng(4)
        truth = np.repeat(np.arange(6), 4)
        Z = {s: {(C, "plain"): rng.normal(size=(24, 6)) + C * np.eye(6)[truth] for C in (0.1, 0.4, 0.2)[:n]} for s, n in (("words", 3), ("characters", 2), ("meaning", 3))}
        best, count = together.chosen_together(Z, truth, 6)
        found = {(a, b, c): by_aim(reciprocal_ranks(Z["words"][a] + Z["characters"][b] + Z["meaning"][c], truth), truth, 6)
                 for a in Z["words"] for b in Z["characters"] for c in Z["meaning"]}
        self.assertEqual(count, 18)
        for aim in AIMS:
            settings, value = best[aim]
            self.assertEqual(value, max(x[aim] for x in found.values()))
            self.assertEqual(found[settings["words"], settings["characters"], settings["meaning"]][aim], value)


class OnTheDiskTests(unittest.TestCase):
    def test_the_similarities_are_the_same(self):
        X = np.random.default_rng(3).normal(size=(53, 8)).astype(np.float32)
        with tempfile.TemporaryDirectory() as folder:
            for i, x in enumerate((X, sparse.csr_matrix(np.where(X > 0.4, X, 0)))):
                K = public_trained.on_the_disk(x, Path(folder) / f"{i}.npy", rows=20)
                np.testing.assert_allclose(K, cosines(x), rtol=1e-6)
                self.assertEqual((K.dtype, K.shape), (np.float32, (53, 53)))
                K._mmap.close()


class GapsTests(unittest.TestCase):
    """The check figures that compare a program with the published files of earlier ones."""

    def test_public_collections(self):
        ours, even, svm = public_trained.OURS, EVEN, together.SVM
        known = {"same_texts_known": {f"{s}/{r}": {"mrr": 0.5, "author_mean_mrr": 0.4} for s in SPACES for r in (ours, even)},
                 "settings": {f"{s}{task}, trained": {"support vector machine": {"development_mrr": {"(0.1, 'plain')": {"songs": 0.3, "artists": 0.2}}}}
                              for s in ("words", "characters") for task in ("", ", same topic")}}

        def mine():
            return ({s: {"settings chosen for the mean over texts": {"systems": {r: {"mrr": 0.5, "author_mean_mrr": 0.4} for r in (ours, even)}}} for s in SPACES},
                    {svm: {s: {"development_mrr": {together.named(svm, (0.1, "plain")): {"songs": 0.3, "artists": 0.2}}} for s in SPACES}})
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(public_trained, "OUT", Path(folder) / "x.json"):
            (Path(folder) / "competing_exemplars_public.json").write_text(json.dumps({"part_1": {"forum, same topic": known}}), encoding="utf-8")
            (Path(folder) / "competing_exemplars_fresh.json").write_text(json.dumps({"part_1_song_poems": known}), encoding="utf-8")
            for name in ("forum, same topic", "songshi"):
                table, settings = mine()
                self.assertEqual(public_trained.largest_gaps(name, table, settings), {ours: 0.0, svm: 0.0})
                table["meaning"]["settings chosen for the mean over texts"]["systems"][even]["author_mean_mrr"] = 0.37
                settings[svm]["characters"]["development_mrr"][together.named(svm, (0.1, "plain"))]["artists"] = 0.25
                self.assertEqual(public_trained.largest_gaps(name, table, settings), {ours: 0.03, svm: 0.05})

    def test_lyrics(self):
        ours, svm, ridge, every = together.OURS, together.SVM, together.RIDGE, (*SPACES, together.ALL)
        earlier = {"same_information": {s: {"a mean": {"systems": {ours: {"mrr": 0.5}}}} for s in (*SPACES, together.JOINED)},
                   "settings": {f"{s}/{name}": {"development_mrr": {key: {"songs": 0.3, "artists": 0.2}}}
                                for s in SPACES for name, key in ((svm, "0.1"), (f"{svm}, balanced", "0.1"), (ridge, "(0.03, 'none')"))}}
        table = {s: {"a mean": {"systems": {f"{ours}, {together.JOINED}" if s == together.ALL else ours: {"mrr": 0.5}}}} for s in every}
        settings = {system: {s: {"development_mrr": {together.named(system, o): {"songs": 0.3, "artists": 0.2} for o in some}} for s in SPACES}
                    for system, some in ((svm, [(0.1, "plain"), (0.1, "balanced")]), (ridge, [(0.03, "none")]))}
        self.assertEqual(together.largest_gaps(settings, table, earlier), {ours: 0.0, svm: 0.0, ridge: 0.0})
        table[together.ALL]["a mean"]["systems"][f"{ours}, {together.JOINED}"]["mrr"] = 0.51
        settings[svm]["words"]["development_mrr"][together.named(svm, (0.1, "balanced"))]["songs"] = 0.32
        settings[ridge]["meaning"]["development_mrr"][together.named(ridge, (0.03, "none"))]["artists"] = 0.24
        self.assertEqual(together.largest_gaps(settings, table, earlier), {ours: 0.01, svm: 0.02, ridge: 0.04})


class RivalsTests(unittest.TestCase):
    """The whole search on invented texts, against the functions of the earlier program."""

    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(8)
        cls.labels = np.r_[np.repeat(np.arange(6), 5), rng.integers(0, 6, 90)]
        cls.fold = np.r_[np.tile(np.arange(5), 6), rng.integers(0, 5, 90)]
        centre = {s: rng.normal(size=(6, 40)) * strength for s, strength in (("words", 0.5), ("characters", 0.4), ("meaning", 0.3))}
        X = {s: unit(rng.normal(size=(120, 40)) + c[cls.labels] + 0.5) for s, c in centre.items()}
        cls.K, cls.weights = {s: (x @ x.T).astype(np.float32) for s, x in X.items()}, 1.0 / rng.integers(1, 3, 120)
        cls.rounds = [(np.flatnonzero(cls.fold == k), np.flatnonzero(cls.fold != k)) for k in range(5)]

    def setUp(self):
        few = {together.SVM: [(C, kind) for kind in together.KINDS for C in (0.3, 3.0)], together.RIDGE: [(0.3, "none"), (3.0, "none"), (1.0, "against the rest")]}
        for where, name, value in ((trained_on_a_card, "card", lambda: "cpu"), (together, "SETTINGS", few)):       # enough to see that it works
            change = mock.patch.object(where, name, value)
            change.start()
            self.addCleanup(change.stop)

    def rivals(self, folder, rounds=None):
        return together.Rivals(self.K, self.labels, self.weights, 6, np.arange(120), rounds or self.rounds, np.ones(len(self.rounds[0][0]), bool), Path(folder), "x", lambda what: None)

    def test_the_scores_are_those_of_the_earlier_functions(self):
        with tempfile.TemporaryDirectory() as folder:
            r = self.rivals(folder)
            for x in ("words", 3.0):
                K = self.K[x] if isinstance(x, str) else together.side_by_side(self.K, x)
                for k, (q, s) in enumerate(self.rounds[:2]):
                    A, b, _ = fit_svm_on_similarities(K[np.ix_(s, s)], self.labels[s], self.weights[s], 6, 3.0, True)
                    np.testing.assert_allclose(r.scores(together.SVM, x, (3.0, "balanced"), k), K[np.ix_(q, s)] @ A + b, atol=1e-5)
                    a, length = ridge_classifier(K, self.labels, self.weights, 6, s, q, 0.3, "per artist")
                    np.testing.assert_allclose(r.scores(together.RIDGE, x, (0.3, "per artist"), k), a / length, atol=1e-5)

    def test_the_choice_is_made_on_the_first_fold_alone_and_a_run_can_be_broken_off(self):
        first = self.fold == 0
        with tempfile.TemporaryDirectory() as folder, tempfile.TemporaryDirectory() as second:
            for system in (together.SVM, together.RIDGE):
                scores, notes = self.rivals(folder).chosen(system)
                files = {p.name: p.stat().st_mtime_ns for p in Path(folder).iterdir()}
                again, same = self.rivals(folder).chosen(system)                           # everything is there already
                self.assertEqual((notes, files), (same, {p.name: p.stat().st_mtime_ns for p in Path(folder).iterdir()}))
                fresh, same = self.rivals(second, self.rounds[:1]).chosen(system)            # the other folds are not even attributed
                self.assertEqual(notes, same)
                for aim in AIMS:
                    self.assertEqual(set(scores[aim]), {"words", "characters", "meaning", together.TOGETHER, together.JOINED})
                    for x in scores[aim]:
                        np.testing.assert_array_equal(scores[aim][x], again[aim][x])
                        np.testing.assert_allclose(scores[aim][x][first], fresh[aim][x][first], atol=1e-4)
                    on_fold_0 = {x: by_aim(reciprocal_ranks(v[first], self.labels[first]), self.labels[first], 6)[aim] for x, v in scores[aim].items()}
                    self.assertEqual(on_fold_0[together.JOINED], notes[together.JOINED]["development_mrr"][aim])
                    for x in ("words", "characters", "meaning", together.TOGETHER):         # the best of all that were tried
                        self.assertEqual(on_fold_0[x], max(f[aim] for f in notes[x]["development_mrr"].values()))


class LevelFieldTests(unittest.TestCase):
    """In a world made by the account the two level rules look level; the plain crowd puts authors with many texts at a disadvantage."""
    def test_which_wrong_authors_come_first(self):
        rng = np.random.default_rng(3)
        sizes = np.r_[rng.integers(6, 10, 24), rng.integers(110, 140, 4)]
        labels, n = np.repeat(np.arange(28), sizes), int(sizes.sum())
        X = {s: sparse.csr_matrix(unit(rng.normal(size=(n, 60)) + 0.8 * rng.normal(size=(28, 60))[labels] + 0.7)) for s in level.SPACES}
        made = {"texts": None, "labels": labels, "groups": np.arange(n), "weights": np.ones(n), "label_count": 28, "fold": rng.integers(0, 5, n)}
        with mock.patch.object(level, "collection", lambda root, name: made), mock.patch.object(level, "describe", lambda *a: X):
            read = level.reading(level.one_collection(None, "invented", lambda what: None))
        for s, ratio in read["D3_level"].items():
            self.assertLess(ratio["no limit"]["ratio"], 0.25, s)
            for rule in (level.ASIDE, level.WORTH):
                self.assertGreater(ratio[rule]["ratio"], 0.4, (s, rule))
                self.assertLess(ratio[rule]["ratio"], 2.5, (s, rule))


class TwoDivisionsTests(unittest.TestCase):
    """The competition beside the ridge classifier with the same ridge and equal weights: what each of them divides by."""
    def test_fair_share_and_length_of_the_weights(self):
        rng, lam = np.random.default_rng(4), 1.0
        labels = np.repeat(np.arange(7), [3, 4, 6, 9, 12, 20, 30])
        X, new, Y = unit(rng.normal(size=(84, 25)) + 0.5), unit(rng.normal(size=(11, 25)) + 0.5), np.eye(7)[labels]
        K = X @ X.T
        S = np.eye(84) - lam * np.linalg.inv(K + lam * np.eye(84))
        V = np.linalg.solve(X.T @ X + lam * np.eye(25), X.T @ Y)                            # the weights of the classifier
        answers = X @ V                                                                    # its outputs for all known texts
        np.testing.assert_allclose(np.einsum("il,ij,jl->l", Y, S, Y), (answers ** 2).sum(0) + lam * (V ** 2).sum(0), atol=1e-10)
        scores, length = trained_on_a_card.ridge_classifiers(K, labels, np.ones(84), 7, new @ X.T, lam)
        np.testing.assert_allclose(scores, new @ V, atol=1e-8)
        np.testing.assert_allclose(length, np.linalg.norm(V, axis=0), atol=1e-8)


class EvenCrowdClassifierTests(unittest.TestCase):
    """With an even crowd the plain sum of the credits is a ridge classifier in which the squared error of text j counts count[j] times."""
    def test_the_plain_sum_with_an_even_crowd(self):
        rng, lam = np.random.default_rng(8), 1.0
        labels = np.repeat(np.arange(6), [3, 5, 8, 11, 25, 40])
        X, w, n = unit(rng.normal(size=(92, 20)) + 0.5), rng.uniform(0.3, 1.0, 92), 92
        count, targets = even_weights(labels), np.eye(6)[labels] * w[:, None]
        self.assertLess(count.min(), 0.3)
        M = np.linalg.inv(shortened(X @ X.T, count) + lam * np.eye(n))
        S = np.eye(n) - lam * M
        for i in range(0, n, 7):
            rest = np.flatnonzero(np.arange(n) != i)
            A = (X[rest].T * count[rest]) @ X[rest] + lam * np.eye(20)                     # weighted least squares with a ridge, without text i
            output = X[i] @ np.linalg.solve(A, (X[rest].T * count[rest]) @ targets[rest])
            credit = S[i, rest] * np.sqrt(count[rest]) / (lam * M[i, i] * np.sqrt(count[i]))
            np.testing.assert_allclose(credit @ targets[rest], output, atol=1e-10)


class WithoutScalingTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(9)
        self.labels, self.w = np.repeat(np.arange(5), [4, 6, 9, 14, 30]), rng.uniform(0.3, 1.0, 63)
        self.X = {s: unit(rng.normal(size=(63, 15)) + 0.8 * rng.normal(size=(5, 15))[self.labels] + 0.5) for s in without.SPACES}

    def test_the_credits_are_products_of_whitened_vectors(self):
        X, lam = self.X["words"], 1.0
        v, U = np.linalg.eigh(X.T @ X + lam * np.eye(15))
        Z = X @ U / np.sqrt(v)
        got = author_scores(without.credits_as_they_are(X @ X.T), self.labels, np.arange(63), self.w, 5)
        for i in range(0, 63, 5):
            for l in range(5):
                own = [j for j in np.flatnonzero(self.labels == l) if j != i]
                mean = self.w[own] @ Z[own]
                self.assertAlmostEqual(got[i, l], Z[i] @ mean / np.linalg.norm(mean), places=10)

    def test_the_study_and_its_rule(self):
        get = {s: x @ x.T for s, x in self.X.items()}
        out = without.study(get.pop, self.labels, np.arange(63), self.w, 5, np.arange(63) % 5)
        self.assertEqual({r["system"] for r in out["without_minus_with"]}, {f"{s}/{without.WITHOUT}" for s in without.EVERYTHING})
        self.assertEqual(len(out["systems"]), 8)
        self.assertTrue(without.little({"ci95": [-0.004, 0.009], "artist_mean_ci95": [-0.009, 0.0]}))
        self.assertFalse(without.little({"ci95": [-0.004, 0.009], "artist_mean_ci95": [-0.011, 0.0]}))


if __name__ == "__main__":
    unittest.main()
