"""Two cures for prolific authors (src/competing_exemplars_two_cures.py). Invented texts only."""
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import competing_exemplars_next_poets as poets  # noqa: E402
import competing_exemplars_two_cures as study  # noqa: E402
import competing_exemplars_within_authors as within  # noqa: E402
from competing_exemplars import reciprocal_ranks  # noqa: E402


def invented(seed=3, width=40):
    """Nine authors with 5 to 120 texts; all texts share something, an author's texts share something more; two pairs of near-copies."""
    rng, sizes = np.random.default_rng(seed), [5, 5, 6, 7, 8, 12, 18, 30, 120]
    labels = np.repeat(np.arange(len(sizes)), sizes)
    X = rng.normal(size=(len(labels), width)) + 0.7 * rng.normal(size=(len(sizes), width))[labels] + 0.8
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    groups = np.arange(len(labels))
    groups[[1, 60]] = [0, 59]                                                              # two texts by one author each
    weights = np.ones(len(labels))
    weights[[0, 1, 59, 60]] = 0.5
    fold = np.concatenate([rng.permutation(n) % 5 for n in sizes])
    fold[[1, 60]] = fold[[0, 59]]
    return X, {"labels": labels, "groups": groups, "weights": weights, "label_count": len(sizes), "fold": fold}


class CureTests(unittest.TestCase):
    def setUp(self):
        self.X, self.d = invented()
        self.K = (self.X @ self.X.T).astype(np.float32)

    def test_ours_are_the_ways_of_the_program_on_the_next_poets(self):
        d, r = self.d, 0.2
        there = poets.four_folds_known(self.K, d["labels"], d["groups"], d["weights"], d["label_count"], d["fold"], r)
        here = study.ours(self.K, d, r)
        self.assertEqual(set(here), {"even, average first", "softer limit", "even", "as it is"})
        for way, x in here.items():
            np.testing.assert_array_equal(x, there[way])
            self.assertTrue((x[d["fold"] == 0] == 0).all() and (x[d["fold"] > 0] != 0).any(1).all())

    def test_the_rival_with_three_settings(self):
        d = self.d
        settings = {"texts": (1.0, "every text", False), "authors": (1.0, "every text", True), "both": (3.0, "every author", True)}
        got = study.the_rival(self.K, d, settings)
        for aim, (lam, count, subtracted) in settings.items():
            for k in study.FOLDS:
                at, known = np.flatnonzero(d["fold"] == k), np.flatnonzero(d["fold"] != k)
                x = within.within_scores(self.K, known, d["labels"], d["groups"], d["weights"], d["label_count"], at, lam, count)[subtracted]
                np.testing.assert_allclose(got[aim][at], x, atol=1e-6)
            self.assertTrue((got[aim][d["fold"] == 0] == 0).all())
        self.assertGreater(np.abs(got["texts"] - got["authors"]).max(), 1e-3)

    def test_the_choice_of_settings(self):
        tried = {"a": {"songs": 0.5, "artists": 0.1}, "b": {"songs": 0.3, "artists": 0.4}, "c": {"songs": 0.42, "artists": 0.35}, "d": {"songs": 0.42, "artists": 0.35}}
        self.assertEqual(study.best_of(tried), {"songs": "a", "artists": "b", "both": "c"})

    def test_the_search_is_that_of_the_earlier_program(self):
        made = {s: invented(width=40 + 5 * i)[0] for i, s in enumerate(study.SPACES)}
        block = within.one_collection(lambda s: made[s] @ made[s].T, self.d, lambda what: None, "ci")["ci"]
        alone, together, notes, about = study.settings_of_the_rival(lambda s: made[s] @ made[s].T, self.d, lambda what: None)
        for s in study.SPACES:
            self.assertEqual(notes[s]["development_mrr"], block["settings"][s]["development_mrr"])
            self.assertEqual((notes[s]["texts"], notes[s]["authors"]), (block["settings"][s]["songs"], block["settings"][s]["artists"]))
        for here, there in study.AIM.items():
            self.assertEqual({s: str(o) for s, o in together[there].items()}, block["settings_chosen_together"][here])
            self.assertEqual(about["development_mrr"][there], block["settings_chosen_together"]["development_mrr"][here])
        again = study.settings_of_the_rival(None, self.d, None, block)                     # read from the published block instead
        self.assertEqual(again[:2], (alone, together))
        self.assertEqual(again[3], about)


class ExperimentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.made = {s: invented(width=40 + 5 * i)[0] for i, s in enumerate(study.SPACES)}       # three descriptions of the same texts
        cls.d = invented()[1]
        cls.d["fold"] = np.concatenate([np.arange(n) % 5 for n in np.bincount(cls.d["labels"])])
        cls.d["groups"], cls.d["weights"] = np.arange(len(cls.d["labels"])), np.ones(len(cls.d["labels"]))
        cls.get = staticmethod(lambda s: cls.made[s] @ cls.made[s].T)
        cls.block = study.study(cls.get, cls.d, lambda what: None, study.NEW)
        cls.earlier = {"ci": within.one_collection(cls.get, cls.d, lambda what: None, "ci")["ci"]}

    def test_a_new_collection(self):
        b, d = self.block, self.d
        self.assertEqual((b["attributed"], b["authors"]), (int((d["fold"] > 0).sum()), 9))
        self.assertEqual(len(b["systems"]), 4 * (4 + 3))
        self.assertEqual(len(b["ours_minus_the_rival"]), 4 * 4 * 3)
        self.assertEqual(sum(x["attributed"] for x in b["by_number_of_texts"].values()), b["attributed"])
        self.assertEqual(set(b["wrong_authors_by_number_of_texts"]), set(b["systems"]))
        # one number done again from the vectors: words, one setting for both means, mean over texts
        K, rr = self.get("words").astype(np.float32), np.zeros(len(d["labels"]))
        lam, count, subtracted = eval(b["settings_of_the_rival"]["words"]["both"])           # a tuple written by study()
        for k in range(1, 5):
            at, known = np.flatnonzero(d["fold"] == k), np.flatnonzero(d["fold"] != k)
            rr[at] = reciprocal_ranks(within.within_scores(K, known, d["labels"], d["groups"], d["weights"], 9, at, lam, count)[subtracted], d["labels"][at])
        self.assertAlmostEqual(b["systems"]["words/" + study.RIVAL["both"]]["mrr"], rr[d["fold"] > 0].mean(), places=4)

    def test_published_settings_and_figures_are_met_again(self):
        again = study.study(self.get, self.d, lambda what: None, "ci", self.earlier["ci"])
        self.assertEqual(again["systems"], self.block["systems"])
        self.assertNotIn("development_mrr", again["settings_of_the_rival"]["words"])
        poems = {"ci": poets.study(self.get, self.d, lambda what: None, "ci")}
        self.assertEqual(study.same_as_elsewhere({"ci": again, study.NEW: self.block}, self.earlier, poems), {"ci": 0.0, study.NEW: None})
        changed = {"ci": again | {"systems": {k: v | {"mrr": v["mrr"] + 0.25} if k == "joined/even" else v for k, v in again["systems"].items()}}}
        self.assertEqual(study.same_as_elsewhere(changed, self.earlier, poems), {"ci": 0.25})
        self.assertEqual(study.same_as_elsewhere(changed, self.earlier, {}), {"ci": 0.0})

    def test_other_settings_than_the_published_ones_stop_the_program(self):
        settings = {s: dict(x) for s, x in self.earlier["ci"]["settings"].items()}
        settings["words"]["songs"] = "(300.0, 'every text', False)"
        with self.assertRaises(SystemExit):
            study.study(self.get, self.d, lambda what: None, "ci", self.earlier["ci"] | {"settings": settings})

    def test_nothing_about_the_lyrics_by_number_of_songs(self):
        b = study.study(self.get, self.d, lambda what: None, "lyrics", self.earlier["ci"])
        self.assertFalse({"by_number_of_texts", "wrong_authors_by_number_of_texts"} & set(b))


class ReadingTests(unittest.TestCase):
    def test_the_rules(self):
        limits = {"texts": ([-0.02, -0.01], [0.5, 0.6]), "authors": ([0.5, 0.6], [-0.005, 0.01]), "both": ([0.001, 0.01], [-0.02, 0.01])}
        rows = [{"system": f"{s}/{w}", "minus": f"{s}/{study.RIVAL[aim]}", "ci95": texts, "artist_mean_ci95": authors}
                for w in study.OURS for s in study.EVERYTHING for aim, (texts, authors) in limits.items()]
        got = study.reading({"ours_minus_the_rival": rows})
        self.assertEqual(set(got), set(study.OURS))
        for x in got.values():
            self.assertEqual(x["H1_a_setting_for_either_mean"]["joined"], {"texts": "worse", "authors": "as good"})
            self.assertEqual(x["H2_one_setting_for_both_means"]["words"], {"texts": "better", "authors": "open"})

    def test_the_published_files_are_read_rightly(self):
        """A run that gave exactly the published figures of whitening within authors would show no difference."""
        there = study.published_blocks("within_authors")
        for n in study.READ_BEFORE:
            settings = there[n]["settings"]
            for s in study.SPACES:
                chosen = study.best_of({study.ast.literal_eval(x): v for x, v in settings[s]["development_mrr"].items()})
                self.assertEqual((str(chosen["songs"]), str(chosen["artists"])), (settings[s]["songs"], settings[s]["artists"]))
            tables = there[n]["same_texts_known"]
            b = {"systems": {f"{s}/{study.RIVAL[aim]}": tables[f"settings chosen for the mean over {aim}"]["systems"][f"{s}/{within.WITHIN}"] for s in study.EVERYTHING for aim in ("texts", "authors")}}
            self.assertEqual(study.same_as_elsewhere({n: b}, there, {}), {n: 0.0})


if __name__ == "__main__":
    unittest.main()
