"""The limit of the even crowd without the text in question, against a fresh inversion for every text. Invented texts only."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import competing_exemplars_strict_limit as study  # noqa: E402
from competing_exemplars import author_scores, compete, even_weights, shortened  # noqa: E402
from competing_exemplars_public import SPACES  # noqa: E402


def invented(sizes, seed=5, width=30):
    """Texts by authors of very different size; some duplicate groups, within one author and between two."""
    rng = np.random.default_rng(seed)
    labels = np.repeat(np.arange(len(sizes)), sizes)
    X = rng.normal(size=(len(labels), width)) + 0.7 * rng.normal(size=(len(sizes), width))[labels] + 0.5
    groups = np.arange(len(labels))
    start = np.cumsum([0, *sizes])
    for a, b in ((start[3], start[3] + 1), (start[3] + 2, start[3] + 3), (start[3] + 3, start[3] + 4), (start[4] + 7, start[3] + 9), (start[0], start[4] + 5), (start[1], start[1] + 1)):
        groups[groups == groups[b]] = groups[a]
        X[b] = X[a] + 0.1 * rng.normal(size=width)
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    groups = np.unique(groups, return_inverse=True)[1]
    pairs = groups * len(sizes) + labels
    weights = 1.0 / np.bincount(pairs)[pairs]
    return X @ X.T, labels, groups, weights


def by_hand(K, labels, groups, weights, L):
    """One inversion for every text: every author's count is the number of texts outside the duplicate group of the text in question."""
    size, out = np.bincount(labels, minlength=L), np.zeros((len(K), L))
    median = np.median(size[size > 0])
    for q in range(len(K)):
        left = size - np.bincount(labels[groups == groups[q]], minlength=L)
        count = np.minimum(1.0, median / np.maximum(left, 1))[labels]
        out[q] = author_scores(compete(shortened(K, count)), labels, groups, weights, L, queries=np.asarray([q]))[0]
    return out


class StrictTests(unittest.TestCase):
    def test_against_a_fresh_inversion_for_every_text(self):
        for sizes in ([4, 6, 9, 30, 41], [3, 5, 12, 13, 14, 60], [1, 2, 8, 15, 16]):
            K, labels, groups, weights = invented(sizes)
            published, strict = study.strict_scores(K, labels, groups, weights, len(sizes))
            np.testing.assert_allclose(published, author_scores(compete(shortened(K, even_weights(labels))), labels, groups, weights, len(sizes)), atol=1e-9)
            np.testing.assert_allclose(strict, by_hand(K, labels, groups, weights, len(sizes)), atol=1e-9)
            above = np.bincount(labels)[labels] > np.median(np.bincount(labels))
            there = np.isfinite(published)                                                  # an author with a single text cannot be found again
            np.testing.assert_array_equal(there, np.isfinite(strict))
            self.assertGreater(np.abs(published[there & above[:, None]] - strict[there & above[:, None]]).max(), 1e-5)   # there is something to repair

    def test_the_published_weights_favour_the_right_author(self):
        K, labels, groups, weights = invented([4, 6, 9, 30, 41])
        published, strict = study.strict_scores(K, labels, np.arange(len(K)), np.ones(len(K)), 5)
        many = np.flatnonzero(labels >= 3)
        self.assertGreater((published[many, labels[many]] > strict[many, labels[many]]).mean(), 0.9)

    def test_nothing_to_repair_at_or_below_the_median(self):
        K, labels, groups, weights = invented([4, 6, 9, 30, 41])
        published, strict = study.strict_scores(K, labels, np.arange(len(K)), np.ones(len(K)), 5)
        np.testing.assert_array_equal(published[labels < 3], strict[labels < 3])


class BlockTests(unittest.TestCase):
    def test_a_collection_and_its_reading(self):
        K, labels, groups, weights = invented([4, 6, 9, 30, 41])
        d = {"labels": labels, "groups": groups, "weights": weights, "label_count": 5, "fold": groups % 5}
        block = study.one_collection(lambda s: K, d, lambda what: None, "x")
        self.assertEqual(len(block["published_minus_strict"]), 4)
        self.assertEqual(set(block["texts_whose_right_author_changes_place"]), {*SPACES, "joined"})
        read = study.reading({"x": block, "y": {"published_minus_strict": [{"system": "words/a", "mrr_difference": 0.0009, "artist_mean_difference": -0.001}]}})
        self.assertEqual(read["y"], {"words": False})


class SameAsElsewhereTests(unittest.TestCase):
    def test_every_description_is_compared_with_its_own_figures(self):
        names = ("mrr", "recall_at_1", "author_mean_mrr")
        mine = {f"{s}/{study.PUBLISHED}": dict.fromkeys(names, 0.1 * i) for i, s in enumerate(study.EVERYTHING)}
        block = {"not_trained": {f"{s}/competition, even crowd": x for s, x in zip(study.EVERYTHING, mine.values())}}
        songs = {f"{s}/even": dict.fromkeys(("songs", "recall_at_1", "artists"), 0.1 * i) for i, s in enumerate(study.EVERYTHING)}
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(study, "OUT", Path(folder) / "x.json"):
            for name, x in (("size", {"even_crowd": {"mrr": songs}}), ("public", {"part_1": {"ci": block}}), ("fresh", {"part_1_song_poems": block})):
                (Path(folder) / f"competing_exemplars_{name}.json").write_text(json.dumps(x), encoding="utf-8")
            got = study.same_as_elsewhere({n: {"systems": mine} for n in ("lyrics", "ci", "songshi")})
        self.assertEqual([x["largest_difference"] for x in got.values()], [0.0] * 3)


if __name__ == "__main__":
    unittest.main()
