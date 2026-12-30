"""The public collections: what is taken off a text, what belongs together, and the experiments on them. Invented texts only."""
import io
import json
import sys
import unittest
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import competing_exemplars_public as study  # noqa: E402
import public_corpora as pc  # noqa: E402
from competing_exemplars import author_scores, compete, reciprocal_ranks  # noqa: E402
from leakage_groups_v2 import near_duplicate_pairs  # noqa: E402


class NewsTests(unittest.TestCase):
    def test_closing_words_of_a_newsroom_go(self):
        body = "Shares rose on Friday.\nThe bank said it would wait -- as it had before -- for the report."
        for end in ("\n-- Sampletown newsroom 61-2 9000-0000", " - Sample Cargo Newsroom Tel+44 000 000 0000 Fax+44 000 000 0000", "\n((--202-000-0000))",
                    "\n((jo.doe@sample.com, Sampletown Bureau (416) 000-0000))", "\n--Jo Doe, Sampletown newsroom +225 00 00 00", "\n-- Jo Doe 61-2 0000-0000",
                    "\nReuters Sampletown Newsdesk - 312-000-0000", "\n-- Sampletown Newsroom +44 000 000 0000 ($ = 0.600 British Pounds)"):
            with self.subTest(end):
                self.assertEqual(pc.without_desk(body + end + "\n\n"), body)

    def test_ordinary_endings_stay(self):
        for text in ("One line.\n($1 = 8.3 yuan)", "The hotline is 1-800-000-0000.", "He is bureau chief of a magazine.", "It ran from 1999-2000.",
                     "One said yes -- the other no."):
            self.assertEqual(pc.without_desk(text), text)


class NearCopyTests(unittest.TestCase):
    def test_matrix_and_search_find_the_same_pairs(self):
        rng = np.random.default_rng(3)
        texts = ["".join(rng.choice(list("abcdefgh"), 300)) for _ in range(40)]
        for i in range(0, 20, 2):
            changed = list(texts[i])
            for at in rng.choice(300, (i + 1) * 2, replace=False):
                changed[at] = "z"
            texts[i + 1] = "".join(changed)
        search = sorted(tuple(sorted((int(a), int(b)))) for a, b in near_duplicate_pairs({str(i): t for i, t in enumerate(texts)}))
        self.assertGreater(len(search), 2)
        self.assertLess(len(search), 10)
        self.assertEqual(sorted(pc.near_copies(texts, block=50)), search)


class ForumTests(unittest.TestCase):
    def archive(self, folder, authors):
        path = Path(folder) / "forum.zip"
        with zipfile.ZipFile(path, "w") as z:
            for a, topics in authors.items():
                for site, numbers in topics.items():
                    for n in numbers:
                        z.writestr(f"FICSIT/{a}/{a}_{site}_{n}.txt", f"text {site} {n} https://sample.org/x <br> end")
        return path

    def test_known_and_later_texts_are_apart_and_topics_differ(self):
        with TemporaryDirectory() as folder:
            path = self.archive(folder, {1: {"cooking-stackexchange-com": range(1, 41), "cooking-meta-stackexchange-com": range(1, 20), "math-stackexchange-com": range(1, 12)},
                                         2: {"math-stackexchange-com": range(1, 31), "physics-stackexchange-com": range(1, 9)},
                                         3: {"math-stackexchange-com": range(1, 31), "gaming-stackexchange-com": range(1, 13)}})
            rows, note = pc.forum(path)
        self.assertEqual(note["authors_with_enough_posts_on_two_topics"], 2)            # author 2 has too few posts on a second topic
        self.assertEqual({r[1] for r in rows}, {"1", "3"})
        for a in ("1", "3"):
            mine = [r for r in rows if r[1] == a]
            self.assertEqual([r[3] for r in mine], ["other topic"] * 10 + ["same topic"] * 10 + ["asked"] * 10)
            self.assertEqual(len({r[2] for r in mine}), 30)
            self.assertEqual({r[4] for r in mine if r[3] != "other topic"} & {r[4] for r in mine if r[3] == "other topic"}, set())
        self.assertEqual({r[4] for r in rows if r[1] == "1"}, {"cooking", "math"})        # a meta site is no second topic
        gap = [int(r[2].rsplit("_", 1)[1][:-4]) for r in rows if r[1] == "3" and r[3] != "other topic"]
        self.assertGreaterEqual(min(gap[10:]) - max(gap[:10]), pc.APART)
        self.assertNotIn("sample.org", rows[0][0])
        self.assertNotIn("<br>", rows[0][0])


class CollectionTests(unittest.TestCase):
    def test_an_author_needs_texts_that_do_not_belong_together(self):
        rng, poems = np.random.default_rng(4), []
        signs = [chr(c) for c in range(0x4E00, 0x4E00 + 3000)]
        for author, series in (("\u7532\u7532", 6), ("\u4e59\u4e59", 6), ("\u4e19\u4e19", 1)):          # the third wrote one series of six poems
            for i in range(6):
                poems.append({"author": {"canonical": author}, "poem": ["".join(rng.choice(signs, 30)), "".join(rng.choice(signs, 30))],
                              "uid": f"{author}{i if series == 6 else 0}_{i}"})
        before = pc.FILES["poems"]
        with TemporaryDirectory() as folder:
            (Path(folder) / "p").mkdir()
            with zipfile.ZipFile(Path(folder) / "p" / "poems.zip", "w") as z:
                z.writestr("output/all_poems.json", json.dumps(poems))
            pc.FILES["poems"] = ("p/poems.zip", None)
            try:
                c = pc.collection(Path(folder), "poems")
            finally:
                pc.FILES["poems"] = before
        self.assertEqual((c["label_count"], len(c["texts"]), c["about"]["leakage_groups"]), (2, 12, 12))


class ExperimentTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(5)
        self.L, n = 4, 40
        self.labels, self.groups = np.repeat(np.arange(self.L), n), np.arange(self.L * n)
        self.groups[1] = self.groups[0]
        X = rng.normal(size=(self.L * n, 30)) + 0.6 * rng.normal(size=(self.L, 30))[self.labels] + 1.0
        X /= np.linalg.norm(X, axis=1, keepdims=True)
        self.K = {s: (X[:, :k] / np.linalg.norm(X[:, :k], axis=1, keepdims=True)) for s, k in (("words", 30), ("characters", 20), ("meaning", 25))}
        self.K = {s: x @ x.T for s, x in self.K.items()}

    def test_a_draw_takes_one_text_per_group_and_no_text_twice(self):
        asked, known = study.draw(self.labels, self.groups, np.random.default_rng(1), 15)
        for l in range(self.L):
            both = np.concatenate([asked[l], known[l]])
            self.assertEqual((len(asked[l]), len(known[l])), (study.ASKED, 15))
            self.assertEqual(len(np.unique(self.groups[both])), len(both))
            self.assertTrue((self.labels[both] == l).all())

    def test_texts_that_are_not_known_do_not_exist(self):
        asked, known = study.draw(self.labels, self.groups, np.random.default_rng(1), 15)
        number = np.asarray([2, 5, 9, 15])
        got, truth = study.one_setting(self.K, self.labels, self.groups, self.L, asked, known, number, dict.fromkeys(self.K, 0.5))
        use = np.concatenate([np.concatenate(asked), *[known[l][:number[l]] for l in range(self.L)]])
        q = np.arange(self.L * study.ASKED)
        S = compete(self.K["words"][np.ix_(use, use)])
        lab = self.labels[use]
        by_hand = np.empty((len(q), self.L))
        for l in range(self.L):
            m = np.flatnonzero((np.arange(len(use)) >= len(q)) & (lab == l))
            by_hand[:, l] = S[np.ix_(q, m)].sum(1) / np.sqrt(S[np.ix_(m, m)].sum())
        np.testing.assert_allclose(got["words", "competition"], by_hand, atol=1e-10)
        np.testing.assert_array_equal(truth, lab[q])

    def test_fewer_candidates_are_ranked_among_themselves(self):
        rng = np.random.default_rng(2)
        truth = rng.integers(0, 8, 60)
        scores = {(s, r): rng.normal(size=(60, 8)) for s in study.SPACES for r in ("cosine", "competition")}
        for x in scores.values():
            x[np.arange(60), truth] += 1.0
        before, study.CANDIDATES = study.CANDIDATES, (3,)
        try:
            out = study.part_4(scores, truth, np.ones(60, bool), 8)
        finally:
            study.CANDIDATES = before
        self.assertAlmostEqual(out["8"]["words/cosine"]["mrr"], reciprocal_ranks(scores["words", "cosine"], truth).mean(), places=4)
        self.assertGreater(out["3"]["words/cosine"]["mrr"], out["8"]["words/cosine"]["mrr"])

    def test_untrained_rules_agree_with_the_library(self):
        n = len(self.labels)
        got, note = study.untrained(self.K["words"], self.labels, self.groups, np.ones(n), self.L, np.arange(n), np.ones(n, bool), np.arange(n) < 40)
        np.testing.assert_allclose(got["cosine"], author_scores(self.K["words"], self.labels, self.groups, np.ones(n), self.L))
        self.assertIn(note["taken_off"], study.TAKEN_OFF)
        X = np.random.default_rng(0).normal(size=(12, 5))
        X /= np.linalg.norm(X, axis=1, keepdims=True)
        Z = X - X.mean(0)
        Z /= np.linalg.norm(Z, axis=1, keepdims=True)
        np.testing.assert_allclose(study.subtracted(X @ X.T), Z @ Z.T, atol=1e-10)


if __name__ == "__main__":
    unittest.main()
