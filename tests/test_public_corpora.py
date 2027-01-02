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

import competing_exemplars_fresh as fresh  # noqa: E402
import competing_exemplars_public as study  # noqa: E402
import public_corpora as pc  # noqa: E402
from competing_exemplars import author_scores, compete, compete_with_crowd, even_weights, reciprocal_ranks, shortened  # noqa: E402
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


class MemberTests(unittest.TestCase):
    def test_members_were_not_seen_before_and_their_known_posts_come_from_everywhere(self):
        many = {"cooking-stackexchange-com": range(1, 41), "math-stackexchange-com": range(1, 31), "gaming-stackexchange-com": range(1, 21)}
        with TemporaryDirectory() as folder:
            path = ForumTests.archive(self, folder, {a: many for a in range(1, 13)} | {13: {"math-stackexchange-com": range(1, 31)}})
            seen = {r[1] for r in pc.forum(path, authors=5)[0]}
            rows, note = pc.members(path, authors=6, known=40, used=5)
            self.assertEqual(rows, pc.members(path, authors=6, known=40, used=5)[0])
        self.assertEqual(note, {"members_with_enough_posts_not_seen_before": 7})             # member 13 has too few posts
        self.assertEqual(len({r[1] for r in rows}), 6)
        self.assertEqual({r[1] for r in rows} & (seen | {"13"}), set())
        for a in {r[1] for r in rows}:
            mine = [r for r in rows if r[1] == a]
            self.assertEqual([r[3] for r in mine], ["asked"] * 10 + ["known"] * 40)
            self.assertEqual(len({r[2] for r in mine}), 50)
            number = {use: [int(r[2].rsplit("_", 1)[1][:-4]) for r in mine if r[3] == use and "cooking" in r[4]] for use in ("asked", "known")}
            self.assertEqual(number["asked"], list(range(31, 41)))                          # the last ten on the main topic
            self.assertGreater(min(number["asked"]) - max(number["known"]), pc.APART)
            self.assertEqual(len({r[4] for r in mine if r[3] == "known"}), 3)
            self.assertNotEqual([r[2] for r in mine[10:]], sorted(r[2] for r in mine[10:]))


class CollectionTests(unittest.TestCase):
    def test_song_poets_are_drawn_and_a_series_belongs_together(self):
        rng, first, second = np.random.default_rng(4), [], []
        signs = [chr(c) for c in range(0x4E00, 0x4E00 + 3000)]

        def poem(author, title, length=60):
            return {"author": author, "title": title, "id": "x", "paragraphs": ["".join(rng.choice(signs, length // 2)) + "\u3002" for _ in range(2)]}
        for author in ("\u7532\u7532", "\u4e59\u4e59", "\u4e01\u4e01"):                                  # three with a series of two and five more titles
            first += [poem(author, "\u6625  \u5176\u4e00"), poem(author, "\u6625  \u5176\u4e8c")]
            second += [poem(author, chr(0x5B00 + i)) for i in range(5)] + [poem(author, "\u53e5", 20)]
        first += [poem("\u4e19\u4e19", "\u79cb  \u5176" + n) for n in "\u4e00\u4e8c\u4e09\u56db\u4e94\u516d"]          # one series of six poems
        first += [poem("\u7121\u540d\u6c0f", chr(0x5B00 + i)) for i in range(9)]                       # nobody
        second[0]["paragraphs"].insert(1, "\u3014\u6ce8\u6ce8\u3015{\u6ce8\u6ce8}\uff08\u6ce8\uff09")
        before = pc.FILES["songshi"]
        with TemporaryDirectory() as folder:
            (Path(folder) / "s").mkdir()
            for number, poems in ((0, first), (1000, second), (11000, []), (2000, [])):
                (Path(folder) / "s" / f"poet.song.{number}.json").write_text(json.dumps(poems), encoding="utf-8")
            self.assertEqual([f.name.split(".")[2] for f in pc.numbered(Path(folder) / "s")], ["0", "1000", "2000", "11000"])
            pc.FILES["songshi"] = ("s", None)
            try:
                c = pc.collection(Path(folder), "songshi")
                two, note = pc.songshi(Path(folder) / "s", authors=2)
                rest, _ = pc.songshi(Path(folder) / "s", authors=2, first=2)
            finally:
                pc.FILES["songshi"] = before
        self.assertEqual((c["label_count"], len(c["texts"]), c["about"]["leakage_groups"]), (3, 21, 18))       # the short poems are left out
        self.assertEqual((c["about"]["texts_read"], c["about"]["of_these_with_at_least_50_letters"]), (24, 21))  # and counted: one of each poet
        self.assertEqual((len({r[1] for r in two}), note), (2, {"poets_with_enough_poems": 3}))
        self.assertEqual((len({r[1] for r in rest}), {r[1] for r in rest} & {r[1] for r in two}), (1, set()))  # the next ones are other poets
        self.assertTrue(all("\u6ce8\u6ce8" not in t.replace(" ", "") for t in c["texts"]))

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
        k = np.concatenate([known[l][:number[l]] for l in range(self.L)])
        use, q, lab = np.concatenate([np.concatenate(asked), k]), np.arange(self.L * study.ASKED), self.labels[k]
        part, crowd = self.K["words"][np.ix_(use, use)], np.arange(len(q), len(use))
        np.testing.assert_allclose(even_weights(lab), np.minimum(1.0, 7.0 / number)[lab])                    # the median of 2, 5, 9 and 15 is 7
        v = np.concatenate([np.ones(len(q)), even_weights(lab)])
        for rule, S in (("competition", compete_with_crowd(part, crowd)), (study.EVEN, compete_with_crowd(shortened(part, v), crowd))):
            by_hand = np.empty((len(q), self.L))
            for l in range(self.L):
                m = crowd[lab == l]
                by_hand[:, l] = S[np.ix_(q, m)].sum(1) / np.sqrt(S[np.ix_(m, m)].sum())
            np.testing.assert_allclose(got["words", rule], by_hand, atol=1e-10)
        alike = np.mean([np.mean([part[i, j] for i in crowd[lab == l] for j in crowd[lab == l] if i != j]) for l in range(self.L)])
        for l in range(self.L):
            m = crowd[lab == l]
            length2 = part[np.ix_(m, m)].sum()
            by_hand = part[np.ix_(q, m)].sum(1) / np.sqrt(max(length2 - (1.0 - alike) * len(m), 0.5 * length2))
            np.testing.assert_allclose(got["words", "noise-corrected average"][:, l], by_hand, atol=1e-10)
        np.testing.assert_array_equal(truth, self.labels[use[q]])

    def test_the_share_of_part_2_is_chosen_with_texts_of_the_first_fold(self):
        first = np.zeros(len(self.labels), bool)
        for l in range(self.L):
            first[np.flatnonzero(self.labels == l)[:6]] = True
        first = np.isin(self.groups, self.groups[first])                   # whole leakage groups
        got = study.share_in_this_design(self.K, self.labels, self.groups, self.L, first, np.random.default_rng(3))
        for s, (share, tried) in got.items():
            self.assertEqual(list(tried), [str(t) for t in study.TAKEN_OFF])
            self.assertEqual(tried[str(share)], max(tried.values()))
        x = next(iter(self.K))
        use, queries, support = study.at_hand([np.array([0]), np.array([9])], [np.array([1, 2, 3]), np.array([10, 11, 12])], np.array([1, 2]))
        self.assertEqual((use.tolist(), queries.tolist(), support.tolist()), ([0, 9, 1, 10, 11], [0, 1], [False, False, True, True, True]))
        self.assertIn(x, got)

    def test_the_noise_correction_has_a_share_for_the_mean_over_authors(self):
        n, mine = len(self.labels), {s: [] for s in study.SPACES}
        develop, rr, scores = np.arange(n) % 5 == 0, {}, []
        for s in study.SPACES:
            got, note = study.untrained(self.K[s], self.labels, self.groups, np.ones(n), self.L, np.arange(n), np.ones(n, bool), develop, mine[s])
            tried = note["development_author_mean_mrr"]
            self.assertEqual(tried[str(note["taken_off_for_the_mean_over_authors"])], max(tried.values()))
            if note["taken_off"] == note["taken_off_for_the_mean_over_authors"]:
                np.testing.assert_array_equal(mine[s][0], got["noise-corrected average"])
            rr |= {f"{s}/{r}": reciprocal_ranks(got[r], self.labels) for r in ("competition", study.EVEN)}
            scores.append(mine[s][0])
        rr |= {f"joined/{r}": rr[f"words/{r}"] for r in ("competition", study.EVEN)}
        out = study.noise_for_authors(scores, rr, self.groups, ~develop, self.labels, self.L)
        right = np.mean([reciprocal_ranks(scores[0], self.labels)[~develop & (self.labels == l)].mean() for l in range(self.L)])
        self.assertAlmostEqual(out["author_mean_mrr"]["words"], right, places=3)
        ours = np.mean([rr["words/competition"][~develop & (self.labels == l)].mean() for l in range(self.L)])
        self.assertAlmostEqual(out["minus"]["words/competition"]["artist_mean_difference"], ours - right, places=3)
        self.assertEqual(set(out["minus"]), {f"{s}/{r}" for s in (*study.SPACES, "joined") for r in ("competition", study.EVEN)})

    def test_texts_to_be_attributed_do_not_compete(self):
        """Whatever the asked texts look like, the scores of one of them do not depend on the others."""
        n, q = len(self.labels), np.arange(0, 160, 8)
        support = ~np.isin(np.arange(n), q)
        both = study.competitions(self.K["words"], self.labels, self.groups, np.ones(n), self.L, q, support)
        for at in (0, 7):
            keep = np.flatnonzero(support | (np.arange(n) == q[at]))
            alone = study.competitions(self.K["words"][np.ix_(keep, keep)], self.labels[keep], self.groups[keep], np.ones(len(keep)), self.L,
                                       np.flatnonzero(keep == q[at]), support[keep])
            for a, b in zip(both, alone):
                np.testing.assert_allclose(a[[at]], b, atol=1e-10)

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
        np.testing.assert_allclose(got["competition"], author_scores(compete(self.K["words"]), self.labels, self.groups, np.ones(n), self.L))
        np.testing.assert_array_equal(got[study.EVEN], got["competition"])                                  # everybody has equally many texts
        share, pairs = note["taken_off"], self.groups[:, None] != self.groups
        self.assertIn(share, study.TAKEN_OFF)
        K, same = self.K["words"], self.labels[:, None] == self.labels
        e = 1.0 - np.mean([K[same & pairs & (self.labels == l)].mean() for l in range(self.L)])
        for q in (0, 1, 50):
            for l in range(self.L):
                m = np.flatnonzero((self.labels == l) & (self.groups != self.groups[q]))
                length2 = K[np.ix_(m, m)].sum()
                single = sum(K[i, j] - (1.0 - e) for i in m for j in m if self.groups[i] == self.groups[j])     # songs 0 and 1 share a group
                self.assertAlmostEqual(got["noise-corrected average"][q, l], K[q, m].sum() / np.sqrt(max(length2 - single, (1.0 - share) * length2)), places=10)
        X = np.random.default_rng(0).normal(size=(12, 5))
        X /= np.linalg.norm(X, axis=1, keepdims=True)
        Z = X - X.mean(0)
        Z /= np.linalg.norm(Z, axis=1, keepdims=True)
        np.testing.assert_allclose(study.subtracted(X @ X.T), Z @ Z.T, atol=1e-10)


class FreshTests(unittest.TestCase):
    """The experiment in which the number of known texts is set, on twelve invented members with 4 asked and 16 known posts."""

    def setUp(self):
        rng, self.L = np.random.default_rng(8), 12
        labels, use = np.repeat(np.arange(self.L), 20), np.tile(["asked"] * 4 + ["known"] * 16, self.L)
        signature, crowd = rng.normal(size=(self.L, 60)), rng.normal(size=(3, 60))
        X = 0.55 * signature[labels] + rng.normal(size=(240, 60)) + 2.0 * np.abs(rng.normal(size=(240, 3))) @ crowd
        X /= np.linalg.norm(X, axis=1, keepdims=True)
        groups = np.arange(240)
        groups[[5, 6]] = 5                                                                 # two known posts of the first member are near-copies
        self.c = dict(texts=[""] * 240, labels=labels, groups=np.unique(groups, return_inverse=True)[1], use=use, label_count=self.L, about={})
        self.X = {"words": X, "characters": X[:, :40] / np.linalg.norm(X[:, :40], axis=1, keepdims=True), "meaning": X[:, 20:] / np.linalg.norm(X[:, 20:], axis=1, keepdims=True)}
        self.before = {k: getattr(fresh, k) for k in ("collection", "describe", "SIZES", "ENOUGH", "SETS_THE_RIVALS", "FOR_THE_ACCOUNT")}
        fresh.collection, fresh.describe = lambda root, name: self.c, lambda root, name, texts: self.X
        fresh.SIZES, fresh.ENOUGH, fresh.SETS_THE_RIVALS, fresh.FOR_THE_ACCOUNT = (2, 6, 16), 6, 4, 8

    def tearDown(self):
        for k, v in self.before.items():
            setattr(fresh, k, v)

    def test_places_and_votes(self):
        place = fresh.places(self.c["labels"], self.c["use"])
        self.assertEqual(place[:20].tolist(), [0, 1, 2, 3, *range(16)])
        support = self.c["use"] == "known"
        w = fresh.one_vote(self.c["labels"], self.c["groups"], support)
        self.assertEqual((w[~support].sum(), w[4], w[5], w[6]), (0.0, 1.0, 0.5, 0.5))
        support[6] = False                                                                 # the copy is not known: the other counts whole
        self.assertEqual(fresh.one_vote(self.c["labels"], self.c["groups"], support)[5], 1.0)

    def test_every_member_is_known_once_from_every_number(self):
        asked_for, whole = [], fresh.untrained

        def watched(K, labels, groups, weights, L, queries, support, develop):
            asked_for.append(np.bincount(labels[support], minlength=L))
            self.assertEqual((len(queries), int(develop.sum()), support[:48].any()), (48, 12, False))
            return whole(K, labels, groups, weights, L, queries, support, develop)
        fresh.untrained = watched
        try:
            block, verdict = fresh.part_2(None, lambda what: None)
        finally:
            fresh.untrained = whole
        self.assertEqual(len(asked_for), 9)
        for turns in (asked_for[:3], asked_for[3:6], asked_for[6:]):
            np.testing.assert_array_equal(np.sort(np.stack(turns), 0), np.tile([[2], [6], [16]], self.L))
            self.assertTrue(all(sorted(np.unique(t, return_counts=True)[1]) == [4, 4, 4] for t in turns))
        self.assertEqual((block["posts_attributed"], block["times"], block["texts_known"]), (36, 3, [96, 96, 96]))
        for name, x in block["systems"].items():                                           # the mean over the three numbers is the whole
            self.assertAlmostEqual(x["mrr"], np.mean([v["value"] for v in x["known_posts"].values()]), places=3)
            self.assertAlmostEqual(sum(x["share_of_wrong_first_places_by_the_size_of_who_gets_them"].values()), 1.0, places=2)
        better = next(r for r in block["competition_minus"] if (r["system"], r["minus"]) == (f"words/{study.EVEN}", "words/cosine"))
        self.assertAlmostEqual(better["mrr_difference"], block["systems"][f"words/{study.EVEN}"]["mrr"] - block["systems"]["words/cosine"]["mrr"], places=3)
        self.assertAlmostEqual(better["mrr_difference"], np.mean([v["value"] for v in better["known_posts"].values()]), places=3)
        self.assertEqual(set(verdict), {"F1", "F3", "F4"})
        self.assertGreater(better["mrr_difference"], 0)

    def test_the_verdict_reads_the_even_crowd(self):
        def rows(ours, rival, text, author):
            return [{"system": f"{s}/{ours}", "minus": f"{s}/{rival}", "ci95": text, "artist_mean_ci95": author} for s in fresh.EVERYTHING]
        poems = {"competition_minus": rows("competition", "cosine", [-0.2, -0.1], [0.1, 0.2]) + rows(study.EVEN, "cosine", [0.01, 0.02], [0.1, 0.2])
                 + rows(study.EVEN, "competition", [0.1, 0.2], [-0.005, 0.01]),
                 "competition_minus_trained": rows("competition", "ridge classifier/texts", [0.1, 0.2], [0.1, 0.2]) + rows(study.EVEN, "ridge classifier/texts", [-0.2, -0.1], [-0.2, -0.1])}
        got = fresh.verdict(poems, {"F1": 1, "F3": 3, "F4": 4})
        self.assertTrue(all(got["F1_even_crowd_above_cosine"]["songshi"].values()) and all(got["F2_even_crowd_repairs"].values()))
        self.assertEqual(set(got["F5_against_trained_classifiers"].values()), {"competition worse"})


if __name__ == "__main__":
    unittest.main()
