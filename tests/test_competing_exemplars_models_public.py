#!/usr/bin/env python3
"""Synthetic tests for the pictures of an author on the public collections: every number against its definition written out.

No corpus is read; all vectors are made up here.

    CHINESE_RAP_CORPUS=v3 python tests/test_competing_exemplars_models_public.py
"""
import itertools
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest import mock

import numpy as np
from scipy import sparse

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import competing_exemplars_models_public as study  # noqa: E402
import competing_exemplars_models_v3 as lyrics  # noqa: E402
from competing_exemplars import compete_with_crowd, even_weights, reciprocal_ranks, scores_of_the_known, shortened, zscore_rows  # noqa: E402

SIZES = (5, 6, 8, 12, 30, 105)
WIDTH = {"words": 160, "characters": 190, "meaning": 24}


def made(sizes=SIZES, seed=2, mark=0.5):
    """Authors with 5 to 105 texts, in three descriptions; two near-copies, which lie in one fold."""
    rng, X = np.random.default_rng(seed), {}
    labels = np.repeat(np.arange(len(sizes)), sizes)
    for s, width in WIDTH.items():
        x = np.abs(rng.normal(size=(len(labels), width)) + mark * rng.normal(size=(len(sizes), width))[labels])
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        X[s] = x if s == "meaning" else sparse.csr_matrix(x)
    groups = np.arange(len(labels))
    groups[7] = 6
    weights = np.where(np.isin(np.arange(len(labels)), (6, 7)), 0.5, 1.0)
    return X, {"labels": labels, "groups": groups, "weights": weights, "label_count": len(sizes), "fold": groups % 5, "about": {"texts": len(labels)}}


def dense(x):
    return np.asarray(x.todense()) if sparse.issparse(x) else x


def mean_of(rr, truth, aim):
    return rr.mean() if aim == "songs" else np.mean([rr[truth == l].mean() for l in np.unique(truth)])


class SimilarityTests(unittest.TestCase):
    def setUp(self):
        X, self.c = made()
        x = dense(X["words"])
        self.K, self.x = x @ x.T, x
        self.queries, self.known = np.flatnonzero(self.c["fold"] == 1), np.flatnonzero(self.c["fold"] != 1)

    def test_the_credits_are_those_of_a_crowd_of_the_known_texts(self):
        labels = self.c["labels"]
        for count in (np.ones(len(self.known)), even_weights(labels[self.known])):
            whole = np.ones(len(labels))
            whole[self.known] = count
            want = compete_with_crowd(shortened(self.K, whole), self.known)
            near, among = study.credits_of(self.K, self.known, self.queries, count)
            np.testing.assert_allclose(near, want[np.ix_(self.queries, self.known)], atol=1e-10)
            np.testing.assert_allclose(among, want[np.ix_(self.known, self.known)], atol=1e-10)
            np.testing.assert_allclose(np.diag(among), 1.0, atol=1e-10)

    def test_the_average_is_the_method(self):
        c = self.c
        for kind, even in ((study.PLAIN, False), (study.EVEN, True)):
            near, among = study.similarities(kind, self.K, self.known, self.queries, c["labels"])
            got = study.every_rule(near, among, c["labels"][self.known], c["weights"][self.known], c["label_count"], **study.GRIDS)["average"]
            want = scores_of_the_known(self.K, self.known, c["labels"], c["groups"], c["weights"], c["label_count"], self.queries, even=even)
            np.testing.assert_allclose(got, want, atol=1e-10)

    def test_who_wrote_a_text_in_question_is_not_read(self):
        c, other = self.c, self.c["labels"].copy()
        other[self.queries] = 0
        for kind in (study.COSINE, study.PLAIN, study.EVEN):
            for a, b in zip(study.similarities(kind, self.K, self.known, self.queries, c["labels"]), study.similarities(kind, self.K, self.known, self.queries, other)):
                np.testing.assert_array_equal(a, b)


class RuleTests(unittest.TestCase):
    def test_two_blocks_give_the_rules_of_the_lyrics(self):
        """pictures() on two blocks against artist_scores() on one matrix, and the general average against its definition."""
        X, c = made(seed=4)
        x = dense(X["characters"])
        queries, known = np.arange(0, len(x), 6), np.setdiff1d(np.arange(len(x)), np.arange(0, len(x), 6))
        S = x @ x.T
        of = {"groups": c["groups"][known]}
        got = lyrics.every_rule(S[np.ix_(queries, known)], S[np.ix_(known, known)], c["labels"][known], c["weights"][known], c["label_count"], **of)
        one = lyrics.artist_scores(S, queries, known, c["labels"], c["weights"], c["label_count"], groups=c["groups"])
        y = x - x[known].mean(0)
        y /= np.linalg.norm(y, axis=1, keepdims=True)
        off = lyrics.artist_scores(y @ y.T, queries, known, c["labels"], c["weights"], c["label_count"], groups=c["groups"])
        self.assertEqual(set(got), set(one) | {k + study.REMOVED for k in one})
        for k, v in got.items():
            np.testing.assert_allclose(v, one[k] if k in one else off[k.replace(study.REMOVED, "")], atol=1e-9)
        some = {"nearest song", "centres 3, one for every 2", "centres up to 3, one for every 2", "hierarchy 0.1" + study.REMOVED, "artists compete 1" + study.REMOVED}
        few = lyrics.every_rule(S[np.ix_(queries, known)], S[np.ix_(known, known)], c["labels"][known], c["weights"][known], c["label_count"], only=some, **of)       # alone or with the others: the same
        self.assertEqual(set(few), some)
        for k, v in few.items():
            np.testing.assert_array_equal(v, got[k])

    def test_the_grids_reach_further_here(self):
        X, c = made()
        x, known = dense(X["words"]), np.flatnonzero(c["fold"] != 1)
        q = np.flatnonzero(c["fold"] == 1)
        S = x @ x.T
        got = study.every_rule(S[np.ix_(q, known)], S[np.ix_(known, known)], c["labels"][known], c["weights"][known], c["label_count"], **study.GRIDS)
        self.assertEqual(set(got), {o for options in study.PICTURES.values() for o in options})       # every rule computed is used, and no other
        for l in range(c["label_count"]):
            m = known[c["labels"][known] == l]
            np.testing.assert_allclose(got["nearest 50"][:, l], np.sort(S[np.ix_(q, m)], 1)[:, -50:].mean(1), atol=1e-12)
            for o in ("nearest 1000", "nearest all"):                          # nobody has more than a hundred
                np.testing.assert_allclose(got[o][:, l], S[np.ix_(q, m)].mean(1), atol=1e-12)
        few = [l for l in range(c["label_count"]) if c["weights"][known][c["labels"][known] == l].sum() < 10]
        np.testing.assert_allclose(got["centres 16, one for every 5"][:, few], got["average"][:, few], atol=1e-12)      # fewer than ten texts: one centre
        self.assertGreater(np.abs(got["centres 16, one for every 5"][:, -1] - got["centres 4, one for every 5"][:, -1]).max(), 1e-3)
        self.assertEqual({k: len(v) for k, v in study.PICTURES.items()}, {"average": 1, "nearest text": 2, "nearest k texts": 22, "weighted texts": 22, "several centres": 60,
                                                                          "hierarchy": 30, "authors compete": 22, "average, same choice": 2})
        self.assertEqual(study.PICTURES["average, same choice"], ["average", "average" + study.REMOVED])


class TaskTests(unittest.TestCase):
    """One whole question with four folds known, against the choice of every setting by hand."""
    @classmethod
    def setUpClass(cls):
        cls.X, cls.c = made()
        c, n = cls.c, len(cls.c["labels"])
        cls.truth, cls.develop = c["labels"], c["fold"] == 0
        cls.block = study.task(cls.X, c, np.arange(n), np.ones(n, bool), cls.develop, True, lambda what: None, "toy")
        cls.scores = {}
        for kind in (study.COSINE, study.PLAIN, study.EVEN):
            for s in study.SPACES:
                x = dense(cls.X[s])
                K, of = x @ x.T, cls.scores.setdefault((kind, s), {})
                for k in range(5):
                    q, known = np.flatnonzero(c["fold"] == k), np.flatnonzero(c["fold"] != k)
                    count = np.ones(n)
                    if kind == study.EVEN:
                        count[known] = even_weights(c["labels"][known])
                    S = K if kind == study.COSINE else compete_with_crowd(shortened(K, count), known)
                    for name, v in study.every_rule(S[np.ix_(q, known)], S[np.ix_(known, known)], c["labels"][known], c["weights"][known], c["label_count"],
                                                    plain=None if kind == study.COSINE else K[np.ix_(known, known)], groups=c["groups"][known], **study.GRIDS).items():
                        of.setdefault(name, np.zeros((n, c["label_count"])))[q] = v

    def figures(self, rr, aim):
        test = ~self.develop
        return mean_of(rr[test], self.truth[test], aim)

    def test_every_description_has_the_setting_that_is_best_on_the_first_fold(self):
        d, truth = self.develop, self.truth
        for (kind, s), of in self.scores.items():
            for rule, options in study.PICTURES.items():
                rr = {o: reciprocal_ranks(of[o], truth) for o in options}
                for aim, key in (("songs", "mrr"), ("artists", "author_mean_mrr")):
                    got = self.block["systems"][study.MEAN[aim]][f"{s}/{rule}/{kind}"][key]
                    if len(options) == 1:
                        self.assertAlmostEqual(got, self.figures(rr[options[0]], aim), delta=1e-4)
                        continue
                    best = self.block["settings"][kind]["chosen"][rule][s][study.MEAN[aim]]
                    seen = {o: mean_of(x[d], truth[d], aim) for o, x in rr.items()}
                    self.assertGreater(seen[best], max(seen.values()) - 1.1e-4)
                    told = self.block["settings"][kind]["notes"][rule]["mrr_on_the_first_fold"][s]
                    self.assertEqual(set(told), set(options))
                    self.assertAlmostEqual(told[best][study.AIMS.index(aim)], seen[best], delta=1.6e-4)
                    self.assertAlmostEqual(got, self.figures(rr[best], aim), delta=1e-4)

    def test_the_joined_score_has_three_settings_chosen_together(self):
        d, truth = self.develop, self.truth
        for kind in (study.PLAIN, study.EVEN):
            z = {(s, o): zscore_rows(v) for s in study.SPACES for o, v in self.scores[kind, s].items()}
            for rule in ("nearest k texts", "hierarchy", "authors compete"):
                rr = {}
                for some in itertools.product(study.PICTURES[rule], repeat=3):
                    if len({o.endswith(study.REMOVED) for o in some}) == 1:     # the general average goes everywhere or nowhere
                        rr[some] = reciprocal_ranks(sum(z[s, o] for s, o in zip(study.SPACES, some)), truth)
                self.assertEqual(self.block["settings"][kind]["notes"][rule]["combinations_tried"], len(rr))
                chosen, grid = self.block["settings"][kind]["chosen"][rule], [o for o in study.PICTURES[rule] if not o.endswith(study.REMOVED)]
                ends = {f"{'joined, ' if s == 'joined' else ''}{t}, {over}" for s in study.EVERY for over in study.MEAN.values() for t in (study.SPACES if s == "joined" else (s,))
                        if (chosen[s][over][t] if s == "joined" else chosen[s][over]).replace(study.REMOVED, "") in {grid[0], grid[-1]} - {"nearest all"}}
                self.assertEqual(set(self.block["settings"][kind]["notes"][rule]["first_or_last_of_its_grid"]), ends)
                for aim, key in (("songs", "mrr"), ("artists", "author_mean_mrr")):
                    best = tuple(self.block["settings"][kind]["chosen"][rule]["joined"][study.MEAN[aim]][s] for s in study.SPACES)
                    self.assertGreater(mean_of(rr[best][d], truth[d], aim), max(mean_of(x[d], truth[d], aim) for x in rr.values()) - 1.1e-4)
                    self.assertAlmostEqual(self.block["systems"][study.MEAN[aim]][f"joined/{rule}/{kind}"][key], self.figures(rr[best], aim), delta=1e-4)

    def test_the_rows_compare_what_they_say(self):
        b, kinds = self.block, (study.COSINE, study.PLAIN, study.EVEN)
        for aim, key, mean in (("songs", "mrr_difference", "mrr"), ("artists", "artist_mean_difference", "author_mean_mrr")):
            over = study.MEAN[aim]
            self.assertEqual(len(study.RICHER), 6)
            for against, average in ((study.AGAINST, study.AVERAGE), (study.AGAINST_CHOICE, study.SAME_CHOICE)):
                self.assertEqual([(r["system"], r["minus"]) for r in b[against][over]], [(f"{s}/{rule}/{k}", f"{s}/{average}/{k}") for k in kinds for s in study.EVERY for rule in study.RICHER])
            self.assertEqual(len(b["average_after_the_competition_minus_picture_before_it"][over]), 2 * 4 * 8)
            for r in b[study.AGAINST][over] + b[study.AGAINST_CHOICE][over] + b["average_after_the_competition_minus_picture_before_it"][over]:
                self.assertAlmostEqual(r[key], b["systems"][over][r["system"]][mean] - b["systems"][over][r["minus"]][mean], delta=1.6e-4)
            for r in b["average_after_the_competition_minus_picture_before_it"][over]:
                self.assertEqual((r["system"].split("/")[1], r["minus"].split("/")[2]), (study.AVERAGE, study.COSINE))
        many = b["authors_with_a_hundred_texts_or_more"]
        sizes = np.bincount(self.truth)
        m = ~self.develop & (sizes[self.truth] >= 100)
        self.assertEqual((many["authors"], many["attributed"]), (1, int(m.sum())))
        for r in many["richer_picture_minus_average"]:
            s, rule, kind = r["system"].split("/")
            chosen = b["settings"][kind]["chosen"][rule][s]["over texts"]
            a, z = (reciprocal_ranks(sum(zscore_rows(self.scores[kind, t][o[t]]) for t in study.SPACES) if s == "joined" else self.scores[kind, s][o], self.truth)
                    for o in (chosen, dict.fromkeys(study.SPACES, "average") if s == "joined" else "average"))
            self.assertAlmostEqual(r["mrr_difference"], (a - z)[m].mean(), delta=1e-4)
        self.assertEqual(sum(x["attributed"] for x in b["by_number_of_texts"].values()), int((~self.develop).sum()))

    def test_the_prolific_among_themselves(self):
        """Only their texts are asked for and only they stand to choose: the same as if the scores of all others were lost."""
        c = dict(self.c, label_count=3, labels=np.array([0, 0, 1, 1, 2, 2])[self.c["labels"]])      # three authors with 11, 20 and 135 texts
        with mock.patch.object(study, "MANY", 20):
            b = study.task(self.X, c, np.arange(len(self.truth)), np.ones(len(self.truth), bool), self.develop, True, lambda what: None, "toy")
        labels = c["labels"]
        sizes = np.bincount(labels)
        self.assertTrue(1 < (sizes >= 20).sum() < 3)
        x, m = dense(self.X["words"]), ~self.develop & (sizes[labels] >= 20)
        K, kind, want = x @ x.T, study.PLAIN, {}
        for k in range(1, 5):
            q, known = np.flatnonzero(m & (c["fold"] == k)), np.flatnonzero(c["fold"] != k)
            S = compete_with_crowd(K, known)
            for name, v in study.every_rule(S[np.ix_(q, known)], S[np.ix_(known, known)], labels[known], c["weights"][known], 3, plain=K[np.ix_(known, known)],
                                            groups=c["groups"][known], **study.GRIDS).items():
                v[:, sizes < 20] = -np.inf
                want.setdefault(name, []).append(reciprocal_ranks(v, labels[q]))
        want, alone = {k: np.concatenate(v).mean() for k, v in want.items()}, b[study.PROLIFIC][study.ALONE]
        for rule in study.PICTURES:
            o = "average" if rule == study.AVERAGE else b["settings"][kind]["chosen"][rule]["words"]["over texts"]
            self.assertAlmostEqual(alone["mrr"][f"words/{rule}/{kind}"], want[o], delta=1e-4)
        for against, average in ((study.AGAINST, study.AVERAGE), (study.AGAINST_CHOICE, study.SAME_CHOICE)):
            self.assertEqual([(r["system"].split("/")[1], r["minus"].split("/")[1]) for r in alone[against]], [(rule, average) for rule in study.RICHER] * 12)
            for r in alone[against]:
                self.assertAlmostEqual(r["mrr_difference"], alone["mrr"][r["system"]] - alone["mrr"][r["minus"]], delta=1.6e-4)

    def test_a_near_copy_among_the_known_texts_stops_the_program(self):
        c, n = dict(self.c), len(self.truth)
        c["fold"] = c["fold"].copy()
        c["fold"][7] = (c["fold"][6] + 1) % 5
        with self.assertRaises(SystemExit):
            study.task(self.X, c, np.arange(n), np.ones(n, bool), self.develop, True, lambda what: None, "toy")
        asked = {"labels": np.repeat([0, 1], 30), "use": np.tile(np.repeat(["asked", "same topic", "other topic"], 10), 2), "groups": np.arange(60)}
        study.check(asked, "forum")
        asked["groups"][45] = asked["groups"][3]                               # a post of one member that another one has copied
        with self.assertRaises(SystemExit):
            study.check(asked, "forum")


class ReadingTests(unittest.TestCase):
    def block(self, songs, artists, many, before, unbounded={}):
        """A block in which every interval is the given one, but for the rules named."""
        def row(system, minus, at):
            return {"system": system, "minus": minus, "ci95": at, "artist_mean_ci95": at}
        def rows(average, songs, artists):
            return {study.MEAN[aim]: [row(f"{s}/{rule}/{k}", f"{s}/{average}/{k}", given.get((s, rule, k), [-0.03, -0.02])) for k in (study.COSINE, study.PLAIN, study.EVEN)
                                      for s in study.EVERY for rule in study.RICHER] for aim, given in (("songs", songs), ("artists", artists))}

        def few(average, given):
            return [row(f"{s}/{rule}/{k}", f"{s}/{average}/{k}", given.get((s, rule, k), [-0.005, 0.005])) for k in (study.PLAIN, study.EVEN) for s in study.EVERY for rule in study.RICHER]
        late = {study.MEAN[aim]: [row(f"{s}/{study.AVERAGE}/{k}", f"{s}/{rule}/{study.COSINE}", before.get((aim, s, rule, k), [0.02, 0.05])) for k in (study.PLAIN, study.EVEN)
                                  for s in study.EVERY for rule in study.PICTURES] for aim in study.AIMS}
        return {study.AGAINST: rows(study.AVERAGE, songs, artists), study.AGAINST_CHOICE: rows(study.SAME_CHOICE, {}, {("meaning", "weighted texts", study.EVEN): [0.001, 0.003]}),
                "average_after_the_competition_minus_picture_before_it": late,
                study.PROLIFIC: {study.AGAINST: few(study.AVERAGE, unbounded), study.ALONE: {study.AGAINST: few(study.AVERAGE, many), study.AGAINST_CHOICE: few(study.SAME_CHOICE, {})}}}

    def test_the_three_rules(self):
        plain, even = study.PLAIN, study.EVEN
        got = study.reading(self.block({("words", "hierarchy", plain): [0.001, 0.02], ("characters", "hierarchy", study.COSINE): [0.1, 0.2]},
                                       {("meaning", "weighted texts", even): [0.002, 0.004], ("joined", "nearest text", plain): [-0.001, 0.03]},
                                       {("joined", "several centres", even): [0.001, 0.002]},
                                       {("artists", "words", "authors compete", plain): [-0.001, 0.02], ("songs", "joined", "average", even): [0.0, 0.1],
                                        ("songs", "meaning", "average, same choice", even): [-0.01, 0.1]},
                                       {("words", "weighted texts", plain): [0.05, 0.06]}))
        enough = got[study.NOT_AHEAD]
        self.assertEqual({(k, s) for k in enough for s, x in enough[k].items() if not x["holds"]}, {(plain, "words"), (even, "meaning")})      # the plain cosines are not asked
        self.assertEqual(enough[plain]["words"]["over texts"]["hierarchy"], "better")
        self.assertEqual(enough[plain]["joined"]["over authors"]["nearest text"], "not separated")
        self.assertEqual(enough[plain]["joined"]["over authors"]["hierarchy"], "worse")
        beside = enough[even]["meaning"][study.SAME]                             # said beside, and read by nobody
        self.assertEqual((beside["over authors"]["weighted texts"], beside["over texts"]["weighted texts"]), ("better", "worse"))
        many = got[study.NOT_AHEAD_FOR_MANY]
        self.assertEqual({(k, s) for k in many for s, x in many[k].items() if not x["holds"]}, {(even, "joined")})
        self.assertEqual(many[plain]["words"]["hierarchy"], "level")
        self.assertEqual((many[plain]["words"]["weighted texts"], many[plain]["words"][study.OPEN]["weighted texts"]), ("level", "better"))      # a favour, and no reason to fail
        self.assertEqual(set(many[plain]["words"][study.SAME].values()), {"level"})
        more = got[study.AHEAD_OF_ALL]
        self.assertEqual({(k, s) for k in more for s, x in more[k].items() if not x["holds"]}, {(plain, "words"), (even, "joined"), (even, "meaning")})

    def test_words(self):
        self.assertEqual([study.word(*x) for x in ((0.001, 0.1), (-0.1, -0.001), (-0.0099, 0.0099), (-0.01, 0.005), (0.0, 0.001), (-0.05, 0.2))],
                         ["better", "worse", "level", "not separated", "level", "not separated"])


class ProgramTests(unittest.TestCase):
    """The whole program on invented collections: news and poems with folds, the forum with ten known posts on two topics. Shorter grids, for the time."""
    def setUp(self):
        grids = {"nearest": (3, None), "centres": (2,)}
        for name, x in (("GRIDS", grids), ("PICTURES", dict(zip(study.PICTURES, lyrics.families(**grids).values(), strict=True)))):
            short = mock.patch.object(study, name, x)
            short.start()
            self.addCleanup(short.stop)

    def test_a_file_open_elsewhere(self):
        """Windows refuses to replace a file that another program reads: the program waits, and gives up in the end."""
        calls, refusals = [], 2

        def replace(*of):
            calls.append(of)
            if len(calls) <= refusals:
                raise PermissionError
        with mock.patch.object(study.os, "replace", replace), mock.patch.object(study.time, "sleep", lambda s: None), redirect_stdout(StringIO()) as said:
            study.put_in_place(Path("a.half"), Path("a.json"))
            self.assertEqual((len(calls), said.getvalue().count("waiting")), (3, 2))
            calls, refusals = [], 99
            with self.assertRaises(PermissionError):
                study.put_in_place(Path("a.half"), Path("a.json"), patience=4)
            self.assertEqual(len(calls), 5)

    def invented(self, root, name):
        if name == "forum":
            X, c = made((30,) * 6, seed=9)
            c["use"] = np.tile(np.repeat(["asked", "same topic", "other topic"], 10), 6)
            c["groups"], c["weights"] = np.arange(180), np.ones(180)
            del c["fold"]
        else:
            X, c = made(SIZES if name == "poems" else (20,) * 6, seed=len(name))
        self.X[name] = X
        return c | {"texts": name}

    def run_it(self, folder, *more, **other):
        self.X = {}
        with mock.patch.object(study, "collection", self.invented), mock.patch.object(study, "describe", lambda root, name, texts: self.X[texts]), \
                mock.patch.object(study, "OUT", Path(folder) / "competing_exemplars_models_public.json"), \
                mock.patch.object(sys, "argv", ["models", "--root", folder, "--out", str(Path(folder) / "out.json"), *(["--only", *more] if more else [])]), \
                mock.patch.multiple(study, **({"MARGIN": study.MARGIN} | other)), redirect_stdout(StringIO()) as said:
            self.assertEqual(study.main(), 0)
        return json.loads((Path(folder) / "out.json").read_text(encoding="utf-8")), said.getvalue()

    def test_collections_one_after_the_other(self):
        with tempfile.TemporaryDirectory() as folder:
            first, _ = self.run_it(folder, "news")
            self.assertEqual(list(first["collections"]), ["news"])
            self.assertNotIn(study.EVEN, first["verdict"]["news"][study.NOT_AHEAD])
            self.assertTrue(first["same_as_elsewhere"]["news"].startswith("not compared"))
            news = first["collections"]["news"]["systems"]["over texts"]
            elsewhere = {"part_1": {"news": {"same_texts_known": {f"{s}/competition": dict(news[f"{s}/average/competition"]) for s in study.SPACES}}}}
            elsewhere["part_1"]["news"]["same_texts_known"]["words/competition"]["author_mean_mrr"] += 0.003
            Path(folder, "competing_exemplars_public.json").write_text(json.dumps(elsewhere), encoding="utf-8")
            second, said = self.run_it(folder, "poems", "forum")
            self.assertEqual(list(second["collections"]), ["news", "poems", "forum, same topic", "forum, other topic"])
            self.assertEqual(second["collections"]["news"], first["collections"]["news"])
            self.assertEqual(second["same_as_elsewhere"]["news"], 0.003)
            self.assertEqual(set(second["verdict"]["poems"]), {study.NOT_AHEAD, study.NOT_AHEAD_FOR_MANY, study.AHEAD_OF_ALL})
            self.assertEqual(set(second["verdict"]["forum, same topic"]), {study.NOT_AHEAD, study.AHEAD_OF_ALL})
            self.assertEqual(second["collections"]["forum, same topic"]["attributed"], 48)               # eight of the ten posts of every member
            self.assertIn("poems: average the same as elsewhere", said)
            self.assertEqual(set(second["minutes"]), {"news", "poems", "forum"})
            # the forum: ten known posts of everybody, on the topic asked for
            X, c = self.X["forum"], self.invented(None, "forum")
            x, labels = dense(X["words"]), c["labels"]
            asked = np.flatnonzero(c["use"] == "asked")
            for use in ("same topic", "other topic"):
                want = scores_of_the_known(x @ x.T, np.flatnonzero(c["use"] == use), labels, c["groups"], c["weights"], 6, asked)
                test = np.tile(np.arange(10), 6) % 5 != 0
                self.assertAlmostEqual(second["collections"][f"forum, {use}"]["systems"]["over texts"]["words/average/competition"]["mrr"],
                                       reciprocal_ranks(want, labels[asked])[test].mean(), delta=1e-4)

    def test_the_file_survives(self):
        """What stands in the file stays there until the same collection has been calculated again, whatever happens in between."""
        def calculated(X, c, queries, support, develop, uneven, clock, name):   # quick: one block for all collections
            if name.startswith("forum") and stop:
                raise KeyboardInterrupt
            return dict(block, calculated_for=name)
        with tempfile.TemporaryDirectory() as folder:
            first, _ = self.run_it(folder, "ci")                               # nobody with a hundred texts
            block, stop, out = first["collections"]["ci"], True, Path(folder) / "out.json"
            self.assertNotIn("authors_with_a_hundred_texts_or_more", block)
            self.assertEqual(set(first["verdict"]["ci"]), {study.NOT_AHEAD, study.AHEAD_OF_ALL})
            self.assertEqual(block["grids"]["nearest k texts"][-1], "nearest all" + study.REMOVED)
            Path(folder, "competing_exemplars_public.json").write_text('{"part_1": {"news"', encoding="utf-8")       # another program is writing
            with self.assertRaises(KeyboardInterrupt):                         # started for everything, broken off in the second collection
                self.run_it(folder, task=calculated)
            held = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(set(held["collections"]), {"ci", "news"})
            self.assertEqual(held["collections"]["ci"], block)
            self.assertIn("JSONDecodeError", held["same_as_elsewhere"]["news"])
            stop = False

            def slowly(*of):                                                   # while the poems are calculated another run finishes the forum
                if of[-1] == "poems":
                    X = self.X
                    self.run_it(folder, "forum", task=calculated)
                    self.X = X
                return calculated(*of)
            held, _ = self.run_it(folder, "poems", task=slowly)
            self.assertEqual(set(held["collections"]), {"ci", "news", "forum, same topic", "forum, other topic", "poems"})
            self.assertEqual(held["collections"]["poems"]["calculated_for"], "poems")
            self.assertFalse(out.with_suffix(".half").exists())
            with self.assertRaises(SystemExit):                                # other settings to choose from: nothing is mixed
                self.run_it(folder, "news", task=calculated, PICTURES=study.PICTURES | {"nearest k texts": study.PICTURES["nearest k texts"][:-1]})
            with self.assertRaises(SystemExit), mock.patch.object(sys, "stderr", StringIO()), mock.patch.object(sys, "argv", ["models", "--root", folder, "--only"]):
                study.main()


if __name__ == "__main__":
    unittest.main()
