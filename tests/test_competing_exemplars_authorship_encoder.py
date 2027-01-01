"""The encoder that was trained to recognise authors (src/competing_exemplars_authorship_encoder.py). Invented texts only."""
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

import competing_exemplars_authorship_encoder as study  # noqa: E402
from competing_exemplars import author_scores, compete, reciprocal_ranks, scores_of_the_known, zscore_rows  # noqa: E402
from competing_exemplars_fresh import SIZES  # noqa: E402
from competing_exemplars_public import EVEN  # noqa: E402
from test_competing_exemplars import one_inversion_for_every_text  # noqa: E402

SPACES = ("words", "characters", "meaning", "authorship", "authorship as typed")


def invented(labels, seed=3, width=40):
    rng, out = np.random.default_rng(seed), {}
    for s in SPACES:
        X = rng.normal(size=(len(labels), width)) + 0.8 * rng.normal(size=(labels.max() + 1, width))[labels] + 0.6
        out[s] = X / np.linalg.norm(X, axis=1, keepdims=True)
    return out


def with_catalogues(sizes):
    labels = np.repeat(np.arange(len(sizes)), sizes)
    n = len(labels)
    return dict(labels=labels, groups=np.arange(n), weights=np.ones(n), label_count=len(sizes), fold=np.arange(n) % 5, texts=[""] * n)


def twelve_members():
    use = np.tile(["asked"] * 10 + ["known"] * 160, 12)
    labels = np.repeat(np.arange(12), 170)
    groups = np.arange(len(labels))
    groups[31] = groups[30]                                                 # two known posts by the first member are near-copies
    return dict(labels=labels, groups=groups, label_count=12, use=use, texts=[""] * len(labels))


class QuestionTests(unittest.TestCase):
    def test_every_member_is_known_once_from_every_number(self):
        c = twelve_members()
        asked = study.questions("members", c)["members"]
        self.assertEqual(len(asked), len(SIZES))
        seen = []
        for at, queries, support, weights, develop in asked:
            np.testing.assert_array_equal(at[queries], np.flatnonzero(c["use"] == "asked"))
            self.assertFalse(support[queries].any() or weights[queries].any())
            self.assertTrue((c["use"][at[support]] == "known").all())
            seen.append(np.bincount(c["labels"][at[support]], minlength=12))
            self.assertEqual(sorted(seen[-1]), sorted(list(SIZES) * 2))     # at any time two members are known from each number
            self.assertEqual(int(develop.sum()), 2 * 12)
            both = np.isin(at, [30, 31])
            if both.sum() == 2:
                np.testing.assert_allclose(weights[both], 0.5)
        np.testing.assert_array_equal(np.sort(np.stack(seen), axis=0), np.tile(np.asarray(SIZES)[:, None], (1, 12)))

    def test_the_other_collections_ask_once(self):
        c = with_catalogues([6, 9, 30])
        (task, asked), = study.questions("poems", c).items()
        self.assertEqual((task, len(asked)), ("poems", 1))
        at, queries, support, weights, develop = asked[0]
        self.assertTrue(support.all() and len(at) == len(queries) == 45)
        np.testing.assert_array_equal(develop, c["fold"] == 0)


class ScoreTests(unittest.TestCase):
    def test_catalogues_as_they_are(self):
        c = with_catalogues([6, 9, 14, 40])
        X, labels = invented(c["labels"]), c["labels"]
        rr, where, test = study.scored(X, c, study.questions("poems", c)["poems"])
        np.testing.assert_array_equal(where, np.arange(len(labels)))
        np.testing.assert_array_equal(test, c["fold"] != 0)
        args, by_hand = (labels, c["groups"], c["weights"], 4), {}
        for s, x in X.items():
            K = x @ x.T
            by_hand[s, "cosine"] = author_scores(K, *args)
            by_hand[s, "competition"] = author_scores(compete(K), *args)
            by_hand[s, EVEN] = one_inversion_for_every_text(K, *args)
        for r in ("cosine", "competition", EVEN):
            for s in SPACES:
                np.testing.assert_allclose(rr[f"{s}/{r}"], reciprocal_ranks(by_hand[s, r], labels))
            for name, parts in study.JOINED.items():
                np.testing.assert_allclose(rr[f"{name}/{r}"], reciprocal_ranks(sum(zscore_rows(by_hand[s, r]) for s in parts), labels))

    def test_members_take_the_mean_of_six_questions_and_only_the_known_compete(self):
        c = twelve_members()
        X, labels = invented(c["labels"], width=25), c["labels"]
        asked = study.questions("members", c)["members"]
        rr, where, test = study.scored(X, c, asked)
        np.testing.assert_array_equal(where, np.flatnonzero(c["use"] == "asked"))
        K, by_hand = X["authorship"] @ X["authorship"].T, 0.0
        for at, queries, support, weights, _ in asked:
            x = scores_of_the_known(K[np.ix_(at, at)], np.flatnonzero(support), labels[at], c["groups"][at], weights, 12, queries)
            by_hand = by_hand + reciprocal_ranks(x, labels[at][queries]) / len(asked)
        np.testing.assert_allclose(rr["authorship/competition"], by_hand)
        self.assertEqual(int(test.sum()), 8 * 12)

    def test_the_whole_block_and_its_reading(self):
        c = with_catalogues([6, 9, 14, 25, 40])
        X = invented(c["labels"])
        X["authorship"] = X["words"]                                         # an encoder that says what the words say
        del X["authorship as typed"]                                         # a Chinese collection: one form only
        blocks = {"poems": study.block(X, c, study.questions("poems", c)["poems"], lambda s: None)}
        x = blocks["poems"]["systems"]
        self.assertEqual(x["authorship/cosine"], x["words/cosine"])
        self.assertIn("mrr_authors_with_fewer_than_20_texts", x["joined/cosine"])
        same = next(r for r in blocks["poems"]["differences"] if (r["system"], r["minus"]) == (f"authorship/{EVEN}", f"words/{EVEN}"))
        self.assertEqual((same["mrr_difference"], study.side(same)), (0.0, "not separated"))
        read = study.verdict(blocks)
        self.assertEqual(set(read["K1_competition_helps_this_encoder"]["poems"]), {"authorship"})
        self.assertEqual(set(read["K1_competition_helps_this_encoder"]["poems"]["authorship"]), {"competition", EVEN})
        self.assertEqual(set(read["K2_adds_to_words_and_characters"]["poems"]), {"BGE-M3", "authorship"})
        self.assertIn(read["K3_this_encoder_in_the_place_of_BGE_M3"]["poems"]["authorship"], ("better", "worse", "not separated"))
        X["authorship as typed"] = X["meaning"]                              # an English one: two forms, each read for itself
        blocks = {"news": study.block(X, c, study.questions("news", c)["news"], lambda s: None)}
        self.assertEqual(set(study.verdict(blocks)["K3_this_encoder_in_the_place_of_BGE_M3"]["news"]), set(study.FORMS))
        same = next(r for r in blocks["news"]["differences"] if (r["system"], r["minus"]) == (f"joined, authorship as typed/{EVEN}", f"joined/{EVEN}"))
        self.assertEqual(same["mrr_difference"], 0.0)

    def test_texts_as_typed_keep_the_order_of_the_collection(self):
        typed = ["It's, a TEST.", "too short", "It's a test!", "Another ONE; here"]
        read, kept = study.READ, study.archive
        try:
            study.READ, study.archive = {"news": lambda path: [(t, "a", "f") for t in typed]}, lambda root, name: ("", "")
            texts = [study.plain(study.one_form(typed[i])) for i in (0, 2, 3)]
            self.assertEqual(study.in_two_forms(Path(), "news", texts), {"authorship": texts, "authorship as typed": [typed[i] for i in (0, 2, 3)]})
            self.assertEqual(study.in_two_forms(Path(), "poems", texts), {"authorship": texts})
            with self.assertRaises(SystemExit):
                study.in_two_forms(Path(), "news", texts + ["not there"])
        finally:
            study.READ, study.archive = read, kept

    def test_both_intervals_decide(self):
        row = dict(ci95=[0.01, 0.02], artist_mean_ci95=[0.003, 0.01])
        self.assertEqual(study.side(row), "better")
        self.assertEqual(study.side(row | {"artist_mean_ci95": [-0.001, 0.01]}), "not separated")
        self.assertEqual(study.side(dict(ci95=[-0.02, -0.01], artist_mean_ci95=[-0.02, -0.001])), "worse")


if __name__ == "__main__":
    unittest.main()
