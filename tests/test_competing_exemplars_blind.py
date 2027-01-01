"""No rule may look at the answer: a text that is credited to somebody else must keep its scores. Invented texts only.

Tested for the rules that are not trained, in the hardest case: every text is attributed in turn and all others are known, so that the
text in question stands among them. Where four folds are known and the fifth is attributed, it does not, and its author cannot enter.
One exception is known: a number that corrects a rival is estimated from all texts.
"""
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import competing_exemplars_average_first as average_first  # noqa: E402
import competing_exemplars_public as public  # noqa: E402
import competing_exemplars_simple_rules as simple  # noqa: E402
import competing_exemplars_which_crowd as which  # noqa: E402
from competing_exemplars import author_scores  # noqa: E402
from competing_exemplars_controls_v3 import partial_correlation  # noqa: E402
from competing_exemplars_fresh import one_vote  # noqa: E402
from text_baselines_v3 import normalised  # noqa: E402

SIZES, WIDTH = (4, 6, 9, 30, 41), 30
L, N = len(SIZES), sum(SIZES)
EVERYTHING = np.ones(N, bool)
ASKED = (0, 2, 5, 11, 19, 21, 23, 40, 54, 60, 88)                          # texts of every author, near-copies among them


def invented(seed=5):
    """Authors with 4 to 41 texts; near-copies within one author and between two."""
    rng = np.random.default_rng(seed)
    labels = np.repeat(np.arange(L), SIZES)
    X = rng.normal(size=(N, WIDTH)) + 0.7 * rng.normal(size=(L, WIDTH))[labels] + 0.5
    groups = np.arange(N)
    for a, b in ((0, 2), (19, 20), (21, 22), (22, 60), (54, 23)):
        groups[groups == groups[b]] = groups[a]
        X[b] = X[a] + 0.1 * rng.normal(size=WIDTH)
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    return X @ X.T, labels, np.unique(groups, return_inverse=True)[1]


K, LABELS, GROUPS = invented()


def largest_change(rule):
    """rule(labels, weights, q) -> {name: scores of text q}. The texts asked for, alone or with their near-copies, are credited to every
    author in turn. Returns {name: the largest change of one of their scores}."""
    worst = {}
    for q in ASKED:
        before = rule(LABELS, one_vote(LABELS, GROUPS, EVERYTHING), q)
        for who in {(q,), tuple(np.flatnonzero(GROUPS == GROUPS[q]))}:
            for to in range(L):
                labels = LABELS.copy()
                labels[list(who)] = to
                after = rule(labels, one_vote(labels, GROUPS, EVERYTHING), q)
                for name, x in before.items():
                    assert np.isfinite(x).all() and np.isfinite(after[name]).all(), name
                    worst[name] = max(worst.get(name, 0.0), float(np.abs(x - after[name]).max()))
    return worst


class Blind(unittest.TestCase):
    def keeps(self, rule, but=()):
        got = largest_change(rule)
        for name, x in got.items():
            if name not in but:
                self.assertLess(x, 1e-5, f"{name} looks at the answer")     # some programs keep their scores in 32 bits
        return got

    def test_the_rules_of_the_main_runs(self):
        settings = np.flatnonzero(~np.isin(GROUPS, GROUPS[list(ASKED)]))[::5]                # other texts set the noise correction

        def rules(labels, weights, q):
            queries = np.r_[q, settings]
            return {k: x[0] for k, x in public.untrained(K, labels, GROUPS, weights, L, queries, EVERYTHING, np.arange(len(queries)) > 0)[0].items()}
        got = self.keeps(rules, but=("noise-corrected average",))
        self.assertEqual(len(got), 5)
        # the exception, a rival: the noise of one text is a single number, estimated from all pairs of texts by one author
        self.assertLess(got["noise-corrected average"], 0.05)

    def test_the_average_text_subtracted_first(self):
        got = self.keeps(lambda labels, weights, q: {k: x[0] for k, x in average_first.ways(K, labels, GROUPS, weights, L, np.asarray([q]), EVERYTHING).items()})
        self.assertEqual(len(got), 7)

    def test_the_average_of_the_authors_averages(self):
        fold = GROUPS % 5
        got = self.keeps(lambda labels, weights, q: {k: x[0] for k, x in which.five_rules(K, labels, GROUPS, weights, L, np.asarray([q]), EVERYTHING, fold).items()})
        self.assertEqual(len(got), 5)

    def test_partial_correlation(self):
        M = partial_correlation(K)
        self.keeps(lambda labels, weights, q: {"partial correlation": author_scores(M, labels, GROUPS, weights, L, queries=np.asarray([q]))[0]})

    def test_rules_that_read_a_score_next_to_those_of_other_texts(self):
        got = self.keeps(lambda labels, weights, q: {str(k): x[q] for k, x in normalised(
            K, author_scores(K, labels, GROUPS, weights, L), labels, GROUPS, weights, L, GROUPS % 5, (3, 10, None)).items()})
        self.assertEqual(len(got), 5)

    def test_simple_rules(self):
        v, U = simple.patterns_of(K.copy())
        strengths = {"dropped": simple.strengths(simple.DROPPED, 3, v), "power": simple.strengths(simple.FLAT, 0.3, v), "ridge": simple.strengths(simple.OURS, 1.0, v)}
        self.keeps(lambda labels, weights, q: {k: simple.scores_from_patterns(v, U, f, labels, GROUPS, weights, L)[q] for k, f in strengths.items()})

        # in an even crowd these rules know four folds, and no text in question or near-copy of it is among them
        fold = GROUPS % 5
        rounds = simple.rounds_of({"labels": LABELS, "fold": fold}, np.arange(N), EVERYTHING)
        self.assertEqual(len(rounds), 5)
        for at, known in rounds:
            self.assertFalse(np.isin(GROUPS[at], GROUPS[known]).any())


if __name__ == "__main__":
    unittest.main()
