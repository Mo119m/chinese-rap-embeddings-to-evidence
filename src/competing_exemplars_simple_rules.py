#!/usr/bin/env python3
"""The everyday remedies: silence common words, leave out or flatten the strongest patterns. Do they do as well, and do their
settings travel?

Written on 31 December 2026, after the lyrics and four public collections had been scored with the method, to answer three
questions of a reader. Nothing in the method or in the other programs is changed by what it shows.

PART 1, COMMON WORDS (lyrics). In this project a word that stands in every song still has the weight 1 for its rarity. Two
everyday remedies silence such words (and runs of characters):
  no floor         the rarity of a word in n_t of n songs is ln(n / n_t), so that a word in every song counts nothing
  common dropped   whatever stands in more than a given share of the songs is left out; the share is the best one on fold 0
Both are read by the cosine and by the competition.

PART 2, DO SETTINGS TRAVEL (public collections)? On the lyrics two simple rules came close to the method for words: leaving out
the strongest patterns, and raising every strength to a small power (src/competing_exemplars_controls_v3.py). Each has a
setting that was found on the development songs. Here they meet news, forum, poems, ci and songshi twice: with the setting of the
lyrics, and with the setting that is best on the first fold of the collection itself (in the forum, which has no folds: on two of the ten posts
in question of every member; the results are those of the other eight). So does the competition, with its ridge of 1 and with the best ridge. Where authors differ in the number of their texts (poems, ci, songshi), every rule is run with the crowd as it is
and with an even crowd, and results are also given by the number of texts.

PART 3, THE RIDGE OF AN EVEN CROWD (poems, ci, songshi). A ridge of 1 is the average strength of a pattern among texts of length one. In
an even crowd the texts are shorter and the average is lower. The method leaves the ridge at 1; here it is also set to the
average.

READING RULES, fixed before the run.
 S1 On folds 1-4 of the lyrics the competition, with the weights of the main run, is better than a remedy of part 1 where both
    intervals of the difference, over songs and over artists, are above zero. The remedies help the competition if they lift it
    in the same way.
 S2 A setting travels to a collection if the rule with the setting of the lyrics loses less than 0.01 against the same rule with
    the setting of the collection, the whole interval over texts. Read for the three rules, in words, characters, meaning and
    joined, with the crowd as it is.
 S3 The competition is better or worse than a simple rule with the setting of the lyrics where both intervals are on the same
    side of zero, level where both lie within 0.01 of zero, otherwise not separated. Like is compared with like: both with the
    crowd as it is, or both with an even crowd.
 S4 The ridge of an even crowd makes no difference if both intervals of the difference between the two ridges lie within 0.01 of
    zero.

CHANGED ON 1 JANUARY 2027, after the results of 31 December 2026 had been read. The rules S1 to S4 stay as they are.
 (a) Who is known. In poems, ci and songshi all other texts had been known, and the even crowd counted the text in question for its author.
     That helps a power of the strengths far more than the competition: a small power credits texts of equal weight, so a text was drawn to
     the authors with as many texts as its own author has. A reader of the manuscript showed it on invented texts. Now four folds are known
     and the fifth is attributed, with either crowd, and the results are those of folds 1 to 4 as before.
 (b) The power for a text outside the patterns (forum, and now the poems). The exponents of the lyrics were found with the text in
     question in the crowd. Without it a small power rebuilds the known texts to the letter and is hardly a whitening. Now each text in
     question stands in the crowd by itself, with the mean weight of the known texts, whoever wrote it (with_the_text_in_the_crowd). The
     mean it has to be: a small power credits texts of equal weight above all. In an even crowd the known texts weigh 0.2 to 0.3 on
     average, and with the weight one, as we had planned it at first, every text would have been drawn to the authors with few texts. A
     language model that read the programs independently showed it on invented texts before this run. To a ridge neither the weight nor the place of the
     text makes a difference. For the rule that drops the strongest patterns the text stays outside, as before; on the lyrics and in the
     news it is inside, which on invented texts serves this rule less well, above all where many patterns are dropped.
 (c) The competition in an even crowd is also read against the simple rules with the crowd as it is, by rule S3: the crowd that suits the
     competition against the crowd that suits the power.
 (d) The setting of a collection itself ("own setting") had been the one that is best over texts, for every description alone. Now there is a
     second one that is best over authors, and for the joined score the settings of the three descriptions are chosen together, every
     combination being scored on the first fold. S2 reads the interval over texts against the first. S3 reads the interval over texts
     against the first and the interval over authors against the second.
 (e) On the lyrics a rule may now be switched off (no pattern dropped, the power 1), as it could be here
     (src/competing_exemplars_controls_v3.py). Before, one pattern was always dropped for meaning, although nothing dropped was better.
 (f) S3 is also read against the rules with the own settings of a collection in the same crowd, which had been missing. A language model
     that read the programs independently pointed out that most cases of "better" rest on a setting that was found on other texts.
 (g) For the joined score the settings of the lyrics are those that were chosen for every description alone. One more row has the three that
     were chosen together there (part 5 of the controls), once for either mean; S3 then reads the interval over texts against the three for the mean
     over songs and the interval over authors against the three for the mean over artists. For a description alone there is one setting of the
     lyrics, the one for the mean over songs.
 (h) The ridge of the competition is tried up to 300, and once more at 100,000, where it is the cosine for all practical purposes, so that its
     range ends by itself, too; before, the largest value, 30, had been the best for words in all three collections of poems.
 (i) The competition with the crowd as it is is also read against the simple rules in an even crowd, by rule S3. In the results of 31 December
     the joined score had its highest mean over authors with the crowd as it is under the competition and in an even crowd under the power, in
     all three collections of poems (there the text in question still counted for its author).
 (j) The method has one constant for all three descriptions. So for the joined score there is one more row for each of the two simple rules: one
     setting for all three descriptions, the one that is best for the joined score on the development songs of the lyrics (part 6 of the
     controls), once for either mean and read as in (g). A language model that had read the manuscript as a referee asked for it. These rows, and
     those of (g), are also read across the two crowds.
The notes (a) to (i) were published at 12:33 on 1 January 2027 and (j) in the evening of that day, when no result of the new run was there. Seen by
then, from trials on the way: words of the ci, setting of the lyrics, MRR over texts / mean over authors: with the crowd as it is, power 0.323 /
0.207, competition 0.273 / 0.200; in an even crowd, competition 0.372 / 0.217. Forum, setting of the lyrics, same topic / other topic:
characters, power 0.541 / 0.178 (0.423 / 0.135 in the first run), words, same topic, 0.579 (0.564). Nothing of the power in an even crowd with
the mean weight.

    CHINESE_RAP_CORPUS=v3 python src/competing_exemplars_simple_rules.py --private-root <root> --root <folder of the archives>

The result file is written after every collection; with --only the parts that stand in it already are kept ("lyrics" is part 1).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy import linalg, sparse

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from competing_exemplars import author_scores, compete, even_weights, members_of, reciprocal_ranks, zscore_rows  # noqa: E402
from competing_exemplars_public import BANDS, SPACES, describe, figures, subtracted, tasks_of  # noqa: E402
from competing_exemplars_trained_together_v3 import chosen_together  # noqa: E402
from competing_exemplars_trained_v3 import by_aim  # noqa: E402
from competing_exemplars_v3 import DEVELOPMENT_FOLD, above, compare, cosines, cosines_in_portions, summary, wrong_authors_by_size  # noqa: E402
from corpus_v3 import V3_CONTENT_SHA256  # noqa: E402
from public_corpora import collection  # noqa: E402

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

OUT = ROOT / "results" / "retrieval-v3" / "competing_exemplars_simple_rules.json"
CONTROLS, LIMITS = OUT.with_name("competing_exemplars_controls.json"), OUT.with_name("competing_exemplars_limits.json")
SHARES = (0.5, 0.2, 0.1, 0.05, 0.02, 0.01)
DROP, POWER = (0, 1, 3, 10, 30, 100, 300), (0.01, 0.03, 0.1, 0.25, 0.5, 0.75, 1.0)
COSINE = 1e5                                                                # so large a ridge leaves the cosine
RIDGES = (0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0, COSINE)
DROPPED, FLAT, OURS = "strongest patterns dropped", "power", "competition"
RULES = (DROPPED, FLAT, OURS)
GRIDS = {DROPPED: DROP, FLAT: POWER, OURS: RIDGES}
OFF = (0, 1.0, COSINE)                                                      # nothing dropped, the power 1, the cosine: there a range ends by itself
ACROSS = {("even", "as it is"): "competition_in_an_even_crowd_minus_simple_rule_with_the_crowd_as_it_is",
          ("as it is", "even"): "competition_with_the_crowd_as_it_is_minus_simple_rule_in_an_even_crowd"}
OWN = {"songs": ", own setting", "artists": ", own setting for the mean over authors"}      # the collection's own, for the mean over texts and for the other
LYRICS, COLLECTIONS = "lyrics", ("news", "forum", "poems", "ci", "songshi")
TOGETHER = ", settings of the lyrics chosen together"                          # for the joined score
ONE = ", one setting of the lyrics for everything"                             # for the joined score, the same in all three descriptions
OTHER = ", for the mean over artists"                                          # the same two, chosen for the other mean
BESIDE = {OWN["songs"]: OWN["artists"], TOGETHER: TOGETHER + OTHER, ONE: ONE + OTHER}       # read over texts against the first, over authors against the second
PORTION = 500
MARGIN = 0.01


# ------------------------------------------------------------------ part 1: common words
def rarity(X):
    """In how many texts every column stands, and the weight that the TF-IDF of this project gives it."""
    n, there = X.shape[0], np.bincount(X.indices, minlength=X.shape[1])
    return n, there, np.log((1.0 + n) / (1.0 + there)) + 1.0


def reweighted(X, factor):
    """Every column multiplied by its factor, every row brought back to length one."""
    Y = (X.astype(np.float64) @ sparse.diags(factor)).tocsr()
    Y.eliminate_zeros()
    length = np.sqrt(np.asarray(Y.multiply(Y).sum(1)).ravel())
    return (sparse.diags(1.0 / np.maximum(length, 1e-12)) @ Y).tocsr()


def no_floor(X):
    n, there, now = rarity(X)
    return reweighted(X, np.log(n / np.maximum(there, 1)) / now)


def common_dropped(X, share):
    n, there, _ = rarity(X)
    return reweighted(X, (there <= share * n).astype(float))


# ------------------------------------------------------------------ part 2: rules that change the strength of the patterns
def strengths(rule, setting, v):
    """The new strength of every pattern, the strongest first."""
    there = v > 1e-6 * v[0]
    if rule == DROPPED:
        return np.where(there & (np.arange(len(v)) >= setting), v, 0.0)
    if rule == FLAT:
        return np.where(there, np.maximum(v, 1e-12) ** setting, 0.0)
    return v / (v + setting)


def patterns_of(K=None, X=None):
    """Strengths and patterns, the strongest first: from the similarities, or from vectors with fewer columns than rows."""
    if X is not None:
        U, s, _ = linalg.svd(X, full_matrices=False, check_finite=False, overwrite_a=True)
        return s ** 2, U
    v, U = linalg.eigh(K, check_finite=False, overwrite_a=True, driver="evd")
    return np.maximum(v[::-1], 0.0), U[:, ::-1]


def scores_from_patterns(v, U, f, labels, groups, weights, L):
    """author_scores(unit_diagonal(U diag(f) U'), ...) without writing that matrix down."""
    d = np.sqrt(np.maximum((U ** 2) @ f, 1e-12))
    w = weights / d                                                            # the lengths of the texts move into the weights
    W = np.zeros((len(labels), L), U.dtype)
    W[np.arange(len(labels)), labels] = w
    P = U.T @ W
    credit = np.asarray(U @ (f[:, None] * P).astype(U.dtype), dtype=np.float64)
    quad, mass = np.einsum("l,la->a", f, np.asarray(P, np.float64) ** 2), np.bincount(labels, weights=weights, minlength=L)
    square, count, before = np.tile(quad, (len(labels), 1)), np.tile(mass, (len(labels), 1)), credit.copy()
    for m in members_of(groups):
        inner = (U[m] * f) @ U[m].T if len(m) > 1 else (d[m] ** 2)[:, None]
        for l in np.unique(labels[m]):
            own = labels[m] == l
            wo = w[m[own]]
            credit[m, l] -= inner[:, own] @ wo
            square[m, l] = quad[l] - 2.0 * float(wo @ before[m[own], l]) + float(wo @ inner[np.ix_(own, own)] @ wo)
            count[m, l] = mass[l] - weights[m[own]].sum()
    out = credit / np.sqrt(np.maximum(square, 1e-12)) / d[:, None]
    out[count < 1e-9] = -np.inf
    return out


def with_the_text_in_the_crowd(v, Z, exponent, step=0.2, low=-40.0, high=40.0):
    """Every strength to the power `exponent` (between 0 and 1) for texts outside the patterns, as if each of them stood in the crowd by
    itself, with the weight one. v: strengths of the patterns U of the known texts; Z: one row per text in question, its similarities to the
    known texts times U. Returns a matrix of the shape of Z; times U' it holds the credits of the known texts.
    For a text in question of the weight q call it with v / q and Z / sqrt(q): [[K, sqrt(q) k], [sqrt(q) k', q]] is q times
    [[K / q, k / sqrt(q)], [k' / sqrt(q), 1]], and the power of the factor is the same for all authors of a text.

    With the text in question the similarities are B = [[K, k], [k', 1]]. A power is a mixture of ridges,
        B^p = sin(pi p)/pi * integral of l^(p-1) B (B + l)^-1 dl,
    and with any ridge l the credits of the added text follow from the known texts alone: l (K + l)^-1 k / S(l), S(l) = 1 + l - k'(K + l)^-1 k.
    So with z = U'k they are U (z g), g(v) = sin(pi p)/pi * integral of l^p / ((v + l) S(l)) dl. The integral is a sum over t = ln l, which
    converges fast; its two ends are known in closed form."""
    there = v > 1e-6 * v[0]
    v = np.where(there, v, 1.0)
    part = np.where(there, Z ** 2, 0.0) / v                                    # what the patterns explain of the text
    rest = 1.0 - part.sum(1)
    rest = np.where(rest < 1e-6, 0.0, rest)                                    # nothing left: a copy, or a vector with fewer columns than texts
    t = np.arange(low, high + step / 2, step)
    ridge, width = np.exp(t), np.full(len(t), step)
    width[[0, -1]] /= 2
    S = rest[:, None] + ridge * (1.0 + part @ (1.0 / (v[:, None] + ridge)))
    g = (width * ridge ** (exponent + 1) / S) @ (1.0 / (ridge[:, None] + v)) + ridge[-1] ** (exponent - 1) / (1 - exponent)
    g += np.where(rest == 0, ridge[0] ** exponent / exponent / (1.0 + (part / v).sum(1)), 0.0)[:, None] / v
    return np.where(there, Z * g * np.sin(np.pi * exponent) / np.pi, 0.0)


def scores_of_strangers(v, U, f, K_qk, labels, groups, weights, L, queries, known, exponent=None, Z=None, weight=1.0):
    """The same when only the texts `known` make up the patterns and speak, and other texts are attributed. The length of a
    query does not change the order of its authors and is left alone. `exponent`: f is this power of the strengths, and every text in
    question stands in the crowd by itself, with the weight `weight` (with_the_text_in_the_crowd); the lengths of the known texts and of
    the authors are those without it. Z: K_qk @ U, where it is at hand."""
    d = np.sqrt(np.maximum((U ** 2) @ f, 1e-12))
    W = np.zeros((len(known), L))
    W[np.arange(len(known)), labels[known]] = weights[known] / d
    Z, factor = K_qk @ U if Z is None else Z, np.where(v > 1e-6 * v[0], f / np.maximum(v, 1e-12), 0.0)

    def read(rows, W, P):
        length, out = np.sqrt(np.maximum(np.einsum("l,la->a", f, P ** 2), 1e-12)), np.zeros((len(rows), L))
        for a in range(0, len(rows), PORTION):
            z = np.asarray(Z[rows[a:a + PORTION]], dtype=np.float64)
            out[a:a + PORTION] = (z * factor if exponent is None or exponent >= 1 else with_the_text_in_the_crowd(v / weight, z / np.sqrt(weight), exponent)) @ P / length
        out[:, ~W.any(0)] = -np.inf
        return out
    P = U.T @ W
    out = read(np.arange(len(queries)), W, P)
    for g in np.intersect1d(groups[queries], groups[known]):                   # near-copies of a query do not speak
        near, silent = np.flatnonzero(groups[known] == g), W.copy()
        silent[near] = 0.0
        rows = np.flatnonzero(groups[queries] == g)
        out[rows] = read(rows, silent, P - U[near].T @ W[near])
    return out


def settings_of_the_lyrics():
    """What the development songs chose for the two simple rules."""
    controls, main_run = (json.loads(p.read_text(encoding="utf-8")) for p in (CONTROLS, CONTROLS.with_name("competing_exemplars.json")))
    if controls["corpus"]["songs"] != main_run["corpus"]["songs"] or "one_setting_for_everything" not in controls:
        raise SystemExit("the settings belong to another state of the lyrics or of the program: run competing_exemplars_controls_v3.py first")
    chosen, out = controls["other_corrections"], {(OURS, s): 1.0 for s in SPACES}
    for s in SPACES:
        note = chosen[s]["settings_chosen_on_fold_0"]
        out[DROPPED, s], out[FLAT, s] = int(note[DROPPED]["setting"]), float(note[FLAT]["setting"])
    out["joined"] = {}
    for aim, tail in (("songs", ""), ("artists", OTHER)):
        together, one = controls["a_setting_for_either_mean"]["joined"][aim]["settings"], controls["one_setting_for_everything"][aim]["settings"]
        out["joined"] |= {TOGETHER + tail: {rule: together[rule] for rule in (DROPPED, FLAT)}, ONE + tail: {rule: dict.fromkeys(SPACES, one[rule]) for rule in (DROPPED, FLAT)}}
    return out


def crowds_of(labels, known):
    """The crowd as it is, and an even one where authors differ in the number of their known texts."""
    even = np.ones(len(labels))
    even[known] = even_weights(labels[known])
    return {"as it is": np.ones(len(labels))} | ({} if (even[known] == 1).all() else {"even": even})


def rounds_of(c, queries, support):
    """[(places of the texts attributed, texts known)]. Where all texts may speak and an even crowd differs from the crowd as it is, four
    folds are known and the fifth is attributed, so that no limit can count the text in question. Else as in the main runs."""
    known = np.flatnonzero(support)
    if support.all() and "even" in crowds_of(c["labels"], known):
        return [(np.flatnonzero(c["fold"] == k), np.flatnonzero(c["fold"] != k)) for k in np.unique(c["fold"])]
    return [(np.arange(len(queries)), known)]


def standardised(scores):
    """Within every text mean zero and standard deviation one. Where a setting leaves nothing of the patterns, all authors are equal: zero."""
    with np.errstate(invalid="ignore"):
        z = zscore_rows(scores.astype(np.float64))
    return np.where(np.isnan(z), 0.0, z)


def own_settings(tried, truth, develop, L):
    """tried: description -> {setting: scores} of one rule. The settings that are best on the texts `develop`, for the mean over texts ("songs")
    and for the mean over authors ("artists"): for every description alone, and for the joined score the three together. Returns
    {(description or "joined", aim): reciprocal ranks} and a note for the JSON."""
    grid, rr, note = list(next(iter(tried.values()))), {}, {}
    ends = [x for x in (grid[0], grid[-1]) if x not in OFF]
    for s, of in tried.items():
        figure = {x: by_aim(reciprocal_ranks(y[develop], truth[develop]), truth[develop], L) for x, y in of.items()}
        best = {aim: max(grid, key=lambda x: figure[x][aim]) for aim in OWN}
        rr |= {(s, aim): reciprocal_ranks(of[best[aim]], truth) for aim in OWN}
        note[s] = {"own": best["songs"], "own_is_the_first_or_last_tried": best["songs"] in ends,
                   "own_for_the_mean_over_authors": best["artists"], "own_for_the_mean_over_authors_is_the_first_or_last_tried": best["artists"] in ends,
                   "first_fold": {f"{x:g}": v["songs"] for x, v in figure.items()}, "first_fold_mean_over_authors": {f"{x:g}": v["artists"] for x, v in figure.items()}}
    best, count = chosen_together({s: {x: standardised(y[develop]).astype(np.float32) for x, y in of.items()} for s, of in tried.items()}, truth[develop], L)
    for aim, (some, _) in best.items():
        rr["joined", aim] = reciprocal_ranks(sum(standardised(tried[s][x]) for s, x in some.items()), truth)
    note["joined"] = {"own": best["songs"][0], "own_for_the_mean_over_authors": best["artists"][0], "combinations_tried": count,
                      "first_fold": best["songs"][1], "first_fold_mean_over_authors": best["artists"][1]}
    return rr, note


def task(X, c, queries, support, develop, lyrics, clock, name):
    """All rules in all descriptions of one question."""
    labels, groups, weights, L = c["labels"], c["groups"], c["weights"], c["label_count"]
    truth, scores, own_ridge, rounds, everything = labels[queries], {}, {}, rounds_of(c, queries, support), {}
    crowds = list(crowds_of(labels, np.flatnonzero(support)))
    for space in SPACES:
        dense = not sparse.issparse(X[space])
        K = cosines_in_portions(X[space])
        tried, average = everything.setdefault(space, {}), []

        def keep(key, at, x, tried=tried):
            tried.setdefault(key, np.zeros((len(queries), L), np.float32))[at] = x
        for rule, change in (("cosine", lambda A: A), ("average text subtracted", subtracted)):
            A = change(K)
            for at, known in rounds:
                keep((rule, "as it is"), at, author_scores(A, labels, groups, weights, L, queries[at], np.isin(np.arange(len(labels)), known)))
            scores[space, rule, "as it is"] = tried.pop((rule, "as it is"))
            del A
        for number, (at, known) in enumerate(rounds):
            whole = len(known) == len(labels)                                  # the text in question stands among the others
            for crowd, count in crowds_of(labels, known).items():
                root = np.sqrt(count)[known]
                if dense and len(known) > X[space].shape[1]:
                    v, U = patterns_of(X=np.asarray(X[space], np.float64)[known] * root[:, None])
                else:
                    A = np.array(K if whole else K[np.ix_(known, known)], dtype=np.float64)
                    A *= root[:, None]
                    A *= root[None, :]
                    v, U = patterns_of(A)
                    del A
                if whole:
                    U = U.astype(np.float32)
                near = None if whole else K[np.ix_(queries[at], known)] * root
                Z, weight = None if whole else near @ U, float(count[known].mean())

                def scored(rule, setting):
                    f = strengths(rule, setting, v)
                    if whole:
                        return scores_from_patterns(v, U, f, labels, groups, weights, L)
                    return scores_of_strangers(v, U, f, near, labels, groups, weights, L, queries[at], known, setting if rule == FLAT else None, Z, weight)
                for rule, grid in GRIDS.items():
                    for s in grid:
                        keep((rule, crowd, s), at, scored(rule, s))
                if crowd == "even":
                    average.append(weight)
                    keep((OURS, crowd, "average"), at, scored(OURS, weight))
                del v, U, Z, near
                clock(f"{name}, {space}, crowd {crowd}, round {number + 1} of {len(rounds)}")
        if average:
            own_ridge[space] = round(float(np.mean(average)), 4)
            scores[space, OURS + ", ridge at the average", "even"] = tried[OURS, "even", "average"]
        del K
    seen, rr = {}, {}
    for crowd in crowds:
        for rule, grid in GRIDS.items():
            scores |= {(s, rule, crowd): everything[s][rule, crowd, lyrics[rule, s]] for s in SPACES}
            own, note = own_settings({s: {x: everything[s][rule, crowd, x] for x in grid} for s in SPACES}, truth, develop, L)
            rr |= {f"{s}/{rule}{OWN[aim]}/{crowd}": x for (s, aim), x in own.items()}
            seen |= {f"{s}/{rule}/{crowd}": ({"of_the_lyrics": lyrics[rule, s]} if s in SPACES else {}) | x for s, x in note.items()}
        for how, of in lyrics["joined"].items():
            for rule, some in of.items():
                rr[f"joined/{rule}{how}/{crowd}"] = reciprocal_ranks(sum(standardised(everything[s][rule, crowd, some[s]]) for s in SPACES), truth)
                seen[f"joined/{rule}/{crowd}"]["of_the_lyrics" + how] = some
    everything.clear()
    for rule, crowd in {(r, k) for _, r, k in scores}:
        scores["joined", rule, crowd] = sum(zscore_rows(scores[s, rule, crowd].astype(np.float64)) for s in SPACES)
    test, sizes = ~develop, np.bincount(labels[support], minlength=L)
    rr |= {f"{s}/{r}/{k}": reciprocal_ranks(x, truth) for (s, r, k), x in scores.items()}
    every, kinds = (*SPACES, "joined"), crowds
    travel = [(f"{s}/{r}/{k}", f"{s}/{r}{own}/{k}") for k in kinds for r in RULES for own in OWN.values() for s in every]
    against = [(f"{s}/{OURS}/{k}", f"{s}/{r}{own}/{k}") for k in kinds for r in (DROPPED, FLAT) for own in ("", *OWN.values()) for s in every]
    against += [(f"joined/{OURS}/{k}", f"joined/{r}{how}/{k}") for k in kinds for how, of in lyrics["joined"].items() for r in of]
    against += [(f"{s}/{OURS}/{k}", f"{s}/average text subtracted/as it is") for k in kinds for s in every]
    ridge = [(f"{s}/{OURS}, ridge at the average/even", f"{s}/{OURS}/even") for s in every] if own_ridge else []

    def table(pairs):
        return compare(rr, pairs, groups[queries], test, truth, L)
    block = {"attributed": int(test.sum()), "authors": L,
             "known": "four folds, the fifth attributed" if len(rounds) > 1 else "all other texts" if support.all() else "other texts than those attributed",
             "settings": seen,
             "systems": {k: figures(x[test], truth[test], L, sizes) for k, x in sorted(rr.items())},
             "setting_of_the_lyrics_minus_own_setting": table(travel), "competition_minus_simple_rule": table(against)}
    if own_ridge:
        block["ridge_at_the_average_of_an_even_crowd"] = {"ridge": own_ridge, "minus_ridge_1": table(ridge)}
        for (ours, theirs), key in ACROSS.items():
            block[key] = table([(f"{s}/{OURS}/{ours}", f"{s}/{r}{own}/{theirs}") for r in (DROPPED, FLAT) for own in ("", *OWN.values()) for s in every]
                               + [(f"joined/{OURS}/{ours}", f"joined/{r}{how}/{theirs}") for how, of in lyrics["joined"].items() for r in of])
    if sizes.min() < 20 <= sizes.max():
        size = sizes[truth]
        shown = [k for k in sorted(rr) if "own setting" not in k and "ridge at" not in k and OTHER not in k]
        block["by_number_of_texts"] = {band: {"authors": int(((sizes >= lo) & (sizes <= hi)).sum()), "attributed": int(m.sum())} |
                                       {k: round(float(rr[k][m].mean()), 4) for k in shown}
                                       for band, lo, hi in BANDS for m in [test & (size >= lo) & (size <= hi)] if m.any()}
        block["wrong_authors_by_number_of_texts"] = {f"{s}/{r}/{k}": wrong_authors_by_size(x[test], truth[test], sizes, BANDS)
                                                     for (s, r, k), x in scores.items() if f"{s}/{r}/{k}" in shown}
    return block


# ------------------------------------------------------------------ reading
def both(row):
    return (*row["ci95"], *row["artist_mean_ci95"])


def side(row):
    lo1, hi1, lo2, hi2 = both(row)
    if min(lo1, lo2) > 0:
        return "better"
    if max(hi1, hi2) < 0:
        return "worse"
    return "level" if max(abs(x) for x in both(row)) < MARGIN else "not separated"


def lyrics_part(private_root, clock):
    from competing_exemplars_v3 import load_spaces
    d, K, folder = load_spaces(private_root)
    labels, groups, weights, L, fold = d["labels"], d["groups"], d["weights"], d["label_count"], d["fold"]
    test, develop = fold != DEVELOPMENT_FOLD, fold == DEVELOPMENT_FOLD
    small, out = np.bincount(labels, minlength=L)[labels] < 20, {}
    del K["meaning"]
    for space in ("words", "characters"):
        X = sparse.load_npz(folder / f"X_{space}.npz").tocsr()
        rr, note = {}, {}

        def add(name, A):
            for reader, S in (("cosine", A), ("competition", compete(A))):
                rr[f"{name}/{reader}"] = reciprocal_ranks(author_scores(S, labels, groups, weights, L), labels)
        add("weights of the main run", K.pop(space))
        add("no floor", cosines(no_floor(X)))
        clock(f"{space}: no floor")
        for share in SHARES:
            add(f"common dropped, {share:g}", cosines(common_dropped(X, share)))
            clock(f"{space}: without what stands in more than {share:.0%} of the songs")
        n, there, _ = rarity(X)
        for reader in ("cosine", "competition"):
            seen = {f"{s:g}": round(float(rr[f"common dropped, {s:g}/{reader}"][develop].mean()), 4) for s in SHARES}
            best = max(seen, key=seen.get)
            rr[f"common dropped/{reader}"] = rr[f"common dropped, {best}/{reader}"]
            note[reader] = {"share": float(best), "features_left_out": int((there > float(best) * n).sum()), "development_mrr": seen}
        names = [f"{a}/{b}" for a in ("weights of the main run", "no floor", "common dropped") for b in ("cosine", "competition")]
        ours = "weights of the main run/competition"
        pairs = [(ours, f"{a}/cosine") for a in ("no floor", "common dropped")] + [(f"{a}/competition", ours) for a in ("no floor", "common dropped")]
        out[space] = {"systems": {k: summary(rr[k][test], labels[test], L, weights[test], small[test]) for k in names},
                      "common_dropped": note, "differences": compare(rr, pairs, groups, test, labels, L)}
    return {"corpus": {"content_sha256": V3_CONTENT_SHA256, "songs": len(labels), "artists": L}, "test_songs": int(test.sum())} | out


def reading(first, tasks):
    def sides(rows):
        at, out = {(r["system"], r["minus"]): r for r in rows}, {}
        for (system, minus), r in at.items():
            (s, _, crowd), rule = system.split("/"), minus.split("/")[1]
            if rule.endswith(tuple(BESIDE.values())):
                continue
            for first, second in BESIDE.items():                               # over texts against the setting for that mean, over authors against the other one
                if rule.endswith(first):
                    r = {"ci95": r["ci95"], "artist_mean_ci95": at[system, minus.replace(first, second)]["artist_mean_ci95"]}
            out[f"{crowd}, {rule}, {s}"] = side(r)
        return out
    lyrics = {
        "S1_competition_better_than": {s: {r["minus"].split("/")[0]: above(r) for r in first[s]["differences"] if r["minus"].endswith("/cosine")} for s in ("words", "characters")},
        "S1_remedy_helps_the_competition": {s: {r["system"].split("/")[0]: above(r) for r in first[s]["differences"] if r["system"].split("/")[0] != "weights of the main run"}
                                            for s in ("words", "characters")}} if first else {}
    unlike = {"S3_competition_in_an_even_crowd_against_rules_with_the_crowd_as_it_is": ACROSS["even", "as it is"],
              "S3_competition_with_the_crowd_as_it_is_against_rules_in_an_even_crowd": ACROSS["as it is", "even"]}
    return lyrics | {
        "S2_setting_of_the_lyrics_travels": {rule: {t: [r["system"].split("/")[0] for r in b["setting_of_the_lyrics_minus_own_setting"]
                                                         if r["system"].split("/")[1:] == [rule, "as it is"] and r["minus"].split("/")[1] == rule + OWN["songs"]
                                                         and r["ci95"][0] > -MARGIN] for t, b in tasks.items()} for rule in RULES},
        "S3_competition_is": {t: sides(b["competition_minus_simple_rule"]) for t, b in tasks.items()},
        **{name: {t: sides(b[key]) for t, b in tasks.items() if key in b} for name, key in unlike.items()},
        "S4_ridge_of_an_even_crowd_makes_no_difference": {t: {r["system"].split("/")[0]: max(abs(x) for x in both(r)) < MARGIN
                                                              for r in b["ridge_at_the_average_of_an_even_crowd"]["minus_ridge_1"]}
                                                          for t, b in tasks.items() if "ridge_at_the_average_of_an_even_crowd" in b}}


def same_as_elsewhere(tasks):
    """The competition with four folds known against src/competing_exemplars_limits.py, both crowds: the largest difference."""
    there = json.loads(LIMITS.read_text(encoding="utf-8"))["collections"]
    return {t: round(max(abs(b["systems"][f"{s}/{OURS}/{crowd}"][what] - there[t]["systems"][f"{s}/{rule}"][what])
                         for s in (*SPACES, "joined") for crowd, rule in (("as it is", "no limit"), ("even", "median")) for what in ("mrr", "author_mean_mrr")), 4)
            for t, b in tasks.items() if t in there and b.get("known", "").startswith("four folds")}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--private-root", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--only", nargs="*", default=(LYRICS, *COLLECTIONS))
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    before = json.loads(args.out.read_text(encoding="utf-8")) if args.out.is_file() and set(args.only) != {LYRICS, *COLLECTIONS} else {}
    started, first, tasks = time.time(), before.get("part_1_common_words"), before.get("part_2_and_3_public_collections", {})
    args.out.parent.mkdir(parents=True, exist_ok=True)

    def clock(what):
        print(f"  {time.time() - started:6.0f}s  {what}", flush=True)

    def write():
        payload = {"arm": "competing exemplars: everyday remedies on the lyrics, and simple rules with the settings of the lyrics on public collections",
                   "part_1_common_words": first, "part_2_and_3_public_collections": tasks, "margin": MARGIN, "verdict": reading(first, tasks),
                   "largest_difference_to_the_comparison_of_limits": same_as_elsewhere(tasks),
                   "privacy": "Aggregate scores; no text, title or name of a song, a poem or an author.",
                   "minutes": round(before.get("minutes", 0.0) + (time.time() - started) / 60, 2)}
        args.out.write_bytes((json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
        return payload
    lyrics = settings_of_the_lyrics()                                          # first: nothing is calculated for a file of the controls that does not fit
    if LYRICS in args.only:
        first = lyrics_part(args.private_root.resolve(), clock)
    for name in (n for n in args.only if n != LYRICS):
        c = collection(args.root.resolve(), name)
        X = describe(args.root.resolve(), name, c["texts"])
        for what, (queries, support, develop) in tasks_of(c).items():
            tasks[name + what] = task(X, c, queries, support, develop, lyrics, clock, name + what)
            write()
        del c, X
    payload = write()
    verdict = payload["verdict"]
    for s in ("words", "characters") if first else ():
        for k, x in first[s]["systems"].items():
            print(f"   {s:10s} {k:40s} {x['mrr']:.4f} / {x['artist_mean_mrr']:.4f}")
    for t, b in tasks.items():
        print(t)
        for k, x in b["systems"].items():
            if k.startswith(("joined", "words")):
                print(f"   {k:70s} {x['mrr']:.4f} / {x['author_mean_mrr']:.4f}")
    print(json.dumps(verdict, indent=1))
    print(f"wrote {args.out.name} in {payload['minutes']} min")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
