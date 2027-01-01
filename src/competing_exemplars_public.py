#!/usr/bin/env python3
"""Does the method carry over? The recipe of the lyrics on four public collections, with nothing changed.

The collections and what is taken off their texts are described in src/public_corpora.py. Words, runs of characters and
BGE-M3 vectors are made by the functions used for the lyrics, the ridge is 1, words + characters + meaning are joined in the
same way. No score had been computed on these collections when the rules P1 to P4 below were written. Texts of the first fold
set the rivals' settings; the numbers of parts 1 and 4 are from the other texts.

THIS IS THE LAST OF FOUR RUNS. The first one (results/retrieval-v3/competing_exemplars_public_first_run.json, 30 December 2026) was
read before two things were changed, and it stays on record; the second one (30 December 2026) before the third point below, the
third one (1 January 2027) before the fourth.
 1. Who competes. In the forum, in the comparison with trained classifiers and in part 2, the texts to be attributed competed as
    well, although nobody may know whose they are. Such silent texts by candidates take credit from the known texts of their own
    authors, and it is lost (src/competing_exemplars.py, "Who competes?"; shown on invented texts in
    tests/test_competing_exemplars.py). Now only the known texts compete there. Poems, ci and news under "not trained" and part 3
    were right and do not change.
 2. An even crowd. In the two collections of poems the competition found the rare poets far better and the prolific ones worse,
    because the hundreds of poems of one author compete with each other. The even crowd (src/competing_exemplars.py) was worked
    out on the ci of the first fold and on the development songs, after the first run had been read, and is reported as a rule
    of its own beside the competition as used for the lyrics. In news and forum everybody has equally many texts, and the two
    are the same. Two collections that nobody had looked at test it: src/competing_exemplars_fresh.py.
 3. The limit of an even crowd. In the second run it counted, for poems and ci under "not trained", the text in question for its
    author, which tells a little about the answer (rule E1 in src/competing_exemplars_strict_limit.py). Since 1 January 2027 only the
    other texts are counted, and the text in question takes part with the weight one (scores_with_an_even_crowd in
    src/competing_exemplars.py). The rules are read as they were written.
 4. Intervals from 100,000 resamples instead of 2,000, and a noise correction that may also take nothing off. In part 2 its share had been
    the one of part 1, where everybody is known from about a hundred texts and the share makes no difference. Now it is chosen in the
    design of part 2. In part 1 a second share is chosen for the mean over authors. And of texts that share a leakage group without being
    copies the noise correction now takes off less (private_part in src/text_baselines_v3.py).
The trained classifiers are tried with C up to 10 and ridges down to 0.03, and the ends of these ranges are often the best values.
src/competing_exemplars_public_trained.py searches further: rule P4 is to be read there. In part 3, C = 1 is fixed and not chosen.

PART 1, THE SAME QUESTION. poems, ci, news: whose text is this, given all other texts outside its leakage group? forum: ten
posts of each of 400 authors are attributed twice, once with ten earlier posts of everybody on the topic of these posts, once
with ten posts of everybody on another topic.
  not trained   cosine; the average text subtracted; the noise-corrected average; the competition; the same with an even crowd
  trained       linear support vector machines and the ridge classifier, one decision per author. They need texts to learn
                from: four folds are known, the fifth is attributed; for the comparison the competition then knows the same four.
Next to it stand, for every description, the two numbers of the account in src/competing_exemplars_size_v3.py (c, what texts by
different authors share, and a, what those of one author share beyond it), estimated on the first fold, and the number of
known texts beyond which every further one lowers the score of the right author, sqrt(e (e + 1)) / a with e = 1 - c - a.
Where authors differ in the number of their texts: is size favoured? Which share of the other wrong authors is a wrong author
ahead of, by the number of texts (one half: no favour).

PART 2, ONE AUTHOR, FEW TEXTS OR MANY. The news has 100 texts of everybody, at least 73 of them without a near-copy among the
others, so here the size of a catalogue can be set by us. The same 20 texts of every journalist are attributed five times: the
journalist is known from 5, 10, 20, 30 and 50 other texts, while ten journalists are known from each of these numbers at any
time. Reference: everybody known from 23, the same total. Four random draws, one text per leakage group. Also counted: who
receives the wrong first places. The share that the noise correction takes off is the best one where texts of the first fold are
attributed and the journalists are known from as many texts of the other folds.

PART 3, THE PUBLISHED DIVISION of the news (50 texts to learn from and 50 to attribute for everyone), so that the accuracy can
be set beside published ones. Nothing is learned from the texts to be attributed, not even the rarity of words, and they are
not in the crowd. Once on the texts as published, once without the closing lines of the newsrooms.

PART 4, MORE CANDIDATES. forum: 50, 100, 200 or all 400 authors to choose from, twenty random draws.

READING RULES, fixed before the run.
 P1 the method carries over to a collection, in one description of its texts, if competition minus cosine is above zero,
    both intervals (leakage groups resampled, authors resampled);
 P2 the size of a catalogue matters less after the competition if the advantage of 50 known texts over 5 is smaller than for
    the cosine, and it matters less than for the noise-corrected average likewise; interval over authors;
 P3 the gain is not only a matter of size if it is above zero, interval over authors, when everybody is known from 23 texts;
 P4 trained classifiers do better, or worse, in a collection where both intervals of the difference are on one side of zero.
Added for the second run, after the development texts had been explored and before the test texts were scored with the even crowd:
 P5 an even crowd repairs the competition where catalogues are uneven (poems, ci) if it is above the crowd as it is over texts,
    the whole interval, and loses less than 0.01 over authors, the whole interval; and it is worth having there if it is above
    the cosine, both intervals. Read for words, characters, meaning and joined.

    python src/competing_exemplars_public.py --root <folder of the archives> --stage embed     (GPU, once)
    python src/competing_exemplars_public.py --root <folder of the archives>
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy import sparse

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from competing_exemplars import (  # noqa: E402
    author_scores, author_sums, compete, compete_with_crowd, even_weights, reciprocal_ranks, scores_of_the_known, scores_with_an_even_crowd,
    unit_diagonal, zscore_rows)
from competing_exemplars_size_v3 import three_numbers  # noqa: E402
from competing_exemplars_trained_v3 import AIMS, by_aim, choose, fit_svm, fit_svm_on_similarities, ridge_classifier  # noqa: E402
from competing_exemplars_v3 import (  # noqa: E402
    above, artist_means, character_vectors, compare, cosines, ends, intervals, into_words, word_vectors, wrong_authors_by_size)
from lyrics_as_sung_v3 import digest, fold as one_form, plain, run_together  # noqa: E402
from public_corpora import FILES, FIRST_FOUR, SEED, archive, collection, news  # noqa: E402
from text_baselines_v3 import TAKEN_OFF, noise_corrected, own_part_of_a_song, private_part  # noqa: E402

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

OUT = ROOT / "results" / "retrieval-v3" / "competing_exemplars_public.json"
SPACES = ("words", "characters", "meaning")
RIDGES = (0.03, 0.1, 0.3, 1.0, 3.0, 10.0)
SVM_C = (0.1, 1.0, 10.0)
BANDS = (("5-9", 5, 9), ("10-19", 10, 19), ("20-49", 20, 49), ("50-99", 50, 99), ("100 or more", 100, 10**9))
SIZES, EVERYBODY, ASKED, DRAWS = (5, 10, 20, 30, 50), 23, 20, 4
CANDIDATES, CANDIDATE_DRAWS = (50, 100, 200), 20
EVEN = "competition, even crowd"
LIMIT = ("only known texts are counted, never the text in question; where it takes part in the crowd, it and its near-copies count one "
         "(since 1 January 2027; rule E1 in src/competing_exemplars_strict_limit.py)")
UNTRAINED = ("cosine", "average text subtracted", "noise-corrected average", "competition", EVEN)
LOSS = 0.01


# ------------------------------------------------------------------ the three descriptions of a text
def encoder_file(root: Path, name: str) -> Path:
    return root / "vectors" / f"{name}_bge-m3.npz"


def published_news(root: Path, as_published: bool):
    """Texts in one form, journalists and parts of the published division, nothing left out."""
    found = news(archive(root, "news")[0], as_published)
    return ([plain(one_form(t)) for t, _, _ in found], np.unique([a for _, a, _ in found], return_inverse=True)[1],
            np.asarray([f.startswith("C50train/") for _, _, f in found]))


def embed(root: Path, only) -> int:
    from embed_as_sung_v3 import ENCODERS, MARGIN, load_encoder, read_all
    make = {name: lambda name=name: collection(root, name)["texts"] for name in FILES} | {
        "news as published": lambda: published_news(root, True)[0], "news divided": lambda: published_news(root, False)[0]}
    todo = {name: read() for name, read in make.items() if not only or name in only}
    encode, tokenizer, info = load_encoder("bge-m3")
    for name, texts in todo.items():
        t = time.time()
        vectors, cut = read_all(encode, tokenizer, texts, ENCODERS["bge-m3"]["window"] - MARGIN)
        encoder_file(root, name).parent.mkdir(exist_ok=True)
        np.savez(encoder_file(root, name), vectors=vectors, info=json.dumps(info | {"texts_sha256": digest(texts), "read_in_pieces": cut}))
        print(f"{name}: {len(texts):,} texts, {cut} in pieces, {time.time() - t:.0f}s", flush=True)
    return 0


def meaning_vectors(root: Path, name: str, texts):
    f = encoder_file(root, name)
    if not f.is_file():
        raise SystemExit(f"{f.name} is missing: run with --stage embed first (GPU)")
    z = np.load(f)
    if json.loads(str(z["info"]))["texts_sha256"] != digest(texts):
        raise SystemExit(f"{f.name} belongs to other texts")
    return z["vectors"]


def describe(root: Path, name: str, texts, learn=None):
    """Vectors of every text in words, characters and meaning. `learn`: only these texts decide which words count and how rare
    they are."""
    out = {}
    for space, make, form in (("words", word_vectors, into_words(texts)), ("characters", character_vectors, [run_together(t) for t in texts])):
        if learn is None:
            out[space] = make(form)[0]
        else:
            _, v = make([form[i] for i in learn])
            out[space] = v.transform(form).tocsr()
    return out | {"meaning": meaning_vectors(root, name, texts)}


# ------------------------------------------------------------------ rules that are not trained
def subtracted(K):
    return unit_diagonal(K - K.mean(0)[None, :] - K.mean(1)[:, None] + K.mean())


def competitions(K, labels, groups, weights, L, queries, support):
    """The competition with the crowd as it is and with an even crowd. Only the texts that may speak take part; where that is every
    other text of the collection, the limits of an even crowd are worked out without the text in question."""
    if support.all():
        plain = author_scores(compete(K), labels, groups, weights, L, queries, support)
        return plain, plain if (even_weights(labels) == 1).all() else scores_with_an_even_crowd(K, labels, groups, weights, L, queries)
    known = np.flatnonzero(support)
    plain = scores_of_the_known(K, known, labels, groups, weights, L, queries)
    return plain, plain if (even_weights(labels[known]) == 1).all() else scores_of_the_known(K, known, labels, groups, weights, L, queries, even=True)


def untrained(K, labels, groups, weights, L, queries, support, develop, for_authors=None):
    """Scores of the five rules, and the share taken off by the noise correction with the best value on `develop`. The list `for_authors`
    receives the scores of this rule with the share that is best there for the mean over authors."""
    truth, known = labels[queries], np.flatnonzero(support)
    out = {"cosine": author_scores(K, labels, groups, weights, L, queries, support),
           "average text subtracted": author_scores(subtracted(K), labels, groups, weights, L, queries, support)}
    sums, own = author_sums(K, labels, groups, weights, L, queries, support), own_part_of_a_song(K, labels, groups, known)
    private = private_part(K, labels, groups, weights, L, own, queries, support)
    rr = {t: reciprocal_ranks(noise_corrected(*sums, private, t)[develop], truth[develop]) for t in TAKEN_OFF}
    tried, by_author = {t: float(x.mean()) for t, x in rr.items()}, {t: float(np.nanmean(artist_means(x, truth[develop], L))) for t, x in rr.items()}
    best, best_by_author = max(tried, key=tried.get), max(by_author, key=by_author.get)
    out["noise-corrected average"] = noise_corrected(*sums, private, best)
    if for_authors is not None:
        for_authors.append(noise_corrected(*sums, private, best_by_author))
    out["competition"], out[EVEN] = competitions(K, labels, groups, weights, L, queries, support)
    return out, {"taken_off": best, "taken_off_for_the_mean_over_authors": best_by_author, "development_mrr": {str(t): round(x, 4) for t, x in tried.items()},
                 "development_author_mean_mrr": {str(t): round(x, 4) for t, x in by_author.items()}, "own_part_of_a_text": round(own, 4)}


def figures(rr, labels, L, sizes=None):
    """MRR and share of right first places over texts, and MRR over authors; below 20 texts if there are such authors."""
    few = np.zeros(len(rr), bool) if sizes is None else sizes[labels] < 20
    return {"mrr": round(float(rr.mean()), 4), "recall_at_1": round(float((rr == 1).mean()), 4),
            "author_mean_mrr": round(float(np.nanmean(artist_means(rr, labels, L))), 4)} | (
           {"mrr_authors_with_fewer_than_20_texts": round(float(rr[few].mean()), 4)} if few.any() else {})


def account(K, labels, groups, texts, sizes):
    """c, a, e from the pairs among `texts`, and from how many known texts on a further one lowers the score of the right author."""
    c, a, e = three_numbers(K[np.ix_(texts, texts)], labels[texts], groups[texts])
    turn = float(np.sqrt(e * (e + 1.0)) / a)
    return {"c_shared": round(c, 5), "a_author": round(a, 5), "e_private": round(e, 5), "more_texts_lower_the_score_beyond": round(turn, 1),
            "authors_with_more_texts": int((sizes > turn).sum())}


# ------------------------------------------------------------------ part 1
def tasks_of(c):
    """name -> (texts to attribute, texts that may speak, which of the former only set the settings of rivals)."""
    if "use" not in c:
        everything = np.arange(len(c["labels"]))
        return {"": (everything, np.ones(len(everything), bool), c["fold"] == 0)}
    asked = np.flatnonzero(c["use"] == "asked")
    place = np.concatenate([np.arange(n) for n in np.bincount(c["labels"][asked])])
    return {f", {use}": (asked, c["use"] == use, place % 5 == 0) for use in ("same topic", "other topic")}


def trained(X, K, c, queries, support, develop, jobs, clock):
    """Ridge classifier and support vector machines in one description, the settings chosen on `develop` for either aim, and
    the competition that knows the same texts."""
    labels, weights, L, truth = c["labels"], c["weights"], c["label_count"], c["labels"][queries]
    if "use" in c:
        rounds = [(np.arange(len(queries)), np.flatnonzero(support))]
    else:                                                                  # the development fold first
        rounds = [(np.flatnonzero(c["fold"] == k), np.flatnonzero(c["fold"] != k)) for k in range(5)]
    out, note = {}, {}

    def filled(rule, which):
        scores = np.zeros((len(queries), L), np.float32)
        for at, train in which:
            scores[at] = rule(train, queries[at])
        return scores

    def tried_and_chosen(name, rule, settings):
        rr = {s: reciprocal_ranks(filled(lambda tr, q, s=s: rule(tr, q, s), rounds[:1])[develop], truth[develop]) for s in settings}
        best, note[name] = choose({s: by_aim(x, truth[develop], L) for s, x in rr.items()})
        for s in sorted(set(best.values())):
            scores = filled(lambda tr, q, s=s: rule(tr, q, s), rounds)
            out.update({f"{name}/{aim}": scores for aim in AIMS if best[aim] == s})
        clock(name)

    def svm(train, q, setting):                                              # the same classifiers either way; the quicker one
        if X.nnz / X.shape[0] > len(train) / 20:
            A, bias, _ = fit_svm_on_similarities(K[np.ix_(train, train)], labels[train], weights[train], L, setting[0], setting[1] == "balanced")
            return K[np.ix_(q, train)] @ A + bias
        coef, bias = fit_svm(X[train], labels[train], weights[train], L, setting[0], setting[1] == "balanced", jobs)
        return np.asarray(X[q] @ coef.T) + bias
    out["competition"] = filled(lambda tr, q: scores_of_the_known(K, tr, labels, c["groups"], weights, L, q), rounds)
    out[EVEN] = out["competition"] if all((even_weights(labels[tr]) == 1).all() for _, tr in rounds) else filled(
        lambda tr, q: scores_of_the_known(K, tr, labels, c["groups"], weights, L, q, even=True), rounds)
    tried_and_chosen("ridge classifier", lambda tr, q, lam: ridge_classifier(K, labels, weights, L, tr, q, lam)[0], RIDGES)
    if sparse.issparse(X):
        tried_and_chosen("support vector machine", svm, [(C, kind) for C in SVM_C for kind in ("plain", "balanced")])
    return out, note


def part_1(root, jobs, clock, names=FIRST_FOUR):
    results = {}
    for name in names:
        c = collection(root, name)
        X = describe(root, name, c["texts"])
        labels, groups, weights, L = c["labels"], c["groups"], c["weights"], c["label_count"]
        sizes = np.bincount(labels, minlength=L)
        free, learned, settings, law, for_authors = {}, {}, {}, {}, {}
        for space in SPACES:
            K = cosines(X[space])
            if "use" not in c:
                law[space] = account(K, labels, groups, np.flatnonzero(c["fold"] == 0), sizes)
            for task, (queries, support, develop) in tasks_of(c).items():
                scores, settings[space + task] = untrained(K, labels, groups, weights, L, queries, support, develop, for_authors.setdefault(task, []))
                free |= {(task, space, rule): x.astype(np.float32) for rule, x in scores.items()}
                clock(f"{name}{task}, {space}: not trained")
                scores, note = trained(X[space], K, c, queries, support, develop, jobs, lambda what: clock(f"{name}{task}, {space}: {what}"))
                learned |= {(task, space, rule): x for rule, x in scores.items()}
                settings[f"{space}{task}, trained"] = note
            del K
        for task, (queries, support, develop) in tasks_of(c).items():
            truth, test = labels[queries], ~develop
            for rule in UNTRAINED:
                free[task, "joined", rule] = sum(zscore_rows(free[task, s, rule].astype(np.float64)) for s in SPACES)
            for rule in {r for t, s, r in learned if (t, "words", r) in learned and (t, "characters", r) in learned}:
                learned[task, "words + characters", rule] = sum(zscore_rows(learned[task, s, rule].astype(np.float64)) for s in ("words", "characters"))
            rr = {f"{s}/{r}": reciprocal_ranks(x, truth) for (t, s, r), x in free.items() if t == task}
            rr4 = {f"{s}/{r}": reciprocal_ranks(x, truth) for (t, s, r), x in learned.items() if t == task}
            pairs = [(f"{s}/{x}", f"{s}/{r}") for s in (*SPACES, "joined") for x in ("competition", EVEN) for r in UNTRAINED[:UNTRAINED.index(x)]]
            pairs4 = [(f"{s}/{x}", k) for x in ("competition", EVEN) for k in rr4 for s in [k.split("/")[0]] if k.count("/") == 2]
            block = {"attributed": int(test.sum()), "authors": L,
                     "not_trained": {k: figures(x[test], truth[test], L, sizes) for k, x in rr.items()},
                     "competition_minus": compare(rr, pairs, groups[queries], test, truth, L),
                     "noise_correction_with_the_share_for_the_mean_over_authors": noise_for_authors(for_authors[task], rr, groups[queries], test, truth, L),
                     "same_texts_known": {k: figures(x[test], truth[test], L, sizes) for k, x in rr4.items()},
                     "competition_minus_trained": compare(rr4, pairs4, groups[queries], test, truth, L),
                     "settings": {k: v for k, v in settings.items() if k.split(", trained")[0].endswith(task)}}
            if "use" not in c:
                size = sizes[truth]
                block["by_number_of_texts"] = {band: {"authors": int(((sizes >= lo) & (sizes <= hi)).sum()), "attributed": int(m.sum())} |
                                               {k: round(float(rr[k][m].mean()), 4) for s in (*SPACES, "joined") for k in (f"{s}/cosine", f"{s}/noise-corrected average", f"{s}/competition", f"{s}/{EVEN}")}
                                               for band, lo, hi in BANDS for m in [test & (size >= lo) & (size <= hi)] if m.any()}
                if sizes.min() < 20 <= sizes.max():
                    block["wrong_authors_by_number_of_texts"] = {
                        "not_trained": {f"{s}/{r}": wrong_authors_by_size(x[test], truth[test], sizes, BANDS) for (t, s, r), x in free.items() if t == task},
                        "same_texts_known, fewer than 20": {f"{s}/{r}": wrong_authors_by_size(x[test], truth[test], sizes, (("few", 1, 19),))["few"]["ahead_of"]
                                                            for (t, s, r), x in learned.items() if t == task}}
            else:
                block["more_candidates"] = part_4({(s, r): free[task, s, r] for s in SPACES for r in ("cosine", "competition")}, truth, test, L)
            results[name + task] = block | {"collection": c["about"]} | ({"account": law} if law else {})
            clock(f"{name}{task}: compared")
    return results


def noise_for_authors(scores, rr, groups, test, truth, L):
    """The mean over authors of the noise-corrected average with the share chosen for it, and how far the competition is above it. `scores`: for
    words, characters and meaning."""
    got = {s: reciprocal_ranks(x, truth) for s, x in zip((*SPACES, "joined"), (*scores, sum(zscore_rows(x) for x in scores)))}
    rows = compare(rr | {(s, "noise"): x for s, x in got.items()}, [(f"{s}/{x}", (s, "noise")) for s in got for x in ("competition", EVEN)], groups, test, truth, L)
    return {"author_mean_mrr": {s: figures(x[test], truth[test], L)["author_mean_mrr"] for s, x in got.items()},
            "minus": {r["system"]: {k: r[k] for k in ("artist_mean_difference", "artist_mean_ci95")} for r in rows}}


# ------------------------------------------------------------------ part 4
def part_4(scores, truth, test, L):
    """The same scores with fewer authors to choose from."""
    rng, out = np.random.default_rng(SEED), {}
    draws = {a: [np.sort(rng.permutation(L)[:a]) for _ in range(CANDIDATE_DRAWS)] for a in CANDIDATES if a < L}
    draws[L] = [np.arange(L)]
    for a, lots in draws.items():
        cells = {f"{s}/{r}": [] for s in (*SPACES, "joined") for r in ("cosine", "competition")}
        for lot in lots:
            q = np.flatnonzero(test & np.isin(truth, lot))
            own = np.searchsorted(lot, truth[q])
            for r in ("cosine", "competition"):
                part = {s: scores[s, r][np.ix_(q, lot)].astype(np.float64) for s in SPACES}
                part["joined"] = sum(zscore_rows(x) for x in part.values())
                for s, x in part.items():
                    cells[f"{s}/{r}"].append(reciprocal_ranks(x, own))
        out[str(a)] = {k: {"mrr": round(float(np.mean([x.mean() for x in v])), 4), "recall_at_1": round(float(np.mean([(x == 1).mean() for x in v])), 4)}
                       for k, v in cells.items()}
    return out


# ------------------------------------------------------------------ part 2
def draw(labels, groups, rng, most):
    """For every author the texts to attribute and, in random order, those that may become known; one text per leakage group."""
    asked, known = [], []
    for l in range(labels.max() + 1):
        m = rng.permutation(np.flatnonzero(labels == l))
        m = m[np.sort(np.unique(groups[m], return_index=True)[1])]
        if len(m) < ASKED + most:
            raise SystemExit("an author has too few texts for part 2")
        asked.append(m[:ASKED])
        known.append(m[ASKED:ASKED + most])
    return asked, known


def at_hand(asked, known, number):
    """The texts that exist when author l is known from number[l] texts, those to be attributed first; the places of these; which are known."""
    a, k = np.concatenate(asked), np.concatenate([m[:n] for m, n in zip(known, number)])
    return np.concatenate([a, k]), np.arange(len(a)), np.arange(len(a) + len(k)) >= len(a)


def share_in_this_design(K, labels, groups, L, first, rng):
    """{description: (the share that the noise correction takes off at most, the MRR of every share)}, chosen where texts of the first fold are
    attributed and the authors are known from five to fifty texts of the other folds, every author once from every number in every draw."""
    got = {s: {t: [] for t in TAKEN_OFF} for s in K}
    for _ in range(DRAWS):
        place, asked, known = rng.permutation(L), [], []
        for l in range(L):
            for which, most, into in ((first, ASKED, asked), (~first, max(SIZES), known)):
                m = rng.permutation(np.flatnonzero((labels == l) & which))
                into.append(m[np.sort(np.unique(groups[m], return_index=True)[1])][:most])
        for shift in range(len(SIZES)):
            use, queries, support = at_hand(asked, known, np.asarray(SIZES)[(place + shift) % len(SIZES)])
            lab, gr = labels[use], groups[use]
            for s, whole in K.items():
                part = whole[np.ix_(use, use)].astype(np.float64)
                sums, own = author_sums(part, lab, gr, np.ones(len(use)), L, queries, support), own_part_of_a_song(part, lab, gr, np.flatnonzero(support))
                for t in TAKEN_OFF:
                    got[s][t].append(float(np.nanmean(artist_means(reciprocal_ranks(noise_corrected(*sums, own * sums[2], t), lab[queries]), lab[queries], L))))
    mrr = {s: {t: float(np.mean(x)) for t, x in tried.items()} for s, tried in got.items()}
    return {s: (max(x, key=x.get), {str(t): round(v, 4) for t, v in x.items()}) for s, x in mrr.items()}


def one_setting(K, labels, groups, L, asked, known, number, taken_off):
    """Scores in every description and joined, when author l is known from number[l] texts. Texts that are neither known nor
    attributed do not exist."""
    use, queries, support = at_hand(asked, known, number)
    lab, gr, one = labels[use], groups[use], np.ones(len(use))
    out = {}
    for s, whole in K.items():
        part = whole[np.ix_(use, use)].astype(np.float64)
        sums, own = author_sums(part, lab, gr, one, L, queries, support), own_part_of_a_song(part, lab, gr, np.flatnonzero(support))
        out[s, "cosine"] = author_scores(part, lab, gr, one, L, queries, support)
        out[s, "noise-corrected average"] = noise_corrected(*sums, own * sums[2], taken_off[s])          # one text of every leakage group
        out[s, "competition"], out[s, EVEN] = competitions(part, lab, gr, one, L, queries, support)
    for r in ("cosine", "noise-corrected average", "competition", EVEN):
        out["joined", r] = sum(zscore_rows(out[s, r]) for s in K)
    return out, lab[queries]


def interval(x):
    """x: one value per author."""
    mean, low, high = intervals(x[:, None])
    return {"value": round(float(mean[0]), 4), "ci95": ends(low[0], high[0])}


def part_2(root, clock):
    c = collection(root, "news")
    X = describe(root, "news", c["texts"])
    labels, groups, L = c["labels"], c["groups"], c["label_count"]
    if L % len(SIZES):
        raise SystemExit("the number of authors is not a multiple of the number of sizes")
    K = {s: cosines(X[s]).astype(np.float32) for s in SPACES}
    chosen = share_in_this_design(K, labels, groups, L, c["fold"] == 0, np.random.default_rng(SEED + 1))
    taken_off, rng = {s: t for s, (t, _) in chosen.items()}, np.random.default_rng(SEED)
    rr, wrong = {}, {}
    for _ in range(DRAWS):
        asked, known = draw(labels, groups, rng, max(SIZES))
        place = rng.permutation(L)
        for shift in range(len(SIZES) + 1):
            number = np.asarray(SIZES)[(place + shift) % len(SIZES)] if shift < len(SIZES) else np.full(L, EVERYBODY)
            scores, truth = one_setting(K, labels, groups, L, asked, known, number, taken_off)
            for key, x in scores.items():
                r = reciprocal_ranks(x, truth)
                for l in range(L):
                    rr.setdefault((key, int(number[l]) if shift < len(SIZES) else "everybody"), np.zeros(L))[l] += r[truth == l].mean() / DRAWS
                if shift < len(SIZES):
                    first = x.argmax(1)
                    miss = first != truth
                    wrong.setdefault(key, np.zeros(len(SIZES)))
                    wrong[key] += np.asarray([(number[first[miss]] == s).sum() for s in SIZES])
        clock("part 2, one draw")
    names = sorted({k for k, _ in rr})
    lead = {k: rr[k, SIZES[-1]] - rr[k, SIZES[0]] for k in names}
    out = {"systems": {f"{s}/{r}": {"known_texts": {str(n): interval(rr[(s, r), n]) for n in (*SIZES, "everybody")},
                                    "advantage_of_50_over_5": interval(lead[s, r]),
                                    "share_of_wrong_first_places_by_the_size_of_who_gets_them": {str(n): round(float(v), 4) for n, v in zip(SIZES, wrong[s, r] / wrong[s, r].sum())},
                                    "share_of_wrong_first_places": round(float(wrong[s, r].sum() / (DRAWS * len(SIZES) * L * ASKED)), 4)}
                       for s, r in names}}
    def minus(ours, rivals):
        return {f"{s}/{r}": {"advantage_of_50_over_5": interval(lead[s, ours] - lead[s, r]),
                             "everybody_known_from_23": interval(rr[(s, ours), "everybody"] - rr[(s, r), "everybody"])} |
                            {f"known_from_{n}": interval(rr[(s, ours), n] - rr[(s, r), n]) for n in SIZES}
                for s in (*SPACES, "joined") for r in rivals}
    out["competition_minus"] = minus("competition", ("cosine", "noise-corrected average"))
    out["even_crowd_minus"] = minus(EVEN, ("cosine", "noise-corrected average", "competition"))
    out["noise_correction"] = {s: {"taken_off": t, "development_mrr": x} for s, (t, x) in chosen.items()}
    out["texts"] = {"attributed_per_author": ASKED, "draws": DRAWS, "authors": L, "everybody_known_from": EVERYBODY}
    return out


# ------------------------------------------------------------------ part 3
def part_3(root, jobs, clock):
    out = {}
    for name, as_published in (("news as published", True), ("news divided", False)):
        texts, labels, learn = published_news(root, as_published)
        X = describe(root, name, texts, np.flatnonzero(learn))
        L, n = labels.max() + 1, len(labels)
        test, train, one = np.flatnonzero(~learn), np.flatnonzero(learn), np.ones(n)
        scores = {}
        for s in SPACES:
            K = cosines(X[s])
            scores[s, "cosine"] = author_scores(K, labels, np.arange(n), one, L, test, learn)
            scores[s, "competition"] = author_scores(compete_with_crowd(K, train), labels, np.arange(n), one, L, test, learn)
            if s != "meaning":
                coef, bias = fit_svm(X[s][train], labels[train], one[train], L, 1.0, False, jobs)
                scores[s, "support vector machine, C = 1"] = np.asarray(X[s][test] @ coef.T) + bias
        for r in ("cosine", "competition"):
            scores["joined", r] = sum(zscore_rows(scores[s, r]) for s in SPACES)
        out[name] = {"attributed": len(test), "accuracy": {f"{s}/{r}": round(float((reciprocal_ranks(x, labels[test]) == 1).mean()), 4) for (s, r), x in scores.items()}}
        clock(f"part 3, {name}")
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--stage", choices=("embed", "compare"), default="compare")
    parser.add_argument("--only", nargs="*", help="embed: only these collections")
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    root, started = args.root.resolve(), time.time()
    if args.stage == "embed":
        return embed(root, args.only)

    def clock(what):
        print(f"  {time.time() - started:6.0f}s  {what}", flush=True)
    first = part_1(root, args.jobs, clock)
    second = part_2(root, clock)
    third = part_3(root, args.jobs, clock)
    everything = (*SPACES, "joined")

    def side(row):
        return "competition better" if above(row) else "competition worse" if max(row["ci95"][1], row["artist_mean_ci95"][1]) < 0 else "not separated"

    def row(rows, space, rival):
        return next(r for r in rows if r["system"] == f"{space}/{EVEN}" and r["minus"] == f"{space}/{rival}")

    def repairs(rows, space):
        r = row(rows, space, "competition")
        return r["ci95"][0] > 0 and r["artist_mean_ci95"][0] > -LOSS
    payload = {
        "arm": "competing exemplars on public collections, fourth run",
        "limit_of_an_even_crowd": LIMIT,
        "design": {"changed_for_these_collections": "nothing: features, encoder, ridge 1 and the joined score are those of the lyrics",
                   "changed_since_the_first_run": "only known texts compete; the even crowd as an additional rule (see the top of the program)",
                   "changed_since_the_second_run": "the limit of an even crowd does not count the text in question",
                   "changed_since_the_third_run": "intervals from 100,000 resamples; the noise correction may take nothing off, takes less off for texts that share a leakage group without being copies, and in part 2 its share is chosen in the design of part 2",
                   "trained_classifiers": "C up to 10, ridges down to 0.03; competing_exemplars_public_trained.json searches further, and rule P4 is to be read there",
                   "settings_of_rivals": "best on the first fold, whose texts are not in the results of parts 1 and 4; part 2 attributes texts of all folds", "resampling": "leakage groups; authors",
                   "archives": {k: {"file": FILES[k][0].split("/")[1], "sha256": FILES[k][1]} for k in FIRST_FOUR}},
        "part_1": first, "part_2_catalogue_size_set_by_us": second, "part_3_published_division": third,
        "verdict": {
            "P1_competition_above_cosine": {k: {r["system"].split("/")[0]: above(r) for r in b["competition_minus"] if r["system"].endswith("/competition") and r["minus"].endswith("/cosine")} for k, b in first.items()},
            "P2_size_matters_less": {k: v["advantage_of_50_over_5"]["ci95"][1] < 0 for k, v in second["competition_minus"].items()},
            "P3_gain_with_equal_catalogues": {s: second["competition_minus"][f"{s}/cosine"]["everybody_known_from_23"]["ci95"][0] > 0 for s in everything},
            "P4_against_trained_classifiers": {k: {r["minus"]: side(r) for r in b["competition_minus_trained"] if r["system"].endswith("/competition")} for k, b in first.items()},
            "P5_even_crowd": {k: {s: {"repairs": repairs(b["competition_minus"], s), "worth_having": above(row(b["competition_minus"], s, "cosine"))} for s in everything}
                              for k, b in first.items() if k in ("poems", "ci")}},
        "privacy": "Aggregate scores of public texts; no text is repeated.", "minutes": round((time.time() - started) / 60, 2)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes((json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    print(json.dumps(payload["verdict"], ensure_ascii=False, indent=1))
    print(f"wrote {args.out.name} in {payload['minutes']} min")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
