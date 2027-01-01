#!/usr/bin/env python3
"""Whitening within authors: the other cure for authors whose own texts hold each other down.

WHY. In the competition the known texts of one author also stand in each other's way. What they have in common is held down like every
other strong pattern, and the more texts there are, the more so (src/competing_exemplars.py, "An even crowd"). Our answer is a limit on
the weight of prolific authors. Speaker recognition has had another one for long (Hatch et al. 2006, Dehak et al. 2011): learn from the
known texts and the names of their authors what varies WITHIN authors, and divide out only that. Jung, Kim and Lee proposed the same for
classes of images on 29 December 2026 (arXiv 2612.46136). They show that whitening with the covariance of all data makes the average of a
frequent class short, so that frequent classes are named less often than they should be, and that whitening within classes does not. We
found their paper on 31 December 2026, in a last search of the literature, after all other results had been read.

WHAT WAS THERE. On the lyrics, src/competing_exemplars_trained_v3.py has whitening within artists among its trained classifiers, with
every song counted alike and without subtracting the average song first. Here it gets both choices, a longer search for the ridge, and
the public collections, where a few authors are known from hundreds of texts.

HOW. D are the known texts minus the average of their author. Every text is whitened with D'D plus a ridge; the rest is as in the method:
every known text is brought to length one, and the score is the cosine with the sum of an author's texts. Chosen on the development texts,
for every description, once for the mean over texts and once for the mean over authors:
  ridge                1, 3 and 10, and on, up or down, while the best lies at an end
  who counts how much  every known text the same in D, or every author the same
  average first        the average of the known texts is subtracted from every text before the comparison, or not
The competition has nothing to choose. It knows the same texts, once with the crowd as it is and once with an even one.

COLLECTIONS and their division are those of the comparisons with trained classifiers (src/competing_exemplars_trained_v3.py and part 1 of
src/competing_exemplars_public.py). Lyrics, news, ci, Song shi poems (songshi), poems: four folds are known, the fifth is attributed,
settings are chosen on the first fold. Forum: ten known posts of everybody, on the topic of the posts to attribute or on another one;
settings are chosen on two of the ten posts to attribute, which are not in the results.

READING RULES, fixed before the run. Whatever comes out is reported.
 G1 For the joined score, for the mean over texts and again for the mean over authors with the settings chosen for it: with the interval of
    the MRR of the competition minus that of whitening within authors, the competition is "better" if the interval is above zero, "as good"
    if it stays above -0.01, "worse" if it is below zero, "open" otherwise. Read for the crowd as it is and for the even crowd.
 G2 What Jung et al. found for images, carried over to authors: whitening within authors leans more towards authors with many texts than the
    competition does. True for a collection of poems (ci, songshi, poems) if, among the wrong authors, those with a hundred texts or more
    come first more often, as a multiple of their share of the candidates, after whitening within authors than after the competition with the
    crowd as it is. Read for words, characters, meaning and joined, with the settings chosen for the mean over texts.

KNOWN BEFOREHAND. On the lyrics, without the two choices (MRR over songs, competition first): words 0.539 and 0.509, characters 0.521 and
0.426, meaning 0.293 and 0.302, joined 0.567 and 0.500. On the public collections nobody had tried it.

The competition must give the figures of the earlier programs, and so must whitening within artists on the development songs of the lyrics
where the settings are the same ("same_as_elsewhere"). The result file is written after every collection. With --only the collections are
added to the file that is there.

    CHINESE_RAP_CORPUS=v3 python src/competing_exemplars_within_authors.py --private-root <root> --root <public root>
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.linalg import cholesky, solve_triangular

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from competing_exemplars import even_weights, reciprocal_ranks, scores_of_the_known, zscore_rows  # noqa: E402
from competing_exemplars_public import BANDS, EVEN, SPACES, describe, figures, tasks_of  # noqa: E402
from competing_exemplars_trained_together_v3 import LOW, searched  # noqa: E402
from competing_exemplars_trained_v3 import AIMS, MARGIN, by_aim, choose  # noqa: E402
from competing_exemplars_v3 import compare, cosines, load_spaces, wrong_authors_by_size  # noqa: E402
from corpus_v3 import V3_CONTENT_SHA256  # noqa: E402
from public_corpora import collection  # noqa: E402

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

OUT = ROOT / "results" / "retrieval-v3" / "competing_exemplars_within_authors.json"
OURS, WITHIN, JOINED = "competition", "whitening within authors", "joined"
LADDER, FIRST = (0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0), (1.0, 3.0, 10.0)
COUNTS = ("every text", "every author")
COLLECTIONS, POEMS = ("lyrics", "news", "forum", "ci", "songshi", "poems"), ("ci", "songshi", "poems")
MEAN_OVER = {"songs": "texts", "artists": "authors"}


# ------------------------------------------------------------------ the rival
def within_scores(K, known, labels, groups, weights, L, queries, lam, count):
    """{average subtracted first or not: scores of the texts `queries`}. K: cosines of all texts; only `known` texts speak and teach.

    With B, which takes the author's average from every known text and multiplies by the root of its weight, D = B X, and
    x'(D'D + lam)^-1 z = (x'z - (Dx)'(DD' + lam)^-1 (Dz)) / lam. Subtracting an average from all texts does not change D. A known text of
    the leakage group of a query teaches but does not speak for it, as in scores_of_the_known."""
    known, queries = np.asarray(known), np.asarray(queries)
    y, w, n = labels[known], np.asarray(weights[known], dtype=np.float64), len(known)
    mass = np.bincount(y, weights=w, minlength=L)
    v = w if count == COUNTS[0] else w / mass[y] * w.sum() / (mass > 0).sum()
    H = np.zeros((n, L))
    H[np.arange(n), y] = 1.0
    G, root, mean = H * (w / mass[y])[:, None], np.sqrt(v), v / v.sum()
    k, new = np.asarray(K[np.ix_(known, known)], dtype=np.float64), np.asarray(K[np.ix_(queries, known)], dtype=np.float64)

    def differences(A):                                                     # A B'
        M = (A @ G)[:, y]
        np.subtract(A, M, out=M)
        M *= root
        return M
    A = differences(k)
    R = (G.T @ A)[y]                                                        # B k B'
    np.subtract(A, R, out=R)
    R *= root[:, None]
    R[np.diag_indices_from(R)] += lam
    R = cholesky(R, lower=True, overwrite_a=True, check_finite=False)
    T = solve_triangular(R, A.T, lower=True, overwrite_b=True, check_finite=False)      # in the place of A
    del A
    U = solve_triangular(R, differences(new).T, lower=True, check_finite=False)
    del R
    length_T, length_U, out = np.einsum("ij,ij->j", T, T), np.einsum("ij,ij->j", U, U), {}
    shared = np.intersect1d(groups[queries], groups[known])
    for subtracted in (False, True):
        m = mean if subtracted else np.zeros(n)
        near, far, t = k @ m, new @ m, T @ m                                # products with the average text, before and after whitening
        level = float(m @ near) - float(t @ t)
        near, far = near - t @ T, far - t @ U
        speaks = H * (w / np.sqrt(np.maximum(np.diag(k) - length_T - 2 * near + level, 1e-12)))[:, None]
        asked = np.asarray([K[q, q] for q in queries], dtype=np.float64) - length_U - 2 * far + level

        def scored(rows, W):                                                # W: known text x author, how much a text says for an author
            one, TW = W.sum(0), T @ W
            square = (W * (k @ W)).sum(0) - (TW * TW).sum(0) - 2 * one * (near @ W) + level * one ** 2
            said = new[rows] @ W - U[:, rows].T @ TW - far[rows][:, None] * one - (near @ W) + level * one
            x = said / np.sqrt(np.maximum(square, 1e-12)) / np.sqrt(np.maximum(asked[rows], 1e-12))[:, None]
            x[:, ~W.any(0)] = -np.inf
            return x
        scores = scored(np.arange(len(queries)), speaks)
        for g in shared:                                                    # only the authors of the silent texts get other scores
            rows, silent = np.flatnonzero(groups[queries] == g), np.flatnonzero(groups[known] == g)
            whose = np.unique(y[silent])
            W = speaks[:, whose].copy()
            W[silent] = 0.0
            scores[np.ix_(rows, whose)] = scored(rows, W)
        out[subtracted] = scores
    return out


# ------------------------------------------------------------------ the collections
def one_collection(get, d, clock, name):
    """Task -> block for the JSON. get(description) -> cosines."""
    labels, groups, weights, L, sizes = d["labels"], d["groups"], d["weights"], d["label_count"], np.bincount(d["labels"], minlength=d["label_count"])
    tasks, scores, notes, out = tasks_of(d), {}, {}, {}
    for s in SPACES:
        K = get(s).astype(np.float32)
        for task, (queries, support, develop) in tasks.items():
            rounds = [(np.arange(len(queries)), np.flatnonzero(support))] if "use" in d else [
                (np.flatnonzero(d["fold"] == k), np.flatnonzero(d["fold"] != k)) for k in range(5)]
            here, truth = scores.setdefault(task, {aim: {} for aim in AIMS}), labels[queries]

            def filled(rule, rest=None):
                x = np.zeros((len(queries), L), np.float32)
                for at, known in rounds:
                    x[at] = rule(known, queries[at]) if rest is None or known is not rounds[0][1] else rest
                return x
            plain = filled(lambda known, q: scores_of_the_known(K, known, labels, groups, weights, L, q))
            even = plain if all((even_weights(labels[known]) == 1).all() for _, known in rounds) else filled(
                lambda known, q: scores_of_the_known(K, known, labels, groups, weights, L, q, even=True))
            clock(f"{name}{task}, {s}: competition")

            at, known = rounds[0]                                           # the development fold, or all there is
            kept, tests = {}, develop[at]

            def settings_of(lam):
                found = {}
                for count in COUNTS:
                    for subtracted, x in within_scores(K, known, labels, groups, weights, L, queries[at], lam, count).items():
                        kept[lam, count, subtracted] = x.astype(np.float32)
                        found[lam, count, subtracted] = by_aim(reciprocal_ranks(x[tests], truth[at][tests]), truth[at][tests], L)
                clock(f"{name}{task}, {s}: ridge {lam:g} {max(v['songs'] for v in found.values())}")
                return found
            best, note = choose(searched(settings_of, LADDER, FIRST))
            notes.setdefault(task, {})[s] = note | {"first_or_last_of_the_ladder": {aim: best[aim][0] in (LADDER[0], LADDER[-1]) for aim in AIMS}}
            made = {x: filled(lambda known, q, x=x: within_scores(K, known, labels, groups, weights, L, q, x[0], x[1])[x[2]], kept[x]) for x in set(best.values())}
            for aim in AIMS:
                here[aim] |= {(s, OURS): plain, (s, EVEN): even, (s, WITHIN): made[best[aim]]}
            clock(f"{name}{task}, {s}: {best}")
        del K
    for task, (queries, support, develop) in tasks.items():
        test, truth, table, verdict = ~develop, labels[queries], {}, {}
        for aim, low in LOW.items():
            x = scores[task][aim]
            x |= {(JOINED, r): sum(zscore_rows(x[s, r].astype(np.float64)) for s in SPACES) for r in (OURS, EVEN, WITHIN)}
            rr = {f"{s}/{r}": reciprocal_ranks(v, truth) for (s, r), v in x.items()}
            rows = compare(rr, [(f"{s}/{r}", f"{s}/{WITHIN}") for s in (*SPACES, JOINED) for r in (OURS, EVEN)], groups[queries], test, truth, L)
            verdict |= {f"{r}, mean over {MEAN_OVER[aim]}": reading(next(row for row in rows if row["system"] == f"{JOINED}/{r}"), low) for r in (OURS, EVEN)}
            bands = BANDS if name in POEMS else (("few", 1, 19),) if sizes.min() < 20 else ()
            table[f"settings chosen for the mean over {MEAN_OVER[aim]}"] = {
                "systems": {k: figures(v[test], truth[test], L, sizes) for k, v in rr.items()}, "competition_minus": rows} | ({
                    "wrong_authors_by_number_of_texts": {f"{s}/{r}": wrong_authors_by_size(v[test], truth[test], sizes, bands) for (s, r), v in x.items()}} if bands else {})
            if name in POEMS:
                size = sizes[truth]
                table[f"settings chosen for the mean over {MEAN_OVER[aim]}"]["by_number_of_texts"] = {
                    band: {"authors": int(((sizes >= lo) & (sizes <= hi)).sum()), "attributed": int(m.sum())} | {k: round(float(v[m].mean()), 4) for k, v in rr.items()}
                    for band, lo, hi in BANDS for m in [test & (size >= lo) & (size <= hi)] if m.any()}
        out[name + task] = {"attributed": int(test.sum()), "authors": int(L), "same_texts_known": table, "settings": notes[task], "G1": verdict} | (
            {"G2": leans(table["settings chosen for the mean over texts"]["wrong_authors_by_number_of_texts"])} if name in POEMS else {})
        clock(f"{name}{task}: {json.dumps(verdict)}")
    return out


# ------------------------------------------------------------------ reading
def reading(row, low):
    a, b = row[low]
    return "better" if a > 0 else "as good" if a > -MARGIN else "worse" if b < 0 else "open"


def leans(wrong):
    """For every description: do authors with a hundred texts or more come first among the wrong ones more often than after the competition?"""
    def first(s, r):
        return wrong[f"{s}/{r}"][BANDS[-1][0]]["first_as_a_multiple_of_their_share"]
    return {s: {"more_than_the_competition": first(s, WITHIN) > first(s, OURS)} | {r: first(s, r) for r in (WITHIN, OURS, EVEN)} for s in (*SPACES, JOINED)}


def earlier_results():
    return [json.loads((OUT.parent / f"competing_exemplars{name}.json").read_text(encoding="utf-8")) for name in ("_trained", "_public", "_fresh")]


def same_as_elsewhere(blocks, earlier):
    """The largest difference to the other programs: the competition with the same texts known, and on the lyrics the development figures of
    whitening within artists with the settings that were tried there, too."""
    (trained, public, fresh), out = earlier, {}
    for name, b in blocks.items():
        mine = b["same_texts_known"]["settings chosen for the mean over texts"]["systems"]
        if name == "lyrics":
            there = {s: trained["same_information"][s]["settings chosen for the mean over songs"]["systems"][OURS] for s in (*SPACES, JOINED)}
            gaps = [abs(there[s][a] - mine[f"{s}/{OURS}"][b_]) for s in there for a, b_ in (("mrr", "mrr"), ("recall_at_1", "recall_at_1"), ("artist_mean_mrr", "author_mean_mrr"))]
            for s in SPACES:
                old = trained["settings"][f"{s}/within-artist whitening"]["development_mrr"]
                new = b["settings"][s]["development_mrr"]
                gaps += [abs(old[lam][aim] - new[str((float(lam), COUNTS[0], False))][aim]) for lam in old if str((float(lam), COUNTS[0], False)) in new for aim in AIMS]
        else:
            there = (fresh["part_1_song_poems"] if name == "songshi" else public["part_1"][name])["same_texts_known"]
            gaps = [abs(there[f"{s}/{r}"][x] - mine[f"{s}/{r}"][x]) for s in SPACES for r in (OURS, EVEN) for x in ("mrr", "recall_at_1", "author_mean_mrr")]
        out[name] = {"figures_compared": len(gaps), "largest_difference": round(max(gaps), 4)}
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--private-root", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--only", nargs="*", default=COLLECTIONS)
    args = parser.parse_args()
    root, started, earlier = args.root.resolve(), time.time(), earlier_results()
    blocks = json.loads(args.out.read_text(encoding="utf-8"))["collections"] if args.only is not COLLECTIONS and args.out.is_file() else {}
    args.out.parent.mkdir(parents=True, exist_ok=True)

    def clock(what):
        print(f"  {time.time() - started:6.0f}s  {what}", flush=True)

    def write():
        payload = {"arm": "competing exemplars against whitening within authors",
                   "status": "asked after a paper found on 31 December 2026, when all other results had been read; rules published before the run",
                   "corpus": {"content_sha256": V3_CONTENT_SHA256}, "margin": MARGIN, "collections": blocks, "same_as_elsewhere": same_as_elsewhere(blocks, earlier),
                   "verdict": {"G1": {k: b["G1"] for k, b in blocks.items()},
                               "G2": {k: {s: v["more_than_the_competition"] for s, v in b["G2"].items()} for k, b in blocks.items() if "G2" in b}},
                   "privacy": "Aggregate scores only: no text, song identifier, per-author value, vector or similarity.",
                   "minutes": round((time.time() - started) / 60, 2)}
        args.out.write_bytes((json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
        return payload

    for name in args.only:
        if name == "lyrics":
            d, Ks, _ = load_spaces(args.private_root.resolve())
            got = one_collection(Ks.pop, d, clock, name)
        else:
            c = collection(root, name)
            X = describe(root, name, c["texts"])
            got = one_collection(lambda s: cosines(X[s]), c, clock, name)
        blocks |= got
        for k, b in got.items():
            print(f"\n{k}: {b['attributed']:,} texts")
            for over, t in b["same_texts_known"].items():
                for row in t["competition_minus"]:
                    print(f"   {over[20:]:22s} {row['system']:36s} {row['mrr_difference']:+.4f} {row['ci95']}   authors {row['artist_mean_difference']:+.4f} {row['artist_mean_ci95']}", flush=True)
        payload = write()
    print(json.dumps({k: payload[k] for k in ("same_as_elsewhere", "verdict")}, indent=1))
    print(f"wrote {args.out.name} in {payload['minutes']} min")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
