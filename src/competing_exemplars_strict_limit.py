#!/usr/bin/env python3
"""The limit of the even crowd without the text in question: does it matter that the published runs count it?

WHY. In an even crowd a text by an author with m known texts counts min(1, median / m). Where all other texts of a collection are
known (the lyrics with an even crowd; poems, ci and songshi with their whole catalogues), the programs work these weights out once,
from all texts of an author, the text in question included. For the right author m is then one too large. This is a small
piece of knowledge about the answer, and it helps: the texts of the right author compete a little less with each other than they
should. A reader of the manuscript found this on 31 December 2026, after all results with the even crowd had been read. Where some
texts are set aside (four folds known; news, forum, members), only the known texts are counted and there is nothing to repair.

WHAT. Here m is, for every text in question, the number of the author's texts that may speak for it: all texts of the author outside
its duplicate group. The median stays that of the whole collection. Nothing else changes: the same rebuild, credits and fair share.
No matrix is inverted again for every text: with P = (K + lam / count)^-1 a new count for the texts a is a change D of the
diagonal there, and P becomes P - P[:, a] (D^-1 + P[a, a])^-1 P[a, :]. tests/test_competing_exemplars_strict_limit.py
compares this with a fresh inversion for every text.

READING RULE, fixed before the run.
 E1 The published numbers stand if the MRR with the published weights and with the strict ones differ by less than 0.001, over texts
    and over authors, for words, characters, meaning and joined, in lyrics, poems, ci and songshi. Where they differ by more, the
    article gives the strict numbers.

The published weights must give the numbers of the other programs again ("same_as_elsewhere").

WHAT FOLLOWED (1 January 2027). E1 did not hold: all differences for words, characters and joined were between 0.0005 and 0.0017. So
the programs in which every other text is known were run again without the text in question in the limit, and the article gives the new
numbers (for src/competing_exemplars_simple_rules.py see the note there). The function they use now, scores_with_an_even_crowd in
src/competing_exemplars.py, goes two small steps further than the strict weights here: the median, too, is that of the known texts, and
the text in question and its near-copies take part with the weight one, whoever wrote them, so that nothing of a text but its words
enters its scores. "same_as_elsewhere" belongs to the files of competing_exemplars_public.json, _fresh.json and _size.json before that.
Against the files of today this program finds the differences reported here.

    CHINESE_RAP_CORPUS=v3 python src/competing_exemplars_strict_limit.py --private-root <root> --root <public root>
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from competing_exemplars import author_scores, crowd_inverse, even_weights, members_of, reciprocal_ranks, shortened, unit_diagonal, zscore_rows  # noqa: E402
from competing_exemplars_public import SPACES, describe, figures  # noqa: E402
from competing_exemplars_v3 import compare, cosines, load_spaces  # noqa: E402
from corpus_v3 import V3_CONTENT_SHA256  # noqa: E402
from public_corpora import collection  # noqa: E402

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

OUT = ROOT / "results" / "retrieval-v3" / "competing_exemplars_strict_limit.json"
COLLECTIONS, EVERYTHING = ("lyrics", "ci", "songshi", "poems"), (*SPACES, "joined")
PUBLISHED, STRICT, MARGIN = "the text in question counted", "only texts that may speak counted", 0.001


# ------------------------------------------------------------------ the strict weights
def changed_counts(labels, groups):
    """{((author, texts of this author in the group), ...): [groups]} for all groups that hold a text by an author above the median."""
    size = np.bincount(labels)
    median, out = np.median(size[size > 0]), {}
    for g in members_of(groups):
        key = tuple((int(l), int(c)) for l, c in zip(*np.unique(labels[g], return_counts=True)) if size[l] > median)
        if key:
            out.setdefault(key, []).append(g)
    return out


def strict_scores(K, labels, groups, weights, L, lam=1.0):
    """(scores with the published weights, scores with the strict ones), text x author; the text's duplicate group never speaks."""
    size, count = np.bincount(labels, minlength=L), even_weights(labels)
    median, v = np.median(size[size > 0]), np.sqrt(count)
    M = crowd_inverse(shortened(K.astype(np.float64), count), lam)
    S = -lam * M
    S[np.diag_indices_from(S)] += 1.0
    published = author_scores(unit_diagonal(S), labels, groups, weights, L)
    del S
    P = M
    P *= v[:, None]
    P *= v[None, :]                                                             # (K + lam / count)^-1
    del M
    out, diagonal, by_author = published.copy(), np.diag(P).copy(), [np.flatnonzero(labels == l) for l in range(L)]
    blocks = [P[np.ix_(b, b)] for b in by_author]
    for key, those in changed_counts(labels, groups).items():
        new, a = count.copy(), np.concatenate([by_author[l] for l, _ in key])
        for l, r in key:
            left = size[l] - r
            new[by_author[l]] = min(1.0, median / left) if left else 1.0
        D = lam / new[a] - lam / count[a]
        if not np.any(D):
            continue
        Pa = P[a]                                                               # a x n
        Q = np.linalg.solve(np.diag(1.0 / D) + Pa[:, a], Pa)
        s = np.sqrt(np.maximum(new - lam * (diagonal - np.einsum("aj,aj->j", Pa, Q)), 1e-12))
        u = weights / s
        own = np.asarray([(u[b] ** 2 * new[b]).sum() - lam * (u[b] @ blocks[l] @ u[b] - (Pa[:, b] @ u[b]) @ (Q[:, b] @ u[b]))
                          for l, b in enumerate(by_author)])                    # squared length of every author's sum
        for g in those:
            row = P[g] - P[np.ix_(g, a)] @ Q                                    # the rows of the texts in question
            there = np.zeros((len(g), L))
            np.add.at(there.T, labels, (row * u).T)                             # text x author: sum of u_j P_ij
            score, square = -lam * there / s[g][:, None], np.tile(own, (len(g), 1))
            for l in np.unique(labels[g]):
                near = np.flatnonzero(labels[g] == l)
                ug, Pgg = u[g[near]], row[np.ix_(near, g[near])]
                score[:, l] += lam * (row[:, g[near]] @ ug) / s[g]
                square[:, l] -= (ug ** 2 * new[g[near]]).sum() - lam * (2.0 * ug @ there[near, l] - ug @ Pgg @ ug)
                if len(near) == size[l]:
                    score[:, l] = -np.inf
            out[g] = np.where(np.isfinite(score), score / np.sqrt(np.maximum(square, 1e-12)), -np.inf)
    return published, out


def one_collection(get, d, clock, name):
    labels, groups, weights, L = d["labels"], d["groups"], np.asarray(d["weights"], dtype=np.float64), d["label_count"]
    test, sizes, scores = d["fold"] != 0, np.bincount(labels, minlength=L), {}
    for s in SPACES:
        scores[s, PUBLISHED], scores[s, STRICT] = (x.astype(np.float32) for x in strict_scores(get(s).astype(np.float32), labels, groups, weights, L))
        clock(f"{name}, {s}")
    for rule in (PUBLISHED, STRICT):
        scores["joined", rule] = sum(zscore_rows(scores[s, rule].astype(np.float64)) for s in SPACES)
    rr = {f"{s}/{r}": reciprocal_ranks(x, labels) for (s, r), x in scores.items()}
    above = sizes[labels] > np.median(sizes[sizes > 0])
    return {"attributed": int(test.sum()), "authors": int(L), "by_authors_above_the_median": int((test & above).sum()),
            "systems": {k: figures(v[test], labels[test], L) for k, v in rr.items()},
            "published_minus_strict": compare(rr, [(f"{s}/{PUBLISHED}", f"{s}/{STRICT}") for s in EVERYTHING], groups, test, labels, L),
            "texts_whose_right_author_changes_place": {s: int((rr[f"{s}/{PUBLISHED}"] != rr[f"{s}/{STRICT}"])[test].sum()) for s in EVERYTHING}}


# ------------------------------------------------------------------ reading
def reading(blocks):
    """E1, for every collection and description: both differences below the margin."""
    return {n: {r["system"].split("/")[0]: bool(max(abs(r["mrr_difference"]), abs(r["artist_mean_difference"])) < MARGIN) for r in b["published_minus_strict"]}
            for n, b in blocks.items()}


def same_as_elsewhere(blocks):
    """The largest difference of the published weights to the results that the article rests on."""
    size, public, fresh = (json.loads((OUT.parent / f"competing_exemplars_{n}.json").read_text(encoding="utf-8")) for n in ("size", "public", "fresh"))
    out = {}
    for name, b in blocks.items():
        if name == "lyrics":
            there = {s: [size["even_crowd"]["mrr"][f"{s}/even"][x] for x in ("songs", "recall_at_1", "artists")] for s in EVERYTHING}
        else:
            block = (fresh["part_1_song_poems"] if name == "songshi" else public["part_1"][name])["not_trained"]
            there = {s: [block[f"{s}/competition, even crowd"][x] for x in ("mrr", "recall_at_1", "author_mean_mrr")] for s in EVERYTHING}
        gaps = [abs(x - b["systems"][f"{s}/{PUBLISHED}"][k]) for s in EVERYTHING for k, x in zip(("mrr", "recall_at_1", "author_mean_mrr"), there[s])]
        out[name] = {"figures_compared": len(gaps), "largest_difference": round(max(gaps, default=9.0), 4)}
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--private-root", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--only", nargs="*", default=COLLECTIONS)
    args = parser.parse_args()
    root, started, blocks = args.root.resolve(), time.time(), {}
    args.out.parent.mkdir(parents=True, exist_ok=True)

    def clock(what):
        print(f"  {time.time() - started:6.0f}s  {what}", flush=True)

    for name in args.only:
        if name == "lyrics":
            d, Ks, _ = load_spaces(args.private_root.resolve())
            get = Ks.pop
        else:
            d = collection(root, name)
            X = describe(root, name, d["texts"])
            get = lambda s, X=X: cosines(X[s])                                  # noqa: E731
        blocks[name] = one_collection(get, d, clock, name)
        for r in blocks[name]["published_minus_strict"]:
            print(f"   {r['system'].split('/')[0]:12s} {r['mrr_difference']:+.4f} {r['ci95']}   authors {r['artist_mean_difference']:+.4f} {r['artist_mean_ci95']}", flush=True)
        payload = {"arm": "competing exemplars: the limit of the even crowd without the text in question",
                   "status": "asked by a reader of the manuscript on 31 December 2026, after all results with the even crowd had been read; rule published before the run",
                   "corpus": {"content_sha256": V3_CONTENT_SHA256}, "margin": MARGIN, "collections": blocks, "same_as_elsewhere": same_as_elsewhere(blocks),
                   "verdict": {"E1_the_published_numbers_stand": reading(blocks)},
                   "privacy": "Aggregate scores only: no text, song identifier, per-author value, vector or similarity.",
                   "minutes": round((time.time() - started) / 60, 2)}
        args.out.write_bytes((json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    print(json.dumps({k: payload[k] for k in ("same_as_elsewhere", "verdict")}, indent=1))
    print(f"wrote {args.out.name} in {payload['minutes']} min")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
