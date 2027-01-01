#!/usr/bin/env python3
"""Must the average text be subtracted before the known texts compete?

WHY. In effect the competition is whitening with a ridge, with one difference: whitening usually subtracts the average first (for
sentence vectors: Su et al. 2021, arXiv 2103.15316). The competition does not. It leaves the average to the ridge, which holds
down the strongest pattern, mostly the average, like every other. A reader of the manuscript asked on 31 December 2026, after all
other results had been read, what the missing step would change. This program answers that and changes nothing in the method.

THE WAYS. K holds the cosines of all texts, mu is the average of the texts that take part.
  competition                  the method: rebuild from K with ridge 1, credits, fair share
  average first                the usual order: mu is subtracted from every vector, K_ij becomes (x_i - mu)'(x_j - mu); then the
                               same three steps with ridge 1
  average first, length one    the same, but every vector is brought back to length one after the subtraction. An average pattern
                               then has the strength 1 again, which is what the ridge of 1 stands for
  average subtracted           no competition: the cosine after the subtraction, for comparison. Here mu is always the average of the
                               known texts. The "average text subtracted" of the earlier programs takes all texts at hand, in the
                               forum with the posts still to be attributed and those on the other topic, for the members with the
                               posts still to be attributed; elsewhere the two are the same
Where authors are known from different numbers of texts, the first three are also run with an even crowd. A text then counts by
its weight in the average as well.

COLLECTIONS AND RULES are those of src/competing_exemplars_v3.py (lyrics, folds 1 to 4 attributed), part 1 of
src/competing_exemplars_public.py (news, forum, ci, poems) and src/competing_exemplars_fresh.py (songshi, and the members in six
turns). Nothing is trained or tuned here.

READING RULES, fixed before the run. Whatever comes out is reported, and the method stays as it is.
 V1 "average first" against the competition, for words, characters, meaning and joined, in every collection, with the crowd as it is
    and with an even one: it "helps" where both intervals of the difference (over texts, over authors) lie above zero, "hurts"
    where both lie below zero, "changes nothing" where both lie within 0.01 of zero; otherwise "not separated".
 V2 "average first, length one" against the competition is read in the same way.

KNOWN BEFOREHAND. The reader had tried the first way on two small parts of the public texts. News with 5 to 60 reports for every
journalist: joined MRR 0.849 instead of 0.851. Ci by poets with at most 60 texts: 0.367 instead of 0.387 over texts, the same over
poets. On the lyrics nobody had tried it.

The MRR of the competition and its share of right first places must be those of the other programs ("same_as_elsewhere"). The result
file is written after every collection. With --only the collections are added to the file that is there.

The even crowd was scored again on 1 January 2027. Where all other texts of a collection are known, its limit had counted the text
in question for its author, which tells a little about the answer (rule E1 in src/competing_exemplars_strict_limit.py). Now only the
other texts are counted, and the text in question takes part with the weight one (scores_with_an_even_crowd in
src/competing_exemplars.py), and intervals come from 100,000 resamples. The rules are read as they were written. The average of an even
crowd had been made with the same weights. Now the text in question counts one in it as well; for the third way, where the lengths
of all vectors depend on it, the average is made for every fifth of the texts from the other four.

    CHINESE_RAP_CORPUS=v3 python src/competing_exemplars_average_first.py --private-root <root> --root <public root>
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

from competing_exemplars import (  # noqa: E402
    author_scores, compete, even_weights, reciprocal_ranks, scores_of_the_known, scores_with_an_even_crowd, unit_diagonal, zscore_rows)
from competing_exemplars_fresh import SETS_THE_RIVALS, SIZES, one_vote, places  # noqa: E402
from competing_exemplars_public import BANDS, LIMIT, SPACES, describe, figures, tasks_of  # noqa: E402
from competing_exemplars_v3 import compare, cosines, load_spaces, wrong_authors_by_size  # noqa: E402
from corpus_v3 import V3_CONTENT_SHA256  # noqa: E402
from public_corpora import SEED, collection  # noqa: E402

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

OUT = ROOT / "results" / "retrieval-v3" / "competing_exemplars_average_first.json"
OURS, FIRST, LENGTH, ALONE = "competition", "average first", "average first, length one", "average subtracted"
EVEN = ", even crowd"
EVERYTHING, MARGIN, FIFTHS = (*SPACES, "joined"), 0.01, 5
COLLECTIONS = ("lyrics", "news", "forum", "members", "ci", "songshi", "poems")


# ------------------------------------------------------------------ the ways
def without_the_average(K, known, count):
    """(x_i - mu)'(x_j - mu) for all texts i and j; mu is the average of the texts `known`, text j counted count[j] times."""
    part = count[known] / count[known].sum()
    near = K[:, known] @ part
    return K - near[:, None] - near[None, :] + float(part @ near[known])


def ways(K, labels, groups, weights, L, queries, support):
    """{way: scores}; the ways with an even crowd only where authors have different numbers of known texts. The matrices of similarities
    are kept in 32 bits between the steps, to save memory; the rebuild itself works in 64 bits."""
    known, ones, every_other = np.flatnonzero(support), np.ones(len(labels)), support.all()
    even = ones.copy()
    even[known] = even_weights(labels[known])

    def read(A, count):
        if every_other:
            return author_scores(compete(A), labels, groups, weights, L, queries, support)
        return scores_of_the_known(A, known, labels, groups, weights, L, queries, even=count is not ones)
    out = {}
    if every_other and (even != 1).any():
        out[OURS + EVEN] = scores_with_an_even_crowd(K, labels, groups, weights, L, queries)
        out[FIRST + EVEN] = scores_with_an_even_crowd(K, labels, groups, weights, L, queries, average_first=True)
        out[LENGTH + EVEN], fifth = np.empty((len(queries), L)), groups % FIFTHS
        for k in np.unique(fifth[queries]):
            at, others = fifth[queries] == k, np.flatnonzero(fifth != k)
            count = ones.copy()
            count[others] = even_weights(labels[others])
            A = unit_diagonal(without_the_average(K, others, count)).astype(np.float32)
            out[LENGTH + EVEN][at] = scores_with_an_even_crowd(A, labels, groups, weights, L, queries[at])
            del A
    for count, tail in ((ones, ""), *(() if every_other or (even == 1).all() else ((even, EVEN),))):
        out[OURS + tail] = read(K, count)
        A = without_the_average(K, known, count).astype(np.float32)
        out[FIRST + tail] = read(A, count)
        A = unit_diagonal(A)
        out[LENGTH + tail] = read(A, count)
        if not tail:
            out[ALONE] = author_scores(A, labels, groups, weights, L, queries, support)
        del A
    return {k: x.astype(np.float32) for k, x in out.items()}


def joined(scores):
    return scores | {("joined", r): sum(zscore_rows(scores[s, r].astype(np.float64)) for s in SPACES) for r in {r for _, r in scores}}


def pairs_of(rules):
    """Every way with the average first against the competition with the same crowd."""
    return [(f"{s}/{way}{tail}", f"{s}/{OURS}{tail}") for tail in ("", EVEN) if OURS + tail in rules for way in (FIRST, LENGTH) for s in EVERYTHING]


# ------------------------------------------------------------------ the collections
def catalogues_as_they_are(get, d, clock, name):
    """Lyrics, news, the two tasks of the forum, ci, songshi and poems. get(description) -> cosines."""
    labels, groups, weights, L = d["labels"], d["groups"], d["weights"], d["label_count"]
    tasks, scores, out = tasks_of(d), {}, {}
    for s in SPACES:
        K = get(s).astype(np.float32)
        for task, (queries, support, _) in tasks.items():
            scores.setdefault(task, {}).update({(s, r): x for r, x in ways(K, labels, groups, weights, L, queries, support).items()})
            clock(f"{name}{task}, {s}")
        del K
    for task, (queries, support, develop) in tasks.items():
        test, truth, sizes = ~develop, labels[queries], np.bincount(labels[support], minlength=L)
        x = joined(scores.pop(task))
        rr = {f"{s}/{r}": reciprocal_ranks(v, truth) for (s, r), v in x.items()}
        block = {"attributed": int(test.sum()), "authors": int(L), "systems": {k: figures(v[test], truth[test], L, sizes) for k, v in sorted(rr.items())},
                 "minus_the_competition": compare(rr, pairs_of({r for _, r in x}), groups[queries], test, truth, L)}
        if name in ("ci", "songshi", "poems"):
            size = sizes[truth]
            block["by_number_of_texts"] = {band: {"authors": int(((sizes >= lo) & (sizes <= hi)).sum()), "attributed": int(m.sum())} |
                                           {k: round(float(v[m].mean()), 4) for k, v in sorted(rr.items())}
                                           for band, lo, hi in BANDS for m in [test & (size >= lo) & (size <= hi)] if m.any()}
            block["wrong_authors_by_number_of_texts"] = {f"{s}/{r}": wrong_authors_by_size(v[test], truth[test], sizes, BANDS) for (s, r), v in sorted(x.items())}
        out[name + task] = block
        clock(f"{name}{task}: compared")
    return out


def numbers_set_by_us(root, clock):
    """The forum members of src/competing_exemplars_fresh.py: the same draws, the same posts, six turns; the mean over the turns."""
    c = collection(root, "members")
    X = describe(root, "members", c["texts"])
    labels, groups, L, known = c["labels"], c["groups"], c["label_count"], c["use"] == "known"
    place, asked = places(labels, c["use"]), np.flatnonzero(c["use"] == "asked")
    truth, test = labels[asked], place[asked] % SETS_THE_RIVALS != 0
    start = np.random.default_rng(SEED).permutation(L)
    turns = [(np.asarray(SIZES)[(start + turn) % len(SIZES)], {}) for turn in range(len(SIZES))]
    for s in SPACES:
        K = cosines(X[s]).astype(np.float32)
        for number, scores in turns:
            use = np.concatenate([asked, np.flatnonzero(known & (place < number[labels]))])
            support = np.arange(len(use)) >= len(asked)
            got = ways(K[np.ix_(use, use)].astype(np.float64), labels[use], groups[use], one_vote(labels[use], groups[use], support), L,
                       np.arange(len(asked)), support)
            scores.update({(s, r): x for r, x in got.items()})
        clock(f"members, {s}")
        del K
    each = [{f"{s}/{r}": reciprocal_ranks(x, truth) for (s, r), x in joined(scores).items()} for _, scores in turns]
    rr = {k: np.mean([x[k] for x in each], 0) for k in each[0]}
    return {"members": {"attributed": int(test.sum()), "times": len(SIZES), "authors": int(L),
                        "systems": {k: figures(v[test], truth[test], L) | {"recall_at_1": round(float(np.mean([(x[k][test] == 1).mean() for x in each])), 4)}   # first in each turn, then the mean
                                    for k, v in sorted(rr.items())},
                        "minus_the_competition": compare(rr, pairs_of({k.split("/")[1] for k in rr}), groups[asked], test, truth, L)}}


# ------------------------------------------------------------------ reading
def side(row):
    lo1, hi1, lo2, hi2 = (*row["ci95"], *row["artist_mean_ci95"])
    if min(lo1, lo2) > 0:
        return "helps"
    if max(hi1, hi2) < 0:
        return "hurts"
    return "changes nothing" if max(abs(x) for x in (lo1, hi1, lo2, hi2)) < MARGIN else "not separated"


def earlier_results():
    return [json.loads((OUT.parent / f"competing_exemplars{name}.json").read_text(encoding="utf-8")) for name in ("", "_public", "_fresh", "_size")]


def same_as_elsewhere(blocks, earlier):
    """The largest difference to the other programs, for the MRR and the share of right first places of the competition."""
    (main, public, fresh, size), out = earlier, {}
    lyrics = main["confirmation"]["systems"] | {f"{k.split('/')[0]}/{OURS + EVEN}": {"mrr": x["songs"], "recall_at_1": x["recall_at_1"]}
                                                for k, x in size["even_crowd"]["mrr"].items() if k.endswith("/even")}
    for name, b in blocks.items():
        there = (lyrics if name == "lyrics" else fresh["part_2_members"]["systems"] if name == "members"
                 else (fresh["part_1_song_poems"] if name == "songshi" else public["part_1"][name])["not_trained"])
        gaps = [abs(there[k][x] - v[x]) for k, v in b["systems"].items() if k.split("/")[1] in (OURS, OURS + EVEN) and k in there for x in ("mrr", "recall_at_1")]
        out[name] = {"figures_compared": len(gaps), "largest_difference": round(max(gaps, default=9.0), 4)}
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--private-root", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--only", nargs="*", default=COLLECTIONS)
    args = parser.parse_args()
    root, started, earlier = args.root.resolve(), time.time(), earlier_results()
    there = json.loads(args.out.read_text(encoding="utf-8")) if args.only is not COLLECTIONS and args.out.is_file() else {"collections": {}}
    if there["collections"] and there.get("limit_of_an_even_crowd") != LIMIT:
        raise SystemExit(f"{args.out.name} was made with another limit: run all collections")
    blocks = there["collections"]
    args.out.parent.mkdir(parents=True, exist_ok=True)

    def clock(what):
        print(f"  {time.time() - started:6.0f}s  {what}", flush=True)

    def write():
        verdict = {rule: {n: {r["system"].replace(way, "").replace("/,", ",").rstrip("/"): side(r) for r in b["minus_the_competition"] if r["system"].split("/")[1].removesuffix(EVEN) == way}
                          for n, b in blocks.items()} for rule, way in (("V1_average_first", FIRST), ("V2_average_first_length_one", LENGTH))}
        payload = {"arm": "competing exemplars: the average text subtracted before the rebuild", "limit_of_an_even_crowd": LIMIT,
                   "status": "asked by a reader of the manuscript on 31 December 2026, after all other results had been read; rules published before the run",
                   "corpus": {"content_sha256": V3_CONTENT_SHA256}, "margin": MARGIN, "collections": blocks, "same_as_elsewhere": same_as_elsewhere(blocks, earlier),
                   "verdict": verdict, "privacy": "Aggregate scores only: no text, song identifier, per-author value, vector or similarity.",
                   "minutes": round((time.time() - started) / 60, 2)}
        args.out.write_bytes((json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
        return payload

    for name in args.only:
        if name == "members":
            got = numbers_set_by_us(root, clock)
        elif name == "lyrics":
            d, Ks, _ = load_spaces(args.private_root.resolve())
            got = catalogues_as_they_are(Ks.pop, d, clock, name)
        else:
            c = collection(root, name)
            X = describe(root, name, c["texts"])
            got = catalogues_as_they_are(lambda s: cosines(X[s]), c, clock, name)
        blocks |= got
        for k, b in got.items():
            print(f"\n{k}: {b['attributed']:,} texts")
            for row in b["minus_the_competition"]:
                print(f"   {row['system']:50s} {row['mrr_difference']:+.4f} {row['ci95']}   authors {row['artist_mean_difference']:+.4f} {row['artist_mean_ci95']}   {side(row)}", flush=True)
        payload = write()
    print(json.dumps({k: payload[k] for k in ("same_as_elsewhere", "verdict")}, indent=1))
    print(f"wrote {args.out.name} in {payload['minutes']} min")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
