#!/usr/bin/env python3
"""The cosine at its best: what is left of the gain if common features are taken out of the vectors beforehand, as anybody can do?

Asked by a reader of the manuscript on 31 December 2026, after all other results on the lyrics had been read. The article compares
the method with the cosine of the same vectors, and in these vectors nothing is dropped for being common. That is not the best
choice for the cosine: without the runs of characters that stand in more than 2% of the songs its MRR rises from 0.328 to 0.452
(src/competing_exemplars_simple_rules.py; figures of the lyrics as they were cleaned in December 2026). What the three descriptions then
reach together had never been calculated.

WAYS TO PREPARE THE VECTORS, each followed by bringing every vector back to length one.
  words, characters   the weights of the main run
                      no floor: the rarity of a word in n_t of n songs is ln(n / n_t), so that a word in every song counts nothing
                      common dropped: whatever stands in more than a given share of the songs is left out (eight shares, 50% to 0.2%; the
                      last two were added on 1 January 2027, because in the joined score 1% had been the best for the characters)
  meaning             the vectors of the main run
                      the average song subtracted
A description alone gets the way with the highest MRR of the cosine on the development songs (fold 0). For the joined score all
10 x 10 x 2 = 200 combinations are tried there and the best one is taken. Since 1 January 2027 both choices are also made for the mean over
artists, and the results over artists are read with these as well ("for_the_mean_over_artists").

COMPARED on folds 1-4, with the three descriptions joined: the cosine of the main run, the cosine at its best, the competition
among the vectors that suit the cosine best, and the method as published (the competition among the vectors of the main run). Every
description alone: the method minus the cosine in its best way, for either mean (added before the run of 1 January 2027, for the table of
the article, in which every rival has the setting that is best for the mean of the column; no reading rule rests on it).

READING RULES, fixed before the run.
 B1 The method is better than the cosine at its best if both intervals of the difference, over songs and over artists, lie above
    zero.
 B2 The competition is worth having even after common features have been taken out by hand if it lifts the very vectors that suit
    the cosine best, again by both intervals.
Both are read a second time with the interval over artists taken from the combination that was chosen for the mean over artists.
KNOWN BEFOREHAND: all figures of the cosine for words and for characters alone, and for the embedding with the average subtracted.
Not known: any joined score, and hence how much of the joined gain can be had in this way.

    CHINESE_RAP_CORPUS=v3 python src/competing_exemplars_strong_cosine_v3.py --private-root <root>
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy import sparse

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from competing_exemplars import author_scores, compete, reciprocal_ranks, unit_diagonal, zscore_rows  # noqa: E402
from competing_exemplars_simple_rules import SHARES as FIRST_SHARES  # noqa: E402
from competing_exemplars_simple_rules import common_dropped, no_floor  # noqa: E402
from competing_exemplars_trained_together_v3 import chosen_together  # noqa: E402
from competing_exemplars_trained_v3 import by_aim  # noqa: E402
from competing_exemplars_v3 import DEVELOPMENT_FOLD, SPACES, above, compare, cosines, load_spaces, summary  # noqa: E402
from corpus_v3 import V3_CONTENT_SHA256  # noqa: E402

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

OUT = ROOT / "results" / "retrieval-v3" / "competing_exemplars_strong_cosine.json"
SHARES = (*FIRST_SHARES, 0.005, 0.002)
MAIN, RARE, CENTRED = "weights of the main run", "no floor", "average subtracted"
COSINE, BEST, SAME, OURS = "cosine", "cosine at its best", "competition among the same vectors", "competition"


def subtracted(K):
    return unit_diagonal(K - K.mean(0)[None, :] - K.mean(1)[:, None] + K.mean())


def ways(space, K, X=None):
    """name -> a function that gives the cosines between all songs after the vectors have been prepared in that way."""
    if space == "meaning":
        return {MAIN: lambda: K, CENTRED: lambda: subtracted(K)}
    return {MAIN: lambda: K, RARE: lambda: cosines(no_floor(X))} | {f"common dropped, {s:g}": (lambda s=s: cosines(common_dropped(X, s))) for s in SHARES}


def standardised(scores):
    """Within every song mean zero and standard deviation one. A song with nothing left in its vector tells nothing: zero for every artist."""
    with np.errstate(invalid="ignore"):
        return np.nan_to_num(zscore_rows(scores), nan=0.0)


def together(z, combination):
    return sum(z[s][way] for s, way in zip(SPACES, combination))


def best_combination(z, truth):
    """z[space][way]: standardised scores of the development songs. Returns the best combination and the MRR of all of them."""
    tried = {c: float(reciprocal_ranks(together(z, c), truth).mean()) for c in itertools.product(*(z[s] for s in SPACES))}
    return max(tried, key=tried.get), tried


def study(K, vectors, labels, groups, weights, L, fold, clock=lambda what: None):
    """K[space]: cosines of the main run. vectors[space]: the sparse vectors of words and of characters."""
    test, develop = fold != DEVELOPMENT_FOLD, fold == DEVELOPMENT_FOLD
    small, prepared = np.bincount(labels, minlength=L)[labels] < 20, {s: ways(s, K[s], vectors.get(s)) for s in SPACES}

    def scored(A):
        return author_scores(A, labels, groups, weights, L)
    z, alone, competed = {s: {} for s in SPACES}, {}, {}
    for s in SPACES:
        seen, competed[s] = {}, scored(compete(K[s]))
        for name, make in prepared[s].items():
            x = scored(make())
            z[s][name], rr = standardised(x).astype(np.float32), reciprocal_ranks(x, labels)
            seen[name] = (float(rr[develop].mean()), rr)
            clock(f"{s}: {name}")
        best = max(seen, key=lambda k: seen[k][0])
        over_artists = {k: by_aim(rr[develop], labels[develop], L)["artists"] for k, (_, rr) in seen.items()}
        other = max(over_artists, key=over_artists.get)
        ours = reciprocal_ranks(competed[s], labels)

        def system_and_difference(way):
            return {"system": summary(seen[way][1][test], labels[test], L, weights[test], small[test]),
                    "differences": compare({OURS: ours, BEST: seen[way][1]}, [(OURS, BEST)], groups, test, labels, L)}
        alone[s] = {"way": best, "development_mrr": {k: round(x, 4) for k, (x, _) in seen.items()},
                    "mrr": {k: round(float(rr[test].mean()), 4) for k, (_, rr) in seen.items()}, **system_and_difference(best),
                    "for_the_mean_over_artists": {"way": other, "development_mrr": over_artists, **system_and_difference(other)}}
    on_fold_0 = {s: {k: x[develop] for k, x in z[s].items()} for s in SPACES}
    chosen, tried = best_combination(on_fold_0, labels[develop])
    there, there_mrr = chosen_together(on_fold_0, labels[develop], L)[0]["artists"]
    there = tuple(there[s] for s in SPACES)
    clock("joined: " + ", ".join(chosen) + "; for the mean over artists: " + ", ".join(there))
    joined = {COSINE: together(z, (MAIN,) * 3), BEST: together(z, chosen)}
    joined[SAME] = sum(standardised(scored(compete(prepared[s][way]()))) for s, way in zip(SPACES, chosen))
    clock(SAME)
    joined[OURS] = sum(standardised(x) for x in competed.values())
    rr = {k: reciprocal_ranks(x, labels) for k, x in joined.items()}
    rr2 = dict(rr) if there == chosen else rr | {
        BEST: reciprocal_ranks(together(z, there), labels),
        SAME: reciprocal_ranks(sum(standardised(scored(compete(prepared[s][way]()))) for s, way in zip(SPACES, there)), labels)}
    return {"alone": alone,
            "joined": {"ways": dict(zip(SPACES, chosen)), "combinations_tried": len(tried), "development_mrr": {"the best": round(tried[chosen], 4), MAIN: round(tried[(MAIN,) * 3], 4)},
                       "systems": {k: summary(x[test], labels[test], L, weights[test], small[test]) for k, x in rr.items()},
                       "differences": compare(rr, [(OURS, BEST), (BEST, COSINE), (SAME, BEST), (SAME, OURS)], groups, test, labels, L),
                       "for_the_mean_over_artists": {
                           "ways": dict(zip(SPACES, there)), "development_mrr": there_mrr, "systems": {k: summary(rr2[k][test], labels[test], L, weights[test], small[test]) for k in (BEST, SAME)},
                           "differences": compare(rr2, [(OURS, BEST), (BEST, COSINE), (SAME, BEST), (SAME, OURS)], groups, test, labels, L)}}}


def same_as_elsewhere(got):
    """The largest difference to the figures that other programs have published."""
    main, simple, controls = (json.loads((OUT.parent / f"competing_exemplars{name}.json").read_text(encoding="utf-8")) for name in ("", "_simple_rules", "_controls"))
    gaps = [abs(got["joined"]["systems"][k][x] - main["confirmation"]["systems"][f"joined/{k}"][x]) for k in (COSINE, OURS) for x in ("mrr", "recall_at_1", "artist_mean_mrr")]
    for s in ("words", "characters"):
        there = simple["part_1_common_words"][s]
        gaps += [abs(got["alone"][s]["mrr"][way] - there["systems"][f"{way}/cosine"]["mrr"]) for way in (MAIN, RARE)]
        gaps += [abs(got["alone"][s]["development_mrr"][f"common dropped, {share}"] - x) for share, x in there["common_dropped"]["cosine"]["development_mrr"].items()]
    gaps.append(abs(got["alone"]["meaning"]["mrr"][CENTRED] - controls["other_corrections"]["meaning"]["systems"]["average song subtracted"]["mrr"]))
    return {"figures_compared": len(gaps), "largest_difference": round(max(gaps), 4)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--private-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    started = time.time()

    def clock(what):
        print(f"  {time.time() - started:6.0f}s  {what}", flush=True)
    d, K, folder = load_spaces(args.private_root.resolve())
    vectors = {s: sparse.load_npz(folder / f"X_{s}.npz").tocsr() for s in ("words", "characters")}
    got = study(K, vectors, d["labels"], d["groups"], d["weights"], d["label_count"], d["fold"], clock)
    rows, over_artists = ({(r["system"], r["minus"]): r for r in x["differences"]} for x in (got["joined"], got["joined"]["for_the_mean_over_artists"]))

    def either(pair):
        return rows[pair]["ci95"][0] > 0 and over_artists[pair]["artist_mean_ci95"][0] > 0
    payload = {"arm": "competing exemplars: the cosine at its best, after common features have been taken out",
               "status": "asked by a reader of the manuscript on 31 December 2026, after all other results on the lyrics had been read; rules published before the run",
               "corpus": {"content_sha256": V3_CONTENT_SHA256, "songs": len(d["labels"]), "artists": d["label_count"]}, "queries": int((d["fold"] != DEVELOPMENT_FOLD).sum())} | got | {
               "same_as_elsewhere": same_as_elsewhere(got),
               "verdict": {"B1_the_method_is_better_than_the_cosine_at_its_best": above(rows[OURS, BEST]), "B2_the_competition_lifts_the_vectors_that_suit_the_cosine_best": above(rows[SAME, BEST]),
                           "B1_with_a_combination_for_either_mean": either((OURS, BEST)), "B2_with_a_combination_for_either_mean": either((SAME, BEST))},
               "privacy": "Aggregate scores only: no text, song identifier, per-artist value or vector.", "minutes": round((time.time() - started) / 60, 2)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes((json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    print(json.dumps({s: {"way": x["way"]} | x["system"] for s, x in got["alone"].items()}, indent=1))
    print(json.dumps(got["joined"], indent=1))
    print(json.dumps({k: payload[k] for k in ("same_as_elsewhere", "verdict")}, indent=1))
    print(f"wrote {args.out.name} in {payload['minutes']} min")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
