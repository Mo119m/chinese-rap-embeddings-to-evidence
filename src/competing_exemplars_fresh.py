#!/usr/bin/env python3
"""Two collections that nobody had looked at: does the even crowd do what it was made for?

The competition was made for the lyrics. On other public collections (src/competing_exemplars_public.py) two things came to light.
Texts that are still to be attributed must not compete. And an author's own texts compete with each other, so that poets known
from hundreds of poems were found less often than with the cosine. The cure, the even crowd (src/competing_exemplars.py: no author
counts for more in the crowd than the author with the median number of texts), was worked out on development texts of those
collections, after their results had been read. So it has to be tried on texts that had no part in it. This program and the
rules below were written and published before any score had been computed on these two:

  songshi   poems by 160 poets of the Song dynasty, 5 to 1,030 by each
  members   posts by 120 members of a network of English question-and-answer sites, none of whom is in the other program

How they are read stands in src/public_corpora.py. Nothing is chosen for them: features, encoder, ridge 1 and the joined score are
those of the lyrics, and the even crowd is the one of src/competing_exemplars.py.

PART 1, POEMS: CATALOGUES AS THEY ARE. Part 1 of src/competing_exemplars_public.py, function for function: rules that are not
trained, every poem attributed by all others, the rivals' settings chosen on the first fold and the results taken from the other
four; then trained classifiers and the competition when four folds are known.

PART 2, MEMBERS: WE SET HOW MANY TEXTS ARE KNOWN. Ten posts of every member are attributed. A member is known from 5, 10, 20, 40, 80
or 160 other posts. These numbers are given out at random, each to twenty members, and passed on five times, so that every member
is known once from every number and every post is attributed six times. Posts that are neither known nor to be attributed do not
exist, and those to be attributed do not compete. Two of the ten posts choose the rivals' settings, the other eight are the results.

READING RULES, each read for words, characters, meaning and joined.
 F1 the competition with an even crowd finds more than the cosine if both intervals of the difference (texts, authors) are above
    zero: in the poems, and for the members with the six numbers taken together;
 F2 the even crowd repairs what the competition does to authors with many texts if, in the poems, it is above the crowd as it is
    over texts, the whole interval, and loses less than 0.01 over authors, the whole interval;
 F3 the number of known texts matters less if the advantage of 160 over 5 known posts is smaller than for the cosine, the whole
    interval over members;
 F4 knowing more does not hurt if no more than 0.01 is lost with 160 known posts against 40, the whole interval over members. The
    account in src/competing_exemplars.py expects the even crowd to pass, and the crowd as it is to fail wherever its turning
    point, sqrt(e (e + 1)) / a, lies well below 160;
 F5 trained classifiers do better, or worse, than the competition with an even crowd in the poems if both intervals of the
    difference are on one side of zero.

The even crowd was scored again on 1 January 2027. Where all other texts of a collection are known, its limit had counted the text
in question for its author, which tells a little about the answer (rule E1 in src/competing_exemplars_strict_limit.py). Now only the
other texts are counted, and the text in question takes part with the weight one (scores_with_an_even_crowd in
src/competing_exemplars.py). Since that day intervals come from 100,000 resamples instead of 2,000, the noise correction may also take
nothing off and takes less off for texts that share a leakage group without being copies (private_part in src/text_baselines_v3.py), and for
the poems a second share is chosen for the mean over authors. The rules are read as they were written. The trained
classifiers are tried with C up to 10, often the best value; src/competing_exemplars_public_trained.py searches further, and F5 is to be
read there.

    python src/competing_exemplars_public.py --root <root> --stage embed --only songshi members       vectors of BGE-M3
    python src/competing_exemplars_fresh.py --root <root>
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

from competing_exemplars import reciprocal_ranks, zscore_rows  # noqa: E402
from competing_exemplars_public import (  # noqa: E402
    EVEN, LIMIT, LOSS, SPACES, UNTRAINED, account, describe, interval, part_1, untrained)
from competing_exemplars_v3 import above, compare, cosines  # noqa: E402
from public_corpora import SEED, collection  # noqa: E402

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

OUT = ROOT / "results" / "retrieval-v3" / "competing_exemplars_fresh.json"
EVERYTHING = (*SPACES, "joined")
SIZES, ENOUGH = (5, 10, 20, 40, 80, 160), 40
SETS_THE_RIVALS = 5                                       # one asked post in five
FOR_THE_ACCOUNT = 10                                      # c and a are estimated on so many known posts of every member


def places(labels, use):
    """The place of every text among those of its author with the same use, in the order of the collection."""
    out = np.zeros(len(labels), int)
    for u in np.unique(use):
        for l in np.unique(labels):
            m = np.flatnonzero((labels == l) & (use == u))
            out[m] = np.arange(len(m))
    return out


def one_vote(labels, groups, support):
    """Weights of the texts that may speak: near-copies by one author count once together."""
    w = np.zeros(len(labels))
    _, which, count = np.unique(np.stack([labels, groups])[:, support], axis=1, return_inverse=True, return_counts=True)
    w[support] = 1.0 / count[which.ravel()]
    return w


def part_2(root, clock):
    """Returns the block for the JSON and the verdicts F1, F3 and F4."""
    c = collection(root, "members")
    X = describe(root, "members", c["texts"])
    labels, groups, L, known = c["labels"], c["groups"], c["label_count"], c["use"] == "known"
    if L % len(SIZES):
        raise SystemExit("the number of members is not a multiple of the number of sizes")
    place, asked = places(labels, c["use"]), np.flatnonzero(c["use"] == "asked")
    truth, develop = labels[asked], place[asked] % SETS_THE_RIVALS == 0
    start = np.random.default_rng(SEED).permutation(L)
    numbers = [np.asarray(SIZES)[(start + turn) % len(SIZES)] for turn in range(len(SIZES))]
    scores, settings, law = {}, {}, {}
    for s in SPACES:
        K = cosines(X[s]).astype(np.float32)
        law[s] = account(K, labels, groups, np.flatnonzero(known & (place < FOR_THE_ACCOUNT)), np.zeros(0))
        law[s].pop("authors_with_more_texts")
        for turn, number in enumerate(numbers):
            use = np.concatenate([asked, np.flatnonzero(known & (place < number[labels]))])
            support = np.arange(len(use)) >= len(asked)
            got, settings[f"{s}, turn {turn + 1}"] = untrained(
                K[np.ix_(use, use)].astype(np.float64), labels[use], groups[use], one_vote(labels[use], groups[use], support), L,
                np.arange(len(asked)), support, develop)
            scores |= {(s, r, turn): x.astype(np.float32) for r, x in got.items()}
            clock(f"members, {s}, turn {turn + 1}")
        del K
    for r in UNTRAINED:
        for turn in range(len(SIZES)):
            scores["joined", r, turn] = sum(zscore_rows(scores[s, r, turn].astype(np.float64)) for s in SPACES)

    test, size = ~develop, np.stack([number[truth] for number in numbers])
    names = [(s, r) for s in EVERYTHING for r in UNTRAINED]
    rr = {k: np.stack([reciprocal_ranks(scores[*k, turn], truth) for turn in range(len(SIZES))]) for k in names}
    own = {k: np.stack([scores[*k, turn][np.arange(len(truth)), truth] for turn in range(len(SIZES))]) for k in names if k[1] in ("competition", EVEN)}

    def by_member(x):
        """number of known posts -> one value per member"""
        return {n: np.asarray([x[(size == n) & test & (truth == l)].mean() for l in range(L)]) for n in SIZES}
    per = {k: by_member(x) for k, x in rr.items()}
    most, least = SIZES[-1], SIZES[0]
    wrong = {}
    for k in names:
        gets = np.zeros(len(SIZES))
        for turn, number in enumerate(numbers):
            first = scores[*k, turn][test].argmax(1)
            gets += np.asarray([(number[first[first != truth[test]]] == n).sum() for n in SIZES])
        wrong[k] = {str(n): round(float(v), 4) for n, v in zip(SIZES, gets / gets.sum())}
    systems = {f"{s}/{r}": {"mrr": round(float(rr[s, r][:, test].mean()), 4), "recall_at_1": round(float((rr[s, r][:, test] == 1).mean()), 4),
                            "known_posts": {str(n): interval(per[s, r][n]) for n in SIZES},
                            f"{most}_minus_{least}": interval(per[s, r][most] - per[s, r][least]),
                            f"{most}_minus_{ENOUGH}": interval(per[s, r][most] - per[s, r][ENOUGH]),
                            "share_of_wrong_first_places_by_the_size_of_who_gets_them": wrong[s, r]} for s, r in names}
    pairs = [((s, x), (s, r)) for s in EVERYTHING for x in ("competition", EVEN) for r in UNTRAINED[:UNTRAINED.index(x)]]
    rows = compare({"/".join(k): x.mean(0) for k, x in rr.items()}, [("/".join(a), "/".join(b)) for a, b in pairs], groups[asked], test, truth, L)
    for row, (a, b) in zip(rows, pairs):
        row["known_posts"] = {str(n): interval(per[a][n] - per[b][n]) for n in SIZES}
        row[f"{most}_minus_{least}"] = interval(per[a][most] - per[a][least] - per[b][most] + per[b][least])
    block = {"members": L, "posts_attributed": int(test.sum()), "times": len(SIZES), "texts_known": [int(n.sum()) for n in numbers],
             "systems": systems, "competition_minus": rows, "account": law, "settings": settings, "collection": c["about"],
             "mean_score_of_the_right_author": {"/".join(k): {n: round(float(v.mean()), 5) for n, v in by_member(x).items()} for k, x in own.items() if k[0] != "joined"}}

    def row(s, ours, rival):
        return next(r for r in rows if r["system"] == f"{s}/{ours}" and r["minus"] == f"{s}/{rival}")
    return block, {"F1": {s: above(row(s, EVEN, "cosine")) for s in EVERYTHING},
                   "F3": {s: row(s, EVEN, "cosine")[f"{most}_minus_{least}"]["ci95"][1] < 0 for s in EVERYTHING},
                   "F4": {r: {s: systems[f"{s}/{r}"][f"{most}_minus_{ENOUGH}"]["ci95"][0] > -LOSS for s in EVERYTHING} for r in ("cosine", "competition", EVEN)}}


def verdict(poems, members):
    def row(s, rival):
        return next(r for r in poems["competition_minus"] if r["system"] == f"{s}/{EVEN}" and r["minus"] == f"{s}/{rival}")

    def side(r):
        return "competition better" if above(r) else "competition worse" if max(r["ci95"][1], r["artist_mean_ci95"][1]) < 0 else "not separated"
    return {"F1_even_crowd_above_cosine": {"songshi": {s: above(row(s, "cosine")) for s in EVERYTHING}, "members": members["F1"]},
            "F2_even_crowd_repairs": {s: row(s, "competition")["ci95"][0] > 0 and row(s, "competition")["artist_mean_ci95"][0] > -LOSS for s in EVERYTHING},
            "F3_size_matters_less": members["F3"], "F4_knowing_more_does_not_hurt": members["F4"],
            "F5_against_trained_classifiers": {r["minus"]: side(r) for r in poems["competition_minus_trained"] if r["system"].endswith(f"/{EVEN}")}}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    root, started = args.root.resolve(), time.time()

    def clock(what):
        print(f"  {time.time() - started:6.0f}s  {what}", flush=True)
    block, members = part_2(root, clock)
    poems = part_1(root, args.jobs, clock, ("songshi",))["songshi"]
    payload = {"arm": "competing exemplars on two collections that nobody had looked at", "limit_of_an_even_crowd": LIMIT,
               "design": {"chosen_for_these_collections": "nothing: features, encoder, ridge 1, joined score and even crowd are as they were",
                          "published_before_any_score": "this program with its reading rules; the history of the repository shows when",
                          "settings_of_rivals": "best on the first fold of the poems and on two of the ten posts of every member, which are not in the results",
                          "trained_classifiers": "C up to 10, ridges down to 0.03; competing_exemplars_public_trained.json searches further, and rule F5 is to be read there",
                          "resampling": "leakage groups; authors"},
               "part_1_song_poems": poems, "part_2_members": block, "verdict": verdict(poems, members),
               "privacy": "Aggregate scores of public texts; no text is repeated.", "minutes": round((time.time() - started) / 60, 2)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes((json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    print(json.dumps(payload["verdict"], ensure_ascii=False, indent=1))
    print(f"wrote {args.out.name} in {payload['minutes']} min")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
