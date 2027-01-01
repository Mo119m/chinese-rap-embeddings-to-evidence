#!/usr/bin/env python3
"""Two questions about the even crowd that a reader of the manuscript asked on 31 December 2026.

  Which crowd?       Where some authors are known from hundreds of texts, a plain and an even crowd differ, and which one is better
                     depends on the collection and on what is wanted (all texts, or every author counted once). Can one find out
                     beforehand? A fifth of the texts whose authors are known is attributed with both crowds, and the better one is
                     taken for the rest. In poems, ci and songshi this is the first fold, all other poems being known; for the forum
                     members it is every fifth post to be attributed, the ones on which the settings of the rivals were chosen.
  Even against even  The even crowd knows how many texts every author has; the old remedy, subtracting the average text, does not.
                     The fair counterpart subtracts the average of the authors' averages, so that an author with much text does not
                     set the norm (Laramee 2018 does so for Delta). Only known texts make up this average. In poems, ci and songshi
                     every text is attributed in turn, and the average is made anew for every fold, from the other four: neither
                     the text in question nor a near-copy of it may take part, because it would weigh the more the fewer texts its
                     own author has, and so give the answer away. (A reviewer of the code found the first version at fault here,
                     before it had been run.)

The results of both crowds on the texts of folds 1 to 4 (members: the other four fifths) had been read before this program was
written. Those on the first fifth had been seen for the ci, on which the even crowd was worked out. For the poems they stood in a
file published two hours earlier, for words, characters and meaning in the mean over texts ("first_fold" in
results/retrieval-v3/competing_exemplars_simple_rules.json). The choices for the ci and these three for the poems are therefore no
predictions; "W1_known_beforehand" lists them. The other average had not been tried.

READING RULES, fixed before the run.
 W1 the crowd is chosen for every collection, description and aim (mean over texts, mean over authors) by the higher figure on the
    first fifth. The choice is "right" if the interval of its difference to the other crowd on the remaining texts lies above
    zero, "wrong" if it lies below zero, and "no matter" otherwise. The known texts are said to tell which crowd to take if no
    choice for the joined score is wrong.
 W2 the even crowd is said to do more than the fair counterpart if, for the joined score, its lead over the average of the authors'
    averages subtracted has both intervals above zero in every collection.

"cosine", "average text subtracted" and both crowds must give the numbers of the other programs again ("same_as_elsewhere").

The even crowd was scored again on 1 January 2027. Where all other texts of a collection are known, its limit had counted the text
in question for its author, which tells a little about the answer (rule E1 in src/competing_exemplars_strict_limit.py). Now only the
other texts are counted, and the text in question takes part with the weight one (scores_with_an_even_crowd in
src/competing_exemplars.py). Since that day, too, intervals come from 100,000 resamples instead of 2,000. The rules are read as they were
written.

    python src/competing_exemplars_which_crowd.py --root <root>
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

from competing_exemplars import author_scores, reciprocal_ranks, unit_diagonal, zscore_rows  # noqa: E402
from competing_exemplars_fresh import SETS_THE_RIVALS, SIZES, one_vote, places  # noqa: E402
from competing_exemplars_public import EVEN, LIMIT, SPACES, competitions, describe, figures, subtracted  # noqa: E402
from competing_exemplars_v3 import above, compare, cosines  # noqa: E402
from public_corpora import SEED, collection  # noqa: E402

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

OUT = ROOT / "results" / "retrieval-v3" / "competing_exemplars_which_crowd.json"
PLAIN, CENTRED, FAIR = "competition", "average text subtracted", "average of the authors' averages subtracted"
RULES, EVERYTHING = ("cosine", CENTRED, FAIR, PLAIN, EVEN), (*SPACES, "joined")
AIMS = {"mean over texts": ("mrr", "ci95"), "mean over authors": ("author_mean_mrr", "artist_mean_ci95")}


def fair_average(K, labels, weights, support):
    """Cosines after the average of the authors' averages has been subtracted; only texts that may speak make up the averages."""
    w = np.where(support, weights, 0.0)
    mass = np.bincount(labels, weights=w)
    p = np.divide(w, mass[labels], out=np.zeros(len(w)), where=mass[labels] > 0) / (mass > 0).sum()
    to_average = K @ p
    return unit_diagonal(K - to_average[None, :] - to_average[:, None] + p @ to_average)


def scores_after_the_fair_average(K, labels, groups, weights, L, queries, support, fold=None):
    """With `fold`, every text is known and attributed in turn; the average for the texts of a fold is made from the other folds."""
    if fold is None:
        return author_scores(fair_average(K, labels, weights, support), labels, groups, weights, L, queries, support)
    out = np.empty((len(queries), L))
    for k in np.unique(fold[queries]):
        at = fold[queries] == k
        out[at] = author_scores(fair_average(K, labels, weights, support & (fold != k)), labels, groups, weights, L, queries[at], support)
    return out


def five_rules(K, labels, groups, weights, L, queries, support, fold=None):
    out = {"cosine": author_scores(K, labels, groups, weights, L, queries, support),
           CENTRED: author_scores(subtracted(K), labels, groups, weights, L, queries, support),
           FAIR: scores_after_the_fair_average(K, labels, groups, weights, L, queries, support, fold)}
    out[PLAIN], out[EVEN] = competitions(K, labels, groups, weights, L, queries, support)
    return out


def chosen(rr, truth, groups, develop, L):
    """W1: which crowd the first fifth recommends, and what the rest says."""
    pairs = [(f"{s}/{EVEN}", f"{s}/{PLAIN}") for s in EVERYTHING]
    rows, out = {r["system"].split("/")[0]: r for r in compare(rr, pairs, groups, ~develop, truth, L)}, {}
    for s in EVERYTHING:
        first = {x: figures(rr[f"{s}/{x}"][develop], truth[develop], L) for x in (PLAIN, EVEN)}
        rest = {x: figures(rr[f"{s}/{x}"][~develop], truth[~develop], L) for x in (PLAIN, EVEN)}
        for aim, (figure, interval) in AIMS.items():
            take = EVEN if first[EVEN][figure] > first[PLAIN][figure] else PLAIN
            low, high = rows[s][interval] if take == EVEN else [-x for x in reversed(rows[s][interval])]
            out[f"{s}, {aim}"] = {"first_fifth": {x: first[x][figure] for x in first}, "take": take, "the_rest": {x: rest[x][figure] for x in rest},
                                  "chosen_minus_other_on_the_rest": [round(low, 4), round(high, 4)],
                                  "choice": "right" if low > 0 else "wrong" if high < 0 else "no matter"}
    return out


def results(rr, truth, groups, develop, L):
    """rr: "description/rule" -> one reciprocal rank per attributed text (members: the mean over the six numbers of known posts)."""
    rest = ~develop
    pairs = [(f"{s}/{a}", f"{s}/{b}") for s in EVERYTHING for a, b in ((EVEN, FAIR), (PLAIN, FAIR), (FAIR, CENTRED))]
    return {"attributed": {"first fifth": int(develop.sum()), "the rest": int(rest.sum())},
            "systems": {k: {f: v for f, v in figures(x[rest], truth[rest], L).items() if f != "recall_at_1"} for k, x in rr.items()},
            "differences": compare(rr, pairs, groups, rest, truth, L), "which_crowd": chosen(rr, truth, groups, develop, L)}


def with_catalogues_as_they_are(root, name, clock):
    c = collection(root, name)
    X = describe(root, name, c["texts"])
    labels, groups, weights, L = c["labels"], c["groups"], c["weights"], c["label_count"]
    everything, scores = np.arange(len(labels)), {}
    for s in SPACES:
        got = five_rules(cosines(X[s]), labels, groups, weights, L, everything, np.ones(len(labels), bool), c["fold"])
        scores |= {(s, r): x.astype(np.float32) for r, x in got.items()}
        clock(f"{name}, {s}")
    scores |= {("joined", r): sum(zscore_rows(scores[s, r].astype(np.float64)) for s in SPACES) for r in RULES}
    return results({f"{s}/{r}": reciprocal_ranks(x, labels) for (s, r), x in scores.items()}, labels, groups, c["fold"] == 0, L)


def with_numbers_set_by_us(root, clock):
    """The forum members of src/competing_exemplars_fresh.py: the same draws, the same posts."""
    c = collection(root, "members")
    X = describe(root, "members", c["texts"])
    labels, groups, L, known = c["labels"], c["groups"], c["label_count"], c["use"] == "known"
    place, asked = places(labels, c["use"]), np.flatnonzero(c["use"] == "asked")
    truth, develop = labels[asked], place[asked] % SETS_THE_RIVALS == 0
    start = np.random.default_rng(SEED).permutation(L)
    numbers, scores = [np.asarray(SIZES)[(start + turn) % len(SIZES)] for turn in range(len(SIZES))], {}
    for s in SPACES:
        K = cosines(X[s]).astype(np.float32)
        for turn, number in enumerate(numbers):
            use = np.concatenate([asked, np.flatnonzero(known & (place < number[labels]))])
            support = np.arange(len(use)) >= len(asked)
            got = five_rules(K[np.ix_(use, use)].astype(np.float64), labels[use], groups[use], one_vote(labels[use], groups[use], support), L,
                             np.arange(len(asked)), support)
            scores |= {(s, r, turn): x for r, x in got.items()}
        clock(f"members, {s}")
    turns = range(len(SIZES))
    scores |= {("joined", r, turn): sum(zscore_rows(scores[s, r, turn]) for s in SPACES) for r in RULES for turn in turns}
    return results({f"{s}/{r}": np.mean([reciprocal_ranks(scores[s, r, turn], truth) for turn in turns], 0) for s in EVERYTHING for r in RULES},
                   truth, groups[asked], develop, L)


def same_as_elsewhere(blocks):
    """The largest difference to the MRR of the same rules in the other programs."""
    out = {}
    for name, block in blocks.items():
        f = OUT.parent / ("competing_exemplars_public.json" if name in ("poems", "ci") else "competing_exemplars_fresh.json")
        d = json.loads(f.read_text(encoding="utf-8"))
        there = (d["part_1"][name] if name in ("poems", "ci") else d["part_1_song_poems"] if name == "songshi" else {"not_trained": d["part_2_members"]["systems"]})["not_trained"]
        out[name] = round(max(abs(there[f"{s}/{r}"]["mrr"] - block["systems"][f"{s}/{r}"]["mrr"]) for s in EVERYTHING for r in RULES if r != FAIR), 4)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--only", nargs="*", default=("members", "poems", "ci", "songshi"))
    args = parser.parse_args()
    root, started = args.root.resolve(), time.time()

    def clock(what):
        print(f"  {time.time() - started:6.0f}s  {what}", flush=True)
    blocks = {n: with_numbers_set_by_us(root, clock) if n == "members" else with_catalogues_as_they_are(root, n, clock) for n in args.only}
    lead = {n: next(r for r in b["differences"] if r["system"] == f"joined/{EVEN}" and r["minus"] == f"joined/{FAIR}") for n, b in blocks.items()}
    verdict = {"W1_the_known_texts_tell_which_crowd_to_take": all(
                   x["choice"] != "wrong" for b in blocks.values() for k, x in b["which_crowd"].items() if k.startswith("joined")),
               "W1_choices": {n: {k: f"{x['take']}: {x['choice']}" for k, x in b["which_crowd"].items()} for n, b in blocks.items()},
               "W1_known_beforehand": {"ci": "all", "poems": [f"{s}, mean over texts" for s in SPACES]},
               "W2_more_than_the_fair_counterpart": {n: above(r) for n, r in lead.items()}}
    payload = {"arm": "competing exemplars: which crowd, and the average of the authors' averages",
               "status": "asked by a reader of the manuscript on 31 December 2026; rules published before the run",
               "limit_of_an_even_crowd": LIMIT, "collections": blocks, "same_as_elsewhere": same_as_elsewhere(blocks), "verdict": verdict,
               "privacy": "Public texts; aggregate scores only.", "minutes": round((time.time() - started) / 60, 2)}
    args.out.write_bytes((json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    for n, b in blocks.items():
        print(f"\n{n}")
        for k, x in b["systems"].items():
            print(f"   {k:60s} {x['mrr']:.4f}  authors {x['author_mean_mrr']:.4f}")
        for k, x in b["which_crowd"].items():
            print(f"   {k:32s} first fifth {x['first_fifth']}  rest {x['the_rest']}  take {x['take']}: {x['choice']} {x['chosen_minus_other_on_the_rest']}")
    print(json.dumps({k: v for k, v in payload.items() if k in ("same_as_elsewhere", "verdict")}, indent=1))
    print(f"wrote {args.out.name} in {payload['minutes']} min")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
