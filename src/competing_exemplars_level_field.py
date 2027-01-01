#!/usr/bin/env python3
"""Why do authors with very many texts lose in a plain crowd, and what does a limit at the median change?

The account says that the crowd damps the score of an author with k known texts, right or wrong, by 1 / sqrt(ka + e + lam): the texts
of one author compete with each other, the more the more there are. In a plain crowd authors with many texts are damped most. In an
even crowd (at most the median number m0) an author far beyond the median is damped by 1 / sqrt(m0 a + m0 e / k + lam) only, which is
less than an author with few texts: the limit does not level the field, it tips it the other way. Two rules level it in the account:

  own texts stand aside      every author is scored with a crowd of the known texts by all others
  what the texts are worth   a text by an author with k known texts counts 1 / (1 + (k - 1) r) in the crowd, r = a / (a + e)

Both are in src/competing_exemplars_limits.py, whose result had been read when this was written. Known beforehand, therefore: the MRR
of all rules, over texts, over authors and by number of texts; and, from src/competing_exemplars_public.py and
src/competing_exemplars_fresh.py, which wrong authors come first with the plain and the even crowd. NOT known: which wrong authors
come first under the two level rules, and every interval of a difference to the plain crowd.

Rules for reading, written before the run (collections of poems: poems, ci, songshi; four folds known, the fifth attributed):
 D1 the reason: the texts of authors with a hundred texts or more are found more often when the author's own texts stand aside than in
    the plain crowd, the whole interval above zero. Read for words, characters, meaning and joined. (The sign is known already.)
 D2 the favour: among the wrong authors, those with a hundred texts or more come first more often under both level rules than in the
    plain crowd, and more often still in the even crowd; for those with five to nine texts the order is the reverse.
 D3 the level: under a level rule the two groups come first equally often in relation to their numbers; their ratio (a hundred or more
    over five to nine) lies between 1/2 and 2.
 D4 the repair: "what the texts are worth" repairs the competition by rule P5 of src/competing_exemplars_public.py: above the plain
    crowd over texts, the whole interval, and less than 0.01 below it over authors, the whole interval.

Whatever comes out, the even crowd stays the published limit: it was fixed before the fresh collections were scored, this was not.

    python src/competing_exemplars_level_field.py --root <folder of the archives>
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
from competing_exemplars_limits import ASIDE, FOLDS, WORTH, alike, scored  # noqa: E402
from competing_exemplars_public import BANDS, SPACES, describe, figures  # noqa: E402
from competing_exemplars_v3 import compare, cosines, wrong_authors_by_size  # noqa: E402
from public_corpora import SEED, collection  # noqa: E402

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

OUT = ROOT / "results" / "retrieval-v3" / "competing_exemplars_level_field.json"
PLAIN, EVEN = "no limit", "median"
RULES = (PLAIN, ASIDE, WORTH, EVEN)
FEW, MANY = BANDS[0][0], BANDS[-1][0]
EVERYTHING = (*SPACES, "joined")


def one_collection(root, name, clock):
    c = collection(root, name)
    X = describe(root, name, c["texts"])
    labels, groups, weights, L, fold = c["labels"], c["groups"], c["weights"], c["label_count"], c["fold"]
    sizes, test, scores, agree = np.bincount(labels, minlength=L), np.isin(fold, FOLDS), {}, {}
    for s in SPACES:
        K = cosines(X[s]).astype(np.float32)
        agree[s] = alike(K, labels, groups, np.flatnonzero(fold == 0))
        for rule in RULES:
            rng, got = np.random.default_rng(SEED), np.zeros((len(labels), L), np.float32)
            for k in FOLDS:
                at = np.flatnonzero(fold == k)
                got[at] = scored(rule, K, np.flatnonzero(fold != k), labels, groups, weights, L, at, rng, agree[s])
            scores[s, rule] = got[test]
            clock(f"{name}, {s}: {rule}")
        del K
    for rule in RULES:
        scores["joined", rule] = sum(zscore_rows(scores[s, rule].astype(np.float64)) for s in SPACES)
    truth, size = labels[test], sizes[labels[test]]
    rr = {f"{s}/{r}": reciprocal_ranks(x, truth) for (s, r), x in scores.items()}
    low, high = next((lo, hi) for band, lo, hi in BANDS if band == MANY)
    many, everything = (size >= low) & (size <= high), np.ones(int(test.sum()), bool)
    pairs = [(f"{s}/{a}", f"{s}/{b}") for s in EVERYTHING for a, b in ((ASIDE, PLAIN), (WORTH, PLAIN), (EVEN, PLAIN), (EVEN, WORTH))]
    return {"attributed": int(test.sum()), "authors": L, "how_alike_two_texts_by_one_author_are": {s: round(x, 5) for s, x in agree.items()},
            "systems": {k: figures(x, truth, L) for k, x in rr.items()},
            "differences": compare(rr, pairs, groups[test], everything, truth, L),
            "texts_of_authors_with_a_hundred_or_more": {"texts": int(many.sum()), "systems": {k: round(float(x[many].mean()), 4) for k, x in rr.items()},
                                                        "differences": compare(rr, pairs, groups[test], many, truth, L)},
            "by_number_of_texts": {band: {k: round(float(x[m].mean()), 4) for k, x in rr.items()}
                                   for band, lo, hi in BANDS for m in [(size >= lo) & (size <= hi)] if m.any()},
            "wrong_authors_by_number_of_texts": {f"{s}/{r}": wrong_authors_by_size(x, truth, sizes, BANDS) for (s, r), x in scores.items()}}


def row(rows, a, b):
    return next(r for r in rows if r["system"] == a and r["minus"] == b)


def reading(block):
    """The four rules for one collection."""
    first = {k: {band: b[band]["first_as_a_multiple_of_their_share"] for band in (FEW, MANY)} for k, b in block["wrong_authors_by_number_of_texts"].items()}
    out = {"D1_own_texts_aside_helps_the_prolific": {}, "D2_order_of_the_favour": {}, "D3_level": {}, "D4_worth_repairs": {}}
    for s in EVERYTHING:
        out["D1_own_texts_aside_helps_the_prolific"][s] = row(block["texts_of_authors_with_a_hundred_or_more"]["differences"], f"{s}/{ASIDE}", f"{s}/{PLAIN}")["ci95"][0] > 0
        out["D2_order_of_the_favour"][s] = {r: bool(first[f"{s}/{PLAIN}"][MANY] < first[f"{s}/{r}"][MANY] < first[f"{s}/{EVEN}"][MANY]
                                                    and first[f"{s}/{PLAIN}"][FEW] > first[f"{s}/{r}"][FEW] > first[f"{s}/{EVEN}"][FEW]) for r in (ASIDE, WORTH)}
        ratio = {r: first[f"{s}/{r}"][MANY] / max(first[f"{s}/{r}"][FEW], 1e-9) for r in RULES}
        out["D3_level"][s] = {r: {"ratio": round(x, 2), "level": bool(0.5 <= x <= 2.0)} for r, x in ratio.items()}
        d = row(block["differences"], f"{s}/{WORTH}", f"{s}/{PLAIN}")
        out["D4_worth_repairs"][s] = bool(d["ci95"][0] > 0 and d["artist_mean_ci95"][0] > -0.01)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--only", nargs="*", default=("poems", "ci", "songshi"))
    args = parser.parse_args()
    root, started = args.root.resolve(), time.time()

    def clock(what):
        print(f"  {time.time() - started:6.0f}s  {what}", flush=True)
    collections = {n: one_collection(root, n, clock) for n in args.only}
    earlier = OUT.with_name("competing_exemplars_limits.json")
    same = None
    if earlier.is_file():
        there = json.loads(earlier.read_text(encoding="utf-8"))["collections"]
        same = round(max(abs(x[what] - there[n]["systems"][k][what]) for n, b in collections.items() if n in there
                         for k, x in b["systems"].items() for what in ("mrr", "author_mean_mrr")), 4)
    payload = {"arm": "competing exemplars: why prolific authors lose in a plain crowd, and what a limit at the median changes",
               "design": {"status": "written after the comparison of limits had been read; rules D1 to D4 before this run",
                          "known": "four folds, the fifth attributed", PLAIN: "the crowd as it is", EVEN: "the even crowd",
                          ASIDE: "every author is scored with a crowd of the known texts by all others", WORTH: "1 / (1 + (k - 1) r)"},
               "collections": collections, "verdict": {n: reading(b) for n, b in collections.items()},
               "largest_difference_to_the_comparison_of_limits": same,
               "privacy": "Aggregate scores of public texts; no text is repeated.", "minutes": round((time.time() - started) / 60, 2)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes((json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    for n, b in collections.items():
        print(n)
        for s in EVERYTHING:
            for r in RULES:
                w = b["wrong_authors_by_number_of_texts"][f"{s}/{r}"]
                print(f"   {s:10s} {r:26s} {b['systems'][f'{s}/{r}']['mrr']:.4f}/{b['systems'][f'{s}/{r}']['author_mean_mrr']:.4f}  a hundred or more "
                      f"{b['texts_of_authors_with_a_hundred_or_more']['systems'][f'{s}/{r}']:.4f}  wrong ones first: {FEW} {w[FEW]['first_as_a_multiple_of_their_share']:.2f}x, "
                      f"{MANY} {w[MANY]['first_as_a_multiple_of_their_share']:.2f}x")
    print(json.dumps(payload["verdict"], indent=1))
    print("largest difference to the comparison of limits:", same)
    print(f"wrote {args.out.name} in {payload['minutes']} min")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
