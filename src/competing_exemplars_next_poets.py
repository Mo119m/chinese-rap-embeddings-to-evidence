#!/usr/bin/env python3
"""Must a limit for prolific authors cost the others? A test on 160 poets whom nobody had scored.

WHAT LED HERE. In the competition the texts of an author compete with each other, so authors known from hundreds of texts lose. The
even crowd (no author counts for more than the author with the median number of texts) gives most or all of it back, but in the
collections of poems it takes more from authors with few texts than rule F2 of src/competing_exemplars_fresh.py allows, for characters
and for the joined score. After these collections had been read, two remedies came to light:

  the softer limit      a text by an author with m known texts counts 1 / (1 + (m - 1) r), r = a / (a + e) from the first fold
                        (src/competing_exemplars_limits.py, src/competing_exemplars_level_field.py; 31 December 2026)
  the average first     the average of the known texts, in which every text counts as much as in the crowd, is subtracted from all
                        texts before they compete, as whitening usually does (src/competing_exemplars_average_first.py; 1 January 2027).
                        With the crowd as it is this costs the poets with many poems a good deal. With an even crowd it costs little
                        over poems, and the poets with few poems get a part of what the limit took back

The account says why the second may help. What all texts have in common lifts a wrong author's score the more, the more texts the author
has. The ridge holds it down but leaves a rest, and the less the crowd weighs, the larger the rest; an even crowd weighs less.

Both remedies were found on collections that had been read, so they prove nothing there. Here they are tried on new texts:

  songshi_next          all poems by the next 160 poets of the random order of which the 160 poets of "songshi" were the first
                        (src/public_corpora.py). Known before the run: the numbers of their poems (21,105 poems of at least 50 characters,
                        4,771 by one poet, 70 poets with fewer than 20, 46 with a hundred or more). No text had been scored.

WHAT IS COMPARED. Four folds are known and the fifth is attributed, results from folds 1 to 4, so neither a limit nor an average can
know anything about the text in question. Three crowds (as it is, even, softer limit), each with the average left to the ridge and with the
average subtracted first; the cosine; and the strongest simple rule on the other poems, the strengths of all patterns to a power below
one in an even crowd, with the exponents that the lyrics had chosen (src/competing_exemplars_simple_rules.py). Nothing is chosen on the
new poems. The same comparison, without the power, is repeated on poems, ci and songshi and on the lyrics: there it is no test, it only adds
the intervals that had not been calculated.

RULES, fixed before the new poets are scored. Each is read for words, characters, meaning and joined on songshi_next.
 N1 the even crowd repairs the competition (rule F2: over poems the whole interval of its difference to the crowd as it is lies above
    zero, over poets it loses less than 0.01, the whole interval)
 N2 the even crowd with the average subtracted first repairs it, by the same rule
 N3 the softer limit repairs it, by the same rule
 N4 the poets with fewer than 20 poems pay nothing for the way of N2, and for that of N3: over these poets it loses less than 0.01
    against the crowd as it is, the whole interval
 N5 the way of N2 finds more than the cosine, both intervals above zero
 N6 the way of N2 against that of N3, and N7 against the power, over poems and over poets: "better" if the interval lies above zero,
    "worse" if below, "as good" if above -0.01, else "open"
Expected from the collections that had been read: N1 holds for words and meaning only; N2, N3 and N5 hold for all four, N4 at least for the
way of N3; N6 better over poems; N7 as good or worse. Whatever comes out is reported. The even crowd of the other programs stays as it is.

CORRECTED BEFORE THE RUN (1 January 2027; no poem of the new poets had been scored). Two things above rest on programs in which all other
texts are known and an even crowd counted the text in question for its author (rule E1 in src/competing_exemplars_strict_limit.py).
  the average first     With four folds known, where nothing can know the author, the way of N2 gains 0.012, 0.011 and 0.017 over poets
                        against the plain even crowd in poems, ci and songshi (joined score; src/competing_exemplars_two_cures.py), not 0.022,
                        0.021 and 0.030, and the poets with few poems get a third to a half of what the limit took back, not most of it
  the power             Its results in an even crowd rested on that knowledge (see src/competing_exemplars_simple_rules.py). Its exponents
                        were found on the lyrics with the text in question in the crowd; so here, too, each text in question stands in the
                        crowd by itself, whoever wrote it. Before, the program treated it as a stranger to the patterns. Its weight is the
                        mean weight of the known texts. We had first planned the weight one, like that of a text in an even crowd of the
                        main programs; but a small power credits texts of equal weight above all, and in an even crowd the known texts
                        weigh far less than one unless their author has few. A language model that read the programs independently showed on invented
                        texts how much this would have held the power back
So N7 is read against the power with either crowd. Apart from that the rules N1 to N7 stay as they are. What we expect now: N2 holds for words
and meaning and may fail for characters and the joined score. N7: against the power with the crowd as it is as good or better over poems and
better over poets; against the power in an even crowd we expect nothing, no fair result of it having been seen on any collection.

    python src/competing_exemplars_public.py --root <root> --stage embed --only songshi_next          vectors of BGE-M3 (GPU)
    CHINESE_RAP_CORPUS=v3 python src/competing_exemplars_next_poets.py --private-root <root> --root <public root>

The result file is written after every collection; with --only the collections that stand in it already are kept.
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

from competing_exemplars import author_scores, reciprocal_ranks, scores_of_the_known, zscore_rows  # noqa: E402
from competing_exemplars_limits import FOLDS, WORTH, alike, counts  # noqa: E402
from competing_exemplars_public import BANDS, SPACES, describe, figures  # noqa: E402
from competing_exemplars_simple_rules import FLAT, patterns_of, scores_of_strangers, settings_of_the_lyrics, strengths  # noqa: E402
from competing_exemplars_v3 import above, compare, cosines_in_portions, load_spaces, wrong_authors_by_size  # noqa: E402
from corpus_v3 import V3_CONTENT_SHA256  # noqa: E402
from public_corpora import collection  # noqa: E402

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

OUT = ROOT / "results" / "retrieval-v3" / "competing_exemplars_next_poets.json"
NEW, READ_BEFORE = "songshi_next", ("poems", "ci", "songshi", "lyrics")
PLAIN, EVEN, SOFT, FIRST = "as it is", "even", "softer limit", ", average first"
CROWDS = {PLAIN: "no limit", EVEN: "median", SOFT: WORTH}                  # the names of the rules in competing_exemplars_limits
WAYS = tuple(crowd + tail for crowd in CROWDS for tail in ("", FIRST))
COSINE, POWER, POWER_PLAIN = "cosine", "power, even", "power, as it is"
EVERYTHING, FEW, MARGIN = (*SPACES, "joined"), 20, 0.01


# ------------------------------------------------------------------ the ways
def as_the_crowd_sees_them(K, known, count, first):
    """The similarities of all texts after the average of the texts `known` has been taken off (if `first`) and every vector has been
    multiplied by the square root of its weight `count`. K stays as it is."""
    A = K.copy()
    if first:
        part = count[known] / count[known].sum()
        near = K[:, known] @ part
        A -= near.astype(K.dtype)[:, None]
        A -= near.astype(K.dtype)[None, :]
        A += K.dtype.type(part @ near[known])
    v = np.sqrt(count).astype(K.dtype)
    A *= v[:, None]
    A *= v[None, :]
    return A


def four_folds_known(K, labels, groups, weights, L, fold, r, tell=lambda what: None):
    """{way: scores of the texts of folds 1 to 4}; the rows of the first fold stay zero."""
    out = {w: np.zeros((len(labels), L), np.float32) for w in (COSINE, *WAYS)}
    for k in FOLDS:
        at, known = np.flatnonzero(fold == k), np.flatnonzero(fold != k)
        out[COSINE][at] = author_scores(K, labels, groups, weights, L, at, fold != k)
        for crowd, rule in CROWDS.items():
            count = np.ones(len(labels))
            count[known] = counts(rule, labels[known], r)
            for tail in ("", FIRST):
                out[crowd + tail][at] = scores_of_the_known(as_the_crowd_sees_them(K, known, count, bool(tail)), known, labels, groups, weights, L, at)
        tell(f"fold {k}")
    return out


def power_of_the_patterns(K, X, labels, groups, weights, L, fold, exponent, crowd=EVEN, tell=lambda what: None):
    """The strengths of the patterns of a crowd to the power `exponent`, as in src/competing_exemplars_simple_rules.py: each text in question
    stands in the crowd by itself, with the mean weight of the known texts. X: the vectors, used instead of the similarities where they have
    fewer columns than there are known texts."""
    out = np.zeros((len(labels), L), np.float32)
    for k in FOLDS:
        at, known = np.flatnonzero(fold == k), np.flatnonzero(fold != k)
        count = counts(CROWDS[crowd], labels[known])
        root = np.sqrt(count)
        if X is not None and X.shape[1] < len(known):
            v, U = patterns_of(X=np.asarray(X, np.float64)[known] * root[:, None])
        else:
            A = np.array(K[np.ix_(known, known)], dtype=np.float64)
            A *= root[:, None]
            A *= root[None, :]
            v, U = patterns_of(A)
            del A
        out[at] = scores_of_strangers(v, U, strengths(FLAT, exponent, v), K[np.ix_(at, known)] * root, labels, groups, weights, L, at, known, exponent,
                                      weight=float(count.mean()))
        del v, U                                                            # before the patterns of the next fold are looked for
        tell(f"power, crowd {crowd}, fold {k}")
    return out


# ------------------------------------------------------------------ one collection
def pairs_of(ways):
    against_plain = [(f"{s}/{w}", f"{s}/{PLAIN}") for w in WAYS if w != PLAIN for s in EVERYTHING]
    others = [(EVEN + FIRST, EVEN), (EVEN + FIRST, SOFT), (EVEN + FIRST, COSINE), (EVEN, COSINE), (SOFT, COSINE), (PLAIN, COSINE)]
    others += [(w, p) for p in (POWER, POWER_PLAIN) if p in ways for w in (EVEN + FIRST, EVEN, SOFT)]
    return against_plain, [(f"{s}/{a}", f"{s}/{b}") for a, b in others for s in EVERYTHING]


def study(get, d, clock, name, vectors=None, exponents=None):
    """get(description) -> similarities. `exponents`: with the power of the patterns, too, in an even crowd and with the crowd as it is."""
    labels, groups, weights, L, fold = d["labels"], d["groups"], d["weights"], d["label_count"], d["fold"]
    sizes, test, scores, agree = np.bincount(labels, minlength=L), np.isin(fold, FOLDS), {}, {}
    for s in SPACES:
        K = get(s).astype(np.float32, copy=False)
        agree[s] = alike(K, labels, groups, np.flatnonzero(fold == 0))

        def tell(what, s=s):
            clock(f"{name}, {s}: {what}")
        scores |= {(s, w): x[test] for w, x in four_folds_known(K, labels, groups, weights, L, fold, agree[s], tell).items()}
        if exponents:
            for w, crowd in ((POWER, EVEN), (POWER_PLAIN, PLAIN)):
                scores[s, w] = power_of_the_patterns(K, vectors if s == "meaning" else None, labels, groups, weights, L, fold, exponents[s], crowd, tell)[test]
        del K
    for w in {w for _, w in scores}:
        scores["joined", w] = sum(zscore_rows(scores[s, w].astype(np.float64)) for s in SPACES)
    truth, size = labels[test], sizes[labels[test]]
    rr = {f"{s}/{w}": reciprocal_ranks(x, truth) for (s, w), x in scores.items()}
    against_plain, others = pairs_of({w for _, w in scores})
    everything, few = np.ones(int(test.sum()), bool), size < FEW
    out = {"attributed": int(test.sum()), "authors": int(L), "authors_with_fewer_than_20_texts": int((sizes < FEW).sum()),
           "how_alike_two_texts_by_one_author_are": {s: round(x, 5) for s, x in agree.items()},
           "systems": {k: figures(x, truth, L, sizes) for k, x in sorted(rr.items())},
           "minus_the_crowd_as_it_is": compare(rr, against_plain, groups[test], everything, truth, L),
           "other_differences": compare(rr, others, groups[test], everything, truth, L),
           "authors_with_fewer_than_20_texts_minus_the_crowd_as_it_is": compare(rr, against_plain, groups[test], few, truth, L)}
    if name != "lyrics":                                                   # too few artists have fifty songs to publish them by number
        out["by_number_of_texts"] = {band: {"authors": int(((sizes >= lo) & (sizes <= hi)).sum()), "attributed": int(m.sum())} |
                                     {k: round(float(x[m].mean()), 4) for k, x in sorted(rr.items())}
                                     for band, lo, hi in BANDS for m in [(size >= lo) & (size <= hi)] if m.any()}
        out["wrong_authors_by_number_of_texts"] = {f"{s}/{w}": wrong_authors_by_size(x, truth, sizes, BANDS) for (s, w), x in sorted(scores.items())}
    return out


# ------------------------------------------------------------------ reading
def row(rows, a, b):
    return next(r for r in rows if r["system"] == a and r["minus"] == b)


def repairs(r):
    """Rule F2 of src/competing_exemplars_fresh.py."""
    return bool(r["ci95"][0] > 0 and r["artist_mean_ci95"][0] > -MARGIN)


def standing(interval):
    low, high = interval
    return "better" if low > 0 else "worse" if high < 0 else "as good" if low > -MARGIN else "open"


def reading(b):
    first, few = b["minus_the_crowd_as_it_is"], b["authors_with_fewer_than_20_texts_minus_the_crowd_as_it_is"]

    def both(a, c):
        return {s: {over: standing(row(b["other_differences"], f"{s}/{a}", f"{s}/{c}")[key]) for over, key in (("texts", "ci95"), ("authors", "artist_mean_ci95"))}
                for s in EVERYTHING}
    out = {rule: {s: repairs(row(first, f"{s}/{way}", f"{s}/{PLAIN}")) for s in EVERYTHING}
           for rule, way in (("N1_even_crowd_repairs", EVEN), ("N2_even_crowd_after_the_average_repairs", EVEN + FIRST), ("N3_softer_limit_repairs", SOFT))}
    out["N4_authors_with_few_texts_pay_nothing"] = {way: {s: row(few, f"{s}/{way}", f"{s}/{PLAIN}")["artist_mean_ci95"][0] > -MARGIN for s in EVERYTHING}
                                                    for way in (EVEN + FIRST, SOFT)}
    out["N5_more_than_the_cosine"] = {s: bool(above(row(b["other_differences"], f"{s}/{EVEN + FIRST}", f"{s}/{COSINE}"))) for s in EVERYTHING}
    out["N6_average_first_against_the_softer_limit"] = both(EVEN + FIRST, SOFT)
    if f"joined/{POWER}" in b["systems"]:
        out["N7_average_first_against_the_power"] = both(EVEN + FIRST, POWER)
        out["N7_average_first_against_the_power_with_the_crowd_as_it_is"] = both(EVEN + FIRST, POWER_PLAIN)
    return out


def same_as_elsewhere(blocks):
    """The largest difference between the crowds without the step and the comparison of limits (src/competing_exemplars_limits.py)."""
    there = json.loads(OUT.with_name("competing_exemplars_limits.json").read_text(encoding="utf-8"))["collections"]
    return {n: round(max(abs(b["systems"][f"{s}/{crowd}"][what] - there[n]["systems"][f"{s}/{rule}"][what])
                         for s in EVERYTHING for crowd, rule in CROWDS.items() for what in ("mrr", "author_mean_mrr")), 4) for n, b in blocks.items() if n in there}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--private-root", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--only", nargs="*", default=(NEW, *READ_BEFORE))
    args = parser.parse_args()
    before = json.loads(args.out.read_text(encoding="utf-8")) if args.out.is_file() and set(args.only) != {NEW, *READ_BEFORE} else {}
    root, started, blocks, about = args.root.resolve(), time.time(), before.get("collections", {}), before.get("about_the_new_collection", {})
    exponents = {s: settings_of_the_lyrics()[FLAT, s] for s in SPACES}
    args.out.parent.mkdir(parents=True, exist_ok=True)

    def clock(what):
        print(f"  {time.time() - started:6.0f}s  {what}", flush=True)

    def write():
        payload = {"arm": "competing exemplars: must a limit for prolific authors cost the others?",
                   "status": {"test": [n for n in blocks if n == NEW], "had_been_read_before": [n for n in blocks if n != NEW],
                              "rules": "N1 to N7, published before the new poets were scored"},
                   "design": {"known": "four folds, the fifth attributed; results from folds 1 to 4", PLAIN: "every text counts one", EVEN: "min(1, median / m)", SOFT: "1 / (1 + (m - 1) r)",
                              "average first": "the average of the known texts, counted as in the crowd, subtracted from every text before the rebuild",
                              "power": {"exponents_of_the_lyrics": exponents, "the text in question": "stands in the crowd by itself, with the mean weight of the known texts"}},
                   "corpus": {"content_sha256": V3_CONTENT_SHA256}, "about_the_new_collection": about, "margin": MARGIN, "collections": blocks,
                   "verdict": {n: reading(b) for n, b in blocks.items()}, "largest_difference_to_the_comparison_of_limits": same_as_elsewhere(blocks),
                   "privacy": "Aggregate scores only: no text, song identifier, per-author value, vector or similarity.", "minutes": round(before.get("minutes", 0.0) + (time.time() - started) / 60, 2)}
        args.out.write_bytes((json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
        return payload

    for name in args.only:
        if name == "lyrics":
            d, Ks, _ = load_spaces(args.private_root.resolve())
            blocks[name] = study(Ks.pop, d, clock, name)
        else:
            c = collection(root, name)
            X = describe(root, name, c["texts"])
            about |= {k: v for k, v in c["about"].items()} if name == NEW else {}
            clock(f"{name}: {c['about']['texts']:,} texts by {c['about']['authors']} authors")
            blocks[name] = study(lambda s: cosines_in_portions(X[s]), c, clock, name, X["meaning"], exponents if name == NEW else None)
            del c, X
        payload = write()
        for s in EVERYTHING:
            print(f"{name}, {s}: " + "  ".join(f"{k.split('/')[1]} {v['mrr']:.4f}/{v['author_mean_mrr']:.4f}" for k, v in blocks[name]["systems"].items() if k.startswith(s + "/")))
        print(json.dumps(payload["verdict"][name], indent=1), flush=True)
    print("largest difference to the comparison of limits:", payload["largest_difference_to_the_comparison_of_limits"])
    print(f"wrote {args.out.name} in {payload['minutes']} min")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
