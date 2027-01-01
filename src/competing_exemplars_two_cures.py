#!/usr/bin/env python3
"""Two cures for prolific authors, head to head on poets who had never been scored.

WHY. Where some authors are known from hundreds of texts, these texts hold each other down in the competition. Two cures are at hand.
  OURS          an even crowd with the average text subtracted first (src/competing_exemplars_next_poets.py, N2's way). It has to know how
                many texts everybody has. Nothing is learned from the labels beyond that, and nothing is tuned.
  THE RIVAL     whitening within authors (src/competing_exemplars_within_authors.py), known from speaker recognition (Hatch et al. 2006) and
                proposed for classes of images by Jung, Kim and Lee on 29 December 2026 (arXiv 2612.46136). It learns from the labels what
                varies within authors and divides out only that. Its ridge, who counts how much, and whether the average text is subtracted
                first are chosen on the development texts, for every description alone and, for the joined score, for the three together.
In the comparison of 1 January 2027 the rival was ahead of the even crowd on all three collections of poems, over poems and over poets, and
ahead of the crowd as it is over poems. But it could choose one setting for the mean over poems and another one for the mean over poets, and
whoever uses a method has one system. So the rival is read twice here: with a setting of its own for either mean, and with one for both.

COLLECTIONS. The test are the next 160 Song poets (songshi_next), of whom nothing had been scored when this was written. Tang poems (poems),
ci, the first 160 Song poets (songshi) and the lyrics had been read before; they are shown, and test nothing. Everywhere four folds are
known and the fifth is attributed; the settings of the rival are chosen on the first fold, and the results are those of the other four. On
the four older collections the rival keeps the settings that are published in competing_exemplars_within_authors.json.

ONE SETTING FOR BOTH MEANS is, for every description, the one among those tried whose MRR over texts and mean MRR over authors on the
development texts have the largest sum; for the joined score it is the combination of three settings with the largest sum.

READING RULES, fixed before the run. MRR of ours minus that of the rival, with its interval: "better" if it lies above zero, "worse" if below
zero, "as good" if it stays above -0.01, "open" otherwise, as in N6. Read for the joined score, which counts, and for every description.
(The questions come in another order than in rule G1 of src/competing_exemplars_within_authors.py: an interval between -0.01 and zero is
"worse" here and "as good" there.)
 H1 a setting for either mean: over texts against the rival with the settings chosen for the mean over texts, over authors against the rival
    with those chosen for the mean over authors.
 H2 one setting for both means: over texts and over authors against the same rival.
What we expect of the joined score on the new poets: H1 worse over texts and as good over authors; H2 as good or better in both means.
For completeness both are also read with the softer limit (every text counts what it is worth, N3's way), with the plain even crowd and with
the crowd as it is in the place of ours.

KNOWN BEFOREHAND. Joined MRR over texts / over authors of the rival with the settings for that mean: poems 0.5602 / 0.2923, ci 0.5041 /
0.3107, songshi 0.6404 / 0.3359, lyrics 0.5733 / 0.5508; of the plain even crowd 0.5505 / 0.2673, 0.4982 / 0.2921, 0.6204 / 0.3035, 0.5711 /
0.5494. Ours had been read on these collections with all other texts known, where it lost up to 0.007 over texts against the plain even crowd
and gained 0.021 to 0.030 over poets and 0.008 over artists. We had not compared the two cures with each other, nor looked at the results of
the rival with one setting for both means.
(Added on 1 January 2027, when the four older collections had been calculated and no poem of the new poets had been scored. With all other
texts known, the average of an even crowd counted the text in question for its author, see src/competing_exemplars_strict_limit.py. In this
program four folds are known and nothing can know the author; here ours gains 0.011 to 0.017 over poets and 0.003 over artists against the
plain even crowd, and loses 0.007 to 0.009 over poems. The rules stay as they are.)
(Changed on 1 January 2027, still before any poem of the new poets had been scored. At first the joined score of the rival added three
descriptions, each with the settings that were the best for it alone. A language model that read the programs independently pointed out that the other trained
rivals of this study choose theirs together, and now this one does so, too, see src/competing_exemplars_within_authors.py. The figures of the
rival under KNOWN BEFOREHAND are those of the first way. On the development texts the new one can only be as good or better.)

The scores of both must be those of the two earlier programs where these have them ("same_as_elsewhere"). The result file is written after
every collection; with --only the collections that stand in it already are kept.

    CHINESE_RAP_CORPUS=v3 python src/competing_exemplars_two_cures.py --private-root <root> --root <public root>
"""

from __future__ import annotations

import argparse
import ast
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from competing_exemplars import reciprocal_ranks, scores_of_the_known, zscore_rows  # noqa: E402
from competing_exemplars_limits import FOLDS, alike, counts  # noqa: E402
from competing_exemplars_next_poets import CROWDS, EVEN, EVERYTHING, FIRST, MARGIN, NEW, PLAIN, READ_BEFORE, SOFT, as_the_crowd_sees_them, row, standing  # noqa: E402
from competing_exemplars_public import BANDS, SPACES, describe, figures  # noqa: E402
from competing_exemplars_v3 import compare, cosines_in_portions, load_spaces, wrong_authors_by_size  # noqa: E402
from competing_exemplars_within_authors import BOTH, Search, best_of, within_scores  # noqa: E402
from corpus_v3 import V3_CONTENT_SHA256  # noqa: E402
from public_corpora import collection  # noqa: E402

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

OUT = ROOT / "results" / "retrieval-v3" / "competing_exemplars_two_cures.json"
OURS = (EVEN + FIRST, SOFT, EVEN, PLAIN)                                    # the way under test, and the others beside it
RIVAL = {"texts": "within authors, settings for the mean over texts", "authors": "within authors, settings for the mean over authors",
         "both": "within authors, one setting for both means"}
AIM = {"songs": "texts", "artists": "authors", BOTH: "both"}                # what src/competing_exemplars_within_authors.py calls the three ways to choose


# ------------------------------------------------------------------ the two cures
def settings_of_the_rival(get, d, tell, published=None):
    """({aim: {description: setting}} for every description alone, the same for the joined score, and two notes for the JSON): chosen on the
    first fold, or read from the block `published` of competing_exemplars_within_authors.json."""
    if published:
        tried = {s: {ast.literal_eval(o): x for o, x in published["settings"][s]["development_mrr"].items()} for s in SPACES}
        about = published["settings_chosen_together"]
        together = {aim: {s: ast.literal_eval(about[aim][s]) for s in SPACES} for aim in AIM}
    else:
        search = Search(d, np.arange(len(d["labels"])), np.flatnonzero(d["fold"] == 0), np.flatnonzero(d["fold"] != 0), np.ones(len(d["labels"]), bool), tell)
        tried = {s: search.alone(get(s), s) for s in SPACES}
        together = search.together(get)
        about = search.notes(together)
    best = {s: best_of(x) for s, x in tried.items()}
    if published and any(str(best[s][aim]) != published["settings"][s][aim] for s in SPACES for aim in ("songs", "artists")):
        raise SystemExit("other settings than the published ones")
    alone = {AIM[aim]: {s: best[s][aim] for s in SPACES} for aim in AIM}
    notes = {s: {aim: str(x[s]) for aim, x in alone.items()} | ({} if published else {"development_mrr": {str(o): x for o, x in tried[s].items()}}) for s in SPACES}
    return alone, {AIM[aim]: x for aim, x in together.items()}, notes, {AIM[aim]: about[aim] for aim in AIM} | {
        k: {AIM[aim]: x for aim, x in about[k].items()} for k in ("development_mrr", "first_or_last_of_the_ladder")} | {k: about[k] for k in ("combinations_tried", "ridges_tried")}


def ours(K, d, r, tell=lambda what: None):
    """{way: scores of the texts of folds 1 to 4}; the rows of the first fold stay zero."""
    labels, groups, weights, L, fold = d["labels"], d["groups"], d["weights"], d["label_count"], d["fold"]
    out = {w: np.zeros((len(labels), L), np.float32) for w in OURS}
    for k in FOLDS:
        at, known = np.flatnonzero(fold == k), np.flatnonzero(fold != k)
        for w in OURS:
            count = np.ones(len(labels))
            count[known] = counts(CROWDS[w.removesuffix(FIRST)], labels[known], r)
            out[w][at] = scores_of_the_known(as_the_crowd_sees_them(K, known, count, w.endswith(FIRST)), known, labels, groups, weights, L, at)
        tell(f"ours, fold {k}")
    return out


def the_rival(K, d, settings, tell=lambda what: None):
    """settings: {any name: (ridge, who counts how much, average first)} -> {name: scores}, as in ours()."""
    labels, groups, weights, L, fold = d["labels"], d["groups"], d["weights"], d["label_count"], d["fold"]
    out = {o: np.zeros((len(labels), L), np.float32) for o in settings.values()}
    for k in FOLDS:
        at, known = np.flatnonzero(fold == k), np.flatnonzero(fold != k)
        for lam, count in sorted({o[:2] for o in out}):
            made = within_scores(K, known, labels, groups, weights, L, at, lam, count)
            for o, x in out.items():
                if o[:2] == (lam, count):
                    x[at] = made[o[2]]
        tell(f"the rival, fold {k}")
    return {name: out[o] for name, o in settings.items()}


# ------------------------------------------------------------------ one collection
def study(get, d, clock, name, published=None):
    """get(description) -> similarities. published: the block of this collection in competing_exemplars_within_authors.json, if it is there."""
    labels, groups, L, fold = d["labels"], d["groups"], d["label_count"], d["fold"]
    sizes, test, scores = np.bincount(labels, minlength=L), np.isin(fold, FOLDS), {}
    alone, together, notes, notes_together = settings_of_the_rival(get, d, lambda what: clock(f"{name}, {what}"), published)
    joined = {aim: 0.0 for aim in RIVAL}
    for s in SPACES:
        K = get(s).astype(np.float32, copy=False)

        def tell(what, s=s):
            clock(f"{name}, {s}: {what}")
        scores |= {(s, w): x[test] for w, x in ours(K, d, alike(K, labels, groups, np.flatnonzero(fold == 0)), tell).items()}
        made = the_rival(K, d, {("alone", aim): x[s] for aim, x in alone.items()} | {("together", aim): x[s] for aim, x in together.items()}, tell)
        for aim in RIVAL:
            scores[s, RIVAL[aim]] = made["alone", aim][test]
            joined[aim] = joined[aim] + zscore_rows(made["together", aim][test].astype(np.float64))
        del K, made
    scores |= {("joined", w): sum(zscore_rows(scores[s, w].astype(np.float64)) for s in SPACES) for w in OURS} | {("joined", RIVAL[aim]): x for aim, x in joined.items()}
    truth, size = labels[test], sizes[labels[test]]
    rr = {f"{s}/{w}": reciprocal_ranks(x, truth) for (s, w), x in scores.items()}
    out = {"attributed": int(test.sum()), "authors": int(L), "settings_of_the_rival": notes, "settings_of_the_rival_for_the_joined_score": notes_together,
           "systems": {k: figures(x, truth, L, sizes) for k, x in sorted(rr.items())},
           "ours_minus_the_rival": compare(rr, [(f"{s}/{w}", f"{s}/{v}") for w in OURS for v in RIVAL.values() for s in EVERYTHING], groups[test], np.ones(len(truth), bool), truth, L)}
    if name != "lyrics":                                                   # too few artists have fifty songs to publish them by number
        out["by_number_of_texts"] = {band: {"authors": int(((sizes >= lo) & (sizes <= hi)).sum()), "attributed": int(m.sum())} |
                                     {k: round(float(x[m].mean()), 4) for k, x in sorted(rr.items())}
                                     for band, lo, hi in BANDS for m in [(size >= lo) & (size <= hi)] if m.any()}
        out["wrong_authors_by_number_of_texts"] = {f"{s}/{w}": wrong_authors_by_size(x, truth, sizes, BANDS) for (s, w), x in sorted(scores.items())}
    return out


# ------------------------------------------------------------------ reading
def reading(b):
    rows = b["ours_minus_the_rival"]

    def read(way, texts, authors):
        return {s: {"texts": standing(row(rows, f"{s}/{way}", f"{s}/{RIVAL[texts]}")["ci95"]),
                    "authors": standing(row(rows, f"{s}/{way}", f"{s}/{RIVAL[authors]}")["artist_mean_ci95"])} for s in EVERYTHING}
    return {way: {"H1_a_setting_for_either_mean": read(way, "texts", "authors"), "H2_one_setting_for_both_means": read(way, "both", "both")} for way in OURS}


def same_as_elsewhere(blocks, within, poets):
    """The largest difference to the two earlier programs, collection by collection; None where they have nothing to compare with."""
    out = {}
    for n, b in blocks.items():
        gaps = []
        if n in within:
            there = within[n]["same_texts_known"]
            gaps += [abs(b["systems"][f"{s}/{RIVAL[aim]}"][x] - there[f"settings chosen for the mean over {aim}"]["systems"][f"{s}/whitening within authors"][x])
                     for s in EVERYTHING for aim in ("texts", "authors") for x in ("mrr", "author_mean_mrr")]
        if n in poets:
            gaps += [abs(b["systems"][f"{s}/{w}"][x] - poets[n]["systems"][f"{s}/{w}"][x]) for s in EVERYTHING for w in OURS for x in ("mrr", "author_mean_mrr")]
        out[n] = round(max(gaps), 4) if gaps else None
    return out


def published_blocks(name):
    p = OUT.with_name(f"competing_exemplars_{name}.json")
    return json.loads(p.read_text(encoding="utf-8"))["collections"] if p.is_file() else {}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--private-root", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--only", nargs="*", default=(NEW, *READ_BEFORE))
    args = parser.parse_args()
    root, started, within = args.root.resolve(), time.time(), published_blocks("within_authors")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    before = json.loads(args.out.read_text(encoding="utf-8")) if args.out.is_file() and set(args.only) != {NEW, *READ_BEFORE} else {"collections": {}, "minutes": 0.0}
    blocks = before["collections"]

    def clock(what):
        print(f"  {time.time() - started:6.0f}s  {what}", flush=True)

    def write():
        payload = {"arm": "competing exemplars: two cures for prolific authors",
                   "status": {"test": [n for n in blocks if n == NEW], "had_been_read_before": [n for n in blocks if n != NEW], "rules": "H1 and H2, published before the new poets were scored"},
                   "design": {"known": "four folds, the fifth attributed; results from folds 1 to 4", "the way under test": OURS[0], "what one of m texts by an author counts": {
                                  EVEN: "min(1, median / m)", SOFT: "1 / (1 + (m - 1) r)", PLAIN: "1"},
                              "the rival": "whitening within authors; settings (ridge, who counts how much, average subtracted first) chosen on the first fold, for every "
                                           "description alone and, for the joined score, for the three together"},
                   "corpus": {"content_sha256": V3_CONTENT_SHA256}, "margin": MARGIN, "collections": blocks, "verdict": {n: reading(b) for n, b in blocks.items()},
                   "same_as_elsewhere": same_as_elsewhere(blocks, within, published_blocks("next_poets")),
                   "privacy": "Aggregate scores only: no text, song identifier, per-author value, vector or similarity.", "minutes": round(before["minutes"] + (time.time() - started) / 60, 2)}
        args.out.write_bytes((json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
        return payload

    for name in args.only:
        published = within.get(name)
        if published and "settings_chosen_together" not in published:
            published = None                                                 # written before settings were chosen together: search here
        if name == "lyrics":
            d, Ks, _ = load_spaces(args.private_root.resolve())
            blocks[name] = study(Ks.__getitem__, d, clock, name, published)
        else:
            c = collection(root, name)
            X = describe(root, name, c["texts"])
            clock(f"{name}: {c['about']['texts']:,} texts by {c['about']['authors']} authors")
            blocks[name] = study(lambda s: cosines_in_portions(X[s]), c, clock, name, published)
            del c, X
        payload = write()
        for s in EVERYTHING:
            print(f"{name}, {s}: " + "  ".join(f"{k.split('/')[1]} {v['mrr']:.4f}/{v['author_mean_mrr']:.4f}" for k, v in blocks[name]["systems"].items() if k.startswith(s + "/")))
        print(json.dumps({w: {k: x["joined"] for k, x in v.items()} for w, v in payload["verdict"][name].items()}, indent=1), flush=True)
    print("largest difference to the earlier programs:", payload["same_as_elsewhere"])
    print(f"wrote {args.out.name} in {payload['minutes']} min")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
