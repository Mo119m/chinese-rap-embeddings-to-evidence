#!/usr/bin/env python3
"""Average, nearest texts, weighted texts, several centres or a hierarchy: what should stand for an author? The public collections.

src/competing_exemplars_models_v3.py asked this on the lyrics. In its results of 1 January 2027, once the songs had competed, no richer picture of
an artist was better than the average for words, for characters or for the three descriptions joined, neither over songs nor over artists; for
meaning an average that leans towards the closest songs was. (Since then that program, too, has been changed in favour of the richer pictures.) But
there hardly any artist has more than fifty songs. Several centres and the nearest or weighted texts should have most to offer where an author
left hundreds of texts, a hierarchy where authors are known from few texts and from very different numbers of them; and the lyrics cannot be
shared. A language model that read the manuscript as a referee made this objection on that day. So the same rules now read five public
collections (src/public_corpora.py): news, forum, poems, ci and songshi. None of the six richer pictures stands in any earlier result file on
these collections; rules and code were public before this program ran.

WHO IS KNOWN. News, poems, ci, songshi: four folds are known, the fifth is attributed. Forum: ten known posts of everybody, on the topic of
the posts to be attributed or on another one. Only the known texts compete, and nobody asks who wrote a text in question.

WHAT IS READ. The plain cosines; the credits after the competition; and for poems, ci and songshi, where authors differ in the number of their
texts, also the credits in an even crowd. The rules are those of the lyrics, imported and not written anew:
  average            the weighted average text
  nearest text       the closest single text
  nearest k texts    the mean of the k closest texts
  weighted texts     an average that leans towards the texts closest to the one in question (attention)
  several centres    the texts of an author in clusters, sought in the plain cosines or in the similarities read; the closest centre counts
  hierarchy          collection -> author -> text: averages of few texts are trusted less
  authors compete    the averages of the authors compete as well
Beside them stands the average with the one choice that all pictures have, "average, same choice": the average known text of the collection may be
taken off before. Two grids go further here, because a poet may have a thousand poems: k up to 1,000, or all known texts; and up to 16 centres, at most one for every
five known texts of an author or one for every two. Where an author has fewer texts than a setting asks for, it takes what there is: with the ten
known posts of the forum every k from 10 on is all of them, and there are at most two or five centres, so that several names stand for one and the
same division (the note on the ends of a range says nothing for the centres there). Every picture but the average may also read the texts after the
average known text of the collection has been taken off.

SETTINGS. Every rule has the setting that is best on the first fold: one for the mean over texts and one for the mean over authors. For the
joined score the settings of the three descriptions are chosen together, for either mean; the average text is then taken off in all three
descriptions or in none (on the lyrics every description chose for itself, which takes longer). First the texts of the first fold are scored with
every setting; then those of the other folds, which alone give the results, with the settings chosen. The forum has no folds: there the settings
come from two of the ten posts in question of every member and the results from the other eight.

READING RULES, fixed before the run and made sharper on 1 January 2027, before any score, after two readers had found that A3 would have rewarded
a picture that simply favours prolific authors. A richer picture is read against the average in the same similarities, over texts with the setting for
texts and over authors with the setting for authors: "better" or "worse" if the 95 % interval lies on one side of zero, else "level" if it
lies within 0.01 of zero, otherwise "not separated".
 A2 After the competition no richer picture was found ahead of the average, in one collection, for one description and one kind of crowd, if none is
    better over texts and none is better over authors. This says that no gain was found, not that there is none; so the words for every
    picture and both means stand beside it, and the same words against the average with the same choice. A picture that is ahead of the average but
    not of that one owes its lead to the average text taken off, and not to a richer picture of an author.
 A3 The same among the authors with a hundred texts or more (poems, ci, songshi): only their texts are asked for, and only these authors stand to
    choose; over texts alone, with the settings chosen for all texts of the first fold. If all authors stood to choose, a picture that simply
    favours prolific authors would gain on these texts at the cost of all others; the words for that case stand beside it. Over these authors, who
    are few, the intervals are given, but not read.
 A4 The average after the competition is ahead of every picture before it, for one description and one kind of crowd, if it is better than all
    eight, over texts and over authors. The average before the competition is the plain cosine with an author's average text; the eighth is the
    same with the average text of the collection taken off or not.
Read for words, characters, meaning and joined. A2 reads 432 intervals, twelve in each of 36 cases; some would lie above zero by chance if no
picture differed from the average, and with thousands of texts a very small difference is enough. So where A2 or A3 fails, the difference is
given with its size. The average has nothing to choose. The nearest text chooses between two settings, the other pictures between 22 and 60 in
every description, and for the joined score between 2,662 and 54,000 combinations.

    python src/competing_exemplars_models_public.py --root <folder of the archives>

The result file is written after every collection. Before every writing it is read again and only the collection just calculated is replaced;
so after a stop go on with --only.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from competing_exemplars import crowd_inverse, even_weights, reciprocal_ranks, zscore_rows  # noqa: E402
from competing_exemplars_models_v3 import AGAINST, AGAINST_CHOICE, CENTRES, MARGIN, NEAREST, REMOVED, SAME_CHOICE, ends_of, every_rule, families  # noqa: E402
from competing_exemplars_public import BANDS, EVEN, SPACES, describe, figures, tasks_of  # noqa: E402
from competing_exemplars_trained_together_v3 import chosen_together  # noqa: E402
from competing_exemplars_trained_v3 import AIMS, by_aim  # noqa: E402
from competing_exemplars_v3 import compare, cosines_in_portions  # noqa: E402
from public_corpora import collection  # noqa: E402

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

OUT = ROOT / "results" / "retrieval-v3" / "competing_exemplars_models_public.json"
COLLECTIONS, UNEVEN = ("news", "forum", "poems", "ci", "songshi"), ("poems", "ci", "songshi")
COSINE, PLAIN = "cosine", "competition"
GRIDS = {"nearest": (*NEAREST[:-1], 100, 200, 500, 1000, None), "centres": (*CENTRES, 8, 16)}         # None: all known texts
AVERAGE, MANY = "average", 100
PICTURES = dict(zip((AVERAGE, "nearest text", "nearest k texts", "weighted texts", "several centres", "hierarchy", "authors compete", SAME_CHOICE),
                    families(**GRIDS).values(), strict=True))
RICHER = tuple(k for k in PICTURES if k not in (AVERAGE, SAME_CHOICE))
EVERY = (*SPACES, "joined")
MEAN = {"songs": "over texts", "artists": "over authors"}                      # the two means a setting is chosen for, and where their intervals stand
INTERVAL = {"songs": "ci95", "artists": "artist_mean_ci95"}
PROLIFIC, ALONE = "authors_with_a_hundred_texts_or_more", "only_these_authors_to_choose_from"
NOT_AHEAD = "A2_no_richer_picture_was_found_ahead_of_the_average"
NOT_AHEAD_FOR_MANY = "A3_the_same_among_the_authors_with_a_hundred_texts_or_more"
AHEAD_OF_ALL = "A4_the_average_after_the_competition_is_ahead_of_every_picture_before_it"
SAME, OPEN = "against_the_average_with_the_same_choice", "with_all_authors_to_choose_from"


# ------------------------------------------------------------------ similarities and credits
def credits_of(K, known, queries, count):
    """The credits of the texts `known` for the texts `queries`, and among themselves, when only the known texts compete and text j of them
    counts `count[j]` in the crowd. Every text earns 1 from itself. The same as the two blocks of compete_with_crowd(shortened(K, count), known),
    without a matrix of all texts."""
    v = np.sqrt(np.asarray(count, dtype=np.float64))
    M = crowd_inverse(K[np.ix_(known, known)] * v[:, None] * v[None, :])
    x = np.asarray(K[np.ix_(queries, known)], dtype=np.float64) * v
    near = x @ M
    own = np.asarray([K[i, i] for i in queries], dtype=np.float64) - np.einsum("qi,qi->q", near, x)
    length = np.sqrt(np.maximum(1.0 - np.diag(M), 1e-12))
    near /= np.sqrt(np.maximum(own, 1e-12))[:, None]
    near /= length[None, :]
    M *= -1.0
    M[np.diag_indices_from(M)] += 1.0
    M /= length[:, None]
    M /= length[None, :]
    return near, M


def similarities(kind, K, known, queries, labels):
    if kind == COSINE:
        return np.asarray(K[np.ix_(queries, known)], np.float64), np.asarray(K[np.ix_(known, known)], np.float64)
    return credits_of(K, known, queries, even_weights(labels[known]) if kind == EVEN else np.ones(len(known)))


def rounds_of(c, queries, support):
    """[(places of the texts attributed, texts known)]: five folds in turn, or the known posts of the forum."""
    if "use" not in c:
        return [(np.flatnonzero(c["fold"] == k), np.flatnonzero(c["fold"] != k)) for k in np.unique(c["fold"])]
    return [(np.arange(len(queries)), np.flatnonzero(support))]


def check(c, name):
    """No near-copy of a text in question may be among the known texts; the rules imported here could not leave it out."""
    for queries, support, _ in tasks_of(c).values():
        if any(np.intersect1d(c["groups"][queries[at]], c["groups"][known]).size for at, known in rounds_of(c, queries, support)):
            raise SystemExit(f"{name}: a near-copy of a text in question is among the known texts")


# ------------------------------------------------------------------ settings
def standardised(x):
    return zscore_rows(x.astype(np.float64)).astype(np.float32)


def best_together(parts, options, truth, L):
    """{aim: {description: setting}} for the joined score, and how many combinations were tried. parts: description -> {setting: scores of the
    development texts}. The average text is taken off in all descriptions or in none."""
    best, tried = {aim: (None, -1.0) for aim in AIMS}, 0
    for removed in (False, True):
        some = [o for o in options if o.endswith(REMOVED) == removed]
        if some:
            found, count = chosen_together({s: {o: standardised(parts[s][o]) for o in some} for s in SPACES}, truth, L)
            best, tried = {aim: max(best[aim], found[aim], key=lambda x: x[1]) for aim in AIMS}, tried + count
    return {aim: x[0] for aim, x in best.items()}, tried


def choose(scores, truth, L):
    """{rule: {description or "joined": {aim: setting}}} from the scores of the development texts, and a note: where a setting is the first or the last
    tried, the number of combinations, and what every setting reached there, over texts and over authors."""
    chosen, note = {}, {}
    for rule, options in PICTURES.items():
        parts = {s: {o: scores[s][o] for o in options} for s in SPACES}
        seen = {s: {o: by_aim(reciprocal_ranks(x, truth), truth, L) for o, x in of.items()} for s, of in parts.items()}
        chosen[rule] = {s: {aim: max(options, key=lambda o: of[o][aim]) for aim in AIMS} for s, of in seen.items()}
        chosen[rule]["joined"], tried = best_together(parts, options, truth, L)
        if len(options) > 1:
            ends = ends_of(options)
            note[rule] = {"combinations_tried": tried, "first_or_last_of_its_grid": [
                f"{s}, {MEAN[aim]}" for s in SPACES for aim in AIMS if chosen[rule][s][aim] in ends] + [
                f"joined, {s}, {MEAN[aim]}" for s in SPACES for aim in AIMS if chosen[rule]["joined"][aim][s] in ends],
                          "mrr_on_the_first_fold": {s: {o: [round(x[aim], 4) for aim in AIMS] for o, x in of.items()} for s, of in seen.items()}}
    return chosen, note


# ------------------------------------------------------------------ one question of one collection
def scores_of(X, c, queries, rounds, kind, only=None):
    """{description: {setting: scores of the texts `queries`}}. rounds: [(places in `queries`, known texts)]; only: description -> the settings wanted,
    if not all."""
    out = {s: {} for s in SPACES}
    for space in SPACES:
        K = cosines_in_portions(X[space])
        for at, known in rounds:
            (near, among), plain = similarities(kind, K, known, queries[at], c["labels"]), None if kind == COSINE else K[np.ix_(known, known)]
            for o, x in every_rule(near, among, c["labels"][known], c["weights"][known], c["label_count"], only=only and only[space], plain=plain,
                                   groups=c["groups"][known], **GRIDS).items():
                out[space].setdefault(o, np.full((len(queries), c["label_count"]), -np.inf, np.float32))[at] = x
        del K
    return out


def task(X, c, queries, support, develop, uneven, clock, name):
    labels, L, rounds = c["labels"], c["label_count"], rounds_of(c, queries, support)
    kinds, sizes = (COSINE, PLAIN, EVEN) if uneven else (COSINE, PLAIN), np.bincount(labels[support], minlength=L)
    check(c, name)
    at_first, later = ([(np.flatnonzero(np.isin(np.flatnonzero(some), at)), known) for at, known in rounds if some[at].any()] for some in (develop, ~develop))
    queries, first = queries[~develop], queries[develop]                       # the settings come from `first`, the results from `queries`
    truth, groups, everyone = labels[queries], c["groups"][queries], np.ones(len(queries), bool)
    size = sizes[truth]
    theirs, prolific = np.flatnonzero(size >= MANY) if uneven else [], np.flatnonzero(sizes >= MANY)       # the texts of prolific authors, and these authors
    rr, settings, among_them = {aim: {} for aim in AIMS}, {}, {}
    for kind in kinds:
        chosen, note = choose(scores_of(X, c, first, at_first, kind), labels[first], L)
        clock(f"{name}, {kind}: settings chosen")
        settings[kind] = {"chosen": {rule: {s: {MEAN[aim]: x for aim, x in of.items()} for s, of in by.items()} for rule, by in chosen.items() if len(PICTURES[rule]) > 1},
                          "notes": note}
        scores = scores_of(X, c, queries, later, kind, {s: {x for by in chosen.values() for aim in AIMS for x in (by[s][aim], by["joined"][aim][s])} for s in SPACES})
        for rule, by in chosen.items():
            for aim in AIMS:
                final = {s: scores[s][by[s][aim]] for s in SPACES}
                final["joined"] = sum(standardised(scores[s][by["joined"][aim][s]]).astype(np.float64) for s in SPACES)
                rr[aim] |= {f"{s}/{rule}/{kind}": reciprocal_ranks(x, truth) for s, x in final.items()}
                if aim == "songs" and len(theirs):
                    among_them |= {f"{s}/{rule}/{kind}": reciprocal_ranks(x[np.ix_(theirs, prolific)], np.searchsorted(prolific, truth[theirs])) for s, x in final.items()}
        del scores, final
        clock(f"{name}, {kind}: scored")
    richer, with_choice = ([(f"{s}/{rule}/{kind}", f"{s}/{against}/{kind}") for kind in kinds for s in EVERY for rule in RICHER] for against in (AVERAGE, SAME_CHOICE))
    before = [(f"{s}/{AVERAGE}/{kind}", f"{s}/{rule}/{COSINE}") for kind in kinds[1:] for s in EVERY for rule in PICTURES]
    block = {"attributed": len(queries), "authors": L, "known": "four folds, the fifth attributed" if len(rounds) > 1 else "ten posts of every member",
             "settings": settings, "grids": grids(),
             "systems": {MEAN[aim]: {k: figures(x, truth, L, sizes) for k, x in rr[aim].items()} for aim in AIMS},
             AGAINST: {MEAN[aim]: compare(rr[aim], richer, groups, everyone, truth, L) for aim in AIMS},
             AGAINST_CHOICE: {MEAN[aim]: compare(rr[aim], with_choice, groups, everyone, truth, L) for aim in AIMS},
             "average_after_the_competition_minus_picture_before_it": {MEAN[aim]: compare(rr[aim], before, groups, everyone, truth, L) for aim in AIMS}}
    if len(theirs):
        everyone_there = np.ones(len(theirs), bool)
        block[PROLIFIC] = {
            "authors": len(prolific), "attributed": len(theirs), AGAINST: compare(rr["songs"], richer, groups, size >= MANY, truth, L),
            ALONE: {"mrr": {k: round(float(x.mean()), 4) for k, x in among_them.items()},
                    AGAINST: compare(among_them, richer, groups[theirs], everyone_there, truth[theirs], L),
                    AGAINST_CHOICE: compare(among_them, with_choice, groups[theirs], everyone_there, truth[theirs], L)}}
    if uneven:
        block["by_number_of_texts"] = {band: {"authors": int(((sizes >= lo) & (sizes <= hi)).sum()), "attributed": int(m.sum())} |
                                       {k: round(float(x[m].mean()), 4) for k, x in rr["songs"].items()}
                                       for band, lo, hi in BANDS for m in [(size >= lo) & (size <= hi)] if m.any()}
    clock(f"{name}: compared")
    return block


def grids():
    return {k: list(v) for k, v in PICTURES.items() if len(v) > 1}


# ------------------------------------------------------------------ reading
def word(low, high):
    return "better" if low > 0 else "worse" if high < 0 else "level" if low > -MARGIN and high < MARGIN else "not separated"


def words_of(rows, aim):
    """{(description, rule, kind): word} for the left side of every row."""
    return {tuple(r["system"].split("/")): word(*r[INTERVAL[aim]]) for r in rows}


def reading(block):
    """A2, A3 and A4 for one question."""
    against, same_choice = ({aim: words_of(block[name][MEAN[aim]], aim) for aim in AIMS} for name in (AGAINST, AGAINST_CHOICE))
    kinds = [k for k in (PLAIN, EVEN) if (SPACES[0], RICHER[0], k) in against["songs"]]
    many = {}
    if PROLIFIC in block:
        alone = block[PROLIFIC][ALONE]
        many, more = words_of(alone[AGAINST], "songs"), {SAME: words_of(alone[AGAINST_CHOICE], "songs"), OPEN: words_of(block[PROLIFIC][AGAINST], "songs")}
    later = {aim: {(r["system"], r["minus"].split("/")[1]): word(*r[INTERVAL[aim]]) for r in block["average_after_the_competition_minus_picture_before_it"][MEAN[aim]]} for aim in AIMS}
    out = {NOT_AHEAD: {}, AHEAD_OF_ALL: {}} | ({NOT_AHEAD_FOR_MANY: {}} if many else {})
    for kind in kinds:
        for s in EVERY:
            said, beside = ({MEAN[aim]: {rule: x[aim][s, rule, kind] for rule in RICHER} for aim in AIMS} for x in (against, same_choice))
            out[NOT_AHEAD].setdefault(kind, {})[s] = {"holds": all("better" not in x.values() for x in said.values())} | said | {SAME: beside}
            if many:
                said, *beside = ({rule: x[s, rule, kind] for rule in RICHER} for x in (many, *more.values()))
                out[NOT_AHEAD_FOR_MANY].setdefault(kind, {})[s] = {"holds": "better" not in said.values()} | said | dict(zip(more, beside))
            said = {MEAN[aim]: {rule: later[aim][f"{s}/{AVERAGE}/{kind}", rule] for rule in PICTURES} for aim in AIMS}
            out[AHEAD_OF_ALL].setdefault(kind, {})[s] = {"holds": all(set(x.values()) == {"better"} for x in said.values())} | said
    return out


def same_as_elsewhere(blocks):
    """The largest difference between the average here and the same numbers in the programs that know the same texts. It only informs: whatever is
    wrong with the other file, the results here are written."""
    def largest(name, block):
        file = OUT.with_name(f"competing_exemplars_{'limits' if name in UNEVEN else 'public'}.json")
        other = json.loads(file.read_text(encoding="utf-8"))["collections" if name in UNEVEN else "part_1"][name]
        there, names = ((other["systems"], {PLAIN: "no limit", EVEN: "median"}) if name in UNEVEN else
                        (other["same_texts_known"], {PLAIN: PLAIN}) if name == "news" else (other["not_trained"], {PLAIN: PLAIN, COSINE: COSINE}))
        return round(max(abs(block["systems"][MEAN["songs"]][f"{s}/{AVERAGE}/{kind}"][k] - there[f"{s}/{as_}"][k])
                         for s in EVERY for kind, as_ in names.items() for k in ("mrr", "author_mean_mrr") if f"{s}/{as_}" in there), 4)
    out = {}
    for name, block in blocks.items():
        try:
            out[name] = largest(name, block)
        except (OSError, ValueError, KeyError) as e:
            out[name] = f"not compared, the other result is missing or not finished ({type(e).__name__})"
    return out


def put_in_place(half, out, patience=600):
    """Windows refuses this while another program has the old file open, even only for reading. Then wait for it, ten minutes at most."""
    for left in range(patience, -1, -1):
        try:
            return os.replace(half, out)
        except PermissionError:
            if not left:
                raise
            print(f"{out.name} is open in another program; waiting", flush=True)
            time.sleep(1)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--only", nargs="+", choices=COLLECTIONS, default=COLLECTIONS)
    args = parser.parse_args()
    root, started = args.root.resolve(), time.time()

    def clock(what):
        print(f"  {time.time() - started:6.0f}s  {what}", flush=True)

    def there():
        done = json.loads(args.out.read_text(encoding="utf-8")) if args.out.is_file() else {}
        if any(b["grids"] != grids() for b in done.get("collections", {}).values()):
            raise SystemExit(f"{args.out.name} holds collections calculated with other settings to choose from: move it away")
        return done.get("collections", {}), done.get("minutes", {})
    there()
    for name in args.only:                                                     # before anything is calculated
        check(collection(root, name), name)
    for name in args.only:
        begun, c, new = time.time(), collection(root, name), {}
        X = describe(root, name, c["texts"])
        for which, (queries, support, develop) in tasks_of(c).items():
            new[name + which] = task(X, c, queries, support, develop, name in UNEVEN, clock, name + which) | {
                "collection": c["about"], "calculated": time.strftime("%Y-%m-%d")}
        del X
        blocks, minutes = there()
        blocks, minutes = blocks | new, minutes | {name: round((time.time() - begun) / 60, 1)}
        verdict = {k: reading(b) for k, b in blocks.items()}
        payload = {"arm": "competing exemplars: pictures of an author on the public collections",
                   "design": {"status": "an objection of 1 January 2027, answered with the rules of the lyrics; rules and code public before the run",
                              "rules_from": "src/competing_exemplars_models_v3.py",
                              "settings": "chosen on the first fold (forum: on two of the ten posts in question of every member), for the mean over texts and for the mean over authors; for the joined score together",
                              "reading": "A2 and A3 say that no gain was found, not that there is none; A3 reads the texts of few authors, among these authors alone, and the intervals over them are given but not read",
                              "margin": MARGIN},
                   "collections": blocks, "verdict": verdict, "same_as_elsewhere": same_as_elsewhere(blocks),
                   "privacy": "Aggregate scores of public texts; no text is repeated.", "minutes": minutes}
        args.out.parent.mkdir(parents=True, exist_ok=True)
        half = args.out.with_suffix(".half")                                   # a stop while writing leaves the old file as it was
        half.write_bytes((json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8"))
        put_in_place(half, args.out)
        for k in new:
            print(f"{k}: average the same as elsewhere {payload['same_as_elsewhere'][k]}")
            for kind in verdict[k][NOT_AHEAD]:
                for s in EVERY:
                    table = blocks[k]["systems"]
                    print(f"   {kind}, {s}: " + "  ".join(f"{rule} {table['over texts'][f'{s}/{rule}/{kind}']['mrr']:.4f}/{table['over authors'][f'{s}/{rule}/{kind}']['author_mean_mrr']:.4f}" for rule in PICTURES)
                          + "   " + "; ".join(f"{rule[:2]} {x[kind][s]['holds']}" for rule, x in verdict[k].items()), flush=True)
    print(f"wrote {args.out.name}, minutes {minutes}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
