#!/usr/bin/env python3
"""Do trained classifiers do better on the public collections when their settings are searched with care?

WHY. src/competing_exemplars_public.py and src/competing_exemplars_fresh.py compared the method with support vector machines on
words and on characters whose C was tried at 0.1, 1 and 10 only. In most cases 10 was the best of the three, so the best value
may lie beyond it. There was no support vector machine on meaning, no classifier for all descriptions, and no ridge classifier
whose scores are divided by the length of the weights, on the lyrics the strongest rival for the mean over artists. This was
noticed on 31 December 2026, after the results of both programs had been read.

WHAT. The trained classifiers of src/competing_exemplars_trained_together_v3.py with the same search, alone on every description,
joined, and one for all descriptions, on poems, ci, Song shi poems, news and forum. Only the ridge has more room: down to 0.001,
because the plain ridge classifier of the two programs was often best with the smallest value tried, 0.03, and since 1 January 2027
up to 300, because 30, the largest value of the first run, had often been the best: for words alone in all three collections of
poems and in the joined score of several collections. The C of the support vector machines still ends at 1000, where the curves are
flat. The texts to attribute, the known texts and the development texts are those of the two programs. Poems, ci, Song shi poems and news: four
folds are known, the fifth is attributed, settings are chosen on the first fold. Forum: ten known posts of everybody, on the
topic of the posts to attribute or on another one; settings are chosen on two of the ten posts to attribute, which are not in
the results. The competition knows the same texts, once with the crowd as it is and once with an even crowd. It has nothing to
choose.

READING RULES, fixed before the run; P4 of the first program with stronger rivals. For the mean over texts, and again for the
mean over authors with the settings chosen for it: the rival is the best on the development texts of the four trained systems on
all descriptions, SVM or ridge classifier, joined or one for all. With the interval of the MRR of the joined competition minus
that of the rival, the competition is
   "better" if the interval is above zero,  "as good" if it stays above -0.01,  "worse" if it is below zero,  "open" otherwise.
Read for the crowd as it is and for the even crowd. The earlier numbers stay on record. An interval between -0.01 and zero is
therefore "as good"; the JSON names these cases.

The largest difference to the numbers of the two programs, where the same thing was calculated, is written beside the results.

The first start ended on the Tang poems, before any result was written: with the largest C and balanced weights the equations between
texts were too badly conditioned for the embedding. Its support vector machines are now found from the vectors of the texts, the same
classifiers by another way (src/trained_on_a_card.py). The rules are unchanged.

    python src/competing_exemplars_public_trained.py --root <folder of the archives>
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy import sparse

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from competing_exemplars import even_weights, reciprocal_ranks, scores_of_the_known, zscore_rows  # noqa: E402
from competing_exemplars_public import EVEN, SPACES, describe, figures, tasks_of  # noqa: E402
from competing_exemplars_trained_together_v3 import ALL, JOINED, LOW, OURS, RIDGE, SETTINGS, SVM, TOGETHER, Rivals, named  # noqa: E402
from competing_exemplars_trained_v3 import BALANCES, MARGIN, RIDGES, by_aim  # noqa: E402
from competing_exemplars_v3 import compare  # noqa: E402
from lyrics_as_sung_v3 import digest  # noqa: E402
from public_corpora import collection  # noqa: E402
from trained_on_a_card import competition  # noqa: E402

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

OUT = ROOT / "results" / "retrieval-v3" / "competing_exemplars_public_trained.json"
COLLECTIONS = ("poems", "ci", "songshi", "news", "forum")
MEAN_OVER = {"songs": "texts", "artists": "authors"}
TRIED = {SVM: SETTINGS[SVM], RIDGE: [(lam, balance) for balance in BALANCES for lam in (0.001, 0.003, 0.01, *RIDGES, 100.0, 300.0)]}


def on_the_disk(X, file, rows=2000):
    """cosines(X) in single precision, calculated in portions and kept on the disk, because three such matrices fill the memory."""
    X = X.astype(np.float64)
    K = np.lib.format.open_memmap(file, mode="w+", dtype=np.float32, shape=(X.shape[0], X.shape[0]))
    for i in range(0, len(K), rows):
        part = X[i:i + rows] @ X.T
        K[i:i + rows] = part.toarray() if sparse.issparse(part) else part
    K.flush()
    return np.load(file, mmap_mode="r")


def ours(rivals, c, s, even):
    """The competition in one description; it knows the same texts as the trained classifiers."""
    labels, groups, weights, L = c["labels"], c["groups"], c["weights"], c["label_count"]
    out = np.zeros((len(rivals.queries), L))
    for r, (at, known) in enumerate(rivals.rounds):
        q = rivals.queries[at]
        if len(np.intersect1d(groups[q], groups[known])):                    # texts of one leakage group do not speak for each other
            out[at] = scores_of_the_known(rivals.K[s], known, labels, groups, weights, L, q, even=even)
        else:
            k, new = rivals.blocks(s, r)
            out[at] = competition(k, labels[known], weights[known], L, new, rivals.K[s][q, q], even_weights(labels[known]) if even else None)
    return out


def reading(row, low):
    a, b = row[low]
    return "better" if a > 0 else "as good" if a > -MARGIN else "worse" if b < 0 else "open"


def one_collection(root, name, folder, clock):
    """Task -> block for the JSON."""
    c = collection(root, name)
    X = describe(root, name, c["texts"])
    vectors = {"meaning": X["meaning"].toarray() if sparse.issparse(X["meaning"]) else np.asarray(X["meaning"])}
    K = {s: on_the_disk(X.pop(s), folder / f"{name}_{s}.npy") for s in SPACES}
    labels, groups, L, sizes = c["labels"], c["groups"], c["label_count"], np.bincount(c["labels"], minlength=c["label_count"])
    clock(f"{name}: {len(labels)} texts by {L} authors")
    blocks = {}
    for task, (queries, support, develop) in tasks_of(c).items():
        rounds = [(np.arange(len(queries)), np.flatnonzero(support))] if "use" in c else [
            (np.flatnonzero(c["fold"] == k), np.flatnonzero(c["fold"] != k)) for k in range(5)]
        rivals = Rivals(K, labels, c["weights"], L, queries, rounds, develop[rounds[0][0]], folder, f"{name}_{digest(c['texts'])[:8]}",
                        lambda what: clock(f"{name}{task}: {what}"), TRIED, vectors)
        scores = {}
        for system, even in ((OURS, False), (EVEN, True)):
            scores[system] = {s: ours(rivals, c, s, even) for s in SPACES}
            scores[system][JOINED] = sum(zscore_rows(x) for x in scores[system].values())
        clock(f"{name}{task}: competition")
        trained, settings = {}, {}
        for system in (SVM, RIDGE):
            trained[system], settings[system] = rivals.chosen(system)

        truth, test, table, verdict = labels[queries], ~develop, {s: {} for s in (*SPACES, ALL)}, {}
        for s in table:
            for aim, low in LOW.items():
                if s == ALL:
                    x = {f"{system}, {JOINED}": scores[system][JOINED] for system in (OURS, EVEN)} | {
                        f"{system}, {how}": trained[system][aim][how] for system in (SVM, RIDGE) for how in (JOINED, TOGETHER)}
                else:
                    x = {system: scores[system][s] for system in (OURS, EVEN)} | {system: trained[system][aim][s] for system in (SVM, RIDGE)}
                rr = {system: reciprocal_ranks(v, truth) for system, v in x.items()}
                on_development_texts = {system: by_aim(v[develop], truth[develop], L) for system, v in rr.items()}
                mine, rest = [k for k in rr if k.startswith(OURS)], [k for k in rr if not k.startswith(OURS)]
                rival = max(rest, key=lambda k: on_development_texts[k][aim])
                rows = compare(rr, [(a, b) for a in mine for b in rest], groups[queries], test, truth, L)
                if s == ALL:
                    for a in mine:
                        r = next(r for r in rows if (r["system"], r["minus"]) == (a, rival))
                        verdict[f"{a}, mean over {MEAN_OVER[aim]}"] = {"rival": rival, "competition_is": reading(r, low)} | (
                            {"although": "the whole interval lies below zero"} if reading(r, low) == "as good" and r[low][1] < 0 else {})
                table[s][f"settings chosen for the mean over {MEAN_OVER[aim]}"] = {
                    "systems": {k: figures(v[test], truth[test], L, sizes) for k, v in rr.items()}, "development_mrr": on_development_texts,
                    "competition_minus_trained": rows, "strongest_trained_classifier_on_the_development_texts": rival}
        for aim in LOW:
            for k, v in table[ALL][f"settings chosen for the mean over {MEAN_OVER[aim]}"]["systems"].items():
                print(f"   {name}{task}, {MEAN_OVER[aim]:8s} {k:62s} {v}", flush=True)
        blocks[name + task] = {"attributed": int(test.sum()), "authors": L, "same_texts_known": table, "settings": settings, "verdict": verdict,
                               "largest_difference_to_the_earlier_programs": largest_gaps(name + task, table, settings), "collection": c["about"]}
        clock(f"{name}{task}: {json.dumps(verdict)} {blocks[name + task]['largest_difference_to_the_earlier_programs']}")
    return blocks


def largest_gaps(name, table, settings):
    """The largest difference to what the two earlier programs found for the competition, and for the support vector machines on the development texts."""
    file, part = ("competing_exemplars_fresh.json", "part_1_song_poems") if name == "songshi" else ("competing_exemplars_public.json", "part_1")
    there = json.loads((OUT.parent / file).read_text(encoding="utf-8"))[part]
    there = there if name == "songshi" else there[name]
    gaps, task = {OURS: [], SVM: []}, "".join(name.partition(",")[1:])
    for s in SPACES:
        for system in (OURS, EVEN):
            here = table[s]["settings chosen for the mean over texts"]["systems"][system]
            gaps[OURS] += [abs(here[k] - there["same_texts_known"][f"{s}/{system}"][k]) for k in ("mrr", "author_mean_mrr")]
        if s != "meaning":
            for key, x in there["settings"][f"{s}{task}, trained"]["support vector machine"]["development_mrr"].items():
                C, kind = key.strip("()").split(", ")
                here = settings[SVM][s]["development_mrr"][named(SVM, (float(C), kind.strip("'")))]
                gaps[SVM] += [abs(x[aim] - here[aim]) for aim in LOW]
    return {k: round(max(x), 4) for k, x in gaps.items()}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--only", nargs="+", choices=COLLECTIONS, default=COLLECTIONS)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    root, started = args.root.resolve(), time.time()
    folder = root / "together"
    folder.mkdir(exist_ok=True)

    def clock(what):
        print(f"  {time.time() - started:6.0f}s  {what}", flush=True)
    results = {}
    for name in args.only:
        results |= one_collection(root, name, folder, clock)
    payload = {"arm": "competing exemplars against trained classifiers with a careful search, public collections",
               "status": "noticed on 31 December 2026, after the results of the two earlier programs had been read; rules published before the run",
               "collections": results, "margin": MARGIN, "verdict": {k: v["verdict"] for k, v in results.items()},
               "privacy": "Aggregate scores of public texts; no text is repeated.", "minutes": round((time.time() - started) / 60, 2)}
    args.out.write_bytes((json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    print(json.dumps(payload["verdict"], ensure_ascii=False, indent=1))
    print(f"wrote {args.out.name} in {payload['minutes']} min")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
