#!/usr/bin/env python3
"""The comparison with training once more, with a search that leaves the trained classifiers every freedom.

WHY. In src/competing_exemplars_trained_v3.py the three descriptions are joined in the same way for every system: the scores for
words, characters and meaning are standardised within a song and added. This form was chosen for the competition. Two
objections were made on 31 December 2026, after that comparison had been read. A reader of the manuscript asked whether one
classifier for all descriptions, the usual way, would do better. A reviewer of the code saw that the three support vector
machines whose scores are added had to be of one kind, all plain or all balanced, although on the development songs words and
characters want one kind and meaning the other, and that their C was tried in steps of ten only.

WHAT. The two kinds of classifier that were the strongest there, both one-vs-rest. As there, a system knows the songs of four
folds and attributes the fifth, and every setting is chosen on fold 0, once for the mean over songs and once for the mean over
artists.

  linear SVM                          squared hinge loss; C from 0.01 to 1000 in steps of about three; plain, or balanced: both sides of
                                      every decision weigh the same
  ridge classifier, over its length   least squares, the score divided by the length of the weights; ridge from 0.03 to 30 in steps of
                                      about three; three ways of weighting the songs

  alone                      on one description; every setting is tried
  joined                     three classifiers, one per description, their standardised scores added; their settings are chosen
                             together, every combination is tried
  one for all descriptions   one classifier on the three vectors side by side. The similarity of two songs is then the weighted mean
                             of their three cosines, with the weight 1 for words and for characters and u for meaning (the
                             vector itself is multiplied by the root of u). u from 0.03 to 30 in steps of about three. The search
                             begins with u = 0.3, 1, 3 and C = 1, 3, 10 and goes on as long as the best value lies at an end

The competition has nothing to choose: ridge 1, the three descriptions added with equal weight. "competition, one matrix" is the
method on the cosines put side by side with u = 1, for comparison only.

READING RULES, fixed before the run. For the mean over songs, and again for the mean over artists with the settings chosen for it:
 J1 all descriptions: the rival is the best on fold 0 of the four trained systems, SVM or ridge classifier, joined or one for
    all. The competition is "as good as training" if the interval of its MRR minus that of the rival stays above -0.01, and
    "better" if the interval is above zero (the margin of rules T1 and T2 of the earlier program).
 J2 one classifier for all descriptions is better or worse than the joined one of the same kind where the interval of the
    difference lies on one side of zero.
 J3 one description alone: as J1, the rival is the better one on fold 0 of the two kinds.
J1 and J3 take the place of T1 and T2. The earlier numbers stay on record.

CHANGED BEFORE THERE WAS A RESULT. This is the third version. The first one tried u = 1, 3 and 10 only. The second one searched u as now
but took the joined classifiers from the earlier program. Each time a review had shown that the narrow search would have made the
trained classifiers look weaker than they are. Neither version had scored a song of the folds 1 to 4.

ADDED AFTER THE RESULT, without a rule: the ridge classifier as it is with ridge 1 and all songs weighted alike, where nothing is tuned
("with_our_constant"). It then differs from the competition in details only: the credits are not scaled, and the sum is divided by
the length of the weights as they are, not after whitening. The question is how much of its lead comes from tuning.

The fits are calculated by src/trained_on_a_card.py, which gives the answers of the functions used before (its test compares them).

    CHINESE_RAP_CORPUS=v3 python src/competing_exemplars_trained_together_v3.py --private-root <root>
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import itertools
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from competing_exemplars import author_scores, compete_with_crowd, reciprocal_ranks, zscore_rows  # noqa: E402
from competing_exemplars_trained_v3 import AIMS, BALANCES, MARGIN, RIDGES, by_aim  # noqa: E402
from competing_exemplars_v3 import DEVELOPMENT_FOLD, SPACES, cache_key, compare, load_spaces, summary  # noqa: E402
from corpus_v3 import V3_CONTENT_SHA256  # noqa: E402
from identity_probe_v2 import FOLDS  # noqa: E402
from trained_on_a_card import Similarities, Vectors, ridge_classifiers, support_vector_machines, support_vector_machines_on_vectors  # noqa: E402

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

OUT = ROOT / "results" / "retrieval-v3" / "competing_exemplars_trained_together.json"
EARLIER = ROOT / "results" / "retrieval-v3" / "competing_exemplars_trained.json"
SHARES, FIRST_SHARES = (0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0), (0.3, 1.0, 3.0)                                  # u, the weight of the cosine for meaning
COSTS, FIRST_COSTS = (0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0), (1.0, 3.0, 10.0)
KINDS = ("plain", "balanced")
SVM, RIDGE, OURS = "linear SVM", "ridge classifier, over its length", "competition"
SETTINGS = {SVM: [(C, kind) for kind in KINDS for C in COSTS], RIDGE: [(lam, balance) for balance in BALANCES for lam in RIDGES]}
TOGETHER, JOINED, ALL = "one for all descriptions", "joined", "all descriptions"
LOW = {"songs": "ci95", "artists": "artist_mean_ci95"}


# ------------------------------------------------------------------ the search
def side_by_side(K, u):
    """The similarities of the three vectors put side by side, the cosine for meaning with the weight u; one on the diagonal."""
    return (K["words"] + K["characters"] + np.float32(u) * K["meaning"]) / np.float32(2.0 + u)


def going_on(figure, ladder, first):
    """figure(x) -> {aim: MRR on the development texts}. Tries the values `first` of the ladder and goes on, up or down, while the
    best one for either aim lies at an end."""
    tried = {x: figure(x) for x in first}
    while True:
        best = {max(tried, key=lambda x: tried[x][aim]) for aim in AIMS}
        low, high = ladder.index(min(tried)), ladder.index(max(tried))
        more = [ladder[i] for i, at in ((low - 1, ladder[low]), (high + 1, ladder[high])) if at in best and 0 <= i < len(ladder)]
        if not more:
            return tried
        tried.update({x: figure(x) for x in more})


def searched(settings_of, ladder=SHARES, first=FIRST_SHARES):
    """settings_of(u) -> {setting: {aim: MRR on the development texts}}. The search over u, for which only the best setting at every u counts."""
    tried = {}

    def at(u):
        found = settings_of(u)
        tried.update(found)
        return {aim: max(x[aim] for x in found.values()) for aim in AIMS}
    going_on(at, ladder, first)
    return tried


def chosen_together(Z, truth, label_count):
    """Z: description -> {setting: standardised scores of the development texts}. Adds the scores of every combination of one setting per
    description. Returns the best combination and its MRR for either aim, and the number of combinations."""
    *begin, last = Z.values()
    best, count = {aim: (None, -1.0) for aim in AIMS}, 0
    for some in itertools.product(*begin):
        begun = sum(z[o] for z, o in zip(begin, some))
        for o, z in last.items():
            x, count = by_aim(reciprocal_ranks(begun + z, truth), truth, label_count), count + 1
            for aim in AIMS:
                if x[aim] > best[aim][1]:
                    best[aim] = dict(zip(Z, (*some, o))), x[aim]
    return best, count


def at_an_end(tried, chosen):
    """Which numbers of a chosen setting (u, if there is one, and C or ridge) are the smallest or largest that was tried with the other parts fixed."""
    out = []
    for i, name in enumerate(("u", "C or ridge")[3 - len(chosen):]):
        others = [o[i] for o in tried if all(a == b for j, (a, b) in enumerate(zip(o, chosen)) if j != i)]
        if chosen[i] in (min(others), max(others)):
            out.append(name)
    return out


def named(system, setting):
    *u, number, kind = setting
    return "".join(f"u {x:g}, " for x in u) + f"{'C' if system == SVM else 'ridge'} {number:g}, {kind}"


def remembered(file, make):
    """What has been calculated stays in the private folder, so that a run that was broken off can go on."""
    if not file.exists():
        part = file.with_suffix(".part.npy")
        np.save(part, make().astype(np.float32))
        os.replace(part, file)
    return np.load(file).astype(np.float64)


class Rivals:
    """Both kinds of classifier on one collection, alone, joined and one for all descriptions.

    K: description -> similarities of all texts. `queries`: the texts to attribute. rounds: [(places in `queries`, known texts)]. The
    development texts are in the first round; `develop` marks them among its places. `name` stands for the texts and their features; the kept
    fits are found by it and by who wrote what and who is known when. settings: what is tried, SETTINGS unless told otherwise. vectors:
    description -> vectors of all texts, for a description with fewer numbers per text than known texts; its support vector machines
    are then found from these vectors, which is the same minimum (src/trained_on_a_card.py)."""

    def __init__(self, K, labels, weights, label_count, queries, rounds, develop, folder, name, clock, settings=None, vectors=None):
        self.K, self.labels, self.weights, self.label_count, self.queries, self.rounds = K, labels, weights, label_count, queries, rounds
        who = hashlib.sha256()
        for x in (labels, weights, queries, develop, *itertools.chain(*rounds)):
            who.update(np.ascontiguousarray(x).tobytes())
        self.develop, self.folder, self.name, self.clock = develop, folder, f"{name}_{who.hexdigest()[:8]}", clock
        self.truth = labels[queries[rounds[0][0]]][develop]
        self.at, self.on_card, self.last = None, None, (None, None)
        self.settings, self.vectors = settings or SETTINGS, vectors or {}
        folder.mkdir(exist_ok=True)

    def blocks(self, x, r):
        """Similarities of the known texts of round r, and of the others with them; x: a description, or u for all side by side."""
        if self.at is None or self.at[0] != (x, r):
            self.at, self.on_card, (at, known) = None, None, self.rounds[r]

            def block(rows):
                part = {s: np.asarray(M[np.ix_(rows, known)], dtype=np.float32) for s, M in self.K.items() if x == s or not isinstance(x, str)}
                return part[x] if isinstance(x, str) else side_by_side(part, x)
            self.at = (x, r), block(known), block(self.queries[at])
        return self.at[1:]

    def scores(self, system, x, setting, r):
        """Scores of the texts of round r for all authors."""
        def fit():
            if system == SVM and isinstance(x, str) and x in self.vectors:
                at, known = self.rounds[r]
                if self.at is None or self.at[0] != ("vectors", x, r):
                    self.at, self.on_card = None, None
                    self.at, self.on_card = (("vectors", x, r),), Vectors(self.vectors[x][known])
                C, kind = setting
                V, constants, _, here = support_vector_machines_on_vectors(
                    self.on_card, self.labels[known], self.weights[known], self.label_count, C, kind == "balanced",
                    start=self.last[1] if self.last[0] == (x, r, kind) else None)
                self.last = (x, r, kind), here
                return self.vectors[x][self.queries[at]].astype(np.float64) @ V + constants
            (k, new), known = self.blocks(x, r), self.rounds[r][1]
            y, w = self.labels[known], self.weights[known]
            if system == RIDGE:
                self.on_card = None
                out, length = ridge_classifiers(k, y, w, self.label_count, new, *setting)
                return out / length
            C, kind = setting
            self.on_card = self.on_card or Similarities(k)
            begin = self.last[1] if self.last[0] == (x, r, kind) else None                     # the fit before, with a similar C
            A, constants, _ = support_vector_machines(self.on_card, y, w, self.label_count, C, kind == "balanced", start=begin)
            self.last = (x, r, kind), A
            return new @ A + constants
        words = (self.name, "svm" if system == SVM else "ridge", r, x if isinstance(x, str) else f"{x:g}", f"{setting[0]:g}", setting[1].replace(" ", "-"))
        return remembered(self.folder / ("_".join(map(str, words)) + ".npy"), fit)

    def on_development_texts(self, system, x, setting):
        return by_aim(reciprocal_ranks(self.scores(system, x, setting, 0)[self.develop], self.truth), self.truth, self.label_count)

    def everywhere(self, system, x, setting):
        out = np.zeros((len(self.queries), self.label_count))
        for r, (at, _) in enumerate(self.rounds):
            out[at] = self.scores(system, x, setting, r)
        return out

    def chosen(self, system):
        """The best settings on the development texts, and the scores of all texts with them: {aim: {description, one for all, joined: scores}}, notes."""
        tried, Z, notes = {}, {}, {}
        for s in self.K:
            tried[s] = {o: self.on_development_texts(system, s, o) for o in self.settings[system]}
            Z[s] = {o: zscore_rows(self.scores(system, s, o, 0)[self.develop]).astype(np.float32) for o in self.settings[system]}
            self.clock(f"{system}, {s}: {len(tried[s])} settings tried")

        def settings_of(u):
            if system == RIDGE:
                found = {(u, *o): self.on_development_texts(system, u, o) for o in self.settings[system]}
            else:
                found = {(u, C, kind): x for kind in KINDS
                         for C, x in going_on(lambda C: self.on_development_texts(system, u, (C, kind)), COSTS, FIRST_COSTS).items()}
            self.clock(f"{system}, one for all descriptions, u {u:g}: {len(found)} settings tried")
            return found
        tried[TOGETHER] = searched(settings_of)
        combination, count = chosen_together(Z, self.truth, self.label_count)
        self.clock(f"{system}, joined: {count} combinations tried")

        out = {aim: {} for aim in AIMS}
        for x, found in tried.items():
            best = {aim: max(found, key=lambda o: found[o][aim]) for aim in AIMS}
            notes[x] = {aim: named(system, best[aim]) for aim in AIMS} | {
                "first_or_last_of_its_range": {aim: at_an_end(found, best[aim]) for aim in AIMS},
                "development_mrr": {named(system, o): f for o, f in found.items()}}
            for aim in AIMS:
                out[aim][x] = self.everywhere(system, *((x, best[aim]) if x != TOGETHER else (best[aim][0], best[aim][1:])))
        notes[JOINED] = {aim: {s: named(system, o) for s, o in combination[aim][0].items()} for aim in AIMS} | {
            "first_or_last_of_its_range": {aim: [s for s, o in combination[aim][0].items() if at_an_end(tried[s], o)] for aim in AIMS},
            "development_mrr": {aim: combination[aim][1] for aim in AIMS}, "combinations_tried": count}
        for aim in AIMS:
            out[aim][JOINED] = sum(zscore_rows(self.everywhere(system, s, o)) for s, o in combination[aim][0].items())
        self.clock(f"{system}: {json.dumps({x: note['songs'] for x, note in notes.items()})} for songs")
        return out, notes


# ------------------------------------------------------------------ the lyrics
def largest_gaps(settings, table, earlier):
    """The largest difference to the numbers of the earlier program, for what was calculated there as well."""
    gaps = {OURS: [], SVM: [], RIDGE: []}
    for s in (*SPACES, ALL):
        there = earlier["same_information"][JOINED if s == ALL else s]
        gaps[OURS] += [abs(there[k]["systems"][OURS]["mrr"] - x["systems"][f"{OURS}, {JOINED}" if s == ALL else OURS]["mrr"]) for k, x in table[s].items()]
    for s in SPACES:
        for system, name, old in ((SVM, f"{s}/{SVM}", "plain"), (SVM, f"{s}/{SVM}, balanced", "balanced"), (RIDGE, f"{s}/{RIDGE}", None)):
            for key, x in earlier["settings"][name]["development_mrr"].items():
                setting = (float(key), old) if old else ast.literal_eval(key)
                here = settings[system][s]["development_mrr"][named(system, setting)]
                gaps[system] += [abs(x[aim] - here[aim]) for aim in AIMS]
    return {k: round(max(x), 4) for k, x in gaps.items()}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--private-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    started = time.time()
    d, K, folder = load_spaces(args.private_root.resolve())
    li, gi, w, L, fold = d["labels"], d["groups"], d["weights"], d["label_count"], d["fold"]
    n, songs = len(li), np.bincount(li, minlength=L)
    confirm, small = fold != DEVELOPMENT_FOLD, songs[li] < 20
    rounds = [(np.flatnonzero(fold == k), np.flatnonzero(fold != k)) for k in (DEVELOPMENT_FOLD, *(k for k in range(FOLDS) if k != DEVELOPMENT_FOLD))]
    text = hashlib.sha256(json.dumps(cache_key(folder), sort_keys=True).encode()).hexdigest()[:12]

    def clock(what):
        print(f"  {time.time() - started:6.0f}s  {what}", flush=True)
    rivals = Rivals({s: x.astype(np.float32) for s, x in K.items()}, li, w, L, np.arange(n), rounds, np.ones(len(rounds[0][0]), bool), folder / "together", text, clock)
    scores, settings = {}, {}
    for system in (SVM, RIDGE):
        scores[system], settings[system] = rivals.chosen(system)

    untuned = {s: rivals.everywhere(RIDGE, s, (1.0, "none")) for s in SPACES}
    clock(f"{RIDGE}, with ridge 1")

    one, ours = np.zeros((n, L)), {s: np.zeros((n, L)) for s in SPACES}
    K[TOGETHER] = side_by_side(K, 1.0)
    for q, s in rounds:
        known = np.isin(np.arange(n), s)
        for x, out in ((TOGETHER, one), *ours.items()):
            out[q] = author_scores(compete_with_crowd(K[x], s), li, gi, w, L, queries=q, support=known)
    joined = sum(zscore_rows(x) for x in ours.values())
    clock("competition")

    table, verdict = {s: {} for s in (*SPACES, ALL)}, {}
    for s in table:
        for aim, low in LOW.items():
            if s == ALL:
                main_system = f"{OURS}, {JOINED}"
                rr = {main_system: joined, f"{OURS}, one matrix": one} | {f"{system}, {how}": scores[system][aim][how] for system in (SVM, RIDGE) for how in (JOINED, TOGETHER)}
            else:
                main_system = OURS
                rr = {OURS: ours[s]} | {system: scores[system][aim][s] for system in (SVM, RIDGE)}
            rr = {name: reciprocal_ranks(x, li) for name, x in rr.items()}
            on_fold_0 = {name: by_aim(x[~confirm], li[~confirm], L) for name, x in rr.items()}
            rival = max((name for name in rr if not name.startswith(OURS)), key=lambda name: on_fold_0[name][aim])
            pairs = [(main_system, name) for name in rr if name != main_system]
            if s == ALL:
                pairs += [(f"{system}, {TOGETHER}", f"{system}, {JOINED}") for system in (SVM, RIDGE)]
            rows = {(r["system"], r["minus"]): r for r in compare(rr, pairs, gi, confirm, li, L)}
            row = rows[main_system, rival]
            verdict[f"{'J1' if s == ALL else 'J3'}, {s}, mean over {aim}"] = {"rival": rival, "as_good_as_training": row[low][0] > -MARGIN, "better": row[low][0] > 0}
            for system in (SVM, RIDGE) if s == ALL else ():
                r = rows[f"{system}, {TOGETHER}", f"{system}, {JOINED}"]
                verdict[f"J2, {system}, mean over {aim}"] = "better" if r[low][0] > 0 else "worse" if r[low][1] < 0 else "not separated"
            systems = {name: summary(x[confirm], li[confirm], L, w[confirm], small[confirm]) for name, x in rr.items()}
            table[s][f"settings chosen for the mean over {aim}"] = {"systems": systems, "development_mrr": on_fold_0, "differences": list(rows.values()),
                                                                    "strongest_trained_classifier_on_fold_0": rival}
            print(f"\n{s}, chosen for the mean over {aim}   (strongest trained on fold 0: {rival})")
            for name, x in systems.items():
                r = rows.get((main_system, name))
                print(f"   {name:62s} {x['mrr']:.4f}  R@1 {x['recall_at_1']:.4f}  artists {x['artist_mean_mrr']:.4f}  <20 {x['mrr_artists_with_fewer_than_20_songs']:.4f}"
                      + (f"   ours minus it {r['mrr_difference']:+.4f} {r['ci95']}  artists {r['artist_mean_difference']:+.4f} {r['artist_mean_ci95']}" if r else ""), flush=True)

    rr = {(s, name): reciprocal_ranks(x[s], li) for name, x in ((OURS, ours | {JOINED: joined}), (RIDGE, untuned | {JOINED: sum(zscore_rows(x) for x in untuned.values())}))
          for s in (*SPACES, JOINED)}
    with_our_constant = {"setting": named(RIDGE, (1.0, "none")), "descriptions": {s: {
        "systems": {name: summary(rr[s, name][confirm], li[confirm], L, w[confirm], small[confirm]) for name in (OURS, RIDGE)},
        "development_mrr": {name: by_aim(rr[s, name][~confirm], li[~confirm], L) for name in (OURS, RIDGE)},
        "differences": compare({name: rr[s, name] for name in (OURS, RIDGE)}, [(OURS, RIDGE)], gi, confirm, li, L)} for s in (*SPACES, JOINED)}}
    print("\n" + json.dumps(with_our_constant, indent=1))

    payload = {"arm": "competing exemplars against trained classifiers with a careful search",
               "corpus": {"content_sha256": V3_CONTENT_SHA256, "songs": n, "artists": L}, "queries": int(confirm.sum()),
               "status": "asked by a reader of the manuscript and by a reviewer of the code on 31 December 2026, after the earlier comparison had been read; rules published first",
               "settings": settings, "same_information": table, "with_our_constant": with_our_constant,
               "largest_difference_to_the_earlier_program": largest_gaps(settings, table, json.loads(EARLIER.read_text(encoding="utf-8"))),
               "margin": MARGIN, "verdict": verdict,
               "privacy": "Aggregate scores only: no text, song identifier, per-artist value, vector or similarity.",
               "minutes": round((time.time() - started) / 60, 2)}
    args.out.write_bytes((json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    print(json.dumps({"differences to the earlier program": payload["largest_difference_to_the_earlier_program"], **verdict}, indent=1))
    print(f"wrote {args.out.name} in {payload['minutes']} min")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
