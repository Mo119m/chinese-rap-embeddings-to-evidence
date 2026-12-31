#!/usr/bin/env python3
"""One classifier for all three descriptions at once: is the joined comparison with trained systems fair?

WHY. In src/competing_exemplars_trained_v3.py the three descriptions are joined in the same way for every system: the scores for
words, characters and meaning are standardised within a song and added. This form was chosen for the competition, on the
development songs. The usual way to train a classifier on several kinds of features is another one: all features side by side in
one vector, one classifier. A reader of the manuscript asked on 31 December 2026 whether the trained systems would do better
that way. This program was written, and its rules were published, before any such classifier had been trained.

WHAT. The similarity of two songs is the weighted mean of their cosines for words, characters and meaning; this is the inner
product of the three vectors put side by side, words and characters with the weight 1 and meaning with the weight u. As in the
other program a system knows the songs of four folds and attributes the fifth, and every setting is chosen on fold 0.

  linear SVM               one-vs-rest, squared hinge loss, plain or balanced; u from 0.3, 1 and 3, C from 1 and 10, both going on (u by
                           factors of about three, C of ten) as long as the best value lies at an end; all chosen on fold 0
  ridge classifier, over its length   one-vs-rest least squares, the score divided by the length of the weights; ridge, balance and u
                           chosen on fold 0, u searched in the same way
  competition, one matrix  the method on the same similarities with u = 1 and ridge 1, nothing chosen (for comparison only)
  joined                   the competition, and both classifiers, with the scores of the three descriptions added as before

READING RULES, fixed before the run. For the mean over songs and again for the mean over artists, settings chosen for that mean:
 J1 the rival is the best on fold 0 of the four trained systems above: SVM or ridge classifier, one for all descriptions or joined.
    The joined competition is "as good as training" if the interval of its MRR minus that of the rival stays above -0.01, and
    "better" if the interval is above zero (the margin of rules T1 and T2 of the other program).
 J2 one classifier for all descriptions is better or worse than the joined one of the same kind where the interval of the
    difference lies on one side of zero.
Whatever comes out is reported beside the earlier comparison.

CHANGED BEFORE THERE WAS A RESULT. The first version tried u = 1, 3 and 10 only. A reviewer of the code showed on invented texts that a
classifier may need a u below one, and that the narrow search would then have made it look weaker than it is. The first run had been
broken off by a restart of the computer; it had printed which fits were done and nothing else.

    CHINESE_RAP_CORPUS=v3 python src/competing_exemplars_trained_together_v3.py --private-root <root>
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from competing_exemplars import author_scores, compete_with_crowd, reciprocal_ranks, zscore_rows  # noqa: E402
from competing_exemplars_trained_v3 import (  # noqa: E402
    AIMS, BALANCES, MARGIN, RIDGES, by_aim, fit_svm_on_similarities, ridge_classifier)
from competing_exemplars_v3 import DEVELOPMENT_FOLD, SPACES, cache_key, compare, load_spaces, summary  # noqa: E402
from corpus_v3 import V3_CONTENT_SHA256  # noqa: E402
from identity_probe_v2 import FOLDS  # noqa: E402

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

OUT = ROOT / "results" / "retrieval-v3" / "competing_exemplars_trained_together.json"
EARLIER = ROOT / "results" / "retrieval-v3" / "competing_exemplars_trained.json"
SHARES, FIRST_SHARES = (0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0), (0.3, 1.0, 3.0)                  # u, the weight of the meaning vector
COSTS, FIRST_COSTS = (0.01, 0.1, 1.0, 10.0, 100.0, 1000.0), (1.0, 10.0)
SVM, RIDGE, OURS = "linear SVM", "ridge classifier, over its length", "competition"
TOGETHER, JOINED = "one for all descriptions", "joined"


def side_by_side(K, u):
    """The similarities of the three vectors put side by side, meaning with the weight u; one on the diagonal."""
    return (K["words"] + K["characters"] + np.float32(u) * K["meaning"]) / np.float32(2.0 + u)


def going_on(figure, ladder, first):
    """figure(x) -> {aim: MRR on fold 0}. Tries the values `first` of the ladder and goes on, up or down, while the best one for
    either aim lies at an end."""
    tried = {x: figure(x) for x in first}
    while True:
        best = {max(tried, key=lambda x: tried[x][aim]) for aim in AIMS}
        low, high = ladder.index(min(tried)), ladder.index(max(tried))
        more = [ladder[i] for i, at in ((low - 1, ladder[low]), (high + 1, ladder[high])) if at in best and 0 <= i < len(ladder)]
        if not more:
            return tried
        tried.update({x: figure(x) for x in more})


def searched(settings_of, ladder=SHARES, first=FIRST_SHARES):
    """settings_of(u) -> {setting: {aim: MRR on fold 0}}. The search over u, for which only the best setting at every u counts."""
    tried = {}

    def at(u):
        found = settings_of(u)
        tried.update(found)
        return {aim: max(x[aim] for x in found.values()) for aim in AIMS}
    going_on(at, ladder, first)
    return tried


def at_an_end(tried, chosen):
    """Which of the two numbers of the chosen setting (u; C or ridge) is the smallest or largest that was tried with the other two parts fixed."""
    out = []
    for i, name in ((0, "u"), (1, "C or ridge")):
        others = sorted(o[i] for o in tried if all(a == b for j, (a, b) in enumerate(zip(o, chosen)) if j != i))
        if len(others) < 2 or chosen[i] in (others[0], others[-1]):
            out.append(name)
    return out


def remembered(file, make):
    """A fit takes minutes. What has been calculated stays in the private folder, so that a run that was broken off can go on."""
    if not file.exists():
        part = file.with_suffix(".part.npy")
        np.save(part, make())
        os.replace(part, file)
    return np.load(file)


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
    by_fold = [(np.flatnonzero(fold == k), np.flatnonzero(fold != k)) for k in range(FOLDS)]
    scores, settings, kept = {aim: {} for aim in AIMS}, {}, {}
    text = hashlib.sha256(json.dumps(cache_key(folder), sort_keys=True).encode()).hexdigest()[:12]
    (folder / "together").mkdir(exist_ok=True)

    def mixed(u):
        if u not in kept:
            kept.clear()                                                   # one matrix at a time
            kept[u] = side_by_side(K, u)
        return kept[u]

    def clock(what):
        print(f"  {time.time() - started:6.0f}s  {what}", flush=True)

    def svm(k, setting):
        u, C, balanced = setting
        q, s = by_fold[k]

        def fit():
            A, constants, _ = fit_svm_on_similarities(mixed(u)[np.ix_(s, s)], li[s], w[s], L, C, balanced)
            return mixed(u)[np.ix_(q, s)] @ A + constants
        out = remembered(folder / "together" / f"{text}_svm_{k}_{u:g}_{C:g}_{'balanced' if balanced else 'plain'}.npy", fit)
        clock(f"SVM, fold {k}, u {u:g}, C {C:g}, {'balanced' if balanced else 'plain'}")
        return out

    def ridge(k, setting):
        u, lam, balance = setting
        q, s = by_fold[k]
        x, length = ridge_classifier(mixed(u), li, w, L, s, q, lam, balance)
        return x / length

    q0, first = by_fold[DEVELOPMENT_FOLD][0], {}

    def on_development_songs(make, o):
        first[o] = make(DEVELOPMENT_FOLD, o)
        return by_aim(reciprocal_ranks(first[o], li[q0]), li[q0], L)

    def tuned(system, tried, make):
        best = {aim: max(tried, key=lambda o: tried[o][aim]) for aim in AIMS}
        settings[system] = {aim: str(best[aim]) for aim in AIMS} | {
            "first_or_last_of_its_range": {aim: at_an_end(tried, best[aim]) for aim in AIMS}, "development_mrr": {str(o): x for o, x in tried.items()}}
        for aim in AIMS:
            if aim == "artists" and best["artists"] == best["songs"]:
                scores[aim][TOGETHER, system] = scores["songs"][TOGETHER, system]
                continue
            out = np.zeros((n, L))
            for k, (q, _) in enumerate(by_fold):
                out[q] = first[best[aim]] if k == DEVELOPMENT_FOLD else make(k, best[aim])
            scores[aim][TOGETHER, system] = out
        clock(f"{system}: {settings[system]['songs']} for songs, {settings[system]['artists']} for artists")

    tuned(SVM, searched(lambda u: {(u, C, balanced): x for balanced in (False, True)
                                   for C, x in going_on(lambda C: on_development_songs(svm, (u, C, balanced)), COSTS, FIRST_COSTS).items()}), svm)
    tuned(RIDGE, searched(lambda u: {(u, lam, balance): on_development_songs(ridge, (u, lam, balance)) for lam in RIDGES for balance in BALANCES}), ridge)

    # the method on one matrix, and joined as in the other program
    one, joined = np.zeros((n, L)), {s: np.zeros((n, L)) for s in SPACES}
    for k, (q, s) in enumerate(by_fold):
        one[q] = author_scores(compete_with_crowd(mixed(1.0), s), li, gi, w, L, queries=q, support=fold != k)
        for space in SPACES:
            joined[space][q] = author_scores(compete_with_crowd(K[space], s), li, gi, w, L, queries=q, support=fold != k)
    clock("competition")

    # the classifiers of the other program, one for every description, their standardised scores added
    earlier, key = json.loads(EARLIER.read_text(encoding="utf-8")), cache_key(folder)
    for aim in AIMS:
        scores[aim][TOGETHER, OURS] = one
        scores[aim][JOINED, OURS] = sum(zscore_rows(joined[space]) for space in SPACES)
        sums = {kind: np.zeros((n, L)) for kind in ("plain", "balanced", RIDGE)}
        for space in SPACES:
            z = np.load(folder / f"trained_svm_{space}.npz")
            if json.loads(str(z["info"]))["key"] != key:
                raise SystemExit(f"{space}: the stored SVM scores belong to another text or other features")
            for kind in ("plain", "balanced"):
                sums[kind] += zscore_rows(z[f"{kind}/{aim}"].astype(np.float64))
            lam, balance = ast.literal_eval(earlier["settings"][f"{space}/{RIDGE}"][aim])
            out = np.zeros((n, L))
            for q, s in by_fold:
                x, length = ridge_classifier(K[space], li, w, L, s, q, lam, balance)
                out[q] = x / length
            sums[RIDGE] += zscore_rows(out)
        kind = max(("plain", "balanced"), key=lambda b: by_aim(reciprocal_ranks(sums[b][q0], li[q0]), li[q0], L)[aim])
        settings[f"{SVM}, {JOINED}, mean over {aim}"] = kind
        scores[aim][JOINED, SVM], scores[aim][JOINED, RIDGE] = sums[kind], sums[RIDGE]
        clock(f"joined, settings for the mean over {aim}")

    table, verdict, ours = {}, {}, f"{OURS}, {JOINED}"
    for aim, low in (("songs", "ci95"), ("artists", "artist_mean_ci95")):
        rr = {f"{system}, {how}": reciprocal_ranks(x, li) for (how, system), x in scores[aim].items()}
        on_fold_0 = {name: by_aim(x[~confirm], li[~confirm], L) for name, x in rr.items()}
        trained = [name for name in rr if not name.startswith(OURS)]
        rival = max(trained, key=lambda name: on_fold_0[name][aim])
        rows = compare(rr, [(ours, name) for name in rr if name != ours]
                       + [(f"{system}, {TOGETHER}", f"{system}, {JOINED}") for system in (SVM, RIDGE)], gi, confirm, li, L)
        row = next(r for r in rows if r["system"] == ours and r["minus"] == rival)
        verdict[f"J1, mean over {aim}"] = {"rival": rival, "as_good_as_training": row[low][0] > -MARGIN, "better": row[low][0] > 0}
        for system in (SVM, RIDGE):
            r = next(r for r in rows if r["system"] == f"{system}, {TOGETHER}" and r["minus"] == f"{system}, {JOINED}")
            verdict[f"J2, {system}, mean over {aim}"] = "better" if r[low][0] > 0 else "worse" if r[low][1] < 0 else "not separated"
        table[f"settings chosen for the mean over {aim}"] = {
            "systems": {name: summary(x[confirm], li[confirm], L, w[confirm], small[confirm]) for name, x in rr.items()},
            "development_mrr": on_fold_0, "differences": rows}
        print(f"\nchosen for the mean over {aim}   (best trained on fold 0: {rival})")
        for name, x in table[f"settings chosen for the mean over {aim}"]["systems"].items():
            r = next((r for r in rows if r["system"] == ours and r["minus"] == name), None)
            print(f"   {name:62s} {x['mrr']:.4f}  R@1 {x['recall_at_1']:.4f}  artists {x['artist_mean_mrr']:.4f}  <20 {x['mrr_artists_with_fewer_than_20_songs']:.4f}"
                  + (f"   ours minus it {r['mrr_difference']:+.4f} {r['ci95']}  artists {r['artist_mean_difference']:+.4f} {r['artist_mean_ci95']}" if r else ""), flush=True)

    gaps = []
    for aim in AIMS:                                                       # the joined systems must give the numbers of the other program again
        block = f"settings chosen for the mean over {aim}"
        there, here = earlier["same_information"][JOINED][block]["systems"], table[block]["systems"]
        svm_there = SVM + (", balanced" if settings[f"{SVM}, {JOINED}, mean over {aim}"] == "balanced" else "")
        gaps += [abs(there[a]["mrr"] - here[f"{b}, {JOINED}"]["mrr"]) for a, b in ((OURS, OURS), (svm_there, SVM), (RIDGE, RIDGE))]
    payload = {"arm": "competing exemplars against one classifier for all descriptions",
               "corpus": {"content_sha256": V3_CONTENT_SHA256, "songs": n, "artists": L}, "queries": int(confirm.sum()),
               "status": "asked by a reader of the manuscript on 31 December 2026, after the comparison with trained systems had been read; rules published first",
               "settings_u_and_C_or_ridge": settings, "same_information": table, "same_as_elsewhere": round(max(gaps), 4),
               "margin": MARGIN, "verdict": verdict,
               "privacy": "Aggregate scores only: no text, song identifier, per-artist value, vector or similarity.",
               "minutes": round((time.time() - started) / 60, 2)}
    args.out.write_bytes((json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    print(json.dumps(verdict, indent=1))
    print(f"wrote {args.out.name} in {payload['minutes']} min")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
