#!/usr/bin/env python3
"""Average, nearest songs, weighted songs, several centres or a hierarchy: what should stand for an artist?

In the method every known song speaks for its artist and the credits are added up; under the competition this is
the same as comparing with the artist's average song. This arm asks whether a richer picture of an artist adds
anything, before and after the songs have competed.

Every artist is described by the songs of the other four folds; the songs of a fold are the queries. All rules read the
same similarity matrix. Settings are chosen on fold 0, for the mean over songs, and scored on folds 1-4; where such a best value is the
first or the last of its grid, the JSON says so. Since 1 January 2027 every rule is also read with a setting chosen for the mean over
artists, and for the joined score the settings of the three descriptions are chosen together, for either mean
("a_setting_for_either_mean"; the grids are named below, and a setting at their end is not marked there). On that day two grids became longer, because their last values had been the best ones. Only the songs of the four folds that are known compete, and the genre's average is taken
over them. In the first run of this arm (30 December 2026) the silent songs of the fifth fold competed as well and took credit from
the known songs of the same artists (src/competing_exemplars.py); this was corrected after its results had been read, and the JSON
keeps what the first run gave under "first_run". The same rules on the public collections: src/competing_exemplars_models_public.py.
CHANGED AGAIN after the results of 1 January 2027 had been read, before the program ran once more; each change gives a richer picture a better
chance. Language models that had read the programs independently found the first two.
 (a) Several centres. After the competition the clusters had been sought in the credits that the songs of an artist give each other. There a song
     as a rule earns more from itself than from all others together, so it hardly ever left the cluster that it was given at the start, and the
     centres were close to chance. Now they are sought in the plain cosines for every kind of similarity. In a second way of dividing ("up to"), a
     song is compared with its own cluster without itself; clusters may then merge, and where the songs of an artist do not fall into groups, few
     are left. And there may be one centre for every two songs, where five had been the least. Fold 0 chooses. (These ways had been tried on the
     songs of fold 0 before.)
 (b) The genre's average song may be taken off under every richer picture, not under the hierarchy alone. Before the competition this helps.
 (c) The nearest k songs may be all.
 (d) In the hierarchy with a small share the scores of all artists are close to -1, and kept in 32 bits they had lost some of the differences
     between them. Now the distance from -1 is kept.
  average                the weighted average song (the prototype)
  nearest song           the closest single song (one exemplar)
  nearest k songs        the mean of the k closest songs, k in 3, 5, 10, 20, 30, 50, or of all
  weighted songs         an average that leans toward the songs closest to the query (attention over exemplars):
                         weights softmax(b x similarity / its standard deviation), b from 0.02 to 4
  several centres        an artist's songs are split into 2, 3 or 4 clusters (spherical k-means in the plain cosines, near-copies
                         sharing one weight), at most one for every five known songs or one for every two; the closest centre counts
  hierarchy              genre -> artist -> song: likelihood ratio of a two-level normal model with one parameter rho, the
                         similarity of two songs by one artist; the fewer songs are known, the more an artist's average is
                         pulled toward the genre's average song (removed first) or toward zero (genre average kept)
  artists compete        the artists' average songs compete with each other as well, with a ridge of their own; after the
                         competition between songs this is a competition on two levels
Every one of them but the average may also read the songs after the genre's average song has been taken off; fold 0 chooses.

READING RULE, fixed before the run.
 A1 a richer picture is better than the average only if both intervals of the difference on folds 1-4, over songs and over
    artists, are above zero, and as good only if both stay above -0.01; reported for words, characters, meaning and joined.

    CHINESE_RAP_CORPUS=v3 python src/competing_exemplars_models_v3.py --private-root <root>
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from competing_exemplars import compete_with_crowd, reciprocal_ranks, unit_diagonal, zscore_rows  # noqa: E402
from competing_exemplars_trained_together_v3 import chosen_together  # noqa: E402
from competing_exemplars_trained_v3 import AIMS  # noqa: E402
from competing_exemplars_v3 import DEVELOPMENT_FOLD, SPACES, above, artist_means, compare, load_spaces, summary  # noqa: E402
from corpus_v3 import V3_CONTENT_SHA256  # noqa: E402
from identity_probe_v2 import FOLDS, SEED  # noqa: E402

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

OUT = ROOT / "results" / "retrieval-v3" / "competing_exemplars_models.json"
NEAREST, LEAN = (3, 5, 10, 20, 30, 50, None), (0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 4.0)       # None: all; 20 and more since 1 January 2027: 10 had been chosen
RHO = (0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 0.5, 0.7, 0.9, 0.95, 0.98, 0.99, 0.995)      # longer since 1 January 2027: 0.0003 and 0.9 had been chosen
ARTIST_RIDGE = (0.0001, 0.001, 0.01, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0)
CENTRES, SONGS_PER_CENTRE, RESTARTS, PATIENCE = (2, 3, 4), (5, 2), 10, 3
REMOVED, MARGIN = ", genre average removed", 0.01


def closeness(A, weights, part, centres, itself=True):
    """How close every song is to the centre of every cluster: (starts, songs, centres). part: (starts, songs) -> cluster. itself=False: in its own
    cluster a song is compared with the centre of the others. A cluster with nothing (else) in it is infinitely far away."""
    (starts, n), at = part.shape, np.arange(len(A))
    run = np.arange(starts)[:, None]
    H = np.zeros((n, starts, centres), A.dtype)
    H[at, run, part] = weights
    pull = (A @ H.reshape(n, -1)).reshape(H.shape)                          # every song against the sum of every cluster
    square = np.repeat((H * pull).sum(0)[None], n, 0)
    if not itself:
        own, mine = weights * A.diagonal(), pull[at, run, part]
        square[at, run, part] += weights * own - 2.0 * weights * mine
        pull[at, run, part] -= own
    return np.where(square > 1e-6, pull / np.sqrt(np.maximum(square, 1e-6)), -np.inf).transpose(1, 0, 2)


def split_into_centres(A, weights, centres, rng, itself=True):
    """Spherical k-means read from the cosines A between one artist's songs: a cluster number for every song. Ten starts go on at once, and of all
    divisions met on the way the one is kept in which the songs are closest to their centres. itself=False: a song is compared with its own cluster
    without itself. Where songs have little in common, its similarity to itself holds a song in the cluster that it was given at the start."""
    n, run = len(A), np.arange(RESTARTS)[:, None]
    seeds = [rng.integers(n, size=RESTARTS)]
    closest = A[seeds[0]]
    while len(seeds) < centres:                                            # k-means++: far from the seeds so far
        far = np.cumsum(np.maximum(1.0 - closest, 0.0) * weights, 1)
        drawn = np.minimum((far < rng.random((RESTARTS, 1)) * far[:, -1:]).sum(1), n - 1)
        seeds.append(np.where(far[:, -1] > 1e-12, drawn, rng.integers(n, size=RESTARTS)))
        closest = np.maximum(closest, A[seeds[-1]])
    part = A[np.stack(seeds, 1)].argmax(1)
    best, kept, idle = np.full(RESTARTS, -np.inf), part, 0
    for _ in range(100):
        close = closeness(A, weights, part, centres, itself)
        here = close[run, np.arange(n), part]
        value = np.where(np.isfinite(here), here, 0.0) @ weights
        better = value > best + 1e-12
        best, kept = np.where(better, value, best), np.where(better[:, None], part, kept)
        idle = 0 if better.any() else idle + 1                             # all songs move at once, so a division may come back
        new = close.argmax(2)
        if idle == PATIENCE or (new == part).all():
            break
        part = new
    return kept[best.argmax()]


def artist_scores(S, queries, support, labels, weights, label_count, seed=SEED, only=None):
    """Every rule that reads one similarity matrix, artists described by the support songs."""
    return pictures(S[np.ix_(queries, support)], S[np.ix_(support, support)], labels[support], weights[support], label_count, seed, only)


def settings_of(nearest=NEAREST, centres=CENTRES):
    """family -> {name of a setting: the setting}, without the choice of taking the genre's average off."""
    return {"average": {"average": None}, "nearest song": {"nearest song": 1}, "nearest k songs": {f"nearest {k or 'all'}": k for k in nearest},
            "weighted songs": {f"weighted {b:g}": b for b in LEAN},
            "several centres": {f"centres {'' if itself else 'up to '}{c}, one for every {p}": (c, p, itself)
                                for itself in (True, False) for p in SONGS_PER_CENTRE for c in centres},
            "hierarchy": {f"hierarchy {r:g}": r for r in RHO}, "artists compete": {f"artists compete {r:g}": r for r in ARTIST_RIDGE}}


def families(**grids):
    """family -> the names of the settings to choose from: all but the average also with the genre's average taken off."""
    return {k: [*v] if k == "average" else [*v, *(o + REMOVED for o in v)] for k, v in settings_of(**grids).items()}


def ends_of(options):
    """The first and the last of every range among the names of settings. To take all known songs ends the range by itself."""
    ranges = {}
    for o in options:
        ranges.setdefault(re.sub(r" (\d\S*?|all)(?=,|$)", " #", o, count=1), []).append(o)      # the same but for the number
    return {x for r in ranges.values() if len(r) > 1 for x in (r[0], r[-1])} - {"nearest all", "nearest all" + REMOVED}


def pictures(near, among, labels, weights, label_count, seed=SEED, only=None, plain=None, **grids):
    """The same from two blocks: near, the similarities of the songs in question to the known songs; among, those between the known songs.
    only: the names of the settings to calculate, if not all. plain: the cosines between the known songs, if `among` are others."""
    wanted = {family: {name: x for name, x in of.items() if only is None or name in only} for family, of in settings_of(**grids).items()}
    out = {name: np.full((len(near), label_count), -np.inf) for of in wanted.values() for name in of}
    average, scale = np.full((len(near), label_count), -np.inf), float(near.std())
    for l in range(label_count):
        m = np.flatnonzero(labels == l)
        if not len(m):
            continue
        sims, inner = near[:, m], among[np.ix_(m, m)]
        a = weights[m] / weights[m].sum()
        num, den2, k = sims @ a, float(a @ inner @ a), 1.0 / float(a @ a)
        average[:, l] = num / np.sqrt(den2)
        closest_first = wanted["nearest song"] | wanted["nearest k songs"]
        ordered = -np.sort(-sims, axis=1) if closest_first else None
        for name, j in closest_first.items():
            out[name][:, l] = ordered[:, :j].mean(1)
        for name, b in wanted["weighted songs"].items():
            e = b * sims / scale + np.log(a)[None, :]
            e = np.exp(e - e.max(1, keepdims=True))
            e /= e.sum(1, keepdims=True)
            out[name][:, l] = (e * sims).sum(1) / np.sqrt(np.maximum(((e @ inner) * e).sum(1), 1e-12))
        closest = {}                                                      # (number of centres, way) -> the closest of them
        for name, (c, p, itself) in wanted["several centres"].items():
            here = min(c, max(1, int(round(weights[m].sum())) // p))
            if here > 1 and (here, itself) not in closest:
                A = np.asarray((among if plain is None else plain)[np.ix_(m, m)], np.float32)
                part = split_into_centres(A, weights[m].astype(np.float32), here, np.random.default_rng([seed, l, here]), itself)
                H = np.zeros((len(m), here))
                H[np.arange(len(m)), part] = weights[m]
                H = H[:, H.sum(0) > 0]
                closest[here, itself] = (sims @ H / np.sqrt(np.maximum(((inner @ H) * H).sum(0), 1e-12))).max(1)
            out[name][:, l] = closest[here, itself] if here > 1 else average[:, l]      # one centre is the average
        for name, rho in wanted["hierarchy"].items():
            c = k * rho / (1 - rho + k * rho)
            v = (1 - rho) * (1 + rho / (1 - rho + k * rho))
            out[name][:, l] = -np.log(v) + (v - 1 + 2 * c * num - c * c * den2) / v      # the log-likelihood, plus one for every artist
    if wanted["average"]:
        out["average"] = average
    if not wanted["artists compete"]:
        return out
    known = np.unique(labels)                                             # the artists' averages rebuild each other
    A = np.zeros((len(labels), len(known)))
    A[np.arange(len(labels)), np.searchsorted(known, labels)] = weights
    C = unit_diagonal(A.T @ among @ A)
    for name, ridge in wanted["artists compete"].items():
        M = np.linalg.inv(C + ridge * np.eye(len(known)))
        out[name][:, known] = average[:, known] @ M / np.sqrt(np.maximum(1.0 - ridge * np.diag(M), 1e-12))
    return out


def without_the_genre(near, among):
    """The two blocks after the average known song has been subtracted from every song, songs of length one before and after."""
    new, known = near.mean(1), among.mean(1)
    genre = known.mean()
    long_new, long_known = (np.sqrt(np.maximum(1.0 - 2.0 * x + genre, 1e-12)) for x in (new, known))
    return ((near - new[:, None] - known[None, :] + genre) / long_new[:, None] / long_known[None, :],
            (among - known[:, None] - known[None, :] + genre) / long_known[:, None] / long_known[None, :])


def every_rule(near, among, labels, weights, label_count, only=None, plain=None, **grids):
    """All settings of families(), or only those named: as they are and with the genre's average removed."""
    only = {o for options in families(**grids).values() for o in options} if only is None else set(only)
    off = {o.removesuffix(REMOVED) for o in only if o.endswith(REMOVED)}
    out = pictures(near, among, labels, weights, label_count, only={o for o in only if not o.endswith(REMOVED)}, plain=plain, **grids)
    if off:
        if plain is not None:
            plain = without_the_genre(plain[:1], plain)[1].astype(np.float32) if any(o.startswith("centres") for o in off) else None
        out |= {name + REMOVED: x for name, x in pictures(*without_the_genre(near, among), labels, weights, label_count, only=off, plain=plain, **grids).items()}
    return out


FAMILIES = families()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--private-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    started = time.time()
    d, K, _ = load_spaces(args.private_root.resolve())
    li, gi, w, L, fold = d["labels"], d["groups"], d["weights"], d["label_count"], d["fold"]
    n = len(li)
    confirm, develop = fold != DEVELOPMENT_FOLD, fold == DEVELOPMENT_FOLD
    small = np.bincount(li, minlength=L)[li] < 20
    by_fold = [(np.flatnonzero(fold == k), np.flatnonzero(fold != k)) for k in range(FOLDS)]
    models, joined, every, verdict = {}, {}, {}, {"A1_better_than_the_average": {}, "A1_as_good_as_the_average": {}}

    def block(rr):
        rows = compare(rr, [(f, "average/" + f.split("/")[1]) for f in rr if not f.startswith("average")], gi, confirm, li, L)
        return {"systems": {k: summary(x[confirm], li[confirm], L, w[confirm], small[confirm]) for k, x in rr.items()},
                "richer_picture_minus_average": rows}

    def read(space):
        rows = models[space]["richer_picture_minus_average"]
        verdict["A1_better_than_the_average"][space] = [r["system"] for r in rows if above(r)]
        verdict["A1_as_good_as_the_average"][space] = [r["system"] for r in rows if above(r, MARGIN)]
        for k, x in models[space]["systems"].items():
            r = next((r for r in rows if r["system"] == k), None)
            print(f"   {k:32s} {x['mrr']:.4f}  artists {x['artist_mean_mrr']:.4f}  <20 {x['mrr_artists_with_fewer_than_20_songs']:.4f}"
                  + (f"   minus the average {r['mrr_difference']:+.4f} {r['ci95']}  artists {r['artist_mean_difference']:+.4f} {r['artist_mean_ci95']}" if r else ""), flush=True)

    def standing(songs, artists):
        """rule -> how it stands against the average song, over songs with the one setting and over artists with the other."""
        def one(low, high):
            return "better" if low > 0 else "worse" if high < 0 else "level" if low > -MARGIN and high < MARGIN else "not separated"
        over = {r["system"]: r["ci95"] for r in songs["richer_picture_minus_average"]}
        return {r["system"]: {"songs": one(*over[r["system"]]), "artists": one(*r["artist_mean_ci95"])} for r in artists["richer_picture_minus_average"]}

    for space in SPACES:
        rr, chosen, rr_artists, for_artists = {}, {}, {}, {}
        for kind in ("cosine", "competition"):
            scores = {}
            for q, s in by_fold:
                S = K[space] if kind == "cosine" else compete_with_crowd(K[space], s)
                for name, x in every_rule(S[np.ix_(q, s)], S[np.ix_(s, s)], li[s], w[s], L, plain=None if kind == "cosine" else K[space][np.ix_(s, s)]).items():
                    scores.setdefault(name, np.full((n, L), -np.inf, np.float32))[q] = x
            tried = {name: reciprocal_ranks(x, li) for name, x in scores.items()}
            over_artists = {name: float(np.nanmean(artist_means(x[develop], li[develop], L))) for name, x in tried.items()}
            for family, options in FAMILIES.items():
                best = max(options, key=lambda o: tried[o][develop].mean())
                rr[f"{family}/{kind}"] = tried[best]
                second = for_artists[f"{family}/{kind}"] = max(options, key=over_artists.get)
                rr_artists[f"{family}/{kind}"] = tried[second]
                every.setdefault(f"{family}/{kind}", {})[space] = {o: zscore_rows(scores[o].astype(np.float64)).astype(np.float32) for o in options}
                joined.setdefault(f"{family}/{kind}", []).append(zscore_rows(scores[best].astype(np.float64)).astype(np.float32))
                if len(options) > 1:
                    chosen[f"{family}/{kind}"] = {"setting": best, "first_or_last_of_its_grid": best in ends_of(options),
                                                  "development_mrr": {o: round(float(tried[o][develop].mean()), 4) for o in options}}
            del S, scores
        models[space] = {"settings_chosen_on_fold_0": chosen, **block(rr), "a_setting_for_either_mean": {"artists": {"settings": for_artists, **block(rr_artists)}}}
        print(f"{space} at {time.time() - started:.0f}s; chosen {json.dumps({k: x['setting'] for k, x in chosen.items()})}", flush=True)
        read(space)
    models["joined"] = block({k: reciprocal_ranks(sum(x.astype(np.float64) for x in parts), li) for k, parts in joined.items()})
    print("joined", flush=True)
    read("joined")
    together = {aim: {"settings": {}, "combinations_tried": {}} for aim in AIMS}
    sums = {aim: {} for aim in AIMS}
    for rule, parts in every.items():
        best, count = chosen_together({s: {o: x[develop] for o, x in parts[s].items()} for s in SPACES}, li[develop], L)
        for aim in AIMS:
            some = together[aim]["settings"][rule] = best[aim][0]
            together[aim]["combinations_tried"][rule] = count
            sums[aim][rule] = reciprocal_ranks(sum(parts[s][some[s]].astype(np.float64) for s in SPACES), li)
    models["joined"]["a_setting_for_either_mean"] = {aim: together[aim] | block(sums[aim]) for aim in AIMS}
    verdict["against_the_average_with_a_setting_for_either_mean"] = {
        s: standing(x["a_setting_for_either_mean"].get("songs", x), x["a_setting_for_either_mean"]["artists"]) for s, x in models.items()}
    print(json.dumps(verdict["against_the_average_with_a_setting_for_either_mean"]), f"at {time.time() - started:.0f}s", flush=True)
    first = json.loads(args.out.read_text(encoding="utf-8")) if args.out.is_file() else {}
    first_run = first.get("first_run") or {
        "what_was_different": "the songs of the fifth fold, which speak for nobody, competed as well",
        "mrr": {s: {k: x["mrr"] for k, x in b["systems"].items() if k.endswith("/competition")} for s, b in first.get("pictures_of_an_artist", {}).items()}}
    payload = {"arm": "competing exemplars: pictures of an artist", "corpus": {"content_sha256": V3_CONTENT_SHA256, "songs": n, "artists": L},
               "queries": int(confirm.sum()), "artists_described_by": "the songs of the other four folds; only they compete", "pictures_of_an_artist": models,
               "margin": MARGIN, "verdict": verdict, "first_run": first_run,
               "privacy": "Aggregate scores only: no text, song identifier, per-artist value, vector or similarity.",
               "minutes": round((time.time() - started) / 60, 2)}
    args.out.write_bytes((json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    print(json.dumps(verdict, indent=1))
    print(f"wrote {args.out.name} in {payload['minutes']} min")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
