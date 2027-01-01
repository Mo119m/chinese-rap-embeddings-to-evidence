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
keeps what the first run gave under "first_run".
  average                the weighted average song (the prototype)
  nearest song           the closest single song (one exemplar)
  nearest k songs        the mean of the k closest songs, k in 3, 5, 10, 20, 30, 50
  weighted songs         an average that leans toward the songs closest to the query (attention over exemplars):
                         weights softmax(b x similarity / its standard deviation), b from 0.02 to 4
  several centres        an artist's songs are split into 2, 3 or 4 clusters (spherical k-means, near-copies sharing one
                         weight, an artist with fewer than 5 songs per cluster gets fewer clusters); the closest centre counts
  hierarchy              genre -> artist -> song: likelihood ratio of a two-level normal model with one parameter rho, the
                         similarity of two songs by one artist; the fewer songs are known, the more an artist's average is
                         pulled toward the genre's average song (removed first) or toward zero (genre average kept)
  artists compete        the artists' average songs compete with each other as well, with a ridge of their own; after the
                         competition between songs this is a competition on two levels

READING RULE, fixed before the run.
 A1 a richer picture is better than the average only if both intervals of the difference on folds 1-4, over songs and over
    artists, are above zero, and as good only if both stay above -0.01; reported for words, characters, meaning and joined.

    CHINESE_RAP_CORPUS=v3 python src/competing_exemplars_models_v3.py --private-root <root>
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
NEAREST, LEAN = (3, 5, 10, 20, 30, 50), (0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 4.0)       # 20 to 50 since 1 January 2027: 10 had been chosen
RHO = (0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 0.5, 0.7, 0.9, 0.95, 0.98, 0.99, 0.995)      # longer since 1 January 2027: 0.0003 and 0.9 had been chosen
ARTIST_RIDGE = (0.0001, 0.001, 0.01, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0)
CENTRES, SONGS_PER_CENTRE, RESTARTS = (2, 3, 4), 5, 10
MARGIN = 0.01


def split_into_centres(A, weights, centres, rng):
    """Spherical k-means read from the cosines A between one artist's songs: a cluster number for every song."""
    best, kept = -np.inf, np.zeros(len(A), int)
    for _ in range(RESTARTS):
        seeds = [int(rng.integers(len(A)))]
        while len(seeds) < centres:                                        # k-means++: far from the seeds so far
            far = np.maximum(1.0 - A[:, seeds].max(1), 0.0) * weights
            seeds.append(int(rng.choice(len(A), p=far / far.sum())) if far.sum() > 1e-12 else int(rng.integers(len(A))))
        part = A[:, seeds].argmax(1)
        for _ in range(100):
            H = np.zeros((len(A), centres))
            H[np.arange(len(A)), part] = weights
            pull = A @ H
            length = np.sqrt(np.maximum(np.einsum("ic,ic->c", H, pull), 0.0))
            closeness = np.where(length > 0, pull / np.maximum(length, 1e-12), -np.inf)
            new = closeness.argmax(1)
            if (new == part).all():
                break
            part = new
        value = float(weights @ closeness.max(1))
        if value > best + 1e-12:
            best, kept = value, part
    return kept


def artist_scores(S, queries, support, labels, weights, label_count, seed=SEED):
    """Every rule that reads one similarity matrix, artists described by the support songs."""
    out = {name: np.full((len(queries), label_count), -np.inf) for name in
           ["average", "nearest song"] + [f"nearest {k}" for k in NEAREST] + [f"weighted {b:g}" for b in LEAN] + [f"centres {c}" for c in CENTRES]
           + [f"hierarchy {r:g}" for r in RHO] + [f"artists compete {r:g}" for r in ARTIST_RIDGE]}
    scale = float(S[np.ix_(queries, support)].std())
    rng = np.random.default_rng(seed)
    for l in range(label_count):
        m = support[labels[support] == l]
        if not len(m):
            continue
        sims, inner = S[np.ix_(queries, m)], S[np.ix_(m, m)]
        a = weights[m] / weights[m].sum()
        num, den2, k = sims @ a, float(a @ inner @ a), 1.0 / float(a @ a)
        out["average"][:, l] = num / np.sqrt(den2)
        ordered = -np.sort(-sims, axis=1)
        out["nearest song"][:, l] = ordered[:, 0]
        for j in NEAREST:
            out[f"nearest {j}"][:, l] = ordered[:, :j].mean(1)
        for b in LEAN:
            e = b * sims / scale + np.log(a)[None, :]
            e = np.exp(e - e.max(1, keepdims=True))
            e /= e.sum(1, keepdims=True)
            out[f"weighted {b:g}"][:, l] = (e * sims).sum(1) / np.sqrt(np.maximum(((e @ inner) * e).sum(1), 1e-12))
        for c in CENTRES:
            c_here = min(c, max(1, int(round(weights[m].sum())) // SONGS_PER_CENTRE))
            part = split_into_centres(unit_diagonal(inner), weights[m], c_here, rng) if c_here > 1 else np.zeros(len(m), int)
            H = np.zeros((len(m), c_here))
            H[np.arange(len(m)), part] = weights[m]
            H = H[:, H.sum(0) > 0]
            out[f"centres {c}"][:, l] = (sims @ H / np.sqrt(np.maximum(np.einsum("ic,ij,jc->c", H, inner, H), 1e-12))).max(1)
        for rho in RHO:
            c = k * rho / (1 - rho + k * rho)
            v = (1 - rho) * (1 + rho / (1 - rho + k * rho))
            out[f"hierarchy {rho:g}"][:, l] = -np.log(v) - (1 - 2 * c * num + c * c * den2) / v
    known = np.unique(labels[support])                                    # the artists' averages rebuild each other
    A = np.zeros((len(support), len(known)))
    A[np.arange(len(support)), np.searchsorted(known, labels[support])] = weights[support]
    C = unit_diagonal(A.T @ S[np.ix_(support, support)] @ A)
    for ridge in ARTIST_RIDGE:
        M = np.linalg.inv(C + ridge * np.eye(len(known)))
        out[f"artists compete {ridge:g}"][:, known] = out["average"][:, known] @ M / np.sqrt(np.maximum(1.0 - ridge * np.diag(M), 1e-12))
    return out


def without_the_genre(S, support):
    """Cosines of the songs after the average known song has been subtracted from all of them."""
    genre = S[:, support].mean(1)
    return unit_diagonal(S - genre[:, None] - genre[None, :] + genre[support].mean())


FAMILIES = {"average": ["average"], "nearest song": ["nearest song"], "nearest k songs": [f"nearest {k}" for k in NEAREST],
            "weighted songs": [f"weighted {b:g}" for b in LEAN], "several centres": [f"centres {c}" for c in CENTRES],
            "hierarchy": [f"hierarchy {r:g}{c}" for c in ("", ", genre average removed") for r in RHO],
            "artists compete": [f"artists compete {r:g}" for r in ARTIST_RIDGE]}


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
                rows = artist_scores(S, q, s, li, w, L)
                rows |= {name + ", genre average removed": x for name, x in artist_scores(without_the_genre(S, s), q, s, li, w, L).items() if name.startswith("hierarchy")}
                for name, x in rows.items():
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
                    grid = [o for o in options if o.endswith("removed") == best.endswith("removed")]
                    chosen[f"{family}/{kind}"] = {"setting": best, "first_or_last_of_its_grid": best in (grid[0], grid[-1]),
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
