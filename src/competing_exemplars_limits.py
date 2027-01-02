#!/usr/bin/env python3
"""Why the median? Other ways to keep prolific authors from making up the crowd.

THIS IS NO TEST. It was written after the first run on the public collections had been read and after the even crowd had been
fixed and published (src/competing_exemplars.py; rules F1 to F5 in src/competing_exemplars_fresh.py). Nothing in the other
programs is changed by what it shows. It answers three questions that a reader may ask about the limit:

  Why the median?              the limit at the first quartile, the mean and the third quartile of the numbers of known texts
  Why a limit on one side?     every author the same: a text by an author with m texts counts median / m, also where that is more than 1
  Why weights at all?          an author's texts beyond the median number are drawn at random and left out of the crowd (they speak);
                               or the texts of the author in question stand aside altogether while the query is rebuilt from the others
  Why not a weight from the account?   added on 31 December 2026. The m texts of an author repeat each other and are worth
                               m / (1 + (m - 1) r) independent ones, r = a / (a + e) with the numbers a and e of the first fold
                               (members: of the known posts). If a text counts 1 / (1 + (m - 1) r) in the crowd, then, in the simple
                               picture of the account, the scores of wrong authors scatter equally whatever the number of their
                               texts, and the score of the right author rises with every text. Tried before on the first fold of ci
                               and on the development songs, where it moved the results less than the limit at the median.

What had been tried before the limit was fixed (added on 1 January 2027, since the sentences above do not say it): on 30 December
2026, on the first fold of ci and on the development songs, limits of 5 and of 20 texts, then the median and the mean beside them, and
crowds with at most 5, 10 or 20 texts of every author. So the median was not the only limit that had been looked at when its rule
was published, though nothing outside those development texts had been. The block "tried_before_the_limit_was_fixed" calculates the
limits of that trial again on the first fold of ci, which has no part in any result.

Collections: poems, ci and songshi with the catalogues as they are, four folds known and the fifth attributed, results from
folds 1 to 4, as in the comparison with trained classifiers in part 1 of src/competing_exemplars_public.py; and the members with
5 to 160 known posts of part 2 of src/competing_exemplars_fresh.py. "no limit" and "median" must give the numbers of those
programs again; the block "same_as_elsewhere" says by how much they differ.

    python src/competing_exemplars_limits.py --root <root>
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

from competing_exemplars import (  # noqa: E402
    author_scores, compete_with_crowd, crowd_inverse, reciprocal_ranks, scores_of_the_known, shortened, zscore_rows)
from competing_exemplars_fresh import SIZES, one_vote, places  # noqa: E402
from competing_exemplars_public import BANDS, SPACES, describe, figures  # noqa: E402
from competing_exemplars_size_v3 import three_numbers  # noqa: E402
from competing_exemplars_v3 import compare, cosines  # noqa: E402
from public_corpora import SEED, collection  # noqa: E402

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

OUT = ROOT / "results" / "retrieval-v3" / "competing_exemplars_limits.json"
LIMITS = {"no limit": lambda m: np.inf, "first quartile": lambda m: np.percentile(m, 25), "median": np.median, "mean": np.mean,
          "third quartile": lambda m: np.percentile(m, 75)}
SAME, CUT, ASIDE, WORTH = "every author the same", "cut to the median at random", "own texts stand aside", "what the texts are worth"
RULES = (*LIMITS, SAME, CUT, ASIDE, WORTH)
FOLDS = (1, 2, 3, 4)
TRIED = {"no limit": LIMITS["no limit"], "5 texts": lambda m: 5.0, "20 texts": lambda m: 20.0, "median": np.median, "mean": np.mean}


def alike(K, labels, groups, texts):
    """r: how much two texts by one author agree beyond what all texts share, as a part of what a text has beyond that. Should they agree less
    than texts by two authors, they are taken as independent (r = 0: no limit); a small first fold can show this by chance."""
    _, a, e = three_numbers(K[np.ix_(texts, texts)], labels[texts], groups[texts])
    return max(0.0, a / (a + e))


def counts(rule, labels, r=None):
    """How much every known text counts in the crowd."""
    size = np.bincount(labels)
    if rule == WORTH:
        return 1.0 / (1.0 + (size[labels] - 1.0) * r)
    level = np.median(size[size > 0]) if rule == SAME else LIMITS[rule](size[size > 0])
    ratio = level / size[labels]
    return ratio if rule == SAME else np.minimum(1.0, ratio)


def levels(size):
    """The limits in texts, given the number of known texts of every author."""
    return {r: round(float(f(size[size > 0])), 1) for r, f in LIMITS.items() if r != "no limit"}


def cut_crowd(labels, known, rng):
    """At most the median number of known texts of every author, drawn at random."""
    size = np.bincount(labels[known])
    most = int(np.median(size[size > 0]))
    return np.sort(np.concatenate([rng.permutation(known[labels[known] == l])[:most] for l in np.unique(labels[known])]))


def aside(K, known, labels, groups, weights, L, queries, lam=1.0):
    """Every author is scored with a crowd of all known texts by the others. The same values, author by author, as
    author_scores(compete_with_crowd(K, known texts by others), ...), from one inversion: with M = (K_kk + lam I)^-1 and
    B = K_qk M, the credits of the texts a for the queries are B_a M_aa^-1 and those among a are M_aa^-1 - lam I."""
    known, queries = np.asarray(known), np.asarray(queries)
    M = crowd_inverse(K[np.ix_(known, known)], lam)
    x = np.asarray(K[np.ix_(queries, known)], dtype=np.float64)
    B = x @ M
    left = np.asarray([K[i, i] for i in queries], dtype=np.float64) - np.einsum("qk,qk->q", B, x)
    out = np.full((len(queries), L), -np.inf)
    for l in np.unique(labels[known]):
        a = np.flatnonzero(labels[known] == l)
        inner = np.linalg.inv(M[np.ix_(a, a)])
        inner = (inner + inner.T) / 2.0
        credit = B[:, a] @ inner
        own = np.sqrt(np.maximum(left + np.einsum("qa,qa->q", credit, B[:, a]), 1e-12))
        S = inner - lam * np.eye(len(a))
        d = np.sqrt(np.maximum(np.diag(S), 1e-12))
        near = groups[queries][:, None] == groups[known[a]][None, :]                      # near-copies of the query do not speak
        w = np.where(near, 0.0, weights[known[a]] / d)
        silent = near.any(1)
        square = np.full(len(queries), float(weights[known[a]] / d @ S @ (weights[known[a]] / d)))
        square[silent] = np.einsum("qa,ab,qb->q", w[silent], S, w[silent])
        with np.errstate(invalid="ignore", divide="ignore"):
            got = (credit * w).sum(1) / np.sqrt(np.maximum(square, 1e-12)) / own
        out[:, l] = np.where((w > 0).any(1), got, -np.inf)
    return out


def scored(rule, K, known, labels, groups, weights, L, queries, rng, r=None):
    if rule == ASIDE:
        return aside(K, known, labels, groups, weights, L, queries)
    if rule == CUT:
        both = np.concatenate([queries, known])
        at = np.full(len(labels), -1)
        at[both] = np.arange(len(both))
        support = np.arange(len(both)) >= len(queries)
        S = compete_with_crowd(K[np.ix_(both, both)], at[cut_crowd(labels, known, rng)])
        return author_scores(S, labels[both], groups[both], weights[both], L, np.arange(len(queries)), support)
    count = np.ones(len(labels))
    count[known] = counts(rule, labels[known], r)
    return scores_of_the_known(K if (count == 1).all() else shortened(K, count), known, labels, groups, weights, L, queries)


def with_catalogues_as_they_are(root, name, clock):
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
    truth, everything = labels[test], np.ones(int(test.sum()), bool)
    rr = {f"{s}/{r}": reciprocal_ranks(x, truth) for (s, r), x in scores.items()}
    pairs = [(f"{s}/median", f"{s}/{r}") for s in (*SPACES, "joined") for r in RULES if r != "median"]
    return {"attributed": int(test.sum()), "authors": L,
            "limits_when_fold_1_is_attributed": levels(np.bincount(labels[fold != 1])),
            "how_alike_two_texts_by_one_author_are": {s: round(x, 5) for s, x in agree.items()},
            "systems": {k: figures(x, truth, L) for k, x in rr.items()},
            "median_minus": compare(rr, pairs, groups[test], everything, truth, L),
            "by_number_of_texts": {band: {k: round(float(x[m].mean()), 4) for k, x in rr.items()}
                                   for band, lo, hi in BANDS for m in [(sizes[truth] >= lo) & (sizes[truth] <= hi)] if m.any()}}


def tried_before(root, clock, name="ci"):
    """The limits of the trial of 30 December 2026: the first fold attributed, the other four known."""
    c = collection(root, name)
    X = describe(root, name, c["texts"])
    labels, groups, weights, L = c["labels"], c["groups"], c["weights"], c["label_count"]
    at, known = np.flatnonzero(c["fold"] == 0), np.flatnonzero(c["fold"] != 0)
    size, scores = np.bincount(labels[known], minlength=L), {}
    limits = {t: float(f(size[size > 0])) for t, f in TRIED.items()}
    for s in SPACES:
        K = cosines(X[s]).astype(np.float32)
        for t, limit in limits.items():
            count = np.ones(len(labels))
            count[known] = np.minimum(1.0, limit / size[labels[known]])
            scores[s, t] = scores_of_the_known(K if (count == 1).all() else shortened(K, count), known, labels, groups, weights, L, at)
            clock(f"{name}, first fold, {s}: {t}")
        del K
    for t in limits:
        scores["joined", t] = sum(zscore_rows(scores[s, t].astype(np.float64)) for s in SPACES)
    return {"collection": name, "attributed": len(at), "limits": {t: round(x, 1) for t, x in limits.items() if np.isfinite(x)},
            "systems": {f"{s}/{t}": {k: v for k, v in figures(reciprocal_ranks(x, labels[at]), labels[at], L).items() if k != "recall_at_1"}
                        for (s, t), x in scores.items()}}


def with_numbers_set_by_us(root, clock):
    """Part 2 of src/competing_exemplars_fresh.py with the other limits: the same draws, the same posts."""
    c = collection(root, "members")
    X = describe(root, "members", c["texts"])
    labels, groups, L, known = c["labels"], c["groups"], c["label_count"], c["use"] == "known"
    place, asked = places(labels, c["use"]), np.flatnonzero(c["use"] == "asked")
    truth, test = labels[asked], place[asked] % 5 != 0
    start = np.random.default_rng(SEED).permutation(L)
    numbers = [np.asarray(SIZES)[(start + turn) % len(SIZES)] for turn in range(len(SIZES))]
    size, scores, agree = np.stack([n[truth] for n in numbers]), {}, {}
    for s in SPACES:
        K = cosines(X[s]).astype(np.float32)
        agree[s] = alike(K, labels, groups, np.flatnonzero(known & (place < min(SIZES[-1], 40))))
        for rule in RULES:
            rng, got = np.random.default_rng(SEED), []
            for number in numbers:
                use = np.concatenate([asked, np.flatnonzero(known & (place < number[labels]))])
                support = np.arange(len(use)) >= len(asked)
                got.append(scored(rule, K[np.ix_(use, use)], np.flatnonzero(support), labels[use], groups[use],
                                  one_vote(labels[use], groups[use], support), L, np.arange(len(asked)), rng, agree[s]))
            scores[s, rule] = got
            clock(f"members, {s}: {rule}")
        del K
    for rule in RULES:
        scores["joined", rule] = [sum(zscore_rows(scores[s, rule][turn]) for s in SPACES) for turn in range(len(SIZES))]
    rr = {f"{s}/{r}": np.stack([reciprocal_ranks(x, truth) for x in turns]) for (s, r), turns in scores.items()}
    pairs = [(f"{s}/median", f"{s}/{r}") for s in (*SPACES, "joined") for r in RULES if r != "median"]
    return {"attributed": int(test.sum()), "times": len(SIZES), "authors": L,
            "limits": levels(numbers[0]), "how_alike_two_texts_by_one_author_are": {s: round(x, 5) for s, x in agree.items()},
            "systems": {k: {"mrr": round(float(x[:, test].mean()), 4),
                            "known_posts": {str(n): round(float(x[(size == n) & test].mean()), 4) for n in SIZES}} for k, x in rr.items()},
            "median_minus": compare({k: x.mean(0) for k, x in rr.items()}, pairs, groups[asked], test, truth, L)}


def same_as_elsewhere(collections):
    """The largest difference between "no limit" and "median" here and the same rules in the other programs."""
    out, folder = {}, OUT.parent
    names = {"no limit": "competition", "median": "competition, even crowd"}
    for name, block in collections.items():
        f = folder / ("competing_exemplars_public.json" if name in ("poems", "ci") else "competing_exemplars_fresh.json")
        if not f.is_file():
            out[name] = "not compared, the other result is missing"
            continue
        d = json.loads(f.read_text(encoding="utf-8"))
        there = {"poems": lambda: d["part_1"]["poems"]["same_texts_known"], "ci": lambda: d["part_1"]["ci"]["same_texts_known"],
                 "songshi": lambda: d["part_1_song_poems"]["same_texts_known"], "members": lambda: d["part_2_members"]["systems"]}[name]()
        gaps = [abs(block["systems"][f"{s}/{r}"]["mrr"] - there[f"{s}/{k}"]["mrr"]) for s in SPACES for r, k in names.items() if f"{s}/{k}" in there]
        out[name] = round(max(gaps), 4) if gaps else "not compared"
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
    collections = {n: with_numbers_set_by_us(root, clock) if n == "members" else with_catalogues_as_they_are(root, n, clock) for n in args.only}
    payload = {"arm": "competing exemplars: other limits for the weight of prolific authors in the crowd",
               "design": {"status": "made after the even crowd had been fixed and published; an answer to questions, not a test",
                          "known": "four folds, the fifth attributed (poems, ci, songshi); 5 to 160 posts (members)",
                          "limit": "a text by an author with m known texts counts min(1, limit / m) in the crowd", SAME: "median / m, also above one",
                          CUT: "the crowd holds at most the median number of texts of every author, one draw; all known texts speak",
                          ASIDE: "every author is scored with a crowd of the known texts by all others",
                          WORTH: "1 / (1 + (m - 1) r), so that an author's texts count together for the number of independent texts they are worth"},
               "collections": collections, "same_as_elsewhere": same_as_elsewhere(collections),
               "tried_before_the_limit_was_fixed": tried_before(root, clock) if "ci" in args.only else None,
               "privacy": "Aggregate scores of public texts; no text is repeated.", "minutes": round((time.time() - started) / 60, 2)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes((json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    for name, block in collections.items():
        print(name, block.get("limits") or block["limits_when_fold_1_is_attributed"], "same as elsewhere:", payload["same_as_elsewhere"][name])
        for r in RULES:
            print(f"   {r:30s}" + "  ".join(f"{s} {block['systems'][f'{s}/{r}']['mrr']:.4f}" + (f"/{block['systems'][f'{s}/{r}']['author_mean_mrr']:.4f}" if name != "members" else "")
                                            for s in (*SPACES, "joined")))
    print(f"wrote {args.out.name} in {payload['minutes']} min")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
