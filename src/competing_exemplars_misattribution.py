#!/usr/bin/env python3
"""Who is named for texts by others? An index from the literature, on the rankings of this article.

WHY. Alipoormolabashi, Patel and Balasubramanian ("Quantifying Misattribution Unfairness in Authorship Attribution", ACL 2025, doi
10.18653/v1/2025.acl-short.80) ask whether all candidates run the same risk of being named for a text they did not write. They
count how often every author is among the first k and add up what goes beyond the count of a random order. With five encoders some
authors were named far too often, above all those near the centre of the collection. All their candidates are known from equally
many texts. Here the numbers differ, and by the account in src/competing_exemplars_size_v3.py that is a second way to the centre:
the more texts an average is made of, the less is left in it of what is private to single texts. The competition was not made for
this index. The test for favour used so far (wrong_authors_by_size in src/competing_exemplars_v3.py) looks at groups of authors
with few or many texts; the index looks at every author, whatever the reason. We came across the article on 31 December 2026,
after all other results had been read.

THE INDEX. N texts are attributed, L authors are candidates, author j wrote n_j of the N texts. The right author is taken out of
every ranking first, so that it plays no part how often a rule finds the right one (the article leaves the right author in).
Author j is then among the first k for c_j of the texts by others; a random order would give E_j = k (N - n_j) / (L - 1). The index
is the sum of max(0, c_j - E_j) over the authors, divided by k N (1 - k / (L - 1)), its value if the same k authors came first for
every text. 0 is even, 1 the worst case. Chance alone keeps a random order above 0; its expected value stands beside. k is 1 and,
as in the article, 5, 10, 15 and 20.

THE REASON. Two rank correlations over the authors of the risk c_j / E_j, k = 10: with the number of known texts, and with the
closeness to the centre, the cosine of an author's average text with the average of all authors' averages (the article's measure;
not defined for the joined score).

COLLECTIONS AND RULES are those of src/competing_exemplars_v3.py (lyrics, folds 1 to 4 attributed), part 1 of
src/competing_exemplars_public.py (poems, ci, news, forum) and src/competing_exemplars_fresh.py (songshi, members; for the members the
index is the mean over the six turns). News and forum have equally many known texts for everybody, or nearly so.

READING RULES, fixed before the run. Whatever comes out is reported.
 M1 the competition spreads the risk more evenly than the cosine where the interval of its index minus that of the cosine (k = 10,
    leakage groups drawn again) lies below zero, and less evenly where it lies above; read for words, characters, meaning and joined
    in every collection, for the plain crowd and for the even one.
 M2 the number of known texts drives the risk where the interval of its rank correlation with the risk (authors drawn again) lies
    above zero; read for the cosine and for the competition in the collections where authors have different numbers of texts.

The MRRs must be those of the other programs ("same_as_elsewhere"); for the lyrics this is checked for the cosine and for the competition
with both crowds.

The even crowd was scored again on 1 January 2027. Where all other texts of a collection are known, its limit had counted the text
in question for its author, which tells a little about the answer (rule E1 in src/competing_exemplars_strict_limit.py). Now only the
other texts are counted, and the text in question takes part with the weight one (scores_with_an_even_crowd in
src/competing_exemplars.py), and the noise correction may also take nothing off and takes less off for texts that share a leakage group
without being copies (private_part in src/text_baselines_v3.py). The rules are read as they were written.

    CHINESE_RAP_CORPUS=v3 python src/competing_exemplars_misattribution.py --private-root <root> --root <public root>
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.stats import binom, rankdata

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from competing_exemplars import reciprocal_ranks, zscore_rows  # noqa: E402
from competing_exemplars_fresh import SETS_THE_RIVALS, SIZES, one_vote, places  # noqa: E402
from competing_exemplars_public import EVEN, LIMIT, SPACES, UNTRAINED, describe, tasks_of, untrained  # noqa: E402
from competing_exemplars_v3 import cosines, load_spaces  # noqa: E402
from corpus_v3 import V3_CONTENT_SHA256  # noqa: E402
from public_corpora import SEED, collection  # noqa: E402

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

OUT = ROOT / "results" / "retrieval-v3" / "competing_exemplars_misattribution.json"
FIRST, READ, DRAWS = (1, 5, 10, 15, 20), 10, 2000
EVERYTHING, UNEVEN = (*SPACES, "joined"), ("lyrics", "poems", "ci", "songshi", "members")
PLAIN = "competition"


# ------------------------------------------------------------------ the index
def named(scores, truth, k):
    """k -> for every text (row) the authors (columns) who are among the first k once the right author has been taken out."""
    x = np.where(np.isfinite(scores), scores, -np.inf).astype(np.float64)
    rows = np.arange(len(truth))
    x[rows, truth] = -np.inf
    order = np.argsort(-x, axis=1, kind="stable")[:, :max(k)]
    out = {}
    for m in k:
        hit = np.zeros(x.shape, bool)
        hit[rows[:, None], order[:, :m]] = True
        out[m] = hit
    return out


def expected(written, texts, k):
    """How often a random order would put every author among the first k for texts by others. `written`: the texts by every author."""
    return k * (texts - written) / (written.shape[-1] - 1.0)


def index(counts, written, k):
    """The index; authors in the last dimension, so that many draws can be calculated at once."""
    texts = written.sum(-1, keepdims=True)
    beyond = np.maximum(0.0, counts - expected(written, texts, k)).sum(-1)
    return beyond / (k * texts[..., 0] * (1.0 - k / (written.shape[-1] - 1.0)))


def of_a_random_order(written, k):
    """The expected index if the wrong authors were shuffled for every text. c_j is then binomial, whatever the other authors do."""
    texts, share = int(written.sum()), k / (len(written) - 1.0)
    beyond = 0.0
    for n, how_many in zip(*np.unique(texts - written.astype(int), return_counts=True)):
        c = np.arange(n + 1)
        beyond += how_many * float((np.maximum(0.0, c - n * share) * binom.pmf(c, n, share)).sum())
    return beyond / (k * texts * (1.0 - share))


def drawn_again(groups, draws=DRAWS):
    """draws x groups: how often every leakage group is drawn; and which group every text belongs to."""
    _, which = np.unique(groups, return_inverse=True)
    rng, G = np.random.default_rng(SEED), which.max() + 1
    return np.stack([np.bincount(rng.integers(0, G, G), minlength=G) for _ in range(draws)]).astype(np.float32), which


def by_group(rows, which, G):
    return np.asarray((sparse.csr_matrix((np.ones(len(which)), (which, np.arange(len(which)))), shape=(G, len(which))) @ rows.astype(np.float64)))


def rank_correlation(x, y, draws=DRAWS):
    """x, y: turns x authors, all turns in one ranking. The interval draws the authors again, each with all of its turns."""
    x, y = np.atleast_2d(x).T, np.atleast_2d(y).T
    rng = np.random.default_rng(SEED)

    def r(i):
        a, b = (rankdata(v[i].reshape(*i.shape[:-1], -1), axis=-1) for v in (x, y))
        a, b = a - a.mean(-1, keepdims=True), b - b.mean(-1, keepdims=True)
        return (a * b).sum(-1) / np.sqrt(np.maximum((a ** 2).sum(-1) * (b ** 2).sum(-1), 1e-12))
    boot = r(rng.integers(0, len(x), (draws, len(x))))
    return {"rank_correlation": round(float(r(np.arange(len(x)))), 4), "ci95": [round(float(v), 4) for v in np.percentile(boot, [2.5, 97.5])]}


def closeness_to_the_centre(K, labels, weights, L, support):
    """The cosine of every author's average text with the average of all authors' averages, everything of length one."""
    w = np.where(support, weights, 0.0)
    P = sparse.csr_matrix((w, (np.arange(len(w)), labels)), shape=(len(w), L))
    B = np.asarray(P.T @ (P.T @ K).T)
    d = np.sqrt(np.maximum(np.diag(B), 1e-24))
    U = B / d[:, None] / d[None, :]
    return U.mean(1) / np.sqrt(U.mean())


# ------------------------------------------------------------------ one collection
def risks(turns, truth, groups, L, first=FIRST, read=READ):
    """turns: list of {"scores": {(description, rule): scores}, "known": known texts of every author, "close": {description: closeness}}."""
    written = np.eye(L)[truth]
    n, (D, which) = written.sum(0), drawn_again(groups)
    n_drawn = D @ by_group(written, which, D.shape[1])
    systems, drawn = {}, {}
    for key in turns[0]["scores"]:
        lists = [named(t["scores"][key], truth, first) for t in turns]
        counts = {k: [x[k].sum(0) for x in lists] for k in first}
        drawn[key] = np.mean([index(D @ by_group(x[read], which, D.shape[1]), n_drawn, read) for x in lists], 0)
        ratio = [c / expected(n, n.sum(), read) for c in counts[read]]
        s, rule = key
        why = {"number of known texts": rank_correlation(ratio, [t["known"].astype(float) for t in turns])} if any(
            len(set(t["known"].tolist())) > 1 for t in turns) else {}
        if s != "joined":
            why["closeness to the centre"] = rank_correlation(ratio, [t["close"][s] for t in turns])
        systems[f"{s}/{rule}"] = {"index": {str(k): round(float(np.mean([index(c, n, k) for c in counts[k]])), 4) for k in first},
                                  "highest_risk_times_expected": round(float(np.mean([r.max() for r in ratio])), 2),
                                  "authors_above_twice_the_expected_count": round(float(np.mean([(r > 2).mean() for r in ratio])), 4),
                                  "risk_goes_with": why}
    rows = []
    for s in EVERYTHING:
        for ours in (PLAIN, EVEN):
            for rival in UNTRAINED[:UNTRAINED.index(ours)]:
                d = drawn[s, ours] - drawn[s, rival]
                a, b = systems[f"{s}/{ours}"]["index"][str(read)], systems[f"{s}/{rival}"]["index"][str(read)]
                rows.append({"system": f"{s}/{ours}", "minus": f"{s}/{rival}", "index_difference": round(a - b, 4),
                             "ci95": [round(float(v), 4) for v in np.percentile(d, [2.5, 97.5])]})
    return {"texts_attributed": int(len(truth)), "authors": int(L), "random_order": {str(k): round(of_a_random_order(n, k), 4) for k in first},
            "systems": systems, "differences": rows}


def joined(scores):
    return scores | {("joined", r): sum(zscore_rows(scores[s, r].astype(np.float64)) for s in SPACES) for r in UNTRAINED}


def figures_of(turns, truth):
    return {f"{s}/{r}": round(float(np.mean([reciprocal_ranks(t["scores"][s, r], truth).mean() for t in turns])), 4) for s, r in turns[0]["scores"]}


def catalogues_as_they_are(get, d, clock, name):
    """Lyrics, poems, ci, songshi, news and the two tasks of the forum. get(description) -> cosines."""
    labels, groups, weights, L = d["labels"], d["groups"], d["weights"], d["label_count"]
    tasks, scores, close, out, mrr = tasks_of(d), {}, {}, {}, {}                            # the first fold only sets the noise correction
    for s in SPACES:
        K = get(s)
        for task, (queries, support, develop) in tasks.items():
            got, _ = untrained(K, labels, groups, weights, L, queries, support, develop)
            scores.setdefault(task, {}).update({(s, r): x.astype(np.float32) for r, x in got.items()})
            close.setdefault(task, {})[s] = closeness_to_the_centre(K, labels, weights, L, support)
            clock(f"{name}{task}, {s}")
        del K
    for task, (queries, support, develop) in tasks.items():
        test, truth = ~develop, labels[queries]
        turn = {"scores": {k: x[test] for k, x in joined(scores[task]).items()}, "known": np.bincount(labels[support], minlength=L), "close": close[task]}
        out[name + task] = risks([turn], truth[test], groups[queries][test], L)
        mrr[name + task] = figures_of([turn], truth[test])
    return out, mrr


def numbers_set_by_us(root, clock):
    """The forum members of src/competing_exemplars_fresh.py: the same draws, the same posts, six turns."""
    c = collection(root, "members")
    X = describe(root, "members", c["texts"])
    labels, groups, L, known = c["labels"], c["groups"], c["label_count"], c["use"] == "known"
    place, asked = places(labels, c["use"]), np.flatnonzero(c["use"] == "asked")
    truth, develop = labels[asked], place[asked] % SETS_THE_RIVALS == 0
    start, turns = np.random.default_rng(SEED).permutation(L), []
    for turn in range(len(SIZES)):
        turns.append({"scores": {}, "known": np.asarray(SIZES)[(start + turn) % len(SIZES)], "close": {}})
    for s in SPACES:
        K = cosines(X[s]).astype(np.float32)
        for turn in turns:
            use = np.concatenate([asked, np.flatnonzero(known & (place < turn["known"][labels]))])
            support, part = np.arange(len(use)) >= len(asked), K[np.ix_(use, use)].astype(np.float64)
            vote = one_vote(labels[use], groups[use], support)
            got, _ = untrained(part, labels[use], groups[use], vote, L, np.arange(len(asked)), support, develop)
            turn["scores"].update({(s, r): x.astype(np.float32) for r, x in got.items()})
            turn["close"][s] = closeness_to_the_centre(part, labels[use], vote, L, support)
        clock(f"members, {s}")
        del K
    test = ~develop
    turns = [t | {"scores": {k: x[test] for k, x in joined(t["scores"]).items()}} for t in turns]
    return {"members": risks(turns, truth[test], groups[asked][test], L)}, {"members": figures_of(turns, truth[test])}


def same_as_elsewhere(mrr):
    """The largest difference to the MRR of the same rules in the other programs."""
    def read(name):
        return json.loads((OUT.parent / f"competing_exemplars{name}.json").read_text(encoding="utf-8"))
    out, main, public, fresh, size = {}, read(""), read("_public"), read("_fresh"), read("_size")
    for name, here in mrr.items():
        if name == "lyrics":                                               # the main program knows two of the rules, the one on sizes the even crowd
            there = {k: main["confirmation"]["systems"][k]["mrr"] for k in here if k in main["confirmation"]["systems"]}
            there |= {f"{k.split('/')[0]}/{EVEN}": x["songs"] for k, x in size["even_crowd"]["mrr"].items() if k.endswith("/even")}
        elif name == "members":
            there = {k: fresh["part_2_members"]["systems"][k]["mrr"] for k in here}
        else:
            block = fresh["part_1_song_poems"] if name == "songshi" else public["part_1"][name]
            there = {k: block["not_trained"][k]["mrr"] for k in here}
        out[name] = {"figures_compared": len(there), "largest_difference": round(max((abs(there[k] - here[k]) for k in there), default=9.0), 4)}
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--private-root", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--only", nargs="*", default=("lyrics", "news", "forum", "members", "ci", "songshi", "poems"))
    args = parser.parse_args()
    root, started, blocks, mrr = args.root.resolve(), time.time(), {}, {}

    def clock(what):
        print(f"  {time.time() - started:6.0f}s  {what}", flush=True)
    for name in args.only:
        if name == "members":
            got, m = numbers_set_by_us(root, clock)
        elif name == "lyrics":
            d, Ks, _ = load_spaces(args.private_root.resolve())
            got, m = catalogues_as_they_are(Ks.pop, d, clock, name)
        else:
            c = collection(root, name)
            X = describe(root, name, c["texts"])
            got, m = catalogues_as_they_are(lambda s: cosines(X[s]), c, clock, name)
        blocks |= got
        mrr |= m
        for k, b in got.items():
            print(f"\n{k}: a random order {b['random_order'][str(READ)]:.3f}")
            for system, x in b["systems"].items():
                print(f"   {system:42s} index " + "  ".join(f"{i}: {v:.3f}" for i, v in x["index"].items())
                      + f"   highest {x['highest_risk_times_expected']:.1f}x   " + "  ".join(f"{w}: {v['rank_correlation']:+.2f} {v['ci95']}" for w, v in x["risk_goes_with"].items()), flush=True)

    def side(row):
        return "more evenly" if row["ci95"][1] < 0 else "less evenly" if row["ci95"][0] > 0 else "not separated"
    rows = {(n, r["system"]): r for n, b in blocks.items() for r in b["differences"] if r["minus"].endswith("/cosine")}
    verdict = {"M1_than_the_cosine": {n: {f"{s}/{x}": side(rows[n, f"{s}/{x}"]) for x in (PLAIN, EVEN) for s in EVERYTHING} for n in blocks},
               "M2_size_drives_the_risk": {n: {f"{s}/{r}": b["systems"][f"{s}/{r}"]["risk_goes_with"]["number of known texts"]["ci95"][0] > 0
                                               for r in ("cosine", PLAIN, EVEN) for s in EVERYTHING} for n, b in blocks.items() if n in UNEVEN}}
    payload = {"arm": "competing exemplars: who is named for texts by others", "limit_of_an_even_crowd": LIMIT,
               "status": "index of Alipoormolabashi et al. (2025), added on 31 December 2026 after all other results had been read; rules published before the run",
               "corpus": {"content_sha256": V3_CONTENT_SHA256}, "read_at_k": READ, "collections": blocks, "mrr": mrr, "same_as_elsewhere": same_as_elsewhere(mrr),
               "verdict": verdict, "privacy": "Aggregate figures only: no text, song identifier, per-author value, vector or similarity.",
               "minutes": round((time.time() - started) / 60, 2)}
    args.out.write_bytes((json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    print(json.dumps({k: payload[k] for k in ("same_as_elsewhere", "verdict")}, indent=1))
    print(f"wrote {args.out.name} in {payload['minutes']} min")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
