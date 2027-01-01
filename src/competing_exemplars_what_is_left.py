#!/usr/bin/env python3
"""What is left of the average text after the competition, and whom does it help?

In the collections of poems an even crowd takes from the poets with few poems, and a part of this, a third to a half with four folds known, comes
back if the average text is subtracted before the texts compete (src/competing_exemplars_average_first.py). The account of the article offers a reason. What all texts have in common
lifts the score of a wrong author, the more so the more texts this author has. The ridge holds it down but leaves a rest, and a crowd that
weighs less leaves a larger rest. An even crowd weighs less. This program looks for the rest itself:

  the credit that a text earns, on average, for a text by somebody else, and for another one by its own author
  the scores of wrong authors, standardised over all authors of a text as for the joined score: their average and their scatter, by the
  number of texts that an author has

with the crowd as it is and with an even crowd, each with the average left to the ridge and subtracted first.

It explains, it tests no method. Written on 1 January 2027, after the average had been found to help on poems, ci and songshi. The figures
of this program had been seen for the words of one fold of the Tang poems: the average credit between poets was 0.00011 with the crowd as it
is, 0.00045 with an even one and 0.00011 again after the subtraction, and wrong poets with a hundred poems or more stood 0.16, 0.52 and 0.27
standard deviations above the average of all poets. Written down before the other descriptions and collections are looked at:

 X1 the credit between texts of different authors is larger in an even crowd than in the crowd as it is, and the subtraction lowers it
 X2 the lead of wrong authors with a hundred texts or more over those with five to nine, in their average standardised score, is larger in an
    even crowd than in the crowd as it is, and the subtraction lowers it
 X3 the account gives the size of the rest. It knows a part c shared by all texts, a part a shared by the texts of an author, and a private part
    e, measured on the cosines of the first fold. For a text by A, a known text by B then earns, before the scaling,
        1 / (1/c + H)  *  (lam + w_A e) / (lam + w_A m_A)  *  lam / (lam + w_B m_B),    m_D = k_D a + e,    H = sum over D of w_D k_D / (lam + w_D m_D)
    with k_D known texts of weight w_D each. If H is far larger than 1/c, this hardly depends on how strong the shared part was, and about
    lam / (sum of all weights) is left. True for a description if the measured average credit between texts of different authors lies between
    half and twice the expected one, in the crowd as it is and in the even one, the average left to the ridge. For the words of the one fold
    the account had given 0.00007 and 0.00039; the crowds weighed 13,183 and 3,001.
Read for poems, ci, songshi and songshi_next and for every description, X2 also for the joined score. Whatever comes out is reported.

X3 was added a few minutes after X1 and X2, and one thing in it was mended about an hour later, both before the run. The formula takes the private
parts of all texts as unrelated. Thousands of texts in a space of 1,024 columns cannot be: the others rebuild a part of what is private to a text. On
invented vectors that follow the account the measured credit was then up to ten times the expected one. In D evenly filled columns this has the
effect of a larger ridge in the place of lam (Silverstein and Bai 1995),
        x = lam + 1/D * trace of T (I + T/x)^-1,        T = what the account expects of the similarities among the known texts as the crowd sees them,
and with x the formula agrees with the invented vectors within a few per cent (larger_ridge). Every description is given its own number of
columns. Columns that are filled unevenly hold less than they could, so the measured credit should lie above the expected one rather than below.

Four folds known, the fifth attributed, results from folds 1 to 4.

    CHINESE_RAP_CORPUS=v3 python src/competing_exemplars_what_is_left.py --root <public root>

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

from competing_exemplars import crowd_inverse, reciprocal_ranks, zscore_rows  # noqa: E402
from competing_exemplars_limits import FOLDS, counts  # noqa: E402
from competing_exemplars_next_poets import CROWDS, EVEN, FIRST, PLAIN, as_the_crowd_sees_them  # noqa: E402
from competing_exemplars_public import BANDS, SPACES, describe  # noqa: E402
from competing_exemplars_size_v3 import three_numbers  # noqa: E402
from competing_exemplars_v3 import cosines_in_portions  # noqa: E402
from corpus_v3 import V3_CONTENT_SHA256  # noqa: E402
from public_corpora import collection  # noqa: E402

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

OUT = ROOT / "results" / "retrieval-v3" / "competing_exemplars_what_is_left.json"
COLLECTIONS = ("poems", "ci", "songshi", "songshi_next")
CROWDS_COMPARED = (PLAIN, EVEN)
WAYS = tuple(crowd + tail for crowd in CROWDS_COMPARED for tail in ("", FIRST))
FEW, MANY = BANDS[0][0], BANDS[-1][0]


def credits_and_scores(A, known, labels, groups, weights, L, at):
    """(scores as in competing_exemplars.scores_of_the_known with ridge one, {"between": (sum, pairs), "within": (sum, pairs)}): the credits that the
    known texts earn for the texts `at`, scaled to one for a text and itself, added up over the pairs of different authors and of one author.
    Pairs from one duplicate group are left out. A: the similarities as the crowd sees them."""
    M, x = crowd_inverse(A[np.ix_(known, known)]), np.asarray(A[np.ix_(at, known)], dtype=np.float64)
    xM = x @ M
    own = np.sqrt(np.maximum(np.asarray([A[i, i] for i in at], dtype=np.float64) - np.einsum("qi,qi->q", xM, x), 1e-12))[:, None]
    diagonal = np.sqrt(np.maximum(1.0 - np.diag(M), 1e-12))
    same, apart = labels[at][:, None] == labels[known][None, :], groups[at][:, None] != groups[known][None, :]
    credit = xM / diagonal / own
    found = {"between": (float(credit[apart & ~same].sum()), int((apart & ~same).sum())), "within": (float(credit[apart & same].sum()), int((apart & same).sum()))}
    del credit, same, apart
    W = np.zeros((len(known), L))
    W[np.arange(len(known)), labels[known]] = weights[known] / diagonal

    def scored(rows, W, MW):
        out = (xM[rows] @ W) / np.sqrt(np.maximum((W * W).sum(0) - (W * MW).sum(0), 1e-12)) / own[rows]
        out[:, ~W.any(0)] = -np.inf
        return out
    MW = M @ W
    out = scored(np.arange(len(at)), W, MW)
    for g in np.intersect1d(groups[at], groups[known]):                      # near-duplicates of a query stay in the crowd but do not speak
        rows, near = np.flatnonzero(groups[at] == g), np.flatnonzero(groups[known] == g)
        silent = W.copy()
        silent[near] = 0.0
        out[rows] = scored(rows, silent, MW - M[:, near] @ W[near])
    return out, found


def larger_ridge(a, e, known, weight, columns, lam=1.0):
    """The ridge that takes the place of lam in the account when the texts have to share `columns` columns. known: how many texts of every author are
    known; weight: how much each of them counts in the crowd. The part shared by all texts fills one direction and is left out."""
    k, w = (np.asarray(x, dtype=np.float64)[np.asarray(known) > 0] for x in (known, weight))
    m, x, before = k * a + e, lam, 0.0
    while x - before > 1e-10 * x:                                            # rises to the solution from below
        before, x = x, lam + float((w * (m / (1.0 + w * m / x) + (k - 1.0) * e / (1.0 + w * e / x))).sum()) / columns
    return x


def expected_credit(c, a, e, known, asked, weight, lam=1.0):
    """What X3 expects: the average scaled credit of a known text for a text by another author. known, asked: how many texts of every author
    are known and are attributed; weight: how much a known text of every author counts in the crowd; lam: the ridge (larger_ridge)."""
    k, n, w = (np.asarray(x, dtype=np.float64)[np.asarray(known) > 0] for x in (known, asked, weight))
    m = k * a + e
    rest, gives, takes = 1.0 / (1.0 / c + (w * k / (lam + w * m)).sum()), lam / (lam + w * m), (lam + w * e) / (lam + w * m)
    new = e + a * takes + rest * takes ** 2                                  # what is left of a new text's similarity with itself, and of a known one's
    old = lam * (m / (k * (lam + w * m)) + (1.0 - 1.0 / k) * e / (lam + w * e)) + rest * gives ** 2
    credit, pairs = rest * np.outer(takes / np.sqrt(new), gives / np.sqrt(old)), np.outer(n, k)
    np.fill_diagonal(pairs, 0.0)
    return float((credit * pairs).sum() / pairs.sum())


def wrong_authors(z, truth, sizes):
    """{band: average and standard deviation of the standardised scores of the authors who did not write the text, and their number}."""
    wrong = np.isfinite(z)
    wrong[np.arange(len(truth)), truth] = False
    out = {}
    for band, lo, hi in BANDS:
        m = (sizes >= lo) & (sizes <= hi)
        x = z[:, m][wrong[:, m]]
        if len(x):
            out[band] = {"authors": int(m.sum()), "average": round(float(x.mean()), 4), "standard_deviation": round(float(x.std()), 4)}
    return out


def study(get, d, clock, name, columns):
    """columns: how many columns every description has."""
    labels, groups, weights, L, fold = d["labels"], d["groups"], d["weights"], d["label_count"], d["fold"]
    sizes, test = np.bincount(labels, minlength=L), np.isin(fold, FOLDS)
    scores, credit, account, crowd_weight, ridge = {}, {}, {}, {}, {}
    develop = np.flatnonzero(fold == 0)
    for s in SPACES:
        K = get(s).astype(np.float32, copy=False)
        account[s] = three_numbers(K[np.ix_(develop, develop)], labels[develop], groups[develop])
        for w in WAYS:
            out, found = np.zeros((len(labels), L)), []
            for k in FOLDS:
                at, known, count = np.flatnonzero(fold == k), np.flatnonzero(fold != k), np.ones(len(labels))
                count[known] = counts(CROWDS[w.removesuffix(FIRST)], labels[known], 0.0)
                out[at], one = credits_and_scores(as_the_crowd_sees_them(K, known, count, w.endswith(FIRST)), known, labels, groups, weights, L, at)
                if not w.endswith(FIRST):
                    size = np.bincount(labels[known], minlength=L)
                    each = np.bincount(labels[known], weights=count[known], minlength=L) / np.maximum(size, 1)
                    x = larger_ridge(*account[s][1:], size, each, columns[s])
                    one |= {"expected": expected_credit(*account[s], size, np.bincount(labels[at], minlength=L), each, x), "weight": float(count[known].sum()), "ridge": x}
                found.append(one)
            scores[s, w] = out[test]
            if not w.endswith(FIRST):
                credit[s, w, "expected"] = float(np.average([one["expected"] for one in found], weights=[one["between"][1] for one in found]))
                crowd_weight[w] = round(float(np.mean([one["weight"] for one in found])), 1)
                ridge[s, w] = round(float(np.mean([one["ridge"] for one in found])), 4)
            credit[s, w] = {kind: sum(one[kind][0] for one in found) / sum(one[kind][1] for one in found) for kind in ("between", "within")}
            clock(f"{name}, {s}: {w}")
        del K
    truth, systems = labels[test], {}
    for w in WAYS:
        scores["joined", w] = sum(zscore_rows(scores[s, w]) for s in SPACES)
    for (s, w), x in scores.items():
        systems[f"{s}/{w}"] = {"mrr": round(float(reciprocal_ranks(x, truth).mean()), 4), "wrong_authors_standardised_scores": wrong_authors(zscore_rows(x), truth, sizes)} | (
            {"average_credit_between_texts_of_different_authors": round(credit[s, w]["between"], 7), "average_credit_between_texts_of_one_author": round(credit[s, w]["within"], 7)} if s in SPACES else {}) | (
            {"expected_by_the_account": round(credit[s, w, "expected"], 7)} if (s, w, "expected") in credit else {})
    return {"attributed": int(test.sum()), "authors": int(L), "weight_of_the_crowd": crowd_weight,
            "account": {s: dict(zip(("c_shared", "a_author", "e_private"), (round(x, 5) for x in v))) for s, v in account.items()},
            "ridge_of_the_account": {s: {"columns": int(columns[s])} | {w: ridge[s, w] for w in CROWDS_COMPARED} for s in SPACES}, "systems": systems}


def reading(b):
    """X1 and X3 for the three descriptions, X2 also for the joined score."""
    def rest(s, w):
        return b["systems"][f"{s}/{w}"]["average_credit_between_texts_of_different_authors"]

    def lead(s, w):
        x = b["systems"][f"{s}/{w}"]["wrong_authors_standardised_scores"]
        return x[MANY]["average"] - x[FEW]["average"]

    def as_expected(s, w):
        return 0.5 <= rest(s, w) / b["systems"][f"{s}/{w}"]["expected_by_the_account"] <= 2.0
    return {"X1_an_even_crowd_leaves_more_and_the_subtraction_less": {s: bool(rest(s, EVEN) > rest(s, PLAIN) and rest(s, EVEN) > rest(s, EVEN + FIRST)) for s in SPACES},
            "X2_so_do_the_leads_of_wrong_authors_with_many_texts": {s: bool(lead(s, EVEN) > lead(s, PLAIN) and lead(s, EVEN) > lead(s, EVEN + FIRST)) for s in (*SPACES, "joined")},
            "X3_about_as_much_as_the_account_expects": {s: bool(as_expected(s, PLAIN) and as_expected(s, EVEN)) for s in SPACES}}


def same_as_elsewhere(blocks):
    """The largest difference in MRR to src/competing_exemplars_next_poets.py."""
    there = OUT.with_name("competing_exemplars_next_poets.json")
    there = json.loads(there.read_text(encoding="utf-8"))["collections"] if there.is_file() else {}
    return {n: round(max(abs(x["mrr"] - there[n]["systems"][k]["mrr"]) for k, x in b["systems"].items()), 4) for n, b in blocks.items() if n in there}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--only", nargs="*", default=COLLECTIONS)
    args = parser.parse_args()
    before = json.loads(args.out.read_text(encoding="utf-8")) if args.out.is_file() and set(args.only) != set(COLLECTIONS) else {}
    root, started, blocks = args.root.resolve(), time.time(), before.get("collections", {})
    args.out.parent.mkdir(parents=True, exist_ok=True)

    def clock(what):
        print(f"  {time.time() - started:6.0f}s  {what}", flush=True)
    for name in args.only:
        c = collection(root, name)
        X = describe(root, name, c["texts"])
        clock(f"{name}: {c['about']['texts']:,} texts by {c['about']['authors']} authors")
        blocks[name] = study(lambda s: cosines_in_portions(X[s]), c, clock, name, {s: X[s].shape[1] for s in SPACES})
        del c, X
        payload = {"arm": "competing exemplars: what is left of the average text after the competition",
                   "status": "explains, tests no method; X1 to X3 were written down after the words of one fold of the Tang poems had been seen",
                   "design": {"known": "four folds, the fifth attributed; results from folds 1 to 4", "credit": "scaled to one for a text and itself; pairs from one duplicate group left out",
                              "standardised": "over all authors of a text, as for the joined score", "weight_of_the_crowd": "sum of the weights of the known texts, average over the folds",
                              "account": "shared, author's and private part of a similarity, measured on the cosines of the first fold"},
                   "corpus": {"content_sha256": V3_CONTENT_SHA256}, "collections": blocks, "verdict": {n: reading(b) for n, b in blocks.items()},
                   "largest_difference_to_the_program_on_the_next_poets": same_as_elsewhere(blocks),
                   "privacy": "Aggregate scores only: no text, per-author value, vector or similarity.", "minutes": round(before.get("minutes", 0.0) + (time.time() - started) / 60, 2)}
        args.out.write_bytes((json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
        for k, x in blocks[name]["systems"].items():
            z = x["wrong_authors_standardised_scores"]
            print(f"{name}, {k}: credit between {x.get('average_credit_between_texts_of_different_authors')} expected {x.get('expected_by_the_account')} within {x.get('average_credit_between_texts_of_one_author')}; "
                  + "  ".join(f"{band} {v['average']:+.3f} ({v['standard_deviation']:.2f})" for band, v in z.items()))
        print(json.dumps(payload["verdict"][name], indent=1), flush=True)
    print("largest difference to the program on the next poets:", payload["largest_difference_to_the_program_on_the_next_poets"])
    print(f"wrote {args.out.name} in {payload['minutes']} min")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
