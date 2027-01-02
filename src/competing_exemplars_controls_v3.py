#!/usr/bin/env python3
"""Do other rules that need no training do as well, what crowd does the competition need, and does the ridge matter?

Runs after src/competing_exemplars_v3.py and changes nothing in the method. Every setting of another rule gets its best
value on fold 0 (the development songs), the rule is then scored on folds 1-4; the method keeps ridge 1. Where the best
value is the first or the last of its grid, the JSON says so; not where the grid ends by itself (rule switched off, all patterns, all
songs), and not for the rules with several parameters (correspondence analysis, BM25).

PART 1, OTHER RULES, in words, characters and meaning. Write K = U diag(v) U' with one strength v per pattern
shared by the corpus. Most corrections of the similarity replace v by f(v) and take the cosine:
  average song subtracted
  strongest patterns dropped           f = 0 for the first k (as all-but-the-top, Mu and Viswanath 2018, without its centring)
  strongest patterns only              f = v for the first r, 0 for the rest (latent semantic analysis)
  strongest patterns only, whitened    f = 1 for the first r, 0 for the rest; the more patterns are kept, the closer
                                       this comes to Argamon's Rotated Delta, whitening without a ridge
  power                                f = v^p
  competition                          f = v / (v + 1)
  each feature on its own              not of this form: every word, run or coordinate is divided by the square root of its
                                       own strength plus 1, the correction without the patterns
  partial correlation                  -M_ij / sqrt(M_ii M_jj) with M = (K + I)^-1, the textbook scaling
Corrections of an artist's score, the first two meant for hubness, the other two for the size of a catalogue
(src/text_baselines_v3.py): CSLS, mutual proximity, Z-norm, noise-corrected average. The last two are also applied after the
competition, to see whether it leaves them anything to do.
For words, on relative frequencies or counts:
  Cosine Delta                         every word standardised, the m most frequent words (Smith and Aldridge 2011)
  Cosine Delta, then competition       the songs compete under Cosine Delta
  correspondence analysis              r strongest dimensions, exponent a (Qi et al. 2023); also followed by the competition
  JGAAP Mahalanobis                    distance to the average song under the inverse covariance of the relative
                                       frequencies of m words, 0.00001 added to the diagonal, as in the JGAAP program
  BM25, language model                 three rules of text retrieval, see src/text_baselines_v3.py
JOINED adds words, characters and meaning, all three under the same rule.

PART 2, THE CROWD. (a) How many songs does it take: random crowds of 250 to 4,000 songs, five draws each. (b) Must
the crowd contain the candidates: the artists are split in two halves, songs of one half are attributed among the
artists of that half, and the crowd is made of the other half's songs only, after removing every song whose leakage
group touches the first half; five splits.

PART 3, THE RIDGE. MRR for ridges from 0.03 to 100, as description; the ridge was fixed at 1 beforehand.

PART 4, THE SAME CONSTANT TUNED. Added on 30 December 2026, after parts 1-3 had been read. Partial correlation and the
correction of each feature on its own contain the constant of the method, and in part 1 it stays at 1 for all three. Here each
of the three gets the value of part 3 that is best for it on fold 0.

PART 5, A SETTING FOR EITHER MEAN. Added on 1 January 2027, after parts 1-4 had been read. In part 1 the setting of a rule is the one that is best
for the mean over songs, and the joined score adds three descriptions, each with the setting that is best for it alone. Here every rule
with a setting gets one for the mean over artists, too, and for the joined score the settings of the three descriptions are chosen
together, once for either mean: every combination is scored on fold 0.

PART 6, ONE SETTING FOR EVERYTHING. Added on 1 January 2027, after parts 1-5 had been read. The method has one constant, and it is the same in all
three descriptions. Here a rule gets one setting for all three, too: the one that is best for the joined score on fold 0, once for either mean.
Where a rule keeps the strongest patterns, a description with fewer patterns than the setting asks for keeps all it has (the embedding has
1,024). A language model that had read the manuscript as a referee asked for this part.

CHANGED ON 1 JANUARY 2027, after the results had been read; all parts were then calculated again.
 (a) CSLS, mutual proximity and Z-norm read a song's score next to what other songs score against the same artist. For the right artist,
     and for no other, those scores had been worked out with the song in question among the artist's songs, which told against the three
     rules; a reader of the manuscript found it. Now the song and its near-copies are left out there, too (normalised in
     src/text_baselines_v3.py). CSLS may also take 500, 1,000, 3,000 or all songs as neighbours, because 200, the last number tried
     before, had been the best one for two descriptions.
 (b) A rule may be switched off: no pattern dropped, the power 1, no noise taken off. For meaning every number of patterns dropped had been
     worse than the plain cosine, and so had taking the noise off (from the share 0.1 on, nearly all of it is gone there). A language model
     that read the programs independently found it.
 (c) In this program the noise correction may take off up to 0.95 and 0.98 of the squared length of an artist's sum, too, because after the
     competition 0.9, the largest share in src/text_baselines_v3.py, had been the best for two descriptions. A language model that read the
     programs independently found this after (a) and (b) had been calculated, so the program ran once more.
 (d) The noise correction had taken the whole private part of a song off for every leakage group, as if its songs were always copies. Of songs that
     have only a stanza in common it now takes off less (private_part in src/text_baselines_v3.py). Found in the same way, before the program ran
     once more.

READING RULES, fixed before the run.
 C1 On folds 1-4 the competition is called better than a rule only where both intervals of the difference, over songs and
    over artists, are above zero, worse where both are below zero, level where both lie within 0.01 of zero; everything else
    is called not separated.
 C2 the crowd need not contain the candidates if, averaged over the five splits, the gain with the other half's
    songs is at least half of the gain with every song.
 C3 (part 4, fixed before it was run) read as C1, the method with its tuned constant against the two rules with theirs.
 C4 (part 5, fixed before it was run) the words of C1 for one interval at a time: over songs against the rule with its settings for the
    mean over songs, over artists against the rule with its settings for the mean over artists.
 C5 (part 6, fixed before it was run) read as C4, for the joined score and the rules with one setting for everything.

    CHINESE_RAP_CORPUS=v3 python src/competing_exemplars_controls_v3.py --private-root <root>
    (--part 4 runs part 4 alone and adds it to the file of the others)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy import linalg, sparse

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from competing_exemplars import (  # noqa: E402
    author_scores, author_sums, compete, compete_with_crowd, crowd_inverse, reciprocal_ranks, unit_diagonal, zscore_rows)
from competing_exemplars_trained_together_v3 import chosen_together  # noqa: E402
from competing_exemplars_trained_v3 import AIMS, by_aim  # noqa: E402
from competing_exemplars_v3 import DEVELOPMENT_FOLD, SPACES, artist_means, compare, cosines, encoder_vectors, load_spaces, summary  # noqa: E402
from corpus_v3 import V3_CONTENT_SHA256  # noqa: E402
from identity_probe_v2 import SEED  # noqa: E402
from text_baselines_v3 import (  # noqa: E402
    TAKEN_OFF, bm25_artist, bm25_songs, language_model, noise_corrected, normalised, own_part_of_a_song, private_part, votes_of_songs)

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

OUT = ROOT / "results" / "retrieval-v3" / "competing_exemplars_controls.json"
DROP, KEEP = (0, 1, 3, 10, 30, 100, 300), (128, 256, 512, 768, 1024, 2048, 4096, 6000, None)      # None: all there are
POWER, NEIGHBOURS = (0.01, 0.03, 0.1, 0.25, 0.5, 0.75, 1.0), (3, 10, 30, 100, 200, 500, 1000, 3000, None)
OFF = {"strongest patterns dropped": 0, "power": 1.0, "noise-corrected average": 0.0, "competition, then noise-corrected average": 0.0}   # a range ends here by itself
EXPONENT, CA_KEEP = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0), (128, 512, 2048, 4096, None)
DELTA_WORDS = (100, 300, 1000, 3000, 10000, None)
JGAAP_RIDGE = 1e-5
BM25_ARTIST = [(k1, b, k3) for k1 in (1.0, 2.0, 5.0, 10.0, 20.0, 50.0) for b in (0.5, 0.75, 1.0) for k3 in (0.0, 1.0, np.inf)]
BM25_SONG = [(k1, b, k3) for k1 in (0.5, 1.2, 3.0, 10.0) for b in (0.0, 0.5, 1.0) for k3 in (0.0, 1.0, np.inf)]
MU = (10.0, 30.0, 100.0, 300.0, 1e3, 3e3, 1e4, 3e4, 1e5, 3e5, 1e6, 3e6)
MARGIN = 0.01
CROWDS, DRAWS, SPLITS = (250, 500, 1000, 2000, 4000), 5, 5
RIDGES = (0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0)


# ------------------------------------------------------------------ patterns
def patterns(K):
    """Eigen-decomposition, strongest pattern first; on the GPU when there is one."""
    try:
        import torch
        if not torch.cuda.is_available():
            raise ImportError
        v, U = torch.linalg.eigh(torch.tensor(K, device="cuda", dtype=torch.float64))
        v, U = v.cpu().numpy(), U.cpu().numpy()
        torch.cuda.empty_cache()
    except (ImportError, RuntimeError):
        v, U = linalg.eigh(K, check_finite=False)
    return np.maximum(v[::-1], 0.0), U[:, ::-1]


def rebuilt(v, U, f):
    keep = f > 0
    return unit_diagonal((U[:, keep] * f[keep]) @ U[:, keep].T)


def each_feature_on_its_own(X, lam=1.0):
    """Cosine after dividing every column by sqrt(its strength + ridge): the ridge without what columns have in common."""
    strength = np.asarray(X.multiply(X).sum(0)).ravel() if sparse.issparse(X) else (X ** 2).sum(0)
    scale = 1.0 / np.sqrt(strength + lam)
    return unit_diagonal(cosines(X @ sparse.diags(scale) if sparse.issparse(X) else X * scale))


def partial_correlation(K, lam=1.0, M=None):
    """-M_ij / sqrt(M_ii M_jj) with M = (K + ridge I)^-1, which may be given."""
    M = crowd_inverse(K, lam) if M is None else M
    d = np.sqrt(np.diag(M))
    P = -M / d[:, None] / d[None, :]
    P[np.diag_indices_from(P)] = 1.0
    return P


# ------------------------------------------------------------------ word counts
def word_counts(folder: Path):
    """Counts of every word in every song as sung, written together with the similarity matrices."""
    return sparse.load_npz(folder / "counts_words.npz").tocsr().astype(np.float64)


def shared_words(counts):
    return np.flatnonzero(np.asarray((counts > 0).sum(0)).ravel() >= 2)


def cosine_delta(counts, m):
    """Cosine similarity of word-by-word standardised relative frequencies, the m most frequent words
    (m = None: every word used in at least two songs)."""
    total = np.asarray(counts.sum(1)).ravel()
    pick = shared_words(counts) if m is None else np.argsort(-np.asarray(counts.sum(0)).ravel(), kind="stable")[:m]
    X = (sparse.diags(1.0 / total) @ counts).tocsr()[:, pick]
    mean = np.asarray(X.mean(0)).ravel()
    sd = np.sqrt(np.maximum(np.asarray(X.multiply(X).mean(0)).ravel() - mean ** 2, 1e-18))
    Z = (X @ sparse.diags(1.0 / sd)).tocsr()
    m0 = mean / sd
    side = np.asarray(Z @ m0).ravel()
    return unit_diagonal(np.asarray((Z @ Z.T).todense()) - side[:, None] - side[None, :] + float(m0 @ m0))


def correspondence(counts):
    """Row side of a correspondence analysis: D_r^-1/2 (P - r c') D_c^-1/2 times its transpose, and its patterns.
    The cosine between two songs does not depend on the row scale, so f(v) = v^a gives exponent a."""
    N = counts[:, shared_words(counts)]
    P = N / N.sum()
    r, c = np.asarray(P.sum(1)).ravel(), np.asarray(P.sum(0)).ravel()
    E = (sparse.diags(1.0 / np.sqrt(r)) @ P @ sparse.diags(1.0 / np.sqrt(c))).tocsr()
    return patterns(np.asarray((E @ E.T).todense()) - np.sqrt(r)[:, None] * np.sqrt(r)[None, :])


def jgaap_mahalanobis(counts, labels, groups, weights, label_count, m=None, queries=None):
    """Minus the squared Mahalanobis distance to an artist's average song. Covariance of the relative frequencies of the m
    most frequent words (m = None: every word used in at least two songs) over all songs divided by (words - 1), 0.00001 on
    its diagonal; computed song by song instead of word by word."""
    pick = shared_words(counts) if m is None else np.argsort(-np.asarray(counts.sum(0)).ravel(), kind="stable")[:m]
    X = (sparse.diags(1.0 / np.asarray(counts.sum(1)).ravel()) @ counts).tocsr()[:, pick]
    G = np.asarray((X @ X.T).todense())
    G = (G - G.mean(0)[None, :] - G.mean(1)[:, None] + G.mean()) / (len(pick) - 1)
    B = np.eye(len(G)) - JGAAP_RIDGE * crowd_inverse(G, JGAAP_RIDGE)
    credit, square, count = author_sums(B, labels, groups, weights, label_count, queries)
    own = np.diag(B) if queries is None else np.diag(B)[queries]
    with np.errstate(invalid="ignore", divide="ignore"):
        out = -(own[:, None] - 2.0 * credit / count + square / count ** 2)
    out[count < 1e-9] = -np.inf
    return out


def in_a_word(low, high):
    return "better" if low > 0 else "worse" if high < 0 else "level" if low > -MARGIN and high < MARGIN else "not separated"


def word(row):
    """C1 in one word."""
    return in_a_word(min(row["ci95"][0], row["artist_mean_ci95"][0]), max(row["ci95"][1], row["artist_mean_ci95"][1]))


def same_constant(d, K, folder, started):
    """Part 4: the method and the two rules that contain its constant, each with the ridge that is best for it on fold 0."""
    li, gi, w, L, fold = d["labels"], d["groups"], d["weights"], d["label_count"], d["fold"]
    confirm, develop = fold != DEVELOPMENT_FOLD, fold == DEVELOPMENT_FOLD
    small = np.bincount(li, minlength=L)[li] < 20
    out, parts = {}, {}
    for space in SPACES:
        v, U = patterns(K[space])
        X = encoder_vectors(folder) if space == "meaning" else sparse.load_npz(folder / f"X_{space}.npz").astype(np.float64)
        rules = {"competition": lambda lam: rebuilt(v, U, v / (v + lam)),
                 "partial correlation": lambda lam: partial_correlation(None, lam, (U / (v + lam)) @ U.T),
                 "each feature on its own": lambda lam: each_feature_on_its_own(X, lam)}
        rr, chosen = {}, {}
        for rule, similarities in rules.items():
            best, seen = -1.0, {}
            for lam in RIDGES:
                scores = author_scores(similarities(lam), li, gi, w, L)
                r = reciprocal_ranks(scores, li)
                seen[f"{lam:g}"] = round(float(r[develop].mean()), 4)
                if r[develop].mean() > best:
                    best, rr[rule], chosen[rule] = float(r[develop].mean()), r, {"ridge": lam}
                    parts.setdefault(rule, {})[space] = zscore_rows(scores).astype(np.float32)
            chosen[rule] |= {"development_mrr": seen, "first_or_last_of_its_grid": chosen[rule]["ridge"] in (RIDGES[0], RIDGES[-1])}
            print(f"   the same constant tuned, {space:10s} {rule:24s} ridge {chosen[rule]['ridge']:g}  MRR {rr[rule][confirm].mean():.4f}  {time.time() - started:.0f}s", flush=True)
        out[space] = {"settings_chosen_on_fold_0": chosen, "systems": {s: summary(x[confirm], li[confirm], L, w[confirm], small[confirm]) for s, x in rr.items()},
                      "competition_minus": compare(rr, [("competition", s) for s in rr if s != "competition"], gi, confirm, li, L)}
    rr = {rule: reciprocal_ranks(sum(p[s].astype(np.float64) for s in SPACES), li) for rule, p in parts.items()}
    out["joined"] = {"systems": {s: summary(x[confirm], li[confirm], L, w[confirm], small[confirm]) for s, x in rr.items()},
                     "competition_minus": compare(rr, [("competition", s) for s in rr if s != "competition"], gi, confirm, li, L)}
    return out, {s: {r["minus"]: word(r) for r in x["competition_minus"]} for s, x in out.items()}


def best_setting(options, d, off=None, open_ended=True, keep_all=True):
    """options: setting -> function giving the scores. The setting of a rule is the one that is best on fold 0 for the mean over songs; the one that is
    best for the mean over artists is kept beside it. off: the setting that switches the rule off, where its range ends by itself, as it does at
    "all". Returns {aim: scores}, what was seen, and the scores of all settings."""
    develop, truth = d["fold"] == DEVELOPMENT_FOLD, d["labels"][d["fold"] == DEVELOPMENT_FOLD]
    best, seen, kept, every = dict.fromkeys(AIMS, -1.0), {aim: {} for aim in AIMS}, {}, {}
    for setting, make in options.items():
        scores = make()
        rr = reciprocal_ranks(scores[develop], truth)
        for aim, mrr in (("songs", float(rr.mean())), ("artists", float(np.nanmean(artist_means(rr, truth, d["label_count"]))))):
            seen[aim][str(setting)] = round(mrr, 4)
            if mrr > best[aim]:
                best[aim], kept[aim] = mrr, (setting, scores)
        if keep_all:
            every[setting] = scores.astype(np.float32)
    note = {"setting": kept["songs"][0], "development_mrr": seen["songs"]}
    ends = [x for x in (list(options)[0], list(options)[-1]) if x not in (off, "all")] if open_ended else []
    if open_ended:
        note["first_or_last_of_its_grid"] = kept["songs"][0] in ends
    note["for_the_mean_over_artists"] = {"setting": kept["artists"][0], "development_mrr": seen["artists"]} | (
        {"first_or_last_of_its_grid": kept["artists"][0] in ends} if open_ended else {})
    return {aim: x for aim, (_, x) in kept.items()}, note, every


def figures_of(scores, d):
    """What the file holds for the scores of some rules: systems, and the competition minus every rule."""
    li, w, L = d["labels"], d["weights"], d["label_count"]
    confirm, small, rr = d["fold"] != DEVELOPMENT_FOLD, np.bincount(li, minlength=L)[li] < 20, {s: reciprocal_ranks(x, li) for s, x in scores.items()}
    return {"systems": {s: summary(x[confirm], li[confirm], L, w[confirm], small[confirm]) for s, x in rr.items()},
            "competition_minus": compare(rr, [("competition", s) for s in rr if s != "competition"], d["groups"], confirm, li, L)}


def words_of_c1(results):
    """C1 for every rule, in the four words of the verdict."""
    return {f"C1_{name}": {s: [r["minus"] for r in x["competition_minus"] if word(r) == which] for s, x in results.items()}
            for name, which in (("competition_better_than", "better"), ("worse_than", "worse"), ("level_with", "level"), ("not_separated_from", "not separated"))}


def chosen_for_either_mean(tried, competition, d):
    """Part 5 for the joined score. tried: rule -> description -> {setting: scores}; competition: the joined scores of the method."""
    develop, truth = d["fold"] == DEVELOPMENT_FOLD, d["labels"][d["fold"] == DEVELOPMENT_FOLD]
    out, scores = {aim: {"settings": {}, "development_mrr": {}, "combinations_tried": {}} for aim in AIMS}, {aim: {"competition": competition} for aim in AIMS}
    for rule, parts in tried.items():
        best, count = chosen_together({s: {o: zscore_rows(x[develop].astype(np.float64)).astype(np.float32) for o, x in parts[s].items()} for s in SPACES}, truth, d["label_count"])
        for aim in AIMS:
            some, mrr = best[aim]
            out[aim]["settings"][rule], out[aim]["development_mrr"][rule], out[aim]["combinations_tried"][rule] = some, mrr, count
            out[aim].setdefault("first_or_last_of_its_grid", {})[rule] = [
                s for s in SPACES if some[s] in (list(parts[s])[0], list(parts[s])[-1]) and some[s] not in (OFF.get(rule), "all")]
            scores[aim][rule] = sum(zscore_rows(parts[s][some[s]].astype(np.float64)) for s in SPACES)
    return {aim: out[aim] | figures_of(scores[aim], d) for aim in AIMS}


def one_for_everything(tried, competition, d):
    """Part 6: the joined score of every rule with the same setting in all three descriptions. The arguments are those of chosen_for_either_mean.
    A setting that one description lacks is a number of patterns above its rank; this description then keeps all its patterns."""
    develop, L = d["fold"] == DEVELOPMENT_FOLD, d["label_count"]
    truth, scores = d["labels"][develop], {aim: {"competition": competition} for aim in AIMS}
    out = {aim: {"settings": {}, "development_mrr": {}, "first_or_last_of_its_grid": {}} for aim in AIMS}
    for rule, parts in tried.items():
        options = max((list(parts[s]) for s in SPACES), key=len)
        if any(set(parts[s]) - set(options) or (len(parts[s]) < len(options) and "all" not in parts[s]) for s in SPACES):
            raise SystemExit(f"{rule}: the settings of the three descriptions do not fit together")
        joined = {o: sum(zscore_rows(parts[s][o if o in parts[s] else "all"].astype(np.float64)) for s in SPACES) for o in options}
        seen, tried_settings = {o: by_aim(reciprocal_ranks(x[develop], truth), truth, L) for o, x in joined.items()}, list(joined)
        for aim in AIMS:
            best = max(joined, key=lambda o: seen[o][aim])
            out[aim]["settings"][rule], scores[aim][rule] = best, joined[best]
            out[aim]["development_mrr"][rule] = {str(o): x[aim] for o, x in seen.items()}
            out[aim]["first_or_last_of_its_grid"][rule] = best in (tried_settings[0], tried_settings[-1]) and best not in (OFF.get(rule), "all")
    return {aim: out[aim] | figures_of(scores[aim], d) for aim in AIMS}


def words_of_c4(results, either):
    """C4: description -> rule -> {aim: word}."""
    def words(songs, artists):
        over = {r["minus"]: r["ci95"] for r in songs["competition_minus"]}
        return {r["minus"]: {"songs": in_a_word(*over[r["minus"]]), "artists": in_a_word(*r["artist_mean_ci95"])} for r in artists["competition_minus"]}
    return {s: words(x["songs"] if "songs" in x else results[s], x["artists"]) for s, x in either.items()}


def show(block, chosen):
    for rule, x in block["systems"].items():
        row = next((r for r in block["competition_minus"] if r["minus"] == rule), None)
        print(f"   {rule:44s} {x['mrr']:.4f}  artists {x['artist_mean_mrr']:.4f}  <20 {x['mrr_artists_with_fewer_than_20_songs']:.4f}"
              + (f"   competition minus it {row['mrr_difference']:+.4f} {row['ci95']}  artists {row['artist_mean_difference']:+.4f} {row['artist_mean_ci95']}" if row else "")
              + (f"   {chosen[rule]['setting']}" + (" (end of the grid)" if chosen[rule].get("first_or_last_of_its_grid") else "") if rule in chosen else ""), flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--private-root", type=Path, required=True)
    parser.add_argument("--part", choices=("all", "4"), default="all")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    started = time.time()
    root = args.private_root.resolve()
    d, K, folder = load_spaces(root)
    if args.part != "all":
        payload = json.loads(args.out.read_text(encoding="utf-8"))
        if payload["corpus"] != {"content_sha256": V3_CONTENT_SHA256, "songs": len(d["labels"]), "artists": d["label_count"]}:
            raise SystemExit(f"{args.out.name} belongs to another corpus")
        payload["the_same_constant_tuned"], payload["verdict"]["C3_the_same_constant_tuned_competition_is"] = same_constant(d, K, folder, started)
        payload["minutes_part_4"] = round((time.time() - started) / 60, 2)
        args.out.write_bytes((json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
        print(json.dumps(payload["verdict"]["C3_the_same_constant_tuned_competition_is"], indent=1))
        print(f"added part 4 to {args.out.name} in {payload['minutes_part_4']} min")
        return 0
    li, gi, w, L, fold = d["labels"], d["groups"], d["weights"], d["label_count"], d["fold"]
    n = len(li)
    confirm, develop = fold != DEVELOPMENT_FOLD, fold == DEVELOPMENT_FOLD

    def scored(S):
        return author_scores(S, li, gi, w, L)

    # ---------------------------------------------------------------- part 1, and the scores that part 5 needs
    results, ridge, by_rule, tried, either = {}, {}, {}, {}, {}
    order = np.arange(n)
    for space in SPACES:
        S = compete(K[space])
        scores, chosen, for_artists = {"cosine": scored(K[space]), "competition": scored(S)}, {}, {}

        def tuned(rule, options, everywhere=True, **how):
            """everywhere: the rule is there for all three descriptions and takes part in the joined score."""
            kept, chosen[rule], every = best_setting(options, d, OFF.get(rule), keep_all=everywhere, **how)
            scores[rule], for_artists[rule] = kept["songs"], kept["artists"]
            if everywhere:
                tried.setdefault(rule, {})[space] = every
        v, U = patterns(K[space])
        rank = int((v > 1e-6 * v[0]).sum())
        scores["average song subtracted"] = scored(unit_diagonal(
            K[space] - K[space].mean(0)[None, :] - K[space].mean(1)[:, None] + K[space].mean()))
        kept = {(r or "all"): min(r or rank, rank) for r in KEEP if r is None or r < rank}
        families = {
            "strongest patterns dropped": {k: np.where(order < k, 0.0, v) for k in DROP},
            "strongest patterns only": {k: np.where(order < r, v, 0.0) for k, r in kept.items()},
            "strongest patterns only, whitened": {k: (order < r).astype(float) for k, r in kept.items()},
            "power": {p: np.where(order < rank, np.maximum(v, 1e-12) ** p, 0.0) for p in POWER}}
        for family, options in families.items():
            tuned(family, {k: (lambda f=f: scored(rebuilt(v, U, f))) for k, f in options.items()})
        scores["each feature on its own"] = scored(each_feature_on_its_own(
            encoder_vectors(folder) if space == "meaning" else sparse.load_npz(folder / f"X_{space}.npz").astype(np.float64)))
        scores["partial correlation"] = scored(partial_correlation(K[space]))
        for name, A in (("", K[space]), ("competition, then ", S)):
            made = normalised(A, scores["competition" if name else "cosine"], li, gi, w, L, fold, () if name else NEIGHBOURS)
            if not name:
                tuned("CSLS", {k or "all": (lambda k=k: made["CSLS", k]) for k in NEIGHBOURS})
                scores["mutual proximity"] = made["mutual proximity"]
            scores[name + "Z-norm"] = made["Z-norm"]
            sums, private = author_sums(A, li, gi, w, L), private_part(A, li, gi, w, L, own_part_of_a_song(A, li, gi, np.flatnonzero(develop)))
            tuned(name + "noise-corrected average", {t: (lambda t=t: noise_corrected(*sums, private, t)) for t in (*TAKEN_OFF, 0.95, 0.98)})
        ridge[space] = {}
        for lam in RIDGES:
            r = reciprocal_ranks(scored(rebuilt(v, U, v / (v + lam))), li)
            ridge[space][f"{lam:g}"] = {"development": round(float(r[develop].mean()), 4), "confirmation": round(float(r[confirm].mean()), 4)}
        strongest, above_one = [round(float(x), 1) for x in v[:5]], int((v > 1).sum())
        del U, S
        for rule, x in scores.items():
            by_rule.setdefault(rule, {})[space] = zscore_rows(x).astype(np.float32)
        if space == "words":
            counts = word_counts(folder)
            tuned("Cosine Delta", {m or "all": (lambda m=m: scored(cosine_delta(counts, m))) for m in DELTA_WORDS}, everywhere=False)
            tuned("Cosine Delta, then competition", {m or "all": (lambda m=m: scored(compete(cosine_delta(counts, m)))) for m in DELTA_WORDS}, everywhere=False)
            cv, cU = correspondence(counts)
            crank = int((cv > 1e-9 * cv[0]).sum())
            grid = {f"{r or 'all'} dimensions, exponent {a:g}": np.where(order < min(r or crank, crank), np.maximum(cv, 1e-15) ** a, 0.0)
                    for r in CA_KEEP for a in EXPONENT}
            tuned("correspondence analysis", {k: (lambda f=f: scored(rebuilt(cv, cU, f))) for k, f in grid.items()}, everywhere=False, open_ended=False)
            scores["correspondence analysis, then competition"] = scored(compete(rebuilt(cv, cU, np.where(order < crank, cv, 0.0))))
            del cU
            tuned("JGAAP Mahalanobis", {m or "all": (lambda m=m: jgaap_mahalanobis(counts, li, gi, w, L, m)) for m in DELTA_WORDS}, everywhere=False)
            print(f"   counts up to JGAAP done, {time.time() - started:.0f}s", flush=True)
            tuned("BM25, an artist as one text", {f"k1 {a:g}, b {b:g}, k3 {c:g}": (lambda a=a, b=b, c=c: bm25_artist(counts, li, gi, w, L, a, b, c))
                                                  for a, b, c in BM25_ARTIST}, everywhere=False, open_ended=False)
            grid = {}
            for a, b, c in BM25_SONG:
                B = bm25_songs(counts, a, b, c)
                grid |= {f"k1 {a:g}, b {b:g}, k3 {c:g}, {how}": votes_of_songs(B, li, gi, w, L, how) for how in ("sum", "mean", "best")}
            tuned("BM25, song by song", {k: (lambda x=x: x) for k, x in grid.items()}, everywhere=False, open_ended=False)
            del grid, B
            tuned("language model", {mu: (lambda mu=mu: language_model(counts, li, gi, w, L, mu)) for mu in MU}, everywhere=False)
        results[space] = {"settings_chosen_on_fold_0": chosen, "strongest_patterns": strongest,
                          "patterns_stronger_than_one": above_one, "rank": rank} | figures_of(scores, d)
        either[space] = {"artists": {"settings": {rule: x["for_the_mean_over_artists"]["setting"] for rule, x in chosen.items()}}
                         | figures_of({"competition": scores["competition"]} | for_artists, d)}
        print(f"\n{space}   {time.time() - started:.0f}s", flush=True)
        show(results[space], chosen)
        print("   ridge", json.dumps(ridge[space]), flush=True)
    joined = {rule: sum(parts[s].astype(np.float64) for s in SPACES) for rule, parts in by_rule.items()}
    results["joined"], either["joined"] = figures_of(joined, d), chosen_for_either_mean(tried, joined["competition"], d)
    one = one_for_everything(tried, joined["competition"], d)
    print("\njoined", flush=True)
    show(results["joined"], {})
    for aim in AIMS:
        print(f"\njoined, settings chosen together for the mean over {aim}", flush=True)
        show(either["joined"][aim], {rule: {"setting": x} for rule, x in either["joined"][aim]["settings"].items()})
        print(f"\njoined, one setting for everything, for the mean over {aim}", flush=True)
        show(one[aim], {rule: {"setting": x} for rule, x in one[aim]["settings"].items()})
    tried.clear()

    # ---------------------------------------------------------------- part 2
    rng = np.random.default_rng(SEED)
    crowd = {}
    for space in ("words", "meaning"):
        sizes = {}
        for m in [m for m in CROWDS if m < n]:
            vals = [float(reciprocal_ranks(scored(compete_with_crowd(K[space], np.sort(rng.choice(n, m, replace=False)))), li)[confirm].mean())
                    for _ in range(DRAWS)]
            sizes[str(m)] = {"mean": round(float(np.mean(vals)), 4), "lowest": round(min(vals), 4), "highest": round(max(vals), 4)}
        splits = []
        for _ in range(SPLITS):
            inside = np.zeros(L, bool)
            inside[rng.permutation(L)[:L // 2]] = True
            mine = inside[li]
            touched = np.zeros(int(gi.max()) + 1, bool)
            touched[gi[mine]] = True
            other = np.flatnonzero(~mine & ~touched[gi])
            q = np.flatnonzero(mine & confirm)

            def among(S):
                s = author_scores(S, li, gi, w, L, queries=q)
                s[:, ~inside] = -np.inf
                return float(reciprocal_ranks(s, li[q]).mean())
            splits.append({"queries": int(len(q)), "crowd_songs": int(len(other)), "cosine": among(K[space]),
                           "crowd_without_any_candidate": among(compete_with_crowd(K[space], other)),
                           "crowd_of_all_songs": among(compete(K[space]))})
        mean = {k: round(float(np.mean([s[k] for s in splits])), 4) for k in ("cosine", "crowd_without_any_candidate", "crowd_of_all_songs")}
        share = (mean["crowd_without_any_candidate"] - mean["cosine"]) / (mean["crowd_of_all_songs"] - mean["cosine"])
        crowd[space] = {"random_crowds_five_draws": sizes, "candidates_absent_five_splits": {
            "mean_mrr_among_half_of_the_artists": mean, "share_of_the_gain_kept": round(float(share), 3),
            "gain_by_split": [round(s["crowd_without_any_candidate"] - s["cosine"], 4) for s in splits],
            "crowd_songs": [s["crowd_songs"] for s in splits]}}
        print(space, json.dumps(crowd[space]), flush=True)

    tuned_block, tuned_words = same_constant(d, K, folder, started)
    payload = {"arm": "competing exemplars: other corrections, the crowd and the ridge",
               "corpus": {"content_sha256": V3_CONTENT_SHA256, "songs": n, "artists": L},
               "queries": {"development_fold_0": int(develop.sum()), "confirmation_folds_1_to_4": int(confirm.sum())},
               "other_corrections": results, "a_setting_for_either_mean": either, "one_setting_for_everything": one, "ridge_curve": ridge, "crowd": crowd,
               "the_same_constant_tuned": tuned_block,
               "margin": MARGIN,
               "verdict": words_of_c1(results) | {
                   "C2_crowd_without_candidates_keeps_half_the_gain": {
                       s: crowd[s]["candidates_absent_five_splits"]["share_of_the_gain_kept"] >= 0.5 for s in crowd},
                   "C3_the_same_constant_tuned_competition_is": tuned_words,
                   "C4_a_setting_for_either_mean_competition_is": words_of_c4(results, either),
                   "C5_one_setting_for_everything_competition_is": words_of_c4({}, {"joined": one})["joined"]},
               "privacy": "Aggregate scores only: no text, song identifier, per-artist value, vector or similarity.",
               "minutes": round((time.time() - started) / 60, 2)}
    args.out.write_bytes((json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    print(json.dumps(payload["verdict"], indent=1, ensure_ascii=False))
    print(f"wrote {args.out.name} in {payload['minutes']} min")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
