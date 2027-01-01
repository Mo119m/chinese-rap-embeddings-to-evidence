#!/usr/bin/env python3
"""Why do artists with many known songs gain too? False witnesses, before and after the competition.

An artist's score is an average over the artist's songs, and an average errs less than a single judgement only as far as the
judgements err independently. Take a song and one WRONG artist. If one song of this artist is closer to it than usual, by
language, topic or manner, the artist's other songs tend to be closer too: false witnesses who agree. Four numbers say what
this costs. Every song's own mean similarity to wrong artists is taken off first, near-copies count once.

  one song tells    how far the songs of the right artist lie above the songs of wrong artists, in units of the scatter of the
                    latter (mean over artists)
  agreement r       the correlation of a song's similarities with two songs of the same wrong artist (intraclass correlation)
  k songs are worth k / (1 + (k - 1) r) independent ones
  lead              (one song tells) * sqrt(what k songs are worth): how far the right artist stands above wrong artists with
                    equally many songs, in units of the scatter of their averages

PART 1. Measured with the development songs asked and all other songs known. The lead is then observed on the songs of folds
1-4, band by band of catalogue size and only against wrong artists of the same band, so that size itself plays no part.

PART 2. The same numbers for every correction of competing_exemplars_controls_v3.py that acts on pairs of songs, with the
settings chosen there on the development songs. The lead they predict for artists with at least 20 songs is set beside the MRR
of the songs of folds 1-4 by these artists. Added after W1 and W2 had been read (W2 fails for words), as description only: the
mean and the median of the observed lead, and how far the closest wrong artist lies above the others (median over the songs). A
mean lead says little about a ranking if it comes from a few songs, or if the closest strangers stick out.

READING RULES, written on 30 December 2026 after a look at the development songs and before the numbers below were computed for
folds 1-4 (the MRR of the corrections over all songs of folds 1-4 had been read before, in the arm on corrections).
 W1 the account explains why artists with many songs gain if, in words, characters and meaning, for the songs of folds 1-4 by
    artists with at least 20 songs taken together, the predicted leads before and after the competition lie within a third of
    the observed ones, and more than half of the predicted rise (as a ratio, on a log scale) is due to the lower agreement
    and not to what a single song tells;
 W2 the four numbers tell which correction works if, in words, characters and meaning, the rank correlation between the
    predicted lead and the MRR over the corrections is at least 0.7.

CHANGED ON 1 JANUARY 2027, after the results had been read. A correction whose chosen setting switches it off is the cosine once more, and now the
cosine counts once in the rank correlation of W2. For meaning it had counted twice ("strongest patterns only" keeps all patterns there), and
W2 had failed narrowly, at 0.68. This was noticed when the programs were read again. On the newly cleaned lyrics W2 is met for meaning
either way (0.86, and 0.72 with every row counted); the JSON gives both.

    CHINESE_RAP_CORPUS=v3 python src/competing_exemplars_witnesses_v3.py --private-root <root>
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from competing_exemplars import author_sums, compete, members_of, reciprocal_ranks, unit_diagonal  # noqa: E402
from competing_exemplars_controls_v3 import (  # noqa: E402
    OUT as CONTROLS, correspondence, cosine_delta, each_feature_on_its_own, partial_correlation, patterns, rebuilt, word_counts)
from competing_exemplars_v3 import DEVELOPMENT_FOLD, SPACES, encoder_vectors, load_spaces  # noqa: E402
from corpus_v3 import V3_CONTENT_SHA256  # noqa: E402

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

OUT = ROOT / "results" / "retrieval-v3" / "competing_exemplars_witnesses.json"
BANDS = ((5, 9), (10, 19), (20, 29), (30, 39), (40, 10**9))
MANY, WORTH_OF, WITHIN, AT_LEAST = 20, (5, 10, 20, 40), 1 / 3, 0.7


class Witnesses:
    """What one song tells and how far the songs of a wrong artist agree, for a set of songs asked."""

    def __init__(self, labels, groups, label_count, asked):
        self.labels, self.asked, self.count = labels, np.asarray(asked), label_count
        once = np.zeros(len(labels), bool)
        once[np.unique(np.stack([groups, labels]), axis=1, return_index=True)[1]] = True
        self.known = np.flatnonzero(once)                                   # one of an artist's near-copies speaks
        row = {int(q): r for r, q in enumerate(self.asked.tolist())}
        self.wrong_artist = np.ones((len(self.asked), label_count), bool)   # nobody who shares a leakage group with the song
        for m in members_of(groups):
            rows = [row[int(q)] for q in m if int(q) in row]
            if rows:
                self.wrong_artist[np.ix_(rows, np.unique(labels[m]))] = False
        theirs = labels[self.known]
        self.wrong = self.wrong_artist[:, theirs]
        self.own = (labels[self.asked][:, None] == theirs[None, :]) & (groups[self.asked][:, None] != groups[self.known][None, :])
        self.member = np.zeros((len(self.known), label_count))
        self.member[np.arange(len(self.known)), theirs] = 1.0

    def numbers(self, S):
        X = np.asarray(S[np.ix_(self.asked, self.known)], np.float64)
        X -= (np.where(self.wrong, X, 0.0).sum(1) / self.wrong.sum(1))[:, None]
        some = self.own.any(1)
        lead = np.where(self.own, X, 0.0).sum(1)[some] / self.own.sum(1)[some]
        who = self.labels[self.asked][some]
        a = float(np.mean([lead[who == l].mean() for l in np.unique(who)]))
        X = np.where(self.wrong, X, 0.0)
        variance = float((X ** 2).sum() / self.wrong.sum())
        k = self.member.sum(0)
        total, square = X @ self.member, (X ** 2) @ self.member
        pairs = np.broadcast_to(k * (k - 1), total.shape)[self.wrong_artist].sum()
        return a / np.sqrt(variance), float((total ** 2 - square)[self.wrong_artist].sum() / pairs / variance)


def worth(k, agreement):
    """How many independent witnesses are worth as much as k that agree like this."""
    return k / (1.0 + (k - 1.0) * agreement)


def expected_lead(tells, agreement, one_over_k):
    """The lead over wrong artists whose numbers of known songs k have the mean reciprocal `one_over_k`."""
    return tells / np.sqrt(agreement + (1.0 - agreement) * one_over_k)


def observed_lead(credit, count, labels, asked, artists):
    """For the asked songs by these artists: own average minus the mean of the wrong artists' averages, over their scatter.

    credit, count: summed similarity and number of known songs, asked songs x artists. Returns the leads, how far the closest wrong
    artist lies above the mean of the wrong ones in the same units, and the mean reciprocal number of known songs."""
    q = np.flatnonzero(np.isin(labels[asked], artists))
    mean = credit[np.ix_(q, artists)] / np.maximum(count[np.ix_(q, artists)], 1e-9)
    at = np.searchsorted(artists, labels[asked[q]])
    own = mean[np.arange(len(q)), at].copy()
    mean[np.arange(len(q)), at] = np.nan
    middle = np.nanmean(mean, 1)
    scatter = float(np.sqrt(np.nanmean((mean - middle[:, None]) ** 2)))
    return (own - middle) / scatter, (np.nanmax(mean, 1) - middle) / scatter, float((1.0 / np.maximum(count[np.ix_(q, artists)], 1e-9)).mean())


def switched_off(chosen):
    """The corrections whose chosen setting leaves the cosine as it is."""
    return [rule for rule, off in (("strongest patterns dropped", 0), ("strongest patterns only", "all"), ("power", 1.0)) if chosen[rule]["setting"] == off]


def corrections(space, K, folder, chosen):
    """name -> similarities of all pairs of songs, for every correction that acts on pairs; settings from the arm on corrections."""
    v, U = patterns(K)
    order, rank = np.arange(len(v)), int((v > 1e-6 * v[0]).sum())
    keep = {rule: min(rank if chosen[rule]["setting"] == "all" else chosen[rule]["setting"], rank) for rule in ("strongest patterns only", "strongest patterns only, whitened")}
    X = encoder_vectors(folder) if space == "meaning" else sparse.load_npz(folder / f"X_{space}.npz").astype(np.float64)
    yield "cosine", K
    yield "average song subtracted", unit_diagonal(K - K.mean(0)[None, :] - K.mean(1)[:, None] + K.mean())
    yield "each feature on its own", each_feature_on_its_own(X)
    yield "strongest patterns dropped", rebuilt(v, U, np.where(order < chosen["strongest patterns dropped"]["setting"], 0.0, v))
    yield "strongest patterns only", rebuilt(v, U, np.where(order < keep["strongest patterns only"], v, 0.0))
    yield "strongest patterns only, whitened", rebuilt(v, U, (order < keep["strongest patterns only, whitened"]).astype(float))
    yield "power", rebuilt(v, U, np.where(order < rank, np.maximum(v, 1e-12) ** chosen["power"]["setting"], 0.0))
    yield "partial correlation", partial_correlation(K)
    yield "competition", compete(K)
    if space == "words":
        counts = word_counts(folder)
        m = chosen["Cosine Delta"]["setting"]
        D = cosine_delta(counts, None if m == "all" else m)
        yield "Cosine Delta", D
        yield "Cosine Delta, then competition", compete(D)
        cv, cU = correspondence(counts)
        crank = int((cv > 1e-9 * cv[0]).sum())
        kept, exponent = chosen["correspondence analysis"]["setting"].split(" dimensions, exponent ")
        yield "correspondence analysis", rebuilt(cv, cU, np.where(order < (crank if kept == "all" else min(int(kept), crank)), np.maximum(cv, 1e-15) ** float(exponent), 0.0))
        yield "correspondence analysis, then competition", compete(rebuilt(cv, cU, np.where(order < crank, cv, 0.0)))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--private-root", type=Path, required=True)
    parser.add_argument("--controls", type=Path, default=CONTROLS, help="the result file of the arm on corrections")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    started = time.time()
    d, K, folder = load_spaces(args.private_root.resolve())
    li, gi, w, L, fold = d["labels"], d["groups"], d["weights"], d["label_count"], d["fold"]
    develop, confirm = np.flatnonzero(fold == DEVELOPMENT_FOLD), np.flatnonzero(fold != DEVELOPMENT_FOLD)
    songs = np.bincount(li, minlength=L)
    controls = json.loads(args.controls.read_text(encoding="utf-8"))
    if controls["corpus"]["content_sha256"] != V3_CONTENT_SHA256 or controls["corpus"]["songs"] != len(li):
        raise SystemExit(f"{args.controls.name} belongs to another corpus")
    asks, by_many = Witnesses(li, gi, L, develop), songs[li[confirm]] >= MANY
    one_over_k = float((1.0 / np.bincount(li, weights=w, minlength=L)[songs >= MANY]).mean())
    account, which, w1, w2 = {}, {}, {}, {}
    for space in SPACES:
        account[space], which[space], chosen = {}, {}, controls["other_corrections"][space]["settings_chosen_on_fold_0"]
        for rule, S in corrections(space, K[space], folder, chosen):
            tells, agreement = asks.numbers(S)
            credit, square, count = author_sums(S, li, gi, w, L, queries=confirm)
            rr = reciprocal_ranks(np.where(count > 1e-9, credit / np.sqrt(np.maximum(square, 1e-12)), -np.inf), li[confirm])
            leads, closest, _ = observed_lead(credit, count, li, confirm, np.flatnonzero(songs >= MANY))
            which[space][rule] = {"one_song_tells": round(tells, 3), "agreement_of_two_songs_of_a_wrong_artist": round(agreement, 4),
                                  "lead_predicted": round(float(expected_lead(tells, agreement, one_over_k)), 3),
                                  "lead_observed_mean": round(float(leads.mean()), 3), "lead_observed_median": round(float(np.median(leads)), 3),
                                  "closest_wrong_artist_median": round(float(np.median(closest)), 3),
                                  "mrr_artists_with_at_least_20_songs": round(float(rr[by_many].mean()), 4)}
            print(f"{space:10s} {rule:42s} " + "  ".join(f"{v:.4f}" for v in which[space][rule].values()), flush=True)
            if rule not in ("cosine", "competition"):
                continue
            bands, seen, said = {}, [], []
            for lo, hi in BANDS:
                leads, _, reciprocal = observed_lead(credit, count, li, confirm, np.flatnonzero((songs >= lo) & (songs <= hi)))
                predicted = float(expected_lead(tells, agreement, reciprocal))
                bands[f"{lo} or more" if hi > 10**6 else f"{lo}-{hi}"] = {
                    "songs_asked": int(len(leads)), "known_songs": round(1.0 / reciprocal, 1), "predicted": round(predicted, 3), "observed": round(float(leads.mean()), 3)}
                if lo >= MANY:
                    seen.append(leads)
                    said.append(np.full(len(leads), predicted))
            account[space][rule] = {
                "one_song_tells": round(tells, 3), "agreement_of_two_songs_of_a_wrong_artist": round(agreement, 4),
                "independent_songs_that_are_worth_as_much_as": {str(k): round(float(worth(k, agreement)), 1) for k in WORTH_OF},
                "lead_by_the_number_of_songs_of_the_artists": bands,
                "lead_artists_with_at_least_20_songs": {"predicted": round(float(np.concatenate(said).mean()), 3), "observed": round(float(np.concatenate(seen).mean()), 3)}}
            print(f"   {json.dumps(account[space][rule])}", flush=True)
        before, after = account[space]["cosine"], account[space]["competition"]
        lead = {k: x["lead_artists_with_at_least_20_songs"] for k, x in (("before", before), ("after", after))}
        share = 1.0 - np.log(after["one_song_tells"] / before["one_song_tells"]) / np.log(lead["after"]["predicted"] / lead["before"]["predicted"])
        account[space]["share_of_the_predicted_rise_due_to_lower_agreement"] = round(float(share), 3)
        w1[space] = bool(share > 0.5 and all(abs(x["predicted"] / x["observed"] - 1) < WITHIN for x in lead.values()))
        twice = switched_off(chosen)
        rows = [x for rule, x in which[space].items() if rule not in twice]
        rank, every = (float(spearmanr([x["lead_predicted"] for x in some], [x["mrr_artists_with_at_least_20_songs"] for x in some]).statistic)
                       for some in (rows, list(which[space].values())))
        which[space] = {"rank_correlation_of_lead_and_mrr": round(rank, 3), "switched_off_by_their_setting_and_not_counted": twice,
                        "rank_correlation_with_every_correction_counted": round(every, 3), "corrections": which[space]}
        w2[space] = rank >= AT_LEAST
        print(f"{space}: share due to agreement {share:.3f}, rank correlation {rank:.3f}, {time.time() - started:.0f}s", flush=True)
    payload = {"arm": "competing exemplars: what a known song is worth, before and after the competition",
               "corpus": {"content_sha256": V3_CONTENT_SHA256, "songs": len(li), "artists": L},
               "numbers_measured_with": f"songs of fold {DEVELOPMENT_FOLD} asked, all other songs known", "leads_and_mrr_observed_on": "songs of folds 1-4",
               "changed_on_1_january_2027": "after the results had been read: a correction that its chosen setting switches off is the cosine once more and does not count in W2",
               "why_artists_with_many_songs_gain": account, "which_correction_works": which,
               "verdict": {"W1_the_account_explains_the_gain": w1, "W2_the_numbers_tell_which_correction_works": w2},
               "privacy": "Aggregates over bands of at least ten artists; no text, song identifier, per-artist value or similarity.",
               "minutes": round((time.time() - started) / 60, 2)}
    if min(int(((songs >= lo) & (songs <= hi)).sum()) for lo, hi in BANDS) < 10:
        raise SystemExit("a band holds fewer than ten artists: merge it before publishing")
    args.out.write_bytes((json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    print(json.dumps(payload["verdict"], indent=1))
    print(f"wrote {args.out.name} in {payload['minutes']} min")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
