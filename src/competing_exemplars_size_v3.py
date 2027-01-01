#!/usr/bin/env python3
"""Small and large catalogues: why does the cosine fail artists with few songs, and how should credits be added?

PART 1, THREE NUMBERS. Think of a song as a part shared by the whole genre, a part shared by the artist's songs, and
a part of its own. Then two songs by different artists have similarity c, two songs by one artist c + a, and the
rest e = 1 - c - a is private to the song. The cosine between a song and the average of k songs is then close to

    own artist        (c + a) / sqrt(c + a + e/k)
    another artist     c      / sqrt(c + a + e/k)

Averaging more songs removes private noise from the average and leaves the shared part, so an unrelated artist looks
closer the more songs are known. c and a are estimated here from pairs of songs of fold 0 only, and the two curves
are then compared with the mean scores observed for the songs of folds 1-4, band by band of catalogue size, before
and after the competition. This is a description of mean scores: next to every band stand the observed and the predicted
lead of the own artist and the observed chance that the own artist beats another artist drawn at random.

PART 2, HOW TO ADD THE CREDITS. Sum, mean and fair share (sum over its length), each before and after the
competition, by catalogue size: is it the competition or the fair share that helps artists with few songs? The sum of
the credits before their scaling is the score of a one-vs-rest ridge classifier trained on all other songs, up to a factor
that depends on the song alone; checked against classifiers refitted from scratch for a sample of songs that have no
near-copy (for the others the classifier knows the near-copies and the sum does not).

PART 3, ONE SONG, ONE VOTE. If the known songs spoke independently, the best use of them would be to turn each
similarity into log-odds ("same artist or not") and add these up over an artist's songs. The log-odds curve is
fitted on pairs of songs of the four training folds (isotonic regression, names used), the votes are added up for
the songs of the fifth. Only the known songs compete: in a first run the songs of the fifth fold took part in the competition as
well, which takes credit from the known songs of their own artists (src/competing_exemplars.py, "Who competes?"); its figures
stay on record under "first run". Two descriptions of how far the votes are from independent: the correlation of the similarities
of one song with two songs of the SAME WRONG artist (after removing each song's own mean, near-copies counted once;
independent votes would give zero), and the factor by which the summed log-odds have to be shrunk to be calibrated
(independent votes would need none, 1).

PART 4, HOW MANY SONGS MUST BE KNOWN. Artists with at least 21 distinct songs, songs of folds 1-4. Only the artist of the
song in question is cut to k songs, k = 1, 2, 3, 5, 10 and 20, drawn at random anew for every song (two draws, nested over k); every
other artist keeps all songs, and the hidden songs do not take part in the competition either. The same songs are attributed at every k.
An artist cut to k songs of a career of at least 21 is not an artist who has no more than k.

PART 5, HELPED OR FAVOURED? Added on 30 December 2026, after parts 1-4 had been read. Cutting only the right artist cannot
tell a rule that sees more in few songs from a rule that likes whoever has few. So look at the wrong artists: which share of
the other wrong artists does one of them get ahead of? One half means that size brings no favour. First by the size of the
catalogues as they are, then as the mirror image of part 4: the same songs, the right artist whole, and one wrong artist,
drawn at random from the same artists with at least 21 songs and sharing no leakage group with the song, cut to k songs (one draw,
nested over k).
Being ahead of half of the others is fairness on average. The MRR, however, lives from the top of the list, and scores that
scatter more when little is known can be fair on average and still come first too often. So the second figure is the MRR that
the wrong artist gets among the wrong artists; without favour it is that of a random order, and below it such artists are held back.

PART 6, AN EVEN CROWD. Added on 30 December 2026, after everything else had been read and after the even crowd
(src/competing_exemplars.py) had been worked out on public poems and on the development songs. The main run let every song count
the same in the crowd. Does it make a difference for the lyrics if no artist counts for more than the artist with the median
number of songs? And what does the account say: from how many known songs on does a further one lower the score of its artist?

PARTS 7 AND 8, NOBODY TO FAVOUR. Added on 1 January 2027, after a run of parts 1-6 on the newly cleaned lyrics had been read. In that
run the share of the noise correction was chosen where it is used for the first time (see below), and Z3 failed in words, characters,
meaning and joined; in the run before it had held in all but meaning. The MRR of an artist known from five songs, while all others are
known from all, was 0.454 with the noise-corrected average and 0.226 with the competition in words, 0.354 and 0.182 in characters, 0.289
and 0.112 in meaning, 0.416 and 0.214 joined. But only the right artist is cut in part 4, also where the share is chosen: whatever lifts
artists with few songs pays there and never costs anything. And by Z5 the noise-corrected average did put them at the top without reason: a
wrong artist cut to five songs had an MRR among the wrong artists 2.1 to 2.6 times that of a random order; with the competition it was 0.7
to 0.9 times. (By Z4 the noise-corrected average neither favoured nor held back such artists on average; the competition held them back in
characters and joined.) The figures of that run at five songs stay on record under "run before parts 7 and 8". A language model that
independently read a first plan for a fairer comparison, before anything of it had been run on the lyrics, showed on invented songs
that part 4 cannot decide the matter. So two more parts take the favour away.
  Part 7: every artist is known from the same number of songs. Nobody can be lifted for having few.
  Part 8: the number is drawn by lot. The artists are put in random order and dealt the six numbers 1, 2, 3, 5, 10, 20 in turn; then the
  numbers are handed on, until after six rounds every artist has been known once from every number. What a rule gains by lifting artists
  with few songs while the right artist has few, it loses while a wrong one has; the two cancel over the six numbers together, not at a
  single one. This is how part 2 of src/competing_exemplars_public.py treats the journalists.
In both parts 20 songs of every artist with at least 21 distinct songs are drawn at random, no two of them from one leakage group; only
these artists (162 of the 226) and their songs exist here (the vocabulary and the weights of its words and characters still come from all
songs, without their labels). The songs that share no leakage group with any drawn song are attributed to one of the 162: those of folds 1-4
for the figures, those of fold 0 for the share of the noise correction. Who is known from k songs is known from the first k of the 20, and
only known songs compete, 162 k of them in part 7 and 1,107 in part 8. All this is done with twenty draws. The reciprocal rank of a song is
its mean over the draws in which it is attributed; over all numbers together, the mean of the six numbers. The songs of every artist are
drawn independently of those of the others, so the intervals over artists contain the luck of the draws already, and those over songs the
larger part of it, but not what a draw does to all songs of one artist at once. The file says how large this luck is as a whole in the
differences on which Z7 and Z8 rest, over songs and over artists (standard error, every draw left out once); it is not to be added to the
intervals. What single songs add to the length is taken from the known songs, anew in every round; while nobody is known from two songs, the
correction changes nothing. Its share is the best one for the songs of fold 0 over all draws and numbers, one for every part, description
and rule.
Two rules join the three of parts 4 and 5: the cosine after the average of the known songs has been subtracted from every song, and the
competition followed by the noise correction, so that the same correction can be compared on both sides. Both had been scored on the same
songs before, with all songs known (src/competing_exemplars_controls_v3.py).
What these parts cannot show. They say which rule is ahead, not why: in part 8 a rule also gains if it only makes the scores of artists with
few and with many songs comparable, and in part 7 equally many songs are not equally much text. So the file says for part 7 at five songs
how often wrong artists of whom little, more or most text is known come first among the wrong ones, as a multiple of their share (thirds of
the artists, by the number of different words, of those that occur in at least two songs, added up over the known songs); for part 8 the
same by the number of known songs. In part 8 only the mean of the six numbers is free of favour. At a single number the right artist is
known from so many songs and most wrong ones are known from more or from fewer, as in part 4; the file gives these MRRs, but nothing is read
from them. The figures of parts 4, 7 and 8 cannot be set side by side, with 226 artists to choose from in part 4 and 162 here. The crowd of
part 7 grows with the number of songs, so it does not tell how many songs are needed. And five songs drawn from a career of at least 21 are
not the five songs of an artist who has no more (by part 1 the songs of such artists are more alike in words and characters, in meaning only
after the competition); the artists with few songs as they are stand in src/competing_exemplars_v3.py and
src/competing_exemplars_controls_v3.py.

READING RULES. Z1 to Z3 were fixed before the first run; with every other rule it is said when it was added. Both intervals: over
leakage groups of songs and over artists.
 Z1 dividing by the length serves small catalogues better than the plain sum if, after the competition, fair share minus sum is
    above zero for artists with fewer than 20 songs, both intervals (songs, artists), in words, characters and meaning; the
    comparison with the mean is reported beside it;
 Z2 votes can be added up only once the songs have competed if, in each space, votes minus fair share stay above -0.01
    after the competition, both intervals, and fall below -0.01 before it, both intervals;
 Z3 the competition helps an artist known from few songs if, in part 4 at k = 5, it beats the cosine and the noise-corrected average, both
    intervals above zero, in words, characters, meaning and joined; all k at which this holds are reported, and those at which one of
    the two is ahead, both intervals below zero.
 Z4 (fixed before the cuts of part 5 were run; the catalogues as they are had been looked at for the cosine and the competition)
    a rule neither favours nor holds back an artist known from few songs if a wrong artist cut to 5 songs gets ahead of
    45% to 55% of the other wrong artists, the whole interval over artists inside; read for every rule, in words,
    characters, meaning and joined.
 Z5 (added after Z4 had been read, before the second figure was computed) a rule puts artists known from few songs at the top
    without reason if the MRR of a wrong artist cut to 5 songs is above that of a random order, the whole interval; read as Z4.
    Since 1 January 2027 the opposite is reported beside it: held back, the whole interval below that of a random order.
 Z6 (fixed before the test songs were scored with it) an even crowd costs the lyrics nothing if even crowd minus crowd as it is
    stays above -0.01, both intervals (songs, artists), in words, characters, meaning and joined.
 Z7 (Z7 and Z8 were written after Z3 had failed, before parts 7 and 8 had been run on the lyrics) where nobody can be favoured for having
    few songs, the competition is ahead of the rules that compare a song with an average if, in part 7 at k = 5, it beats the cosine, the
    cosine with the average song subtracted and the noise-corrected average, both intervals above zero.
 Z8 where the number of known songs is drawn by lot, the competition is ahead of them if, in part 8 over all numbers together, it beats
    the same three, both intervals above zero.
    Z7 and Z8 are read in words, characters, meaning and joined, each for itself. Reported beside them: whether one of the three is ahead,
    both intervals below zero; in part 7 the same two readings at all other numbers of songs; and everything once more for the competition
    followed by the noise correction against the noise-corrected average.

Part 6 was run again on 1 January 2027. In the first run the limit of the even crowd had counted the song in question for its artist,
which tells a little about the answer (rule E1 in src/competing_exemplars_strict_limit.py). Now only the other songs are counted, and
the song in question takes part with the weight one (scores_with_an_even_crowd in src/competing_exemplars.py). On the same day all
parts were run once more with the newly cleaned lyrics (src/lyrics_as_sung_v3.py).

THE NOISE CORRECTION takes what single songs add to the squared length of an artist's sum off it (private_part in src/text_baselines_v3.py;
since 1 January 2027 less than before for songs that share a leakage group without being copies), but at most a certain share of it: 0, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.98, 0.99, 0.995 or 0.998; of equally good ones the smallest is used.
Up to the run named above the largest had been 0.9. It was the best for words and characters on the songs of fold 0, so larger ones were added;
after the competition, which leaves two songs next to nothing in common, they are needed all the more. If the largest is the best one
again, the file says so. Since 1 January 2027 the share is chosen where it is used, in parts 4 and 5 on the songs of fold 0 whose artist is
known from 1, 2, 3, 5, 10 or 20 songs while all others are known from all. Until then it had been chosen with all songs known. Half of the
squared length was best there for words and characters, but of the squared length of an average of five songs more than three quarters are
noise (by part 1), so the rule had hardly corrected the artists of whom few songs are known, for whom it is made. This was noticed when
the programs were read again, after all results. One share serves the whole curve up to 20 songs. Where all songs are known, at the end
of the curve and for the catalogues as they are, the share is the one that is best with all songs known.

    CHINESE_RAP_CORPUS=v3 python src/competing_exemplars_size_v3.py --private-root <root>
    (--part 4 runs parts 4 and 5, --part 7 parts 7 and 8, --part 5 or 6 this part alone; the results are added to the file of the others)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from competing_exemplars import (  # noqa: E402
    HiddenTexts, author_scores, author_sums, compete, compete_with_crowd, crowd_inverse, even_weights, members_of, reciprocal_ranks,
    scores_with_an_even_crowd, unit_diagonal, zscore_rows)
from competing_exemplars_v3 import (  # noqa: E402
    DEVELOPMENT_FOLD, LAMBDA, SPACES, above, artist_means, compare, ends, intervals, load_spaces, wrong_authors_by_size)
from corpus_v3 import V3_CONTENT_SHA256  # noqa: E402
from identity_probe_v2 import FOLDS, SEED  # noqa: E402
from text_baselines_v3 import TAKEN_OFF, noise_corrected, own_part_of_a_song, private_part  # noqa: E402

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

OUT = ROOT / "results" / "retrieval-v3" / "competing_exemplars_size.json"
BANDS = ((5, 9), (10, 19), (20, 29), (30, 39), (40, 10**9))
CHECKED = 12
CURVE = (1, 2, 3, 4, 5, 7, 10, 15, 20, 30, 40, 60)
OTHER_PAIRS = 1_500_000
KNOWN, DRAWS, LOTS = (1, 2, 3, 5, 10, 20), 2, 20
SYSTEMS = ("cosine", "noise-corrected average", "competition")
CENTRED, AFTER = "average song subtracted", "competition, then noise-corrected average"
RULES, TOGETHER = ("cosine", CENTRED, "noise-corrected average", "competition", AFTER), "all numbers"      # parts 7 and 8
SHARES = (*TAKEN_OFF, 0.95, 0.98, 0.99, 0.995, 0.998)                      # of the squared length that may be taken off
MARGIN, NO_FAVOUR = 0.01, (0.45, 0.55)
CROWDS = ("as it is", "even")
BEFORE = "run_before_parts_7_and_8"


def group_mask(groups):
    """True where two songs share a leakage group."""
    mask = np.zeros((len(groups), len(groups)), bool)
    for m in members_of(groups):
        mask[np.ix_(m, m)] = True
    return mask


def three_numbers(S, labels, groups):
    """c, a and e from pairs of songs; every artist weighs the same in the same-artist mean."""
    c = float(S[(labels[:, None] != labels[None, :]) & ~group_mask(groups)].mean())
    e = own_part_of_a_song(S, labels, groups, np.arange(len(labels)))
    return c, 1.0 - e - c, e


def predicted(c, a, e, k):
    length = np.sqrt(c + a + e / np.asarray(k, float))
    return (c + a) / length, c / length


def move_together(S, labels, groups):
    """Intraclass correlation of the similarities of one song with the songs of a wrong artist, near-copies counted once."""
    one = np.unique(np.stack([groups, labels]), axis=1, return_index=True)[1]
    S, labels, groups = S[np.ix_(one, one)], labels[one], groups[one]
    X = S - S.mean(1, keepdims=True)
    W = np.zeros((len(labels), int(labels.max()) + 1))
    W[np.arange(len(labels)), labels] = 1.0
    k = W.sum(0)
    total, square = X @ W, (X ** 2) @ W
    wrong = np.ones((len(labels), len(k)), bool)
    wrong[np.arange(len(labels)), labels] = False
    for m in members_of(groups):                                          # and no artist who shares a leakage group
        wrong[np.ix_(m, np.unique(labels[m]))] = False
    pairs = np.broadcast_to(k * (k - 1), wrong.shape)[wrong].sum()
    count = np.broadcast_to(k, wrong.shape)[wrong].sum()
    mean = total[wrong].sum() / count
    variance = square[wrong].sum() / count - mean ** 2
    return float(((total ** 2 - square)[wrong].sum() / pairs - mean ** 2) / variance)


def log_odds_curve(S, labels, groups, train, rng):
    """log P(similarity | same artist) - log P(similarity | another artist), fitted on pairs of training songs."""
    from sklearn.isotonic import IsotonicRegression
    i, j = np.triu_indices(len(train), 1)
    i, j = train[i], train[j]
    ok = groups[i] != groups[j]
    i, j = i[ok], j[ok]
    same = labels[i] == labels[j]
    yes, no = np.flatnonzero(same), np.flatnonzero(~same)
    no = rng.choice(no, min(OTHER_PAIRS, len(no)), replace=False)
    pick = np.concatenate([yes, no])
    y = np.r_[np.ones(len(yes)), np.zeros(len(no))]
    weight = np.where(y == 1, 0.5 / len(yes), 0.5 / len(no)) * len(y)     # both kinds of pair weigh the same
    fitted = IsotonicRegression(y_min=1e-3, y_max=1 - 1e-3, out_of_bounds="clip").fit(S[i[pick], j[pick]], y, sample_weight=weight)

    def curve(x):
        p = fitted.predict(np.ravel(x)).reshape(np.shape(x))
        return np.log(p / (1 - p))
    return curve


def shrink_factor(votes, truth):
    """The b that makes softmax(b x votes) the best calibrated: 1 if the votes are independent, less if they repeat each other."""
    rows = np.arange(len(truth))
    return float(minimize_scalar(lambda b: -(b * votes[rows, truth] - logsumexp(b * votes, axis=1)).mean(), bounds=(0.0, 3.0), method="bounded").x)


# ------------------------------------------------------------------ part 6: an even crowd
def even_crowd(d, K, law):
    """Returns the block for the JSON and the verdict Z6."""
    li, gi, w, L = d["labels"], d["groups"], d["weights"], d["label_count"]
    songs, tested, count = np.bincount(li, minlength=L), d["fold"] != DEVELOPMENT_FOLD, even_weights(li)
    scores = {(s, "as it is"): author_scores(compete(k, LAMBDA), li, gi, w, L) for s, k in K.items()}
    scores |= {(s, "even"): scores_with_an_even_crowd(k, li, gi, w, L, lam=LAMBDA) for s, k in K.items()}
    scores |= {("joined", x): sum(zscore_rows(scores[s, x]) for s in K) for x in CROWDS}
    rr = {f"{s}/{x}": reciprocal_ranks(v, li) for (s, x), v in scores.items()}
    rows = compare(rr, [(f"{s}/even", f"{s}/as it is") for s in (*K, "joined")], gi, tested, li, L)
    few = tested & (songs[li] < 20)
    out = {"limit": "worked out without the song in question, which takes part with weight one; the median and the smallest weight given here are those of all songs", "artists_with_more_songs_than_the_median": int((songs > np.median(songs)).sum()), "median_songs": float(np.median(songs)),
           "smallest_weight_of_a_song": round(float(count.min()), 3),
           "a_further_song_lowers_the_score_beyond": {s: round(float(np.sqrt(x["cosine"]["e_private"] * (x["cosine"]["e_private"] + LAMBDA)) / x["cosine"]["a_artist"]), 1) for s, x in law.items()},
           "mrr": {k: {"songs": round(float(x[tested].mean()), 4), "recall_at_1": round(float((x[tested] == 1).mean()), 4),
                       "artists": round(float(np.nanmean(artist_means(x[tested], li[tested], L))), 4), "artists_with_fewer_than_20_songs": round(float(x[few].mean()), 4)} for k, x in rr.items()},
           "even_minus_as_it_is": rows}
    for r in rows:
        print(f"   even crowd, {r['system']}: {r['mrr_difference']:+.4f} {r['ci95']}  artists {r['artist_mean_difference']:+.4f} {r['artist_mean_ci95']}", flush=True)
    return out, {r["system"].split("/")[0]: above(r, MARGIN) for r in rows}


# ------------------------------------------------------------------ parts 4 and 5: one artist cut to k songs
class Cutting:
    """Scores of a song when one artist, right or wrong, is known from chosen songs only and the artist's other songs are hidden.

    few_known: the share of the noise correction is chosen where the right artist is cut; otherwise with all songs known. `whole` holds the
    scores with this share for a song whose artists are all whole, `uncut` the same with the share that is best with all songs known."""

    def __init__(self, d, K, few_known=False):
        self.li, self.gi, w, L = d["labels"], d["groups"], d["weights"], d["label_count"]
        self.K, develop = K, np.flatnonzero(d["fold"] == DEVELOPMENT_FOLD)
        self.whole, self.uncut, self.own_part, self.share, self.share_uncut, self.hiding, self.tried = {}, {}, {}, {}, {}, {}, {}
        for name in SPACES:
            sums = author_sums(K[name], self.li, self.gi, w, L)
            own = self.own_part[name] = own_part_of_a_song(K[name], self.li, self.gi, develop)
            private = private_part(K[name], self.li, self.gi, w, L, own)
            whole = {t: noise_corrected(*sums, private, t) for t in (SHARES if few_known else TAKEN_OFF)}
            uncut = {t: float(reciprocal_ranks(x[develop], self.li[develop]).mean()) for t, x in whole.items()}
            self.tried[name] = self.artist_cut(name, whole, develop) if few_known else uncut
            self.share[name], self.share_uncut[name] = (max(whole, key=x.get) for x in (self.tried[name], uncut))
            M = crowd_inverse(K[name], LAMBDA)
            cosine, competition = (author_scores(S, self.li, self.gi, w, L) for S in (K[name], compete(K[name], LAMBDA, M)))
            for store, share in ((self.whole, self.share), (self.uncut, self.share_uncut)):
                store |= {(name, "cosine"): cosine, (name, "noise-corrected average"): whole[share[name]], (name, "competition"): competition}
            self.hiding[name] = HiddenTexts(M, LAMBDA, self.li, self.gi, w, L)
            del M, whole                                                   # before the next description needs the room
        for store in (self.whole, self.uncut):
            store |= {("joined", x): sum(zscore_rows(store[s, x]) for s in SPACES) for x in SYSTEMS}

    def artist_cut(self, name, whole, develop):
        """Share of the noise correction -> MRR of the songs of fold 0 whose artist is known from k songs, for all k of part 4, and all other artists from all."""
        rng, found = np.random.default_rng(SEED), {t: [] for t in whole}
        for q in develop:
            me = self.li[[q]]
            order = one_of_every_group(np.flatnonzero((self.li == me) & (self.gi != self.gi[q])), self.gi, rng)
            if len(order) < max(KNOWN):
                continue
            for known in (order[:k] for k in KNOWN):
                credit, square = self.K[name][q, known].sum()[None], self.K[name][np.ix_(known, known)].sum()[None]
                for t, scores in whole.items():
                    row = scores[[q]].copy()
                    row[0, me] = noise_corrected(credit, square, np.asarray([float(len(known))]), self.own_part[name] * len(known), t)
                    found[t].append(reciprocal_ranks(row, me)[0])
        return {t: float(np.mean(x)) for t, x in found.items()}

    def rows(self, q, artist, known, hidden):
        """(space, rule) -> the scores of song q for all artists."""
        out, k = {}, np.asarray([float(len(known))])
        for s in SPACES:
            credit, square = self.K[s][q, known].sum()[None], self.K[s][np.ix_(known, known)].sum()[None]
            for x in SYSTEMS[:2]:
                out[s, x] = self.whole[s, x][q].copy()
            out[s, "cosine"][artist] = (credit / np.sqrt(square))[0]
            out[s, "noise-corrected average"][artist] = noise_corrected(credit, square, k, self.own_part[s] * k, self.share[s])[0]
            out[s, "competition"] = self.hiding[s].scores(q, artist, known, hidden)
        for x in SYSTEMS:
            out["joined", x] = sum(zscore_rows(out[s, x][None, :])[0] for s in SPACES)
        return out


def one_of_every_group(songs, groups, rng):
    """The songs in random order, one of every leakage group."""
    mixed = rng.permutation(songs)
    return mixed[np.sort(np.unique(groups[mixed], return_index=True)[1])]


def reading(rows, s, mine, rivals, sizes, at):
    """Does the rule `mine` beat all rivals at the size `at`, both intervals above zero? Beside it: all sizes at which it does, and the rivals that are
    ahead of it at a size, both intervals below zero."""
    row = {(r["system"], r["minus"]): r for r in rows}
    against = {k: {x: row[f"{s}/{mine}/{k}", f"{s}/{x}/{k}"] for x in rivals} for k in sizes}
    good = [k for k in sizes if all(above(r) for r in against[k].values())]
    behind = {str(k): [x for x, r in against[k].items() if max(r["ci95"][1], r["artist_mean_ci95"][1]) < 0] for k in sizes}
    return {"over_all_numbers" if at == TOGETHER else f"at_{at}_known_songs": at in good, "holds_at": good,
            "a_rival_is_ahead_at": {k: x for k, x in behind.items() if x}}


def known_from_few_songs(d, cut, started):
    """Part 4. Returns the block for the JSON and the verdict Z3."""
    li, gi, L, n, sizes = d["labels"], d["groups"], d["label_count"], len(d["labels"]), (*KNOWN, "all")
    distinct = np.asarray([len(np.unique(gi[li == l])) for l in range(L)])
    mask = (d["fold"] != DEVELOPMENT_FOLD) & (distinct[li] >= max(KNOWN) + 1)
    queries = np.flatnonzero(mask)
    got = {f"{s}/{x}/{k}": np.zeros(n) for s in (*SPACES, "joined") for x in SYSTEMS for k in KNOWN}
    got |= {f"{s}/{x}/all": reciprocal_ranks(scores, li) for (s, x), scores in cut.uncut.items()}
    rng = np.random.default_rng(SEED)
    for number, q in enumerate(queries):
        l, me = int(li[q]), li[[q]]
        same = np.flatnonzero((li == l) & (np.arange(n) != q))
        for _ in range(DRAWS):
            order = one_of_every_group(same[gi[same] != gi[q]], gi, rng)
            for k in KNOWN:
                for (s, x), row in cut.rows(q, l, order[:k], np.setdiff1d(same, order[:k])).items():
                    got[f"{s}/{x}/{k}"][q] += float(reciprocal_ranks(row[None, :], me)[0]) / DRAWS
        if number % 1000 == 999:
            print(f"   known songs: {number + 1:,} of {len(queries):,} songs, {time.time() - started:.0f}s", flush=True)
    curves, helps = {}, {}
    for s in (*SPACES, "joined"):
        rows = compare({key: x for key, x in got.items() if key.startswith(s + "/")},
                       [(f"{s}/competition/{k}", f"{s}/{x}/{k}") for k in sizes for x in SYSTEMS[:2]], gi, mask, li, L)
        curves[s] = {"mrr": {x: {str(k): round(float(got[f"{s}/{x}/{k}"][queries].mean()), 4) for k in sizes} for x in SYSTEMS}, "competition_minus": rows}
        helps[s] = reading(rows, s, "competition", SYSTEMS[:2], KNOWN, 5)
        print(s, json.dumps(curves[s]["mrr"]), helps[s], flush=True)
    return {"songs_attributed": int(len(queries)), "artists": int((distinct >= max(KNOWN) + 1).sum()), "candidates": L, "draws": DRAWS,
            "noise_correction_takes_off_at_most": cut.share, "with_all_songs_known_it_takes_off_at_most": cut.share_uncut,
            "the_largest_share_tried_was_the_best": {s: t == SHARES[-1] for s, t in cut.share.items()}, "curves": curves,
            "development_mrr_of_every_share_where_the_artist_is_cut": {s: {str(t): round(x, 4) for t, x in tried.items()} for s, tried in cut.tried.items()}}, helps


def among_the_wrong(row, artist, own):
    """Where a wrong artist stands among the wrong artists: the share of the others it is ahead of, and its reciprocal rank."""
    others = np.delete(row, [artist, own])
    above = (others > row[artist]).sum() + (others == row[artist]).sum() / 2
    return 1.0 - above / len(others), 1.0 / (1.0 + above)


def wrong_artists(d, cut, started):
    """Part 5. Returns the block for the JSON and the verdicts Z4, Z5 and the opposite of Z5."""
    li, gi, L = d["labels"], d["groups"], d["label_count"]
    confirm, songs = np.flatnonzero(d["fold"] != DEVELOPMENT_FOLD), np.bincount(li, minlength=L)
    names = [(f"{lo} or more" if hi > 10**6 else f"{lo}-{hi}", lo, hi) for lo, hi in BANDS]
    as_they_are = {s: {x: wrong_authors_by_size(cut.uncut[s, x][confirm], li[confirm], songs, names) for x in SYSTEMS} for s in (*SPACES, "joined")}
    for s, table in as_they_are.items():
        for x, bands in table.items():
            print(f"   wrong artists, {s:10s} {x:24s} " + "  ".join(f"[{b}] {v['ahead_of']:.3f}, first {v['first_as_a_multiple_of_their_share']:.2f}x" for b, v in bands.items()), flush=True)
    distinct = np.asarray([len(np.unique(gi[li == l])) for l in range(L)])
    often = np.flatnonzero(distinct >= max(KNOWN) + 1)
    queries = confirm[distinct[li[confirm]] >= max(KNOWN) + 1]
    rng, who = np.random.default_rng(SEED), np.zeros(len(queries), int)
    got = {(s, x, k): np.zeros((len(queries), 2)) for s in (*SPACES, "joined") for x in SYSTEMS for k in (*KNOWN, "all")}
    for number, q in enumerate(queries):
        own, near = int(li[q]), np.unique(li[gi == gi[q]])
        l = who[number] = int(rng.choice(np.setdiff1d(often, near)))
        songs_of = np.flatnonzero(li == l)
        order = one_of_every_group(songs_of, gi, rng)
        for k in KNOWN:
            for (s, x), row in cut.rows(q, l, order[:k], np.setdiff1d(songs_of, order[:k])).items():
                got[s, x, k][number] = among_the_wrong(row, l, own)
        for s in (*SPACES, "joined"):
            for x in SYSTEMS:
                got[s, x, "all"][number] = among_the_wrong(cut.uncut[s, x][q], l, own)
        if number % 1000 == 999:
            print(f"   wrong artists: {number + 1:,} of {len(queries):,} songs, {time.time() - started:.0f}s", flush=True)
    curves, fair, on_top, held_back = {}, {}, {}, {}
    random_order = float(np.mean(1.0 / np.arange(1, L)))                    # the MRR of one of L - 1 wrong artists in a random order
    for s in (*SPACES, "joined"):
        curves[s], fair[s], on_top[s], held_back[s] = {}, {}, {}, {}
        for x in SYSTEMS:
            curves[s][x] = {}
            for k in (*KNOWN, "all"):
                per_artist = np.stack([artist_means(got[s, x, k][:, i], who, L) for i in (0, 1)], 1)
                per_artist = per_artist[np.isfinite(per_artist[:, 0])]
                mean, lo, hi = intervals(per_artist)
                curves[s][x][str(k)] = {"ahead_of": round(float(mean[0]), 4), "ci95": ends(lo[0], hi[0]),
                                        "mrr_among_the_wrong": round(float(mean[1]), 4), "mrr_ci95": ends(lo[1], hi[1])}
            five = curves[s][x]["5"]
            fair[s][x] = NO_FAVOUR[0] < five["ci95"][0] and five["ci95"][1] < NO_FAVOUR[1]
            on_top[s][x], held_back[s][x] = five["mrr_ci95"][0] > random_order, five["mrr_ci95"][1] < random_order
            print(f"   one wrong artist cut, {s:10s} {x:24s} " + "  ".join(f"{k}: {v['ahead_of']:.3f}, {v['mrr_among_the_wrong']:.3f}" for k, v in curves[s][x].items())
                  + f"   Z4 {fair[s][x]}  Z5 {on_top[s][x]}, held back {held_back[s][x]}", flush=True)
    return {"one_half_means": "size brings no favour", "catalogues_as_they_are": as_they_are,
            "the_noise_correction_takes_off_at_most": {"catalogues as they are and all songs known": cut.share_uncut, "one wrong artist cut": cut.share},
            "one_wrong_artist_cut_to_k_songs": {"songs": int(len(queries)), "artists_cut": int(len(often)),
                                                "mrr_among_the_wrong_in_a_random_order": round(random_order, 4), "curves": curves}}, fair, on_top, held_back


def on_record(earlier):
    """What the last run without parts 7 and 8 said about artists known from five songs, kept when its file is replaced. earlier: the file as it is."""
    known = earlier.get("known_songs", {})
    if BEFORE in earlier or not known or "with_all_songs_known_it_takes_off_at_most" in known:
        return earlier.get(BEFORE)
    cuts = earlier["wrong_artists"]["one_wrong_artist_cut_to_k_songs"]["curves"]
    return {"noise_correction_takes_off_at_most": known["noise_correction_takes_off_at_most"],
            "right_artist_cut_to_5_songs_mrr": {s: {x: v["5"] for x, v in c["mrr"].items()} for s, c in known["curves"].items()},
            "wrong_artist_cut_to_5_songs": {s: {x: v["5"] for x, v in c.items()} for s, c in cuts.items()},
            "verdict": {k: v for k, v in earlier["verdict"].items() if k.startswith(("Z3", "Z4", "Z5"))}}


# ------------------------------------------------------------------ parts 7 and 8: equally many songs of every artist, or a number drawn by lot
def sums_of_the_known(K, labels, label_count, known, queries, way):
    """author_sums for songs that share no leakage group with a known one, no two known songs of an artist from one group, every known song with one
    vote: the credits added up, the squared length of the sum, the number of songs; and what single songs add to the squared length (nothing
    while no artist is known from two songs). way: cosine, average song subtracted (the average of the known songs) or competition (of the known songs alone)."""
    S, Q, own = K[np.ix_(known, known)], K[np.ix_(queries, known)], np.diag(K)[queries]
    if way == "competition":
        M = crowd_inverse(S, LAMBDA)
        QM, length = Q @ M, np.sqrt(1.0 - LAMBDA * np.diag(M))
        Q = np.sqrt(LAMBDA) * QM / length / np.sqrt(own - np.einsum("qi,qi->q", QM, Q))[:, None]
        S = (np.eye(len(known)) - LAMBDA * M) / length / length[:, None]
    elif way == CENTRED:
        near, centre, far = S.mean(1), S.mean(), Q.mean(1)
        Q = (Q - far[:, None] - near + centre) / np.sqrt(own - 2.0 * far + centre)[:, None] / np.sqrt(np.diag(S) - 2.0 * near + centre)
        S = unit_diagonal(S - near[:, None] - near + centre)
    W = np.zeros((len(known), label_count))
    W[np.arange(len(known)), labels[known]] = 1.0
    square, count, shape = np.einsum("il,il->l", W, S @ W), W.sum(0), (len(queries), 1)
    several = count > 1
    alike = (square - count)[several] / (count * (count - 1.0))[several]
    private = (1.0 - float(alike.mean()) if several.any() else 0.0) * count
    return Q @ W, np.tile(square, shape), np.tile(count, shape), np.tile(private, shape)


def dealt(lot, equal):
    """From how many songs every artist is known, round by round: all from the same number, or the numbers dealt in turn and then handed on."""
    return [np.full(len(lot), k) if equal else np.asarray(KNOWN)[(lot + handed_on) % len(KNOWN)] for handed_on, k in enumerate(KNOWN)]


def first_among_the_wrong(scores, truth, kind, kinds):
    """How often the first of the wrong artists is of every kind, and how often it would be without favour. kind: one number for every artist."""
    x = scores.copy()
    x[np.arange(len(truth)), truth] = -np.inf
    wrong = np.bincount(kind, minlength=kinds) - np.eye(kinds)[kind[truth]]
    return np.stack([np.bincount(kind[x.argmax(1)], minlength=kinds), wrong.sum(0) / (x.shape[1] - 1.0)])


def luck_of_the_draws(gap, asked, labels, label_count):
    """The standard error that chance in the drawing alone leaves in a mean over songs and in a mean over artists: every draw is left out
    once (the jackknife). gap, asked: a row for every draw, a column for every song; a song counts with its mean over the draws that ask it."""
    def means(draws):
        times = asked[draws].sum(0)
        there = times > 0
        x = gap[draws].sum(0)[there] / times[there]
        return float(x.mean()), float(np.nanmean(artist_means(x, labels[there], label_count)))
    left = np.asarray([means(np.arange(len(gap)) != draw) for draw in range(len(gap))])
    return np.sqrt((len(gap) - 1.0) / len(gap) * ((left - left.mean(0)) ** 2).sum(0))


def nobody_to_favour(d, K, equal, started):
    """Part 7 (equal) or part 8. Returns the block for the JSON, the verdict Z7 or Z8, and the same for the competition followed by the noise correction."""
    distinct = np.asarray([len(np.unique(d["groups"][d["labels"] == l])) for l in range(d["label_count"])])
    often = np.flatnonzero(distinct >= max(KNOWN) + 1)
    place = np.full(d["label_count"], -1)
    place[often] = np.arange(len(often))
    songs, L = np.flatnonzero(place[d["labels"]] >= 0), len(often)               # from here on only the songs of these artists exist
    li, gi, develop, n = place[d["labels"][songs]], d["groups"][songs], d["fold"][songs] == DEVELOPMENT_FOLD, len(songs)
    text, K = d["different_words"][songs], {s: k[np.ix_(songs, songs)] for s, k in K.items()}
    rng, drawn = np.random.default_rng(SEED), []
    for _ in range(LOTS):
        order = np.stack([one_of_every_group(np.flatnonzero(li == l), gi, rng)[:max(KNOWN)] for l in range(L)])
        drawn.append((order, rng.permutation(L), ~np.isin(gi, gi[order])))

    def rounds(asked):
        for draw, (order, lot, free) in enumerate(drawn):
            for number in dealt(lot, equal):
                yield draw, number, order[np.arange(max(KNOWN)) < number[:, None]], np.flatnonzero(free & asked)

    corrected = {"cosine": "noise-corrected average", "competition": AFTER}
    tried = {(s, x): {t: [] for t in SHARES} for s in SPACES for x in corrected.values()}
    for _, _, known, q in rounds(develop):
        for s in SPACES:
            for way, x in corrected.items():
                sums = sums_of_the_known(K[s], li, L, known, q, way)
                for t in SHARES:
                    tried[s, x][t].append(reciprocal_ranks(noise_corrected(*sums, t), li[q]))
    tried = {key: {t: float(np.concatenate(x).mean()) for t, x in found.items()} for key, found in tried.items()}
    share = {key: max(SHARES, key=found.get) for key, found in tried.items()}
    print(f"   part {7 if equal else 8}: shares {share}, {time.time() - started:.0f}s", flush=True)
    rr, asked = {f"{s}/{x}/{k}": np.zeros(n) for s in (*SPACES, "joined") for x in RULES for k in KNOWN}, np.zeros(n)
    kinds = ("least", "middle", "most") if equal else tuple(str(k) for k in KNOWN)
    first = {(s, x): np.zeros((2, len(kinds))) for s in (*SPACES, "joined") for x in RULES}
    by_draw, took = {(s, x): np.zeros((LOTS, n)) for s in (*SPACES, "joined") for x in RULES[:4]}, np.zeros((LOTS, n), bool)       # where Z7 or Z8 is read
    for draw, number, known, q in rounds(~develop):
        asked[q] += 1
        took[draw, q] = True
        scores = {}
        for s in SPACES:
            for way in ("cosine", CENTRED, "competition"):
                sums = sums_of_the_known(K[s], li, L, known, q, way)
                scores[s, way] = noise_corrected(*sums, 0.0)
                if way in corrected:
                    scores[s, corrected[way]] = noise_corrected(*sums, share[s, corrected[way]])
        scores |= {("joined", x): sum(zscore_rows(scores[s, x]) for s in SPACES) for x in RULES}
        kind = np.searchsorted(KNOWN, number)
        if equal:                                                          # thirds of the artists, by how much text is known of them
            kind = np.bincount(li[known], weights=text[known], minlength=L).argsort(kind="stable").argsort() * 3 // L
        for (s, x), v in scores.items():
            r = reciprocal_ranks(v, li[q])
            for k in np.unique(number):
                mine = number[li[q]] == k                                  # the songs whose own artist is known from k songs
                rr[f"{s}/{x}/{k}"][q[mine]] += r[mine]
            if not equal or number[0] == 5:
                first[s, x] += first_among_the_wrong(v, li[q], kind, len(kinds))
                if (s, x) in by_draw:                                      # five songs, or the mean over the six numbers
                    by_draw[s, x][draw, q] += r if equal else r / len(KNOWN)
    attributed, sizes = asked > 0, (*KNOWN, TOGETHER)
    times = asked / len(KNOWN)                                             # in every draw a song is asked once with every number
    rr = {key: np.divide(x, times, out=np.zeros(n), where=attributed) for key, x in rr.items()}
    rr |= {f"{s}/{x}/{TOGETHER}": np.mean([rr[f"{s}/{x}/{k}"] for k in KNOWN], 0) for s in (*SPACES, "joined") for x in RULES}
    curves, better, both_sides, at = {}, {}, {}, 5 if equal else TOGETHER
    read = sizes if equal else (TOGETHER,)                                 # at a single number part 8 is no freer of favour than part 4
    luck = {s: {x: dict(zip(("mrr_difference", "artist_mean_difference"), np.round(luck_of_the_draws(by_draw[s, "competition"] - by_draw[s, x], took, li, L), 4).tolist()))
                for x in RULES[:3]} for s in (*SPACES, "joined")}
    for s in (*SPACES, "joined"):
        pairs = [(f"{s}/competition/{k}", f"{s}/{x}/{k}") for k in sizes for x in RULES[:3]] + [(f"{s}/{AFTER}/{k}", f"{s}/{x}/{k}") for k in sizes for x in RULES[2:4]]
        rows = compare({key: x for key, x in rr.items() if key.startswith(s + "/")}, pairs, gi, attributed, li, L)
        curves[s] = {"mrr": {x: {str(k): round(float(rr[f"{s}/{x}/{k}"][attributed].mean()), 4) for k in sizes} for x in RULES},
                     "competition_minus": rows[:3 * len(sizes)], "competition_then_noise_correction_minus": rows[3 * len(sizes):]}
        better[s], both_sides[s] = reading(rows, s, "competition", RULES[:3], read, at), reading(rows, s, AFTER, RULES[2:3], read, at)
        print(f"   part {7 if equal else 8}, {s}: {json.dumps(curves[s]['mrr'])}\n      {better[s]}\n      both sides corrected {both_sides[s]}", flush=True)
    print(f"   part {7 if equal else 8}: {int(attributed.sum()):,} songs, {times[attributed].mean():.1f} draws each, {time.time() - started:.0f}s", flush=True)
    return {"artists": L, "draws": LOTS, "songs_attributed": int(attributed.sum()), "mean_number_of_draws_in_which_a_song_is_attributed": round(float(times[attributed].mean()), 1),
            "mrr_in_a_random_order": round(float(np.mean(1.0 / np.arange(1, L + 1))), 4),
            "free_of_favour": "every number of songs" if equal else "only the mean of all numbers together, not the figures at a single number",
            "noise_correction_takes_off_at_most": {s: share[s, "noise-corrected average"] for s in SPACES},
            "noise_correction_after_the_competition_takes_off_at_most": {s: share[s, AFTER] for s in SPACES},
            "the_largest_share_tried_was_the_best": {x: {s: share[s, x] == SHARES[-1] for s in SPACES} for x in corrected.values()},
            "development_mrr_of_every_share": {f"{s}/{x}": {str(t): round(v, 4) for t, v in found.items()} for (s, x), found in tried.items()},
            "standard_error_that_the_luck_of_the_draws_leaves_in_the_competition_minus": luck,
            "curves": curves, "first_among_the_wrong_artists_as_a_multiple_of_their_share": {
                "by": "thirds of the artists by the number of different words (of those in at least two songs), added up over the known songs, at five known songs" if equal else "number of known songs",
                **{s: {x: dict(zip(kinds, np.round(first[s, x][0] / first[s, x][1], 2).tolist())) for x in RULES} for s in (*SPACES, "joined")}}}, better, both_sides


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--private-root", type=Path, required=True)
    parser.add_argument("--part", choices=("all", "4", "5", "6", "7"), default="all")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    started = time.time()
    d, K, folder = load_spaces(args.private_root.resolve())
    d["different_words"] = np.diff(sparse.load_npz(folder / "X_words.npz").tocsr().indptr)
    made, verdict = {}, {}

    def cuts():
        cut = Cutting(d, K, few_known=True)
        if args.part != "5":
            made["known_songs"], verdict["Z3_helps_with_few_known_songs"] = known_from_few_songs(d, cut, started)
        (made["wrong_artists"], verdict["Z4_no_favour_at_5_known_songs"], verdict["Z5_on_top_without_reason_at_5_known_songs"],
         verdict["Z5_the_opposite_held_back_at_5_known_songs"]) = wrong_artists(d, cut, started)

    def favouring_nobody():
        (made["every_artist_known_from_the_same_number_of_songs"], verdict["Z7_ahead_when_all_are_known_from_equally_many_songs"],
         verdict["Z7_with_the_same_correction_on_both_sides"]) = nobody_to_favour(d, K, True, started)
        (made["number_of_known_songs_drawn_by_lot"], verdict["Z8_ahead_when_the_number_is_drawn_by_lot"],
         verdict["Z8_with_the_same_correction_on_both_sides"]) = nobody_to_favour(d, K, False, started)

    if args.part != "all":
        payload = json.loads(args.out.read_text(encoding="utf-8"))
        if payload["corpus"] != {"content_sha256": V3_CONTENT_SHA256, "songs": len(d["labels"]), "artists": d["label_count"]}:
            raise SystemExit(f"{args.out.name} belongs to another corpus")
        if args.part == "6":
            made["even_crowd"], verdict["Z6_even_crowd_costs_the_lyrics_nothing"] = even_crowd(d, K, payload["size_account"])
        elif args.part == "7":
            favouring_nobody()
        else:
            cuts()
        payload = json.loads(args.out.read_text(encoding="utf-8"))         # read again: another part may have been added in the meantime
        payload |= {BEFORE: on_record(payload)} | made
        payload["verdict"] |= verdict
        payload[f"minutes_part_{args.part}"] = round((time.time() - started) / 60, 2)
        args.out.write_bytes((json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
        print(f"added part {args.part} to {args.out.name} in {payload[f'minutes_part_{args.part}']} min")
        return 0
    li, gi, w, L, fold = d["labels"], d["groups"], d["weights"], d["label_count"], d["fold"]
    n = len(li)
    develop, confirm = np.flatnonzero(fold == DEVELOPMENT_FOLD), np.flatnonzero(fold != DEVELOPMENT_FOLD)
    tested = fold != DEVELOPMENT_FOLD
    songs = np.bincount(li, minlength=L)
    mass = np.bincount(li, weights=w, minlength=L)                      # distinct songs of an artist
    kinds = ("cosine", "competition")

    def of(name, kind):
        return K[name] if kind == "cosine" else compete(K[name], LAMBDA)

    # ---------------------------------------------------------------- part 1
    law, worst, moves = {}, {}, {}
    for name in SPACES:
        law[name], moves[name], worst[name] = {}, {}, 0.0
        for kind in kinds:
            S = of(name, kind)
            moves[name][kind] = round(move_together(S, li, gi), 4)
            c, a, e = three_numbers(S[np.ix_(develop, develop)], li[develop], gi[develop])
            scores = author_scores(S, li, gi, w, L, queries=confirm)
            beaten = 1.0 - (1.0 / reciprocal_ranks(scores, li[confirm]) - 1.0) / (L - 1.0)
            bands = []
            for lo, hi in BANDS:
                artists = np.flatnonzero((songs >= lo) & (songs <= hi))
                q = np.flatnonzero(np.isin(li[confirm], artists))
                k_own, k_other = float((mass[li[confirm[q]]] - 1.0).mean()), float(mass[artists].mean())
                own = float(scores[q, li[confirm[q]]].mean())
                other = float(np.mean([scores[li[confirm] != l, l].mean() for l in artists]))
                p_own, p_other = float(predicted(c, a, e, k_own)[0]), float(predicted(c, a, e, k_other)[1])
                bands.append({"songs": f"{lo} or more" if hi > 10**6 else f"{lo}-{hi}", "artists": int(len(artists)), "queries": int(len(q)),
                              "own_artist": {"known_songs": round(k_own, 1), "observed": round(own, 5), "predicted": round(p_own, 5)},
                              "other_artist": {"known_songs": round(k_other, 1), "observed": round(other, 5), "predicted": round(p_other, 5)},
                              "lead_of_the_own_artist": {"observed": round(own - other, 5), "predicted": round(p_own - p_other, 5)},
                              "chance_to_beat_a_random_other_artist": round(float(beaten[q].mean()), 4)})
                if kind == "cosine":
                    worst[name] = max(worst[name], abs(p_own / own - 1), abs(p_other / other - 1))
            law[name][kind] = {"c_shared": round(c, 5), "a_artist": round(a, 5), "e_private": round(e, 5), "bands": bands,
                               "curve": {"known_songs": list(CURVE), "own": [round(float(x), 5) for x in predicted(c, a, e, CURVE)[0]],
                                         "other": [round(float(x), 5) for x in predicted(c, a, e, CURVE)[1]]}}
            print(f"{name:10s} {kind:12s} c {c:.5f} a {a:.5f}  moves together {moves[name][kind]}  "
                  + "  ".join(f"[{b['songs']}] own {b['own_artist']['observed']:.4f}/{b['own_artist']['predicted']:.4f} "
                              f"other {b['other_artist']['observed']:.4f}/{b['other_artist']['predicted']:.4f} beats {b['chance_to_beat_a_random_other_artist']:.3f}"
                              for b in bands), flush=True)

    # ---------------------------------------------------------------- parts 2 and 3
    identity, adding, z1, z2, shrink = {}, {}, {}, {}, {}
    alone = np.flatnonzero(np.bincount(gi)[gi] == 1)                     # songs that are their own leakage group
    band = songs[li]
    few = tested & (band < 20)
    for name in SPACES:
        M = crowd_inverse(K[name], LAMBDA)
        plain = author_sums(np.eye(n) - M, li, gi, w, L)[0]
        sample = np.random.default_rng(SEED).choice(alone, min(CHECKED, len(alone)), replace=False)
        gap, agree = 0.0, 0
        for q in sample:
            rest = np.flatnonzero(np.arange(n) != q)
            A = K[name][np.ix_(rest, rest)].copy()
            A[np.diag_indices_from(A)] += LAMBDA
            W = np.zeros((len(rest), L))
            W[np.arange(len(rest)), li[rest]] = w[rest]
            refit = K[name][q, rest] @ cho_solve(cho_factor(A, lower=True, overwrite_a=True, check_finite=False), W, check_finite=False)
            gap = max(gap, float(np.abs(plain[q] / M[q, q] - refit).max()))  # 1 - H_qq = M_qq
            agree += int(np.array_equal(np.argsort(-plain[q], kind="stable"), np.argsort(-refit, kind="stable")))
        identity[name] = {"songs_without_a_near_copy_checked": int(len(sample)), "largest_gap_to_the_refitted_classifier": float(f"{gap:.1e}"),
                          "identical_rankings": agree}
        rr, shrink[name] = {"sum of unscaled credits (ridge classifier)/competition": reciprocal_ranks(plain, li)}, {}
        for kind in kinds:
            S = of(name, kind) if kind == "cosine" else compete(K[name], LAMBDA, M)
            credit, square, count = author_sums(S, li, gi, w, L)
            rr[f"sum/{kind}"] = reciprocal_ranks(credit, li)
            rr[f"mean/{kind}"] = reciprocal_ranks(np.where(count > 1e-9, credit / np.maximum(count, 1e-9), -np.inf), li)
            rr[f"fair share/{kind}"] = reciprocal_ranks(credit / np.sqrt(np.maximum(square, 1e-12)), li)
            votes, share4 = np.zeros((n, L)), np.zeros((n, L))
            for k in range(FOLDS):                                        # names of the other four folds only
                train, q = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
                T = S if kind == "cosine" else compete_with_crowd(K[name], train, LAMBDA)       # only known songs compete
                curve = log_odds_curve(T, li, gi, train, np.random.default_rng(SEED + k))
                W = np.zeros((len(train), L))
                W[np.arange(len(train)), li[train]] = w[train]
                votes[q] = curve(T[np.ix_(q, train)]) @ W
                share4[q] = author_scores(T, li, gi, w, L, queries=q, support=fold != k)
            rr[f"votes added up, four folds known/{kind}"] = reciprocal_ranks(votes, li)
            rr[f"fair share, four folds known/{kind}"] = reciprocal_ranks(share4, li)
            shrink[name][kind] = round(shrink_factor(votes[confirm], li[confirm]), 3)
        del M
        table = {}
        for key, x in rr.items():
            table[key] = {"all_songs": round(float(x[confirm].mean()), 4), "artist_mean": round(float(np.nanmean(artist_means(x[confirm], li[confirm], L))), 4)}
            for label, lo, hi in (("5-9", 5, 9), ("10-19", 10, 19), ("20 or more", 20, 10**9)):
                table[key][f"{label} songs"] = round(float(x[tested & (band >= lo) & (band <= hi)].mean()), 4)
        ways = [("fair share/competition", "sum/competition"), ("fair share/competition", "mean/competition")]
        rows = {"fewer_than_20_songs": compare(rr, ways + [("fair share/cosine", "mean/cosine")], gi, few, li, L),
                "all_songs": compare(rr, ways + [("fair share/competition", "sum of unscaled credits (ridge classifier)/competition")]
                                     + [(f"votes added up, four folds known/{k}", f"fair share, four folds known/{k}") for k in kinds], gi, tested, li, L)}
        adding[name] = {"mrr": table, "comparisons": rows}
        z1[name] = above(rows["fewer_than_20_songs"][0])
        before, after = rows["all_songs"][3], rows["all_songs"][4]
        z2[name] = above(after, MARGIN) and max(before["ci95"][1], before["artist_mean_ci95"][1]) < -MARGIN
        print(f"{name}   {time.time() - started:.0f}s   {identity[name]}   votes have to be shrunk to {shrink[name]}", flush=True)
        for key, x in table.items():
            print(f"   {key:56s} " + "  ".join(f"{a} {b:.4f}" for a, b in x.items()), flush=True)
        for r in rows["fewer_than_20_songs"] + rows["all_songs"]:
            print(f"      {r['system']} - {r['minus']}: {r['mrr_difference']:+.4f} {r['ci95']}  artists {r['artist_mean_difference']:+.4f} {r['artist_mean_ci95']}", flush=True)

    even, z6 = even_crowd(d, K, law)
    first = json.loads(args.out.read_text(encoding="utf-8")) if args.out.is_file() else {}
    first_run = first.get("first_run") or {
        "what_was_different": "part 3: the songs to be attributed competed as well",
        "votes_and_fair_share_four_folds_known": {s: {k: v for k, v in x["mrr"].items() if "four folds known/competition" in k} | {
            "comparison": next(r for r in x["comparisons"]["all_songs"] if r["system"] == "votes added up, four folds known/competition")}
            for s, x in first.get("adding_credits", {}).items()},
        "summed_votes_have_to_be_shrunk_to": {s: x["competition"] for s, x in first.get("summed_votes_have_to_be_shrunk_to", {}).items()}}

    # ---------------------------------------------------------------- parts 4 and 5, 7 and 8
    cuts()
    favouring_nobody()

    payload = {"arm": "competing exemplars: catalogue size, how to add credits, and how many songs must be known",
               "corpus": {"content_sha256": V3_CONTENT_SHA256, "songs": n, "artists": L},
               "three_numbers_estimated_on": f"pairs of songs of fold {DEVELOPMENT_FOLD}", "scores_observed_on": "songs of folds 1-4",
               "size_account": law, "largest_relative_error_of_a_predicted_band_mean_of_the_cosine": {s: round(x, 3) for s, x in worst.items()},
               "classifier_identity": identity, "adding_credits": adding,
               "similarities_with_two_songs_of_a_wrong_artist_move_together": moves, "summed_votes_have_to_be_shrunk_to": shrink,
               **made, "even_crowd": even, "first_run": first_run, BEFORE: on_record(first), "margin": MARGIN,
               "verdict": {"Z1_fair_share_beats_the_sum_for_small_catalogues": z1, "Z2_votes_add_up_only_after_the_competition": z2,
                           **verdict, "Z6_even_crowd_costs_the_lyrics_nothing": z6},
               "privacy": "Aggregates over bands of at least ten artists; no text, song identifier, per-artist value or similarity.",
               "minutes": round((time.time() - started) / 60, 2)}
    if min(b["artists"] for b in law["words"]["cosine"]["bands"]) < 10:
        raise SystemExit("a band holds fewer than ten artists: merge it before publishing")
    args.out.write_bytes((json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    print(json.dumps(payload["verdict"], indent=1))
    print(f"wrote {args.out.name} in {payload['minutes']} min")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
