#!/usr/bin/env python3
"""Rules a reader would expect next to a cosine: direct cures of its size effect and of hubs, and three rules of text retrieval.

  noise-corrected average   The average of k songs has the squared length |m|^2 + e/k, where e is what a single song has of
                            its own. The cosine divides by the root of all of it; here e/k is taken off first, but never more than a
                            chosen share of the whole, |m|^2 + e/k. e is one number for the corpus, one minus the mean similarity of two
                            songs by one artist. Songs of one leakage group share one vote. If they are copies, this vote is as noisy as
                            that of a single song; if they have only a stanza in common, it is less so, and less is taken off.
  Z-norm                    Every artist's scores are standardised by the scores of songs by OTHER artists, taken from the
                            other folds (Auckenthaler et al. 2000): whoever is close to everybody is no longer favoured.
  CSLS, mutual proximity    Two cures of hubs (Conneau et al. 2018; Schnitzer et al. 2012): the score of a song against an artist is
                            read next to the best scores of other songs against the same artist, or next to its rank among them.
  BM25, artist as one text  All songs of an artist read as one document (Robertson and Zaragoza 2009); how rare a word is, is still
                            counted over the songs.
  BM25, song by song        BM25 scores of the artist's songs, added up, averaged, or the best one: the vote of the documents
                            in expert finding (Macdonald and Ounis 2006).
  language model            One word distribution per artist, smoothed with that of the corpus (Dirichlet; Balog et al. 2006).

All of them leave the leakage group of the song to be attributed out of what is known about an artist. Settings are
chosen by the caller. The three normalisations compare a song with other songs, and so these, too, have to meet the artist without
the leakage group of the song in question. Until 1 January 2027 they did not: only the right artist was read next to scores that
the song in question had helped to make, which told against these three rules. Until that day, too, the noise correction took the whole of
e off for every leakage group, as if its songs were always copies; a language model that read the program independently found it.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy import sparse

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from competing_exemplars import author_sums, members_of  # noqa: E402


# ------------------------------------------------------------------ cures of the size effect
def own_part_of_a_song(S, labels, groups, songs):
    """e = 1 - the mean similarity of two songs by one artist, over the listed songs; every artist weighs the same."""
    means = []
    for l in np.unique(labels[songs]):
        m = songs[labels[songs] == l]
        apart = groups[m][:, None] != groups[m][None, :]
        if apart.any():
            means.append(float(S[np.ix_(m, m)][apart].mean()))
    return 1.0 - float(np.mean(means))


TAKEN_OFF = (0.0, 0.1, 0.25, 0.5, 0.75, 0.9)                                 # the shares that are tried; with 0 nothing is taken off


def private_part(S, labels, groups, weights, label_count, own_part, queries=None, support=None):
    """What single songs add to the squared length of every artist's sum; rows, columns and the missing leakage group as in author_sums.

    A song that shares a leakage group with no other song of the artist adds own_part. Songs of one group have one vote together and add what
    w'Sw is within the group, less what it would be if they were as alike as two songs by one artist are on average, (1 - own_part) (sum w)^2."""
    n = len(labels)
    queries = np.arange(n) if queries is None else np.asarray(queries)
    w = np.where(np.ones(n, bool) if support is None else support, weights, 0.0).astype(np.float64)
    row_of = {int(q): r for r, q in enumerate(queries.tolist())}
    total, missing = np.zeros(label_count), np.zeros((len(queries), label_count))
    for m in members_of(groups):
        rows = [row_of[q] for q in m.tolist() if q in row_of]
        for l in np.unique(labels[m]):
            own = m[(labels[m] == l) & (w[m] > 0)]
            if len(own):
                adds = float(w[own] @ S[np.ix_(own, own)] @ w[own]) - (1.0 - own_part) * float(w[own].sum()) ** 2
                total[l] += adds
                missing[rows, l] = adds
    return total - missing


def noise_corrected(credit, square, count, private, at_most):
    """Summed similarity over the length of the sum without the part that single songs add to it: `private`, from private_part, or
    own_part * count where no two songs of an artist share a leakage group."""
    length2 = np.maximum(square - private, (1.0 - at_most) * square)
    out = credit / np.sqrt(np.maximum(length2, 1e-12))
    out[count < 1e-9] = -np.inf
    return out


def normalised(S, scores, labels, groups, weights, label_count, fold, neighbours=()):
    """Z-norm, mutual proximity and CSLS (one for every number of neighbours) of `scores`, which must be author_scores(S, ...).

    Z-norm standardises by the songs of other artists outside the song's own fold. Mutual proximity is the product of two shares: of the
    artists that the song is less close to, and of the songs that are less close to the artist. CSLS is twice the score minus the mean of
    the k best scores of the artist and minus that of the song (k = None: of all). What other songs score against an artist is worked out
    without the leakage group of the song in question."""
    n, W = len(labels), np.zeros((len(labels), label_count))
    W[np.arange(n), labels] = weights
    with_all, (credit, square, count) = S @ W, author_sums(S, labels, groups, weights, label_count)
    size = {k: min(k or n, n) for k in neighbours}
    most = max(size.values(), default=1)
    z, lower = np.empty(scores.shape), np.empty(scores.shape)
    near = {k: np.empty(scores.shape) for k in neighbours}

    def first(column):
        """The best scores of a column, added up from the first to the last."""
        return np.cumsum(np.sort(np.partition(column, n - most)[n - most:])[::-1])

    def standard(column, l, k):
        x = column[(fold != k) & (labels != l) & np.isfinite(column)]
        return x.mean(), x.std()
    for l in range(label_count):                                               # as if nobody had written the song in question
        column = scores[:, l].astype(np.float64)
        for k in np.unique(fold):
            m, sd = standard(column, l, k)
            z[fold == k, l] = (column[fold == k] - m) / sd
        lower[:, l] = np.searchsorted(np.sort(column), column, side="right") / n
        for k in neighbours:
            near[k][:, l] = first(column)[size[k] - 1] / size[k]
    for l in range(label_count):                                               # the artists who have songs in its leakage group
        own = np.flatnonzero(labels == l)
        rows = np.flatnonzero(np.isin(groups, groups[own]))                    # songs that are themselves without some songs of this artist
        shared = ((groups[rows][:, None] == groups[own][None, :]) * weights[own]) @ S[np.ix_(own, own)]
        for g in np.unique(groups[own]):
            part = groups[own] == g
            out, w, asked = own[part], weights[own[part]], groups == g
            c, q = credit[:, l] - S[:, out] @ w, square[:, l] - 2.0 * float(w @ with_all[out, l]) + float(w @ S[np.ix_(out, out)] @ w)
            q[rows] += 2.0 * (shared[:, part] @ w)
            column = c / np.sqrt(np.maximum(q, 1e-12))
            column[count[:, l] - w.sum() < 1e-9] = -np.inf
            column[asked] = scores[asked, l]                                   # these never met their own group
            m, sd = standard(column, l, fold[out[0]])
            z[asked, l] = (column[asked] - m) / sd
            lower[asked, l] = (column[None, :] <= column[asked][:, None]).sum(1) / n
            for k in neighbours:
                near[k][asked, l] = first(column)[size[k] - 1] / size[k]
    out, order = {"Z-norm": z}, -np.sort(-scores, axis=1)
    above = np.argsort(np.argsort(-scores, axis=1), axis=1) / label_count
    out["mutual proximity"] = (1.0 - above) * lower
    for k in neighbours:
        out["CSLS", k] = 2.0 * scores - near[k] - order[:, :min(size[k], label_count)].mean(1)[:, None]
    return out


# ------------------------------------------------------------------ text retrieval
def artist_counts(counts, labels, weights, label_count):
    """Words x artists: how often the songs of an artist use a word; near-copies share one weight."""
    member = sparse.csr_matrix((weights, (np.arange(len(labels)), labels)), shape=(len(labels), label_count))
    return np.asarray((counts.T @ member).todense())


def without_own_group(counts, labels, groups, weights):
    """For every song and every artist with songs in its leakage group: (song, artist, the counts to be taken off)."""
    for m in members_of(groups):
        for l in np.unique(labels[m]):
            own = m[labels[m] == l]
            gone = np.asarray((sparse.diags(weights[own]) @ counts[own]).sum(0)).ravel()
            for q in m:
                yield int(q), int(l), gone


def by_artist(counts, labels, groups, weights, label_count, query, word_part, length_part):
    """score(song, artist) = sum over words t of query[song, t] word_part(t, C(t), |C|), plus length_part(|song|, |C|), where C
    are the word counts of the artist's songs without the leakage group of the song."""
    C = artist_counts(counts, labels, weights, label_count)
    size, length = np.asarray(counts.sum(1)).ravel(), C.sum(0)
    out = np.asarray(query @ word_part(np.arange(len(C)), C, length)) + length_part(size[:, None], length[None, :])
    for q, l, gone in without_own_group(counts, labels, groups, weights):
        at = slice(query.indptr[q], query.indptr[q + 1])
        t, rest = query.indices[at], length[l] - gone.sum()
        left = np.maximum(C[t, l] - gone[t], 0.0)[:, None]
        out[q, l] = -np.inf if rest < 1e-9 else query.data[at] @ word_part(t, left, np.asarray([rest]))[:, 0] + length_part(size[q], rest)
    return out


def inverse_document_frequency(counts):
    df = np.asarray((counts > 0).sum(0)).ravel()
    return np.log1p((counts.shape[0] - df + 0.5) / (df + 0.5))


def words_asked(counts, k3):
    """Weights of the words of a song read as a query: saturated frequency (k3 = 0: a word counts once) times rarity."""
    Q = counts.astype(np.float64).tocsr()
    Q.data = Q.data if np.isinf(k3) else (k3 + 1.0) * Q.data / (k3 + Q.data)
    return (Q @ sparse.diags(inverse_document_frequency(counts))).tocsr()


def bm25_artist(counts, labels, groups, weights, label_count, k1, b, k3):
    average = float(artist_counts(counts, labels, weights, label_count).sum(0).mean())
    return by_artist(counts, labels, groups, weights, label_count, words_asked(counts, k3),
                     lambda t, C, length: C * (k1 + 1.0) / (C + k1 * (1.0 - b + b * length / average)), lambda size, length: 0.0 * size)


def language_model(counts, labels, groups, weights, label_count, mu):
    p = np.asarray(counts.sum(0)).ravel() / counts.sum()
    return by_artist(counts, labels, groups, weights, label_count, counts.astype(np.float64).tocsr(),
                     lambda t, C, length: np.log1p(C / (mu * p[t])[:, None]), lambda size, length: size * np.log(mu / (mu + length)))


def bm25_songs(counts, k1, b, k3):
    """Songs x songs: the BM25 score of the column song, as a document, for the row song, as a query."""
    length = np.asarray(counts.sum(1)).ravel()
    D = counts.astype(np.float64).tocsr()
    row = np.repeat(np.arange(D.shape[0]), np.diff(D.indptr))
    D.data = D.data * (k1 + 1.0) / (D.data + k1 * (1.0 - b + b * length[row] / length.mean()))
    return np.asarray((words_asked(counts, k3) @ D.T).todense())


def votes_of_songs(B, labels, groups, weights, label_count, how):
    """An artist's score from the scores of the artist's songs: "sum", "mean" or "best"."""
    n = len(labels)
    W = np.zeros((n, label_count))
    W[np.arange(n), labels] = weights
    if how == "best":
        out = np.full((n, label_count), -np.inf)
        for l in range(label_count):
            m = np.flatnonzero(labels == l)
            out[:, l] = np.where(groups[None, m] != groups[:, None], B[:, m], -np.inf).max(1)
        return out
    credit, count = B @ W, np.tile(W.sum(0), (n, 1))
    for m in members_of(groups):
        for l in np.unique(labels[m]):
            own = m[labels[m] == l]
            credit[m, l] -= B[np.ix_(m, own)] @ weights[own]
            count[m, l] -= weights[own].sum()
    with np.errstate(invalid="ignore", divide="ignore"):
        out = credit / count if how == "mean" else credit
    return np.where(count < 1e-9, -np.inf, out)
