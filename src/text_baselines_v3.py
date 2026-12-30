#!/usr/bin/env python3
"""Rules a reader would expect next to a cosine: two direct cures of its size effect, and three rules of text retrieval.

  noise-corrected average   The average of k songs has the squared length |m|^2 + e/k, where e is what a single song has of
                            its own. The cosine divides by all of it; here e/k is taken off first, never more than a
                            chosen share of |m|^2. e is one number for the corpus, one minus the mean similarity of two songs
                            by one artist.
  Z-norm                    Every artist's scores are standardised by the scores of songs by OTHER artists, taken from the
                            other folds (Auckenthaler et al. 2000): whoever is close to everybody is no longer favoured.
  BM25, artist as one text  All songs of an artist read as one document (Robertson and Zaragoza 2009).
  BM25, song by song        BM25 scores of the artist's songs, added up, averaged, or the best one: the vote of the documents
                            in expert finding (Macdonald and Ounis 2006).
  language model            One word distribution per artist, smoothed with that of the corpus (Dirichlet; Balog et al. 2006).

All of them leave the leakage group of the song to be attributed out of what is known about an artist. Settings are
chosen by the caller.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy import sparse

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from competing_exemplars import members_of  # noqa: E402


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


def noise_corrected(credit, square, count, own_part, at_most):
    """Summed similarity over the length of the sum without the part that single songs add to it."""
    length2 = np.maximum(square - own_part * count, (1.0 - at_most) * square)
    out = credit / np.sqrt(np.maximum(length2, 1e-12))
    out[count < 1e-9] = -np.inf
    return out


def z_norm(scores, labels, fold):
    """Every artist's scores standardised by the scores of the songs of other artists outside the song's own fold."""
    out = np.empty_like(scores)
    finite = np.isfinite(scores)
    for k in np.unique(fold):
        q, cohort = fold == k, fold != k
        for l in range(scores.shape[1]):
            x = scores[cohort & (labels != l) & finite[:, l], l]
            out[q, l] = (scores[q, l] - x.mean()) / x.std()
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
