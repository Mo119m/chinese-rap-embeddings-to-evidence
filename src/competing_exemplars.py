#!/usr/bin/env python3
"""Competing exemplars: whose text is this, when every known text may claim it?

K holds the cosine similarities between all texts of a corpus, in any representation (words, runs of
characters, a neural embedding). Two texts can be close because one author wrote both, or because both
use what everybody in the corpus uses. Three steps separate the two:

  1. Rebuild.     Every text is rebuilt from all other texts at once (ridge regression, ridge lam). The
                  others compete: what many of them could supply is split among the many, what only a few
                  could supply goes to those few.
  2. Credit.      The credit of text j for text i is S_ij, with

                      S = I - lam (K + lam I)^-1        scaled so that a text earns 1 from itself.

                  Before the scaling, S_ij is the coefficient of j in the rebuild of i times a number that depends
                  on i alone.
  3. Fair share.  An author's score is the sum of the credits of the author's texts divided by the length
                  of that sum, sqrt(w' S w). Once strangers earn no credit, which steps 1 and 2 see to, the number of
                  an author's texts does not raise the score of a stranger's text.

Steps 1 and 2 read no name: nothing is trained, and no list of words and no number of dimensions is
chosen. lam = 1, the average strength of a pattern among texts of unit length, is used everywhere.

What it is equal to, checked in tests/test_competing_exemplars.py and tests/test_competing_exemplars_arms.py:
  * S is the cosine in the full feature space after dividing every direction by the square root of its strength
    plus lam (ridge whitening), so no singular value decomposition and no truncation is needed;
  * the credits before the scaling, simply added up, rank the authors exactly as a one-vs-rest ridge classifier
    trained on the authors' names without text i; the scaling and step 3 are what depart from that classifier;
  * with a separate crowd r, S = K_tt - K_tr (K_rr + lam I)^-1 K_rt; the crowd need not contain any candidate.

The formula of S is old (ridge regression; an unlabelled similarity in Ye et al. 2007 and Lu et al. 2012).
The cost is one inversion of an n x n matrix: seconds for several thousand texts on a laptop.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import cho_factor, cho_solve


# ------------------------------------------------------------------ steps 1 and 2: rebuild and credit
def crowd_inverse(K: np.ndarray, lam: float = 1.0) -> np.ndarray:
    """(K + lam I)^-1, symmetric, in float64."""
    A = np.array(K, dtype=np.float64)
    A[np.diag_indices_from(A)] += lam
    M = cho_solve(cho_factor(A, lower=True, overwrite_a=True, check_finite=False),
                  np.eye(len(A)), check_finite=False)
    return (M + M.T) / 2.0


def unit_diagonal(S: np.ndarray) -> np.ndarray:
    s = np.sqrt(np.maximum(np.diag(S), 1e-12))
    return S / s[:, None] / s[None, :]


def compete(K: np.ndarray, lam: float = 1.0, M: np.ndarray | None = None) -> np.ndarray:
    """The credit of every text for every other text. K: cosine similarities between all texts."""
    S = -lam * (crowd_inverse(K, lam) if M is None else M)
    S[np.diag_indices_from(S)] += 1.0
    return unit_diagonal(S)


def compete_with_crowd(K: np.ndarray, crowd: np.ndarray, lam: float = 1.0) -> np.ndarray:
    """The same with a chosen crowd: `crowd` indexes the rows of K that take part in the rebuild."""
    r = np.asarray(crowd)
    A = np.array(K[np.ix_(r, r)], dtype=np.float64)
    A[np.diag_indices_from(A)] += lam
    K_r = np.asarray(K[r], dtype=np.float64)
    S = np.asarray(K, dtype=np.float64) - K_r.T @ cho_solve(cho_factor(A, lower=True, check_finite=False), K_r,
                                                            check_finite=False)
    return unit_diagonal(S)


# ------------------------------------------------------------------ step 3: the authors
def members_of(group_ids: np.ndarray) -> list[np.ndarray]:
    order = np.argsort(group_ids, kind="stable")
    cuts = np.flatnonzero(np.diff(group_ids[order])) + 1
    return np.split(order, cuts)


def author_sums(S: np.ndarray, labels: np.ndarray, group_ids: np.ndarray, weights: np.ndarray,
                label_count: int, queries: np.ndarray | None = None, support: np.ndarray | None = None):
    """For every query and author, the query's leakage group left out: the summed credit w' S_q, the squared
    length of the author's sum w' S w, and the number of texts sum(w)."""
    n = len(labels)
    queries = np.arange(n) if queries is None else np.asarray(queries)
    w = np.where(np.ones(n, bool) if support is None else support, weights, 0.0).astype(np.float64)
    W = np.zeros((n, label_count))
    W[np.arange(n), labels] = w
    A = S @ W                                            # text x author: sum of w_j S_ij
    quad = np.einsum("il,il->l", W, A)                   # author: sum of w_i w_j S_ij
    mass = W.sum(0)
    credit, square, count = A[queries].copy(), np.tile(quad, (len(queries), 1)), np.tile(mass, (len(queries), 1))
    row_of = {int(q): r for r, q in enumerate(queries.tolist())}
    for m in members_of(group_ids):
        rows = [(row_of[int(q)], int(q)) for q in m if int(q) in row_of]
        if not rows:
            continue
        for l in np.unique(labels[m]):
            own = m[(labels[m] == l) & (w[m] > 0)]
            if not len(own):
                continue
            wo = w[own]
            new_quad = quad[l] - 2.0 * float(wo @ A[own, l]) + float(wo @ S[np.ix_(own, own)] @ wo)
            for r, q in rows:
                credit[r, l] -= float(S[q, own] @ wo)
                square[r, l] = new_quad
                count[r, l] = mass[l] - wo.sum()
    return credit, square, count


def author_scores(S: np.ndarray, labels: np.ndarray, group_ids: np.ndarray, weights: np.ndarray,
                  label_count: int, queries: np.ndarray | None = None, support: np.ndarray | None = None) -> np.ndarray:
    """Sum of the credits of an author's texts over the length of that sum, the query's leakage group left out.

    Given plain cosines instead of S this is the usual baseline, the cosine with the author's average text.
    `support` restricts the texts that may speak for an author. An author left without a text scores -inf.
    """
    credit, square, count = author_sums(S, labels, group_ids, weights, label_count, queries, support)
    scores = credit / np.sqrt(np.maximum(square, 1e-12))
    scores[count < 1e-9] = -np.inf
    return scores


def strict_author_scores(M: np.ndarray, lam: float, labels: np.ndarray, group_ids: np.ndarray,
                         weights: np.ndarray, label_count: int, queries: np.ndarray | None = None) -> np.ndarray:
    """The same with a crowd that never contains the query's own leakage group.

    M is the inverse for the whole corpus; removing a group g uses the block-inverse identity
    M(-g) = M - M[:, g] M[g, g]^-1 M[g, :], so nothing is inverted again.
    """
    n = len(labels)
    queries = np.arange(n) if queries is None else np.asarray(queries)
    row_of = {int(q): r for r, q in enumerate(queries.tolist())}
    by_label = [np.flatnonzero(labels == l) for l in range(label_count)]
    size = max(len(m) for m in by_label)
    pad = np.full((label_count, size), -1)
    for l, m in enumerate(by_label):
        pad[l, :len(m)] = m
    there = pad >= 0
    idx = np.where(there, pad, 0)
    blocks = M[idx[:, :, None], idx[:, None, :]] * (there[:, :, None] & there[:, None, :])
    w_pad = np.where(there, weights[idx], 0.0)
    diag = np.diag(M).copy()
    out = np.full((len(queries), label_count), -np.inf)
    for g in members_of(group_ids):
        rows = [(row_of[int(q)], j) for j, q in enumerate(g) if int(q) in row_of]
        if not rows:
            continue
        inv = np.linalg.inv(M[np.ix_(g, g)])
        Mg = M[g]                                        # |g| x n
        T = inv @ Mg                                     # |g| x n
        d = 1.0 - lam * (diag - np.einsum("gj,gj->j", Mg, T))      # new diagonal of S before rescaling
        inside = np.isin(idx, g) & there
        a = np.where(inside | ~there, 0.0, w_pad / np.sqrt(np.maximum(d[idx], 1e-12)))
        ok = a.sum(1) > 0
        Mg_pad, T_pad = Mg[:, idx], T[:, idx]            # |g| x L x size
        ma = np.einsum("glj,lj->gl", Mg_pad, a)
        ta = np.einsum("glj,lj->gl", T_pad, a)
        quad = np.einsum("lj,lj->l", a, a) - lam * (np.einsum("li,lij,lj->l", a, blocks, a, optimize=True)
                                                    - np.einsum("gl,gl->l", ma, ta))
        num = -np.einsum("glj,lj->gl", T_pad, a)         # x_q' (X'X + lam I)^-1 x_j without the group
        with np.errstate(invalid="ignore", divide="ignore"):
            sc = num / np.sqrt(np.maximum(quad, 1e-12))
        sc[:, ~ok] = -np.inf
        for r, j in rows:
            out[r] = sc[j]
    return out


class HiddenTexts:
    """Author scores for one text when some texts are hidden: they speak for nobody and leave the crowd as well.

    Uses the same block-inverse identity as strict_author_scores, so that nothing is inverted again:
    M(-H) = M - M[:, H] M[H, H]^-1 M[H, :].
    """

    def __init__(self, M, lam, labels, group_ids, weights, label_count):
        self.M, self.lam, self.groups, self.label_count = M, lam, group_ids, label_count
        by_label = [np.flatnonzero(labels == l) for l in range(label_count)]
        size = max(len(m) for m in by_label)
        pad = np.full((label_count, size), -1)
        for l, m in enumerate(by_label):
            pad[l, :len(m)] = m
        self.there, self.idx = pad >= 0, np.where(pad >= 0, pad, 0)
        self.blocks = M[self.idx[:, :, None], self.idx[:, None, :]] * (self.there[:, :, None] & self.there[:, None, :])
        self.w = np.where(self.there, weights[self.idx], 0.0)
        self.diag = np.diag(M).copy()

    def scores(self, q, author, known, hidden):
        """One row of scores: `author` is known from the texts `known` only, one vote each (none: -inf); every other author from
        all texts outside the leakage group of q. The same values as author_scores of a corpus without the hidden texts."""
        w = np.where(self.groups[self.idx] == self.groups[q], 0.0, self.w)
        w[author] = np.isin(self.idx[author], known) & self.there[author]
        M, H = self.M, np.asarray(hidden, int)
        Mh = M[H]                                                          # |H| x n
        T = np.linalg.solve(M[np.ix_(H, H)], Mh) if len(H) else Mh
        d = 1.0 - self.lam * (self.diag - np.einsum("hj,hj->j", Mh, T))    # the diagonal of S without the hidden texts
        a = w / np.sqrt(np.maximum(d[self.idx], 1e-12))
        row = (M[q] - M[q, H] @ T)[self.idx]
        quad = (a * a).sum(1) - self.lam * (np.einsum("li,lij,lj->l", a, self.blocks, a, optimize=True)
                                            - np.einsum("hl,hl->l", np.einsum("hlj,lj->hl", Mh[:, self.idx], a), np.einsum("hlj,lj->hl", T[:, self.idx], a)))
        with np.errstate(invalid="ignore", divide="ignore"):
            out = -self.lam * (row * a).sum(1) / np.sqrt(np.maximum(quad, 1e-12)) / np.sqrt(max(d[q], 1e-12))
        return np.where(w.sum(1) > 0, out, -np.inf)


# ------------------------------------------------------------------ reading a score matrix
def reciprocal_ranks(scores: np.ndarray, truth: np.ndarray) -> np.ndarray:
    own = scores[np.arange(len(truth)), truth][:, None]
    if np.isnan(scores).any():
        raise ValueError("a text has no score for some author")
    rank = 1.0 + (scores > own).sum(1) + ((scores == own).sum(1) - 1) / 2.0
    return 1.0 / rank


def zscore_rows(scores: np.ndarray) -> np.ndarray:
    x = np.where(np.isfinite(scores), scores, np.nan)
    return np.where(np.isfinite(scores), (x - np.nanmean(x, 1, keepdims=True)) / np.nanstd(x, 1, keepdims=True), -np.inf)
