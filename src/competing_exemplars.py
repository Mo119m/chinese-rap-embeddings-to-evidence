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

Who competes? The texts that may speak for their authors, and texts by strangers if wanted. A silent text by a candidate, one
that is to be attributed as well or is left out on purpose, should stay outside: it is as good a source for the text in question
as the known texts of the same author, takes its share of the credit from them, and this credit is lost. Texts by strangers
show just as well what all texts share, without this price. Whether the text in question itself takes part makes hardly any
difference (strict_author_scores).

An even crowd. Whoever wrote a large part of the crowd sees personal habits treated as common property: an author's own texts
compete with each other, and from some number of texts on the score of the right author falls with every further one. It does
not matter where most authors have a similar number of texts, as in the lyrics; it does where a few have hundreds. There no
author should weigh more in the crowd than the author in the middle: a text by an author with m texts counts min(1, median / m)
(even_weights). In the rebuild this makes its coefficient the more expensive the more texts its author has. In practice
the vector of the text is made shorter before the competition (shortened); nothing else changes. Only known texts are counted.
Where every text of a collection is attributed in turn and all others are known, every text in question has limits of its own
(scores_with_an_even_crowd): its author's other texts are counted, it is not, and in the crowd it counts one, whoever wrote it.

Steps 1 and 2 read no name (an even crowd needs to know how many texts belong together, no more): nothing is trained, and no
list of words and no number of dimensions is chosen. lam = 1, the average strength of a pattern among texts of unit length, is
used everywhere.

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
from scipy import sparse
from scipy.linalg import cho_factor, cho_solve


PORTION = 400                                            # texts in question scored at a time in an even crowd


# ------------------------------------------------------------------ steps 1 and 2: rebuild and credit
def crowd_inverse(K: np.ndarray, lam: float = 1.0) -> np.ndarray:
    """(K + lam I)^-1, symmetric, in float64. Besides K no more than two matrices of its size exist at a time."""
    A = np.array(K, dtype=np.float64, order="F")
    del K                                                # gone at once if the caller does not hold it
    A[np.diag_indices_from(A)] += lam
    M = cho_solve(cho_factor(A, lower=True, overwrite_a=True, check_finite=False),
                  np.eye(len(A), order="F"), overwrite_b=True, check_finite=False)
    del A
    M += M.T
    M /= 2.0
    return M


def unit_diagonal(S: np.ndarray) -> np.ndarray:
    s = np.sqrt(np.maximum(np.diag(S), 1e-12))
    return S / s[:, None] / s[None, :]


def compete(K: np.ndarray, lam: float = 1.0, M: np.ndarray | None = None) -> np.ndarray:
    """The credit of every text for every other text. K: cosine similarities between all texts."""
    S = -lam * (crowd_inverse(K, lam) if M is None else M)
    S[np.diag_indices_from(S)] += 1.0
    return unit_diagonal(S)


def even_weights(labels: np.ndarray) -> np.ndarray:
    """How much every text counts in an even crowd: no author weighs more than the author with the median number of texts."""
    size = np.bincount(labels)
    return np.minimum(1.0, np.median(size[size > 0]) / size[labels])


def shortened(K: np.ndarray, count: np.ndarray) -> np.ndarray:
    """The similarities after every text's vector has been multiplied by the square root of `count`.

    compete(shortened(K, count)) are the credits of a rebuild in which the coefficient b_j costs lam b_j^2 / count_j, that is
    K - K V (V K V + lam I)^-1 V K with V = diag(sqrt(count)), scaled to one: the lengths themselves drop out in the scaling."""
    v = np.sqrt(np.asarray(count, dtype=K.dtype))
    return K * v[:, None] * v[None, :]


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


def scores_of_the_known(K: np.ndarray, known: np.ndarray, labels: np.ndarray, group_ids: np.ndarray, weights: np.ndarray,
                        label_count: int, queries: np.ndarray, lam: float = 1.0, even: bool = False) -> np.ndarray:
    """The three steps when only the texts `known` compete and speak; `even`: they form an even crowd (even_weights).

    The same values as author_scores(compete_with_crowd(K, known, lam), ..., support=known), with less memory. A known text that
    shares a leakage group with a query stays in the crowd but does not speak."""
    known, queries = np.asarray(known), np.asarray(queries)
    v = np.sqrt(even_weights(labels[known])) if even else np.ones(len(known))
    M = crowd_inverse(K[np.ix_(known, known)] * v[:, None] * v[None, :], lam)
    W = np.zeros((len(known), label_count))
    W[np.arange(len(known)), labels[known]] = weights[known] / np.sqrt(np.maximum(1.0 - lam * np.diag(M), 1e-12))

    def scored(q, W, MW):
        square, there = (W * W).sum(0) - lam * (W * MW).sum(0), W.any(0)
        x = np.asarray(K[np.ix_(q, known)], dtype=np.float64) * v
        own = np.asarray([K[i, i] for i in q], dtype=np.float64) - np.einsum("qi,qi->q", x @ M, x)
        out = np.sqrt(lam) * (x @ MW) / np.sqrt(np.maximum(square, 1e-12))[None, :] / np.sqrt(np.maximum(own, 1e-12))[:, None]
        out[:, ~there] = -np.inf
        return out
    MW, out = M @ W, np.zeros((len(queries), label_count))
    for at in range(0, len(queries), 2000):
        out[at:at + 2000] = scored(queries[at:at + 2000], W, MW)
    for g in np.intersect1d(group_ids[queries], group_ids[known]):
        rows, near = np.flatnonzero(group_ids[queries] == g), np.flatnonzero(group_ids[known] == g)
        silent = W.copy()
        silent[near] = 0.0
        out[rows] = scored(queries[rows], silent, MW - M[:, near] @ W[near])
    return out


def limits_of_the_known(labels: np.ndarray, group_ids: np.ndarray, label_count: int, groups=None):
    """The limits of an even crowd for the texts of every leakage group (of the given ones), when all texts outside it are known.

    Returns {median number of known texts: {((author, known texts of this author), ...): [groups]}}. Only authors are named whose
    known texts count something else than they would if the group were known as well."""
    size, plans = np.bincount(labels, minlength=label_count), {}
    for g in members_of(group_ids) if groups is None else groups:
        left = size - np.bincount(labels[g], minlength=label_count)
        if not left.any():
            continue
        median = float(np.median(left[left > 0]))
        key = tuple((int(l), int(left[l])) for l in np.unique(labels[g]) if min(1.0, median / max(left[l], 1)) != min(1.0, median / size[l]))
        plans.setdefault(median, {}).setdefault(key, []).append(g)
    return plans


def scores_with_an_even_crowd(K: np.ndarray, labels: np.ndarray, group_ids: np.ndarray, weights: np.ndarray, label_count: int,
                              queries: np.ndarray | None = None, lam: float = 1.0, average_first: bool = False) -> np.ndarray:
    """author_scores in an even crowd, when every text is attributed in turn and all texts outside its leakage group are known.

    Nothing of the text in question but its words may enter its scores. So the limits are worked out without it: the number of known
    texts of every author and the median of these numbers are those of the texts outside its leakage group. The text in
    question and its near-copies take part, as in author_scores after compete, but with the weight one, whoever wrote them, and they do
    not speak. Credited to somebody else, a text gets the same scores (tests/test_competing_exemplars.py).

    average_first: the average text is subtracted from every vector before the rebuild, every text counted by its weight.

    Nothing is inverted anew for every text. Let P = (K + lam / count)^-1. New counts for the texts a change the diagonal by D, and P
    becomes P - P[:, a] (D^-1 + P[a, a])^-1 P[a, :]. Subtracting the average with the weights w = count changes P by
    - s s' / sum(s) + w w' / (lam sum(w)) with s = P 1."""
    queries = np.arange(len(labels)) if queries is None else np.asarray(queries)
    asked = np.isin(group_ids, group_ids[queries])
    n, L, size = len(labels), label_count, np.bincount(labels, minlength=label_count)
    by_author, out = [np.flatnonzero(labels == l) for l in range(L)], np.full((n, L), -np.inf)
    whose = sparse.csr_matrix((np.ones(n), (labels, np.arange(n))), shape=(L, n))

    def by_authors(x):                                                           # rows x texts -> rows x authors: sums over an author's texts
        return (whose @ x.T).T
    for median, plan in limits_of_the_known(labels, group_ids, L, [g for g in members_of(group_ids) if asked[g[0]]]).items():
        count = np.minimum(1.0, median / size[labels])
        v = np.sqrt(count)

        def weighted():
            A = np.array(K, dtype=np.float64)
            A *= v[:, None]
            A *= v[None, :]
            return A
        P = crowd_inverse(weighted(), lam)
        P *= v[:, None]
        P *= v[None, :]                                                          # (K + lam / count)^-1
        diagonal, blocks, total = np.diag(P).copy(), [P[np.ix_(b, b)] for b in by_author], P.sum(1)
        for key, those in plan.items():
            # the limits of this key: P becomes P - Pa' Q for all its groups
            new, a = count.copy(), np.concatenate([np.zeros(0, int), *(by_author[l] for l, _ in key)])
            for l, known in key:
                new[by_author[l]] = min(1.0, median / max(known, 1))
            Pa = P[a]
            Q = np.linalg.solve(np.diag(1.0 / (lam / new[a] - lam / count[a])) + Pa[:, a], Pa) if len(a) else Pa
            diag_key, total_key = diagonal - np.einsum("aj,aj->j", Pa, Q), total - Pa.T @ Q.sum(1)
            blocks_key = [B - Pa[:, b].T @ Q[:, b] for B, b in zip(blocks, by_author)] if len(a) else blocks
            at = 0
            while at < len(those):
                part, rows = [], 0
                while at < len(those) and (not part or rows + len(those[at]) <= PORTION):
                    part.append(those[at])
                    rows, at = rows + len(those[at]), at + 1
                t, which = np.concatenate(part), np.repeat(np.arange(len(part)), [len(g) for g in part])
                starts = np.flatnonzero(np.r_[True, which[1:] != which[:-1]])
                R = P[t] - Pa[:, t].T @ Q                                        # text in question x text
                # the texts of the group count one: P becomes P - R_g' C_g with C_g = D (1 + P_gg D)^-1 R_g
                C = np.zeros_like(R)
                for s, g in zip(starts, part):
                    D = lam - lam / new[g]
                    if D.any():
                        here = slice(s, s + len(g))
                        C[here] = D[:, None] * np.linalg.solve(np.eye(len(g)) + R[here][:, g] * D, R[here])
                omega = np.tile(new, (len(part), 1))
                omega[which, t] = 1.0
                changed = np.add.reduceat(R * C, starts, axis=0)
                diag = diag_key - changed
                new_rows = R.copy()
                for s, g in zip(starts, part):
                    here = slice(s, s + len(g))
                    new_rows[here] -= R[here][:, g] @ C[here]
                if average_first:
                    # subtracting the weighted average: P becomes P - s s' / (1's) + w w' / (lam sum w), with s = P 1
                    sums = total_key - np.add.reduceat(C * total_key[t][:, None], starts, axis=0)
                    sigma, mass = sums.sum(1), omega.sum(1)
                    diag = diag - sums ** 2 / sigma[:, None] + omega ** 2 / (lam * mass)[:, None]
                    new_rows += (-sums[which, t] / sigma[which])[:, None] * sums[which] + omega[which] / (lam * mass[which])[:, None]
                d = np.maximum(omega - lam * diag, 1e-12)
                U = weights / np.sqrt(d)
                there = by_authors(new_rows * U[which])
                square = np.stack([((U[:, b] @ B) * U[:, b]).sum(1) for B, b in zip(blocks_key, by_author)], 1)
                square -= np.add.reduceat(by_authors(R * U[which]) * by_authors(C * U[which]), starts, axis=0)
                if average_first:
                    square += by_authors(U * omega) ** 2 / (lam * mass)[:, None] - by_authors(U * sums) ** 2 / sigma[:, None]
                square = (by_authors(U ** 2 * omega) - lam * square)[which]
                credit = -lam * there
                for s, g in zip(starts, part):                                   # the leakage group does not speak
                    here = np.arange(s, s + len(g))
                    for l in np.unique(labels[g]):
                        near = here[labels[g] == l]
                        own, x = t[near], U[which[s], t[near]]
                        credit[here, l] += lam * new_rows[np.ix_(here, own)] @ x
                        square[here, l] -= (x ** 2).sum() - lam * (2.0 * x @ there[near, l] - x @ new_rows[np.ix_(near, own)] @ x)
                        if len(own) == size[l]:
                            credit[here, l] = -np.inf
                out[t] = credit / np.sqrt(np.maximum(square, 1e-12)) / np.sqrt(d[which, t])[:, None]
        del P, blocks
    out[:, size == 0] = -np.inf
    return out[queries]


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
        return self._scores(q, w, np.asarray(hidden, int))

    def without(self, q, hidden):
        """One row of scores: every author from all texts outside the leakage group of q that are not hidden."""
        w = np.where((self.groups[self.idx] == self.groups[q]) | np.isin(self.idx, hidden), 0.0, self.w)
        return self._scores(q, w, np.asarray(hidden, int))

    def _scores(self, q, w, H):
        M = self.M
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
