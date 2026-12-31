#!/usr/bin/env python3
"""Synthetic tests for src/competing_exemplars.py. No corpus is read.

    python tests/test_competing_exemplars.py
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from competing_exemplars import (  # noqa: E402
    HiddenTexts, author_scores, author_sums, compete, compete_with_crowd, crowd_inverse, even_weights, reciprocal_ranks,
    scores_of_the_known, shortened, strict_author_scores, unit_diagonal, zscore_rows)


def unit(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def corpus(shared, seed=0, authors=12, texts=9, features=400):
    """Authors with a weak signature, texts with noise, and `shared` strong patterns common to all."""
    rng = np.random.default_rng(seed)
    labels = np.repeat(np.arange(authors), texts)
    x = 0.45 * rng.normal(size=(authors, features))[labels] + rng.normal(size=(len(labels), features))
    if shared:
        x += 14.0 * np.abs(rng.normal(size=(len(labels), shared))) @ unit(rng.normal(size=(shared, features)))
    groups = np.arange(len(labels))
    groups[1], groups[10], groups[11] = 0, 9, 9                      # a duplicate pair, a cross-author triple
    x[1] = x[0] + 0.01 * rng.normal(size=features)
    _, groups = np.unique(groups, return_inverse=True)
    sizes = {}
    for g, l in zip(groups, labels):
        sizes[g, l] = sizes.get((g, l), 0) + 1
    weights = np.asarray([1.0 / sizes[g, l] for g, l in zip(groups, labels)])
    return unit(x), labels, groups, weights


def test_equals_ridge_whitening_in_the_full_space():
    x, *_ = corpus(2)
    lam = 0.7
    precision = np.linalg.inv(x.T @ x + lam * np.eye(x.shape[1]))
    np.testing.assert_allclose(compete(x @ x.T, lam), unit_diagonal(x @ precision @ x.T), atol=1e-8)


def test_the_credit_is_the_coefficient_in_the_rebuild_from_all_other_texts():
    x, *_ = corpus(1)
    lam = 1.0
    S, M = compete(x @ x.T, lam), crowd_inverse(x @ x.T, lam)
    np.testing.assert_allclose(np.diag(S), 1.0)
    s = np.sqrt(1.0 - lam * np.diag(M))
    for i in (0, 7, 30):
        rest = np.flatnonzero(np.arange(len(x)) != i)
        b = np.linalg.solve(x[rest] @ x[rest].T + lam * np.eye(len(rest)), x[rest] @ x[i])   # rebuild text i from the others
        np.testing.assert_allclose(S[i, rest] * s[i] * s[rest] / (lam * M[i, i]), b, atol=1e-9)


def test_a_crowd_of_all_texts_is_the_same_as_no_crowd_given():
    x, *_ = corpus(2)
    K = x @ x.T
    np.testing.assert_allclose(compete_with_crowd(K, np.arange(len(K)), 1.0), compete(K, 1.0), atol=1e-8)


def test_a_separate_crowd_is_a_ridge_prediction_residual():
    x, *_ = corpus(2)
    r = np.arange(0, 60)
    K = x @ x.T
    residual_gram = K - K[:, r] @ np.linalg.solve(K[np.ix_(r, r)] + np.eye(60), K[r])
    np.testing.assert_allclose(compete_with_crowd(K, r, 1.0), unit_diagonal(residual_gram), atol=1e-9)


def test_author_scores_match_the_definition():
    x, labels, groups, weights = corpus(2)
    S = compete(x @ x.T)
    got = author_scores(S, labels, groups, weights, 12)
    for q in (0, 1, 9, 10, 11, 40, 107):
        for l in range(12):
            m = np.flatnonzero((labels == l) & (groups != groups[q]))
            a = weights[m]
            want = float(S[q, m] @ a) / np.sqrt(a @ S[np.ix_(m, m)] @ a)
            assert abs(got[q, l] - want) < 1e-9, (q, l)
    credit, square, count = author_sums(S, labels, groups, weights, 12, queries=np.array([9, 40]))
    m = np.flatnonzero((labels == 1) & (groups != groups[9]))
    assert abs(credit[0, 1] - S[9, m] @ weights[m]) < 1e-9 and abs(square[0, 1] - weights[m] @ S[np.ix_(m, m)] @ weights[m]) < 1e-9
    assert abs(count[0, 1] - weights[m].sum()) < 1e-12


def test_strict_scores_equal_a_fresh_inverse_without_the_group():
    x, labels, groups, weights = corpus(3)
    K, lam = x @ x.T, 1.0
    got = strict_author_scores(crowd_inverse(K, lam), lam, labels, groups, weights, 12)
    for q in (0, 1, 9, 10, 11, 55):
        keep = np.flatnonzero(groups != groups[q])
        precision = np.linalg.inv(x[keep].T @ x[keep] + lam * np.eye(x.shape[1]))
        z = x @ np.linalg.cholesky(precision)
        z[keep] = unit(z[keep])
        for l in range(12):
            m = keep[labels[keep] == l]
            p = weights[m] @ z[m]
            want = float(z[q] @ p) / np.linalg.norm(p)
            # the query is not rescaled, which cannot change its ranking
            assert abs(got[q, l] / got[q, 0] - want / (z[q] @ (weights[k0(labels, keep, 0)] @ z[k0(labels, keep, 0)])
                                                         / np.linalg.norm(weights[k0(labels, keep, 0)] @ z[k0(labels, keep, 0)]))) < 1e-6


def k0(labels, keep, l):
    return keep[labels[keep] == l]


def mrr(S, labels, groups, weights):
    return float(reciprocal_ranks(author_scores(S, labels, groups, weights, 12), labels).mean())


def test_helps_when_the_crowd_shares_patterns_and_does_no_harm_when_it_does_not():
    with_crowd, without = [], []
    for seed in range(4):
        x, labels, groups, weights = corpus(6, seed)
        K = x @ x.T
        with_crowd.append(mrr(compete(K), labels, groups, weights) - mrr(K, labels, groups, weights))
        x, labels, groups, weights = corpus(0, seed)
        K = x @ x.T
        without.append(mrr(compete(K), labels, groups, weights) - mrr(K, labels, groups, weights))
    assert min(with_crowd) > 0.05, with_crowd
    assert np.mean(without) > -0.05, without


def test_the_whole_method_in_four_lines():
    """The listing printed in the article: X holds the known texts, W[j, a] is one if author a wrote text j and zero otherwise, Q
    holds the texts in question. The same scores as the functions used for the results, up to a factor for every text in Q."""
    x, labels, groups, weights = corpus(2)
    unknown = np.isin(np.arange(len(x)), np.arange(4, len(x), 9))          # one text of every author, none has a near-copy
    X, Q, W = x[~unknown], x[unknown], np.eye(12)[labels[~unknown]]

    M = np.linalg.inv(X @ X.T + np.eye(len(X)))                            # rebuild
    W = W / np.sqrt(1 - M.diagonal())[:, None]                             # credit
    length = np.sqrt(np.sum(W * (W - M @ W), axis=0))                      # fair share
    score = Q @ X.T @ M @ W / length

    known, q, one, alone = np.flatnonzero(~unknown), np.flatnonzero(unknown), np.ones(len(x)), np.arange(len(x))
    want = author_scores(compete_with_crowd(x @ x.T, known), labels, alone, one, 12, queries=q, support=~unknown)
    np.testing.assert_allclose(score / score[:, :1], want / want[:, :1], atol=1e-8)
    np.testing.assert_allclose(scores_of_the_known(x @ x.T, known, labels, alone, one, 12, q), want, atol=1e-9)


def test_only_the_known_texts_compete():
    """scores_of_the_known and HiddenTexts.without equal the plain functions on a corpus without the silent texts."""
    x, labels, groups, weights = corpus(3)
    K, rng = x @ x.T, np.random.default_rng(5)
    known = np.flatnonzero((groups % 4 != 1) & (labels != 7) & (np.arange(len(x)) != 10))
    assert np.isin([9, 11], known).all() and groups[9] == groups[10] == groups[11]
    for lam in (1.0, 0.3):
        for q in (np.flatnonzero(groups % 4 == 1), np.r_[known[:3], 10, 9]):     # 9, 10 and 11 are near-copies, 9 and 11 are known
            want = author_scores(compete_with_crowd(K, known, lam), labels, groups, weights, 12, queries=q, support=np.isin(np.arange(len(x)), known))
            got = scores_of_the_known(K, known, labels, groups, weights, 12, q, lam)
            np.testing.assert_allclose(got, want, atol=1e-9)
            assert np.all(np.isneginf(got[:, 7]))
    hiding = HiddenTexts(crowd_inverse(K), 1.0, labels, groups, weights, 12)
    for i in (2, 20, 77):
        hidden = np.setdiff1d(rng.choice(len(x), 40, replace=False), np.flatnonzero(groups == groups[i]))
        rest = np.setdiff1d(np.arange(len(x)), hidden)
        want = author_scores(compete(K[np.ix_(rest, rest)]), labels[rest], groups[rest], weights[rest], 12, queries=[int(np.searchsorted(rest, i))])[0]
        np.testing.assert_allclose(hiding.without(i, hidden), want, atol=1e-9)


def test_silent_texts_by_the_authors_take_credit():
    """Twelve authors are known from three texts each. Five more texts of everybody that are not known to be theirs do harm in the
    crowd, compared with as many texts by strangers, whatever the texts share."""
    lead, found = [], []
    for shared in (0, 4):
        for seed in range(4):
            x, labels, _, _ = corpus(shared, seed, authors=24)
            K, one, alone, place = x @ x.T, np.ones(len(x)), np.arange(len(x)), np.arange(len(x)) % 9
            ours, rest = labels < 12, place > 3
            q, known = np.flatnonzero(ours & (place == 0)), ours & (place >= 1) & (place <= 3)
            silent, strangers = (author_scores(compete_with_crowd(K, np.flatnonzero(known | crowd)), np.minimum(labels, 12), alone, one, 13, queries=q,
                                               support=known)[:, :12] for crowd in (ours & rest, ~ours & rest))
            at = np.arange(len(q)), labels[q]
            lead.append(float((zscore_rows(strangers)[at] - zscore_rows(silent)[at]).mean()))
            found.append(float((reciprocal_ranks(strangers, labels[q]) - reciprocal_ranks(silent, labels[q])).mean()))
    assert min(lead) > 0, lead
    assert np.mean(found) > 0.01, found


def test_an_even_crowd_is_a_rebuild_in_which_prolific_authors_pay_more():
    """compete(shortened(K, count)) are the credits when the coefficient b_j costs lam b_j^2 / count_j."""
    x, labels, _, _ = corpus(2)
    lam, n = 0.7, len(x)
    labels = np.minimum(labels, 8)                                       # eight authors with 9 texts, one with 36
    count, K = even_weights(labels), x @ x.T
    np.testing.assert_allclose(np.unique(count), [0.25, 1.0])
    S = np.zeros((n, n))                                                 # the crowd rebuilds text i; S_ij: text j times what is left of i
    for i in range(n):
        b = np.linalg.solve(K + lam * np.diag(1.0 / count), K[:, i])
        S[i] = (x[i] - b @ x) @ x.T
    np.testing.assert_allclose(compete(shortened(K, count), lam), unit_diagonal(S), atol=1e-8)
    alone, one, asked, known = np.arange(n), np.ones(n), np.arange(0, n, 3), np.setdiff1d(np.arange(n), np.arange(0, n, 3))
    P = np.linalg.inv(K[np.ix_(known, known)] + lam * np.diag(1.0 / even_weights(labels[known])))
    want = author_scores(unit_diagonal(K - K[:, known] @ P @ K[known]), labels, alone, one, 9, queries=asked, support=~np.isin(alone, asked))
    np.testing.assert_allclose(scores_of_the_known(K, known, labels, alone, one, 9, asked, lam, even=True), want, atol=1e-9)
    np.testing.assert_allclose(even_weights(np.repeat(np.arange(5), 7)), 1.0)       # equal catalogues: nothing changes


def test_an_authors_own_texts_compete_and_an_even_crowd_keeps_this_in_bounds():
    """Two texts by one author have the similarity a, others none. The score of the right author, known from k texts that count f
    each, is then exactly a sqrt(k l / ((ka + e)(ka + e + l)) / own) with l = lam / f. In the crowd as it is, what the author
    earns before the division by the text's own part falls beyond sqrt(e(e + lam)) / a texts; in an even crowd it never does."""
    a, lam, others = 0.05, 1.0, 10
    e = 1.0 - a

    def earned(k, f):
        return a * np.sqrt(k * (lam / f) / ((k * a + e) * (k * a + e + lam / f)))
    sizes = (1, 5, 10, 27, 60, 200)
    for even in (False, True):
        for k in sizes:
            labels = np.r_[0, np.zeros(k, int), np.repeat(np.arange(1, 8), others)]
            K = np.where(labels[:, None] == labels[None, :], a, 0.0) + e * np.eye(len(labels))
            f = min(1.0, others / k) if even else 1.0
            own = 1.0 - k * a ** 2 / (k * a + e + lam / f)
            got = scores_of_the_known(K, np.arange(1, len(labels)), labels, np.arange(len(labels)), np.ones(len(labels)), 8, np.array([0]), lam, even)[0]
            np.testing.assert_allclose(got[0], earned(k, f) / np.sqrt(own), atol=1e-10)
            np.testing.assert_allclose(got[1:], 0.0, atol=1e-10)
    k = np.arange(1, 2000)
    assert abs(k[earned(k, 1.0).argmax()] - np.sqrt(e * (e + lam)) / a) <= 1
    assert np.all(np.diff(earned(k, np.minimum(1.0, others / k))) > 0)


def test_the_crowd_formula_is_the_woodbury_identity():
    x, *_ = corpus(2)
    r, lam = np.arange(0, 60), 0.7
    metric = np.linalg.inv(np.eye(x.shape[1]) + x[r].T @ x[r] / lam)
    np.testing.assert_allclose(compete_with_crowd(x @ x.T, r, lam), unit_diagonal(x @ metric @ x.T), atol=1e-8)
    left = x - x[:, :] @ x[r].T @ np.linalg.inv(x[r] @ x[r].T + lam * np.eye(len(r))) @ x[r]      # what the crowd leaves of a text
    np.testing.assert_allclose(compete_with_crowd(x @ x.T, r, lam), unit_diagonal(left @ x.T), atol=1e-8)


def test_the_competition_does_not_depend_on_the_order_of_the_texts():
    x, *_ = corpus(2)
    p = np.random.default_rng(1).permutation(len(x))
    S = compete(x @ x.T)
    np.testing.assert_allclose(compete(x[p] @ x[p].T), S[np.ix_(p, p)], atol=1e-9)


def test_an_author_without_texts_scores_minus_infinity():
    x, labels, groups, weights = corpus(0)
    support = labels != 3
    s = author_scores(compete(x @ x.T), labels, groups, weights, 12, support=support)
    assert np.all(np.isneginf(s[:, 3])) and np.all(np.isfinite(np.delete(s, 3, axis=1)))
    z = zscore_rows(s)
    assert np.all(np.isneginf(z[:, 3]))
    np.testing.assert_allclose(np.delete(z, 3, axis=1).mean(1), 0, atol=1e-12)


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
