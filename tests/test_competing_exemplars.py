#!/usr/bin/env python3
"""Synthetic tests for src/competing_exemplars.py. No corpus is read.

    python tests/test_competing_exemplars.py
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from competing_exemplars import (  # noqa: E402
    author_scores, author_sums, compete, compete_with_crowd, crowd_inverse, reciprocal_ranks, strict_author_scores,
    unit_diagonal, zscore_rows)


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
    """The listing printed in the article: X holds all texts, W[j, a] the weight of text j for author a, a row of zeros if the
    author is unknown. The same scores as the functions used for the results."""
    X, labels, groups, weights = corpus(2)
    unknown = np.isin(np.arange(len(X)), np.arange(4, len(X), 9))          # one text of every author, none has a near-copy
    W = np.zeros((len(X), 12))
    W[np.arange(len(X)), labels] = np.where(unknown, 0.0, weights)

    K = X @ X.T                                                            # cosines of all texts
    S = np.eye(len(K)) - np.linalg.inv(K + np.eye(len(K)))                 # rebuild and credit
    S = S / np.sqrt(np.outer(S.diagonal(), S.diagonal()))
    score = S @ W / np.sqrt(np.sum(W * (S @ W), axis=0))                   # fair share

    want = author_scores(compete(K), labels, np.arange(len(X)), np.where(unknown, 0.0, weights), 12, queries=np.flatnonzero(unknown))
    np.testing.assert_allclose(score[unknown], want, atol=1e-9)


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
