#!/usr/bin/env python3
"""Synthetic tests for the analyses of competing exemplars: every helper against its definition written out.

No corpus is read; all texts and vectors are made up here.

    CHINESE_RAP_CORPUS=v3 python tests/test_competing_exemplars_arms.py
"""

import json
import os
import sys
from pathlib import Path

import numpy as np
from scipy import sparse

os.environ.setdefault("CHINESE_RAP_CORPUS", "v3")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "src"))

from competing_exemplars import (  # noqa: E402
    HiddenTexts, author_scores, author_sums, compete, compete_with_crowd, crowd_inverse, even_weights, reciprocal_ranks, shortened,
    unit_diagonal, zscore_rows)
from competing_exemplars_absent_v3 import FALSE_ALARMS, OpenList, evidence, resamples  # noqa: E402
from competing_exemplars_anatomy_v3 import between_share  # noqa: E402
from competing_exemplars_controls_v3 import (  # noqa: E402
    JGAAP_RIDGE, correspondence, cosine_delta, each_feature_on_its_own, jgaap_mahalanobis, partial_correlation, patterns, rebuilt)
from competing_exemplars_models_v3 import ARTIST_RIDGE, LEAN, NEAREST, RHO, artist_scores, split_into_centres  # noqa: E402
from competing_exemplars_robustness_v3 import (  # noqa: E402
    GUEST, average_without, competition_of_the_kept, kept_songs, shared_passages, units)
import competing_exemplars_controls_v3 as controls  # noqa: E402
import competing_exemplars_second_program as second  # noqa: E402
from competing_exemplars_size_v3 import (  # noqa: E402
    among_the_wrong, even_crowd, log_odds_curve, move_together, predicted, shrink_factor, three_numbers)
from competing_exemplars_trained_v3 import (  # noqa: E402
    choose, feature_sampling, fit_logistic, fit_reader, fit_svm, fit_svm_on_similarities, reader_features, ridge_classifier, within_artist_whitening)
from competing_exemplars_v3 import (  # noqa: E402
    above, character_vectors, compare, extra_gain_of_small_catalogues, song_means, word_vectors, wrong_authors_by_size)
from competing_exemplars_witnesses_v3 import Witnesses, expected_lead, observed_lead, worth  # noqa: E402
from embed_as_sung_v3 import pieces, read_all  # noqa: E402
from lyrics_as_sung_v3 import run_together  # noqa: E402
from test_competing_exemplars import corpus, one_inversion_for_every_text, uneven, unit  # noqa: E402
from text_baselines_v3 import (  # noqa: E402
    bm25_artist, bm25_songs, language_model, noise_corrected, normalised, own_part_of_a_song, votes_of_songs)

AUTHORS = 12


def cosine(a, b):
    return float(a @ b / np.linalg.norm(a) / np.linalg.norm(b))


# ------------------------------------------------------------------ models of an artist
def test_every_artist_model_equals_its_definition():
    x, labels, groups, weights = corpus(2)
    S = x @ x.T
    queries, support = np.arange(0, len(x), 7), np.setdiff1d(np.arange(len(x)), np.arange(0, len(x), 7))
    got = artist_scores(S, queries, support, labels, weights, AUTHORS)
    scale = S[np.ix_(queries, support)].std()
    for r, q in enumerate(queries[:6]):
        for l in range(AUTHORS):
            m = support[labels[support] == l]
            a = weights[m] / weights[m].sum()
            s = np.asarray([x[q] @ x[j] for j in m])
            mean = a @ x[m]
            assert abs(got["average"][r, l] - cosine(x[q], mean)) < 1e-10
            assert abs(got["nearest song"][r, l] - s.max()) < 1e-10
            for k in NEAREST:
                assert abs(got[f"nearest {k}"][r, l] - np.sort(s)[::-1][:k].mean()) < 1e-10
            for b in LEAN:
                e = a * np.exp(b * s / scale)
                assert abs(got[f"weighted {b:g}"][r, l] - cosine(x[q], e @ x[m])) < 1e-9
            for rho in RHO:                                               # genre -> artist -> song, normal at each level
                k = 1.0 / (a ** 2).sum()
                pull = k * rho / (k * rho + 1 - rho)                      # how far the artist's average is believed
                spread = (1 - rho) + rho * (1 - rho) / (k * rho + 1 - rho)
                expect = -np.log(spread) - ((x[q] - pull * mean) ** 2).sum() / spread
                assert abs(got[f"hierarchy {rho:g}"][r, l] - expect) < 1e-9
    means = unit(np.stack([weights[m] @ x[m] for m in (support[labels[support] == l] for l in range(AUTHORS))]))
    both = np.vstack([x[queries], means])                                 # the artists' averages are the crowd
    for ridge in ARTIST_RIDGE:
        S2 = compete_with_crowd(both @ both.T, np.arange(len(queries), len(both)), ridge)[:len(queries), len(queries):]
        ours = got[f"artists compete {ridge:g}"]
        np.testing.assert_allclose(ours / np.linalg.norm(ours, axis=1, keepdims=True), S2 / np.linalg.norm(S2, axis=1, keepdims=True), atol=1e-8)


def test_several_centres_find_artists_with_two_styles():
    rng = np.random.default_rng(0)
    styles = rng.normal(size=(4, 2, 200))                                 # four artists, two unrelated styles each
    labels, style = np.repeat(np.arange(4), 24), np.tile([0, 1], 48)
    x = unit(styles[labels, style] + rng.normal(size=(96, 200)))
    A, weights = x @ x.T, np.ones(96)
    for l in range(4):
        m = np.flatnonzero(labels == l)
        part = split_into_centres(A[np.ix_(m, m)], weights[m], 2, np.random.default_rng(l))
        assert len(set(zip(part.tolist(), style[m].tolist()))) == 2       # the two clusters are the two styles
    queries, support = np.arange(0, 96, 5), np.setdiff1d(np.arange(96), np.arange(0, 96, 5))
    got = artist_scores(A, queries, support, labels, weights, 4)
    for r, q in enumerate(queries):
        for l in range(4):
            here = support[labels[support] == l]
            assert abs(got["centres 2"][r, l] - max(cosine(x[q], x[here[style[here] == k]].sum(0)) for k in (0, 1))) < 1e-10
    few = np.concatenate([support[labels[support] == l][:9] for l in range(4)])       # nine songs are too few for two centres
    got = artist_scores(A, queries, few, labels, weights, 4)
    np.testing.assert_allclose(got["centres 4"], got["average"], atol=1e-12)


def test_leaving_out_the_closest_in_topic():
    x, labels, groups, weights = corpus(2)
    n = len(x)
    S, topic = x @ x.T, np.random.default_rng(3).normal(size=(n, n))
    q = np.array([0, 1, 9, 10, 40])
    keep = kept_songs(topic, 0.5, labels, groups, q, AUTHORS)
    gone = np.ones((n, n), bool)
    gone[q] = ~keep
    got = average_without(S, gone, labels, groups, weights, AUTHORS, q)
    after = competition_of_the_kept(S, keep, labels, weights, AUTHORS, q, device="cpu")
    for r, i in enumerate(q):
        left = []
        for l in range(AUTHORS):
            m = np.flatnonzero((labels == l) & (groups != groups[i]))
            m = m[np.argsort(-topic[i, m])][int(np.floor(0.5 * len(m))):]
            left.extend(m)
            assert abs(got[r, l] - cosine(x[i], weights[m] @ x[m])) < 1e-10
        assert np.array_equal(np.flatnonzero(keep[r]), np.sort(left))
        want = author_scores(compete_with_crowd(S, np.sort(left)), labels, np.arange(n), weights, AUTHORS, queries=[i], support=np.isin(np.arange(n), left))[0]
        np.testing.assert_allclose(after[r] / after[r, 0], want / want[0], atol=2e-4)    # only the songs kept compete and speak
    everything = kept_songs(topic, 0.0, labels, groups, np.arange(n), AUTHORS)
    np.testing.assert_array_equal(everything, groups[:, None] != groups[None, :])


# ------------------------------------------------------------------ other corrections
def test_patterns_and_the_ridge_as_a_weight_on_patterns():
    x, *_ = corpus(3)
    K = x @ x.T
    v, U = patterns(K)
    assert np.all(np.diff(v) <= 1e-9)
    np.testing.assert_allclose((U * v) @ U.T, K, atol=1e-7)
    np.testing.assert_allclose(rebuilt(v, U, v / (v + 0.7)), compete(K, 0.7), atol=1e-7)


def test_cosine_delta_is_the_cosine_of_standardised_frequencies():
    rng = np.random.default_rng(1)
    counts = rng.poisson(0.6, size=(40, 90))
    counts[:, 0] += 1
    f = counts / counts.sum(1, keepdims=True)
    for m in (20, None):
        pick = np.flatnonzero((counts > 0).sum(0) >= 2) if m is None else np.argsort(-counts.sum(0), kind="stable")[:m]
        z = (f[:, pick] - f[:, pick].mean(0)) / f[:, pick].std(0)
        np.testing.assert_allclose(cosine_delta(sparse.csr_matrix(counts, dtype=float), m), unit(z) @ unit(z).T, atol=1e-8)


def test_features_on_their_own_and_the_partial_correlation():
    x, *_ = corpus(2)
    want = unit(x / np.sqrt((x ** 2).sum(0) + 1.0))
    np.testing.assert_allclose(each_feature_on_its_own(x), want @ want.T, atol=1e-10)
    np.testing.assert_allclose(each_feature_on_its_own(sparse.csr_matrix(x)), want @ want.T, atol=1e-10)
    precision = np.linalg.inv(x @ x.T + np.eye(len(x)))
    d = np.sqrt(np.diag(precision))
    lam, K = 0.4, x @ x.T
    v, U = patterns(K)
    np.testing.assert_allclose(partial_correlation(None, lam, (U / (v + lam)) @ U.T), partial_correlation(K, lam), atol=1e-8)
    strength = (x ** 2).sum(0)
    np.testing.assert_allclose(each_feature_on_its_own(x, lam), unit(x / np.sqrt(strength + lam)) @ unit(x / np.sqrt(strength + lam)).T, atol=1e-10)
    P = partial_correlation(x @ x.T)
    off = ~np.eye(len(x), dtype=bool)
    np.testing.assert_allclose(P[off], (-precision / d[:, None] / d[None, :])[off], atol=1e-10)
    np.testing.assert_allclose(np.diag(P), 1.0)


def counts_of(seed, texts=40, words=90):
    counts = np.random.default_rng(seed).poisson(0.6, size=(texts, words))
    counts[:, 0] += 1
    counts[:, -1] = 0
    counts[3, -1] = 2                                                     # a word in one text only is left out
    return counts


def test_correspondence_analysis_against_its_definition():
    counts = counts_of(2)
    v, U = correspondence(sparse.csr_matrix(counts, dtype=float))
    P = counts[:, (counts > 0).sum(0) >= 2].astype(float)
    P /= P.sum()
    r, c = P.sum(1), P.sum(0)
    u, sv, _ = np.linalg.svd((P - np.outer(r, c)) / np.sqrt(np.outer(r, c)), full_matrices=False)
    for a in (0.5, 1.0):
        rows = unit(u[:, :12] * sv[:12] ** a / np.sqrt(r)[:, None])       # row coordinates, 12 dimensions, exponent a
        np.testing.assert_allclose(rebuilt(v, U, np.where(np.arange(len(v)) < 12, np.maximum(v, 1e-15) ** a, 0.0)), rows @ rows.T, atol=1e-7)


def test_jgaap_mahalanobis_against_the_word_by_word_covariance():
    counts = counts_of(4, texts=36, words=60)
    labels, groups = np.repeat(np.arange(6), 6), np.arange(36)
    pick = (counts > 0).sum(0) >= 2
    f = (counts / counts.sum(1, keepdims=True))[:, pick]
    centred = f - f.mean(0)
    inverse = np.linalg.inv(centred.T @ centred / (pick.sum() - 1) + JGAAP_RIDGE * np.eye(pick.sum()))
    got = jgaap_mahalanobis(sparse.csr_matrix(counts, dtype=float), labels, groups, np.ones(36), 6)
    want = np.zeros((36, 6))
    for q in range(36):
        for l in range(6):
            d = f[q] - f[(labels == l) & (np.arange(36) != q)].mean(0)
            want[q, l] = -d @ inverse @ d
    ratio = got / want                                                    # equal up to one constant for all
    np.testing.assert_allclose(ratio, ratio[0, 0], rtol=1e-6)


# ------------------------------------------------------------------ cures of the size effect, text retrieval
def test_noise_correction():
    x, labels, groups, weights = corpus(2)
    S = x @ x.T
    sums = author_sums(S, labels, groups, weights, AUTHORS)
    e = own_part_of_a_song(S, labels, groups, np.arange(len(x)))
    means = []
    for l in range(AUTHORS):
        m = np.flatnonzero(labels == l)
        means.append(np.mean([S[i, j] for i in m for j in m if groups[i] != groups[j]]))
    assert abs(e - (1 - np.mean(means))) < 1e-12
    np.testing.assert_allclose(noise_corrected(*sums, 0.0, 0.9), author_scores(S, labels, groups, weights, AUTHORS), atol=1e-12)
    got = noise_corrected(*sums, e, 0.5)
    for q in (0, 9, 33):
        for l in range(AUTHORS):
            m = np.flatnonzero((labels == l) & (groups != groups[q]))
            w = weights[m]
            length2 = w @ S[np.ix_(m, m)] @ w
            assert abs(got[q, l] - w @ S[q, m] / np.sqrt(max(length2 - e * w.sum(), 0.5 * length2))) < 1e-10


def test_z_norm_csls_and_mutual_proximity_meet_every_artist_without_the_song():
    x, labels, groups, weights = corpus(2)
    S, fold, n = x @ x.T, groups % 5, len(x)
    plain = author_scores(S, labels, groups, weights, AUTHORS)
    got = normalised(S, plain, labels, groups, weights, AUTHORS, fold, (3, 8, None))
    assert set(got) == {"Z-norm", "mutual proximity", ("CSLS", 3), ("CSLS", 8), ("CSLS", None)}
    for q in range(n):
        others = author_scores(S, labels, groups, weights, AUTHORS, support=groups != groups[q])       # nobody has the song in question
        np.testing.assert_allclose(others[q], plain[q], atol=1e-12)
        for l in range(AUTHORS):
            cohort = others[(fold != fold[q]) & (labels != l), l]
            assert abs(got["Z-norm"][q, l] - (plain[q, l] - cohort.mean()) / cohort.std()) < 1e-9
            shares = (plain[q] <= plain[q, l]).mean() * (others[:, l] <= plain[q, l] + 1e-12).mean()
            assert abs(got["mutual proximity"][q, l] - shares) < 1e-12
            for k in (3, 8, None):
                near = np.sort(others[:, l])[-(k or n):].mean() + np.sort(plain[q])[-(k or n):].mean()
                assert abs(got["CSLS", k][q, l] - (2.0 * plain[q, l] - near)) < 1e-10


def test_normalisations_replaced_in_a_file():
    """Only the three rules change; the cosine and the competition must be those of the file."""
    x, labels, groups, weights = corpus(2)
    d = {"labels": labels, "groups": groups, "weights": weights, "label_count": AUTHORS, "fold": groups % 5}
    K = {s: np.abs(x @ x.T) ** p for s, p in (("words", 1.0), ("characters", 1.5), ("meaning", 2.0))}
    rules, parts, replaced = {}, {}, ["CSLS", "mutual proximity", "Z-norm", "competition, then Z-norm"]
    for s in controls.SPACES:
        rules[s] = {"cosine": author_scores(K[s], labels, groups, weights, AUTHORS), "competition": author_scores(controls.compete(K[s]), labels, groups, weights, AUTHORS),
                    **{rule: np.random.default_rng(i).normal(size=(len(x), AUTHORS)) for i, rule in enumerate(["another rule"] + replaced)}}
        for rule, y in rules[s].items():
            parts.setdefault(rule, {})[s] = controls.zscore_rows(y).astype(np.float32)
    rules["joined"] = {rule: sum(p[s].astype(np.float64) for s in controls.SPACES) for rule, p in parts.items()}
    before = {s: {"settings_chosen_on_fold_0": {"another rule": 7}} | controls.figures_of(y, d) for s, y in rules.items()}
    payload = {"other_corrections": json.loads(json.dumps(before)), "verdict": {"C2": "as it was"}}
    controls.normalisations_again(d, K, payload, 0.0)
    for s, y in payload["other_corrections"].items():
        assert y["systems"]["another rule"] == before[s]["systems"]["another rule"] and all(y["systems"][r] != before[s]["systems"][r] for r in replaced)
        assert [r["minus"] for r in y["competition_minus"]] == ["cosine", "another rule", *replaced]
        assert y["competition_minus"][1] == before[s]["competition_minus"][1] and y["settings_chosen_on_fold_0"]["another rule"] == 7
    assert payload["verdict"]["C2"] == "as it was" and "C1_level_with" in payload["verdict"]
    payload["other_corrections"]["words"]["systems"]["cosine"]["mrr"] += 0.0001
    try:
        controls.normalisations_again(d, K, payload, 0.0)
    except SystemExit:
        return
    raise AssertionError("another cosine was accepted")


def test_bm25_and_the_language_model_against_their_formulas():
    _, labels, groups, weights = corpus(1)
    D = np.random.default_rng(9).poisson(0.6, (len(labels), 40)).astype(float)
    D[:, 0] += 1
    C, n = sparse.csr_matrix(D), len(D)
    df = (D > 0).sum(0)
    idf, p = np.log1p((n - df + 0.5) / (df + 0.5)), D.sum(0) / D.sum()
    average = np.mean([(weights[labels == l] @ D[labels == l]).sum() for l in range(AUTHORS)])
    runs = [((k1, b, k3), bm25_artist(C, labels, groups, weights, AUTHORS, k1, b, k3)) for k1, b, k3 in ((1.2, 0.75, 8.0), (5.0, 1.0, 0.0), (2.0, 0.5, np.inf))]
    lm = language_model(C, labels, groups, weights, AUTHORS, 30.0)
    songs = bm25_songs(C, 1.2, 0.75, 8.0)
    votes = {how: votes_of_songs(songs, labels, groups, weights, AUTHORS, how) for how in ("sum", "mean", "best")}
    q, j, length = 3, 17, D.sum(1)
    asked = 9 * D[q] / (8 + D[q]) * idf
    assert abs(songs[q, j] - (asked * D[j] * 2.2 / (D[j] + 1.2 * (0.25 + 0.75 * length[j] / length.mean()))).sum()) < 1e-10
    for q in (0, 9, 33):
        for l in range(AUTHORS):
            m = np.flatnonzero((labels == l) & (groups != groups[q]))
            c = weights[m] @ D[m]
            for (k1, b, k3), got in runs:
                asked = D[q] if np.isinf(k3) else (k3 + 1) * D[q] / np.maximum(k3 + D[q], 1e-12)
                want = (asked * idf * c * (k1 + 1) / (c + k1 * (1 - b + b * c.sum() / average))).sum()
                assert abs(got[q, l] - want) < 1e-9
            assert abs(lm[q, l] - (D[q] * np.log((c + 30.0 * p) / (c.sum() + 30.0) / p)).sum()) < 1e-9
            for how, want in (("sum", weights[m] @ songs[q, m]), ("mean", weights[m] @ songs[q, m] / weights[m].sum()), ("best", songs[q, m].max())):
                assert abs(votes[how][q, l] - want) < 1e-9


# ------------------------------------------------------------------ catalogue size
def test_three_numbers_and_the_two_curves_match_a_simulation():
    rng = np.random.default_rng(2)
    dimensions, c, a = 6000, 0.05, 0.03
    size = np.repeat([4, 12, 40], 12)
    labels = np.repeat(np.arange(len(size)), size)
    shared, own = rng.normal(size=dimensions), rng.normal(size=(len(size), dimensions))
    x = unit(np.sqrt(c) * shared + np.sqrt(a) * own[labels] + np.sqrt(1 - c - a) * rng.normal(size=(len(labels), dimensions)))
    S, alone = x @ x.T, np.arange(len(labels))
    got = three_numbers(S, labels, alone)
    assert abs(got[0] - c) < 0.004 and abs(got[1] - a) < 0.006 and abs(sum(got) - 1) < 1e-12
    scores = author_scores(S, labels, alone, np.ones(len(labels)), len(size))
    for k in (4, 12, 40):
        artists = np.flatnonzero(size == k)
        q = np.flatnonzero(np.isin(labels, artists))
        other = np.mean([scores[labels != l, l].mean() for l in artists])
        assert abs(predicted(*got, k - 1)[0] / scores[q, labels[q]].mean() - 1) < 0.05
        assert abs(predicted(*got, k)[1] / other - 1) < 0.05


def test_a_ridge_classifier_is_the_plain_sum_of_the_credits():
    x, labels, groups, weights = corpus(2)
    K, n = x @ x.T, len(x)
    M = np.linalg.inv(K + np.eye(n))
    num, _, _ = author_sums(np.eye(n) - M, labels, groups, weights, AUTHORS)
    alone = np.flatnonzero(np.bincount(groups)[groups] == 1)
    for q in alone[::9]:
        rest = np.flatnonzero(np.arange(n) != q)
        targets = np.zeros((n, AUTHORS))
        targets[np.arange(n), labels] = weights
        coef = np.linalg.solve(x[rest].T @ x[rest] + np.eye(x.shape[1]), x[rest].T @ targets[rest])   # primal ridge regression
        np.testing.assert_allclose(num[q] / M[q, q], x[q] @ coef, atol=1e-8)
    keep = 1.0 / np.sqrt(1.0 - np.diag(M))                                # and dividing by the length gives the method
    num, square, _ = author_sums(np.eye(n) - M, labels, groups, weights * keep, AUTHORS)
    np.testing.assert_allclose(num * keep[:, None] / np.sqrt(square), author_scores(compete(K), labels, groups, weights, AUTHORS), atol=1e-8)


def test_similarities_with_one_artist_move_together_when_the_artist_has_a_trait():
    rng = np.random.default_rng(6)
    labels, groups = np.repeat(np.arange(30), 10), np.arange(300)
    trait = rng.normal(size=(300, 30))[:, labels]                         # how close text q is to artist l, whoever wrote q
    for share in (0.0, 0.3):
        S = np.sqrt(share) * trait + np.sqrt(1 - share) * rng.normal(size=(300, 300))
        assert abs(move_together(S, labels, groups) - share) < 0.02
        twice = np.r_[np.arange(300), np.arange(0, 300, 3)]               # near-copies of a third of the songs change nothing
        assert abs(move_together(S[np.ix_(twice, twice)], labels[twice], groups[twice]) - move_together(S, labels, groups)) < 1e-12


def test_the_log_odds_curve_finds_the_true_log_odds():
    rng = np.random.default_rng(7)
    labels, groups = np.repeat(np.arange(40), 15), np.arange(600)
    same = labels[:, None] == labels[None, :]
    S = rng.normal(size=(600, 600)) + 1.0 * same
    S = np.triu(S, 1) + np.triu(S, 1).T
    curve = log_odds_curve(S, labels, groups, np.arange(600), np.random.default_rng(0))
    x = np.array([-0.5, 0.0, 0.5, 1.0, 1.5])
    np.testing.assert_allclose(curve(x), x - 0.5, atol=0.35)              # N(1,1) against N(0,1): log-odds = x - 1/2


def test_the_shrink_factor_is_one_for_independent_votes_and_a_half_for_votes_counted_twice():
    rng = np.random.default_rng(3)
    evidence = 1.5 * rng.normal(size=(20000, 8))
    truth = (evidence + rng.gumbel(size=evidence.shape)).argmax(1)        # calibrated: P(author) = softmax(evidence)
    assert abs(shrink_factor(evidence, truth) - 1.0) < 0.04
    assert abs(shrink_factor(2 * evidence, truth) - 0.5) < 0.02


def test_scores_with_hidden_songs_equal_a_corpus_without_them():
    x, labels, groups, weights = corpus(2)
    K, n = x @ x.T, len(x)
    hiding, rng = HiddenTexts(crowd_inverse(K), 1.0, labels, groups, weights, AUTHORS), np.random.default_rng(4)
    for q in (0, 1, 33, 70):
        mine = np.flatnonzero((labels == labels[q]) & (np.arange(n) != q))
        others = rng.permutation(mine[groups[mine] != groups[q]])
        for k in (1, 3, len(others)):
            known, hidden = others[:k], np.setdiff1d(mine, others[:k])
            keep = np.setdiff1d(np.arange(n), hidden)
            S, at = compete(K[np.ix_(keep, keep)]), {j: i for i, j in enumerate(keep)}
            want = np.zeros(AUTHORS)
            for l in range(AUTHORS):
                m = known if l == labels[q] else np.flatnonzero((labels == l) & (groups != groups[q]))
                w, r = np.ones(k) if l == labels[q] else weights[m], [at[j] for j in m]
                want[l] = S[at[q], r] @ w / np.sqrt(w @ S[np.ix_(r, r)] @ w)
            np.testing.assert_allclose(hiding.scores(q, labels[q], known, hidden), want, atol=1e-9)
        wrong = next(l for l in range(AUTHORS) if l not in labels[groups == groups[q]])      # the same when a wrong artist is cut
        theirs = rng.permutation(np.flatnonzero(labels == wrong))
        keep = np.setdiff1d(np.arange(n), theirs[2:])
        S, at = compete(K[np.ix_(keep, keep)]), {j: i for i, j in enumerate(keep)}
        want = np.zeros(AUTHORS)
        for l in range(AUTHORS):
            m = theirs[:2] if l == wrong else np.flatnonzero((labels == l) & (groups != groups[q]))
            w, r = np.ones(2) if l == wrong else weights[m], [at[j] for j in m]
            want[l] = S[at[q], r] @ w / np.sqrt(w @ S[np.ix_(r, r)] @ w)
        np.testing.assert_allclose(hiding.scores(q, wrong, theirs[:2], theirs[2:]), want, atol=1e-9)


def test_the_favour_shown_to_small_catalogues_equals_its_definition():
    rng = np.random.default_rng(5)
    sizes, truth = rng.integers(5, 60, 40), rng.integers(0, 40, 300)
    scores = rng.normal(size=(300, 40)) + 0.03 * sizes                      # a rule that likes large catalogues
    bands = (("few", 5, 19), ("many", 20, 10**9), ("nobody", 1, 4))
    got = wrong_authors_by_size(scores, truth, sizes, bands)
    assert set(got) == {"few", "many"}
    for name, lo, hi in bands[:2]:
        m = np.flatnonzero((sizes >= lo) & (sizes <= hi))
        ahead = [np.mean([among_the_wrong(scores[i], l, truth[i])[0] for i in range(300) if truth[i] != l]) for l in m]
        assert abs(got[name]["ahead_of"] - np.mean(ahead)) < 1e-4
        first = [max((l for l in range(40) if l != truth[i]), key=lambda l: scores[i, l]) in m for i in range(300)]
        chance = [np.mean([l in m for l in range(40) if l != truth[i]]) for i in range(300)]
        assert abs(got[name]["first_as_a_multiple_of_their_share"] - np.mean(first) / np.mean(chance)) < 1e-3
    assert got["few"]["ahead_of"] < 0.4 < 0.55 < got["many"]["ahead_of"]
    even = wrong_authors_by_size(rng.normal(size=(3000, 40)), rng.integers(0, 40, 3000), sizes, bands)
    assert all(abs(x["ahead_of"] - 0.5) < 0.01 for x in even.values())
    ahead, reciprocal = among_the_wrong(np.asarray([3.0, 1.0, 2.0, 2.0, 9.0]), 2, 0)
    assert ahead == 0.5 and abs(reciprocal - 1 / 2.5) < 1e-12              # one below, one equal, one above: rank 2.5
    ranks = [among_the_wrong(row, 7, 3)[1] for row in rng.normal(size=(20000, 40))]
    assert abs(np.mean(ranks) - np.mean(1.0 / np.arange(1, 40))) < 0.01    # a random order of the 39 wrong artists


# ------------------------------------------------------------------ what a known song is worth
def test_an_even_crowd_changes_nothing_when_catalogues_are_equal():
    x, labels, groups, weights = corpus(2)
    K = {s: x[:, a:b] / np.linalg.norm(x[:, a:b], axis=1, keepdims=True) for s, a, b in (("words", 0, 400), ("characters", 0, 250), ("meaning", 150, 400))}
    K = {s: v @ v.T for s, v in K.items()}
    law = {s: {"cosine": dict(zip(("c_shared", "a_artist", "e_private"), three_numbers(k, labels, groups)))} for s, k in K.items()}
    d = {"labels": labels, "groups": groups, "weights": weights, "label_count": AUTHORS, "fold": groups % 5}
    out, verdict = even_crowd(d, K, law)
    assert all(verdict.values()) and all(r["mrr_difference"] == 0 == r["artist_mean_difference"] for r in out["even_minus_as_it_is"])
    keep = np.flatnonzero((labels == 0) | (np.arange(len(x)) % 9 < 4))                     # now one artist has 9 songs, the others 4
    d = {k: v[keep] if isinstance(v, np.ndarray) else v for k, v in d.items()}
    d["groups"] = np.unique(d["groups"], return_inverse=True)[1]
    out, _ = even_crowd(d, {s: k[np.ix_(keep, keep)] for s, k in K.items()}, law)
    assert (out["median_songs"], out["artists_with_more_songs_than_the_median"], out["smallest_weight_of_a_song"]) == (4.0, 1, round(4 / 9, 3))
    test, k = d["fold"] != 0, K["words"][np.ix_(keep, keep)]
    by_hand = reciprocal_ranks(one_inversion_for_every_text(k, d["labels"], d["groups"], d["weights"], AUTHORS), d["labels"])
    assert abs(out["mrr"]["words/even"]["songs"] - by_hand[test].mean()) < 1e-4
    c, a = law["words"]["cosine"]["c_shared"], law["words"]["cosine"]["a_artist"]
    assert abs(out["a_further_song_lowers_the_score_beyond"]["words"] - np.sqrt((1 - c) * (2 - c)) / a) < 0.1
    K, labels, groups, weights = uneven([3, 6, 9, 9, 9, 50])                               # here the three crowds differ in their MRR
    d, tested = {"labels": labels, "groups": groups, "weights": weights, "label_count": 6, "fold": groups % 5}, groups % 5 != 0
    out, _ = even_crowd(d, {"words": K}, {"words": law["words"]})
    counted = author_scores(compete(shortened(K, even_weights(labels))), labels, groups, weights, 6)
    by_hand, as_it_is, counted = (reciprocal_ranks(x, labels)[tested].mean() for x in (
        one_inversion_for_every_text(K, labels, groups, weights, 6), author_scores(compete(K), labels, groups, weights, 6), counted))
    assert abs(out["mrr"]["words/even"]["songs"] - by_hand) < 1e-4 and abs(out["mrr"]["words/as it is"]["songs"] - as_it_is) < 1e-4
    assert min(abs(by_hand - as_it_is), abs(by_hand - counted)) > 1e-3


def test_the_numbers_of_the_witnesses_equal_their_definition():
    x, labels, groups, weights = corpus(2)
    S, asked = x @ x.T, np.arange(1, len(x), 3)
    tells, agreement = Witnesses(labels, groups, AUTHORS, asked).numbers(S)
    once = [j for j in range(len(x)) if not any(groups[i] == groups[j] and labels[i] == labels[j] for i in range(j))]
    lead, single, pair, pairs = {}, [], 0.0, 0
    for q in asked:
        near = set(labels[groups == groups[q]].tolist())
        wrong = [j for j in once if labels[j] not in near]
        level = np.mean([S[q, j] for j in wrong])
        own = [S[q, j] - level for j in once if labels[j] == labels[q] and groups[j] != groups[q]]
        if own:
            lead.setdefault(labels[q], []).append(np.mean(own))
        single += [(S[q, j] - level) ** 2 for j in wrong]
        for i in wrong:
            for j in wrong:
                if i != j and labels[i] == labels[j]:
                    pair, pairs = pair + (S[q, i] - level) * (S[q, j] - level), pairs + 1
    variance = np.mean(single)
    assert abs(tells - np.mean([np.mean(v) for v in lead.values()]) / np.sqrt(variance)) < 1e-10
    assert abs(agreement - pair / pairs / variance) < 1e-10


def test_the_lead_follows_from_what_a_song_tells_and_how_far_the_witnesses_agree():
    rng = np.random.default_rng(3)
    artists, songs, asked, tells, r = 60, 25, 1500, 0.8, 0.15
    labels = np.repeat(np.arange(artists), songs)
    groups, a = np.arange(len(labels)), np.arange(asked)
    S = rng.normal(size=(asked, 1)) + np.sqrt(r) * rng.normal(size=(asked, artists))[:, labels] + np.sqrt(1 - r) * rng.normal(size=(asked, len(labels)))
    S += tells * (labels[a][:, None] == labels[None, :])
    S = np.vstack([S, np.zeros((len(labels) - asked, len(labels)))]) if asked < len(labels) else S
    got = Witnesses(labels, groups, artists, a).numbers(S)
    assert abs(got[0] - tells) < 0.05 and abs(got[1] - r) < 0.02
    credit, square, count = author_sums(S, labels, groups, np.ones(len(labels)), artists, queries=a)
    leads, closest, reciprocal = observed_lead(credit, count, labels, a, np.arange(artists))
    average = credit[:5] / count[:5]
    for q in range(5):
        others = np.delete(average[q], labels[q])
        scale = (average[q, labels[q]] - others.mean()) / leads[q]
        assert abs(closest[q] - (others.max() - others.mean()) / scale) < 1e-9
    assert abs(leads.mean() / expected_lead(*got, reciprocal) - 1) < 0.05
    assert abs(expected_lead(tells, r, 1 / 25) - tells * np.sqrt(worth(25, r))) < 1e-12
    assert worth(40, 0.0) == 40 and worth(40, 1.0) == 1 and abs(worth(10**9, 0.2) - 5) < 1e-6


# ------------------------------------------------------------------ songs whose artist is not in the list
def test_songs_without_their_artist_equal_a_corpus_without_the_artist():
    x, labels, groups, weights = corpus(8)
    K = x @ x.T
    M = crowd_inverse(K, 1.0)
    hiding = HiddenTexts(M, 1.0, labels, groups, weights, AUTHORS)
    for q in (0, 17, 60):
        others = np.flatnonzero((labels == labels[q]) & (np.arange(len(x)) != q))
        got = hiding.scores(q, int(labels[q]), others[:0], others)
        left = np.setdiff1d(np.arange(len(x)), others)                     # everything again, without the artist's other texts
        S = compete(K[np.ix_(left, left)], 1.0, crowd_inverse(K[np.ix_(left, left)], 1.0))
        want = author_scores(S, labels[left], groups[left], weights[left], AUTHORS)[int(np.flatnonzero(left == q)[0])]
        rest = np.arange(AUTHORS) != labels[q]
        np.testing.assert_allclose(got[rest], want[rest], atol=1e-9)
        assert got[labels[q]] == -np.inf


def test_the_open_list_equals_its_definition():
    rng = np.random.default_rng(12)
    n = 60
    known, unknown, right = np.round(rng.normal(0.8, 1, n), 1), np.round(rng.normal(0, 1, n), 1), rng.random(n) < 0.6      # with ties
    weights = np.stack([np.ones(n), rng.integers(0, 4, n).astype(float), rng.random(n)])
    got = OpenList(known, right, unknown).measures(weights)
    for w, row in zip(weights, got):
        w = w / w.sum()
        area = sum(w[i] * w[j] * ((known[i] > unknown[j]) + 0.5 * (known[i] == unknown[j])) for i in range(n) for j in range(n))
        assert abs(row[0] - area) < 1e-12
        for rate, value in zip(FALSE_ALARMS, row[1:]):
            open_at = [t for t in np.r_[known, unknown] if w[unknown >= t].sum() <= rate + 1e-12]
            assert abs(value - max([w[(known >= t) & right].sum() for t in open_at], default=0.0)) < 1e-12
    found, best = evidence(np.array([[0.1, 0.7, 0.4, -np.inf], [3.0, 1.0, 2.5, 0.0]]))
    assert best.tolist() == [1, 0]
    np.testing.assert_allclose(found["best score"], [0.7, 3.0])
    np.testing.assert_allclose(found["lead over the second"], [0.3, 0.5])
    units = np.array([0, 0, 1, 2, 2, 2])
    drawn = resamples(units, 500, np.random.default_rng(1))
    assert drawn.shape == (500, 6) and (drawn[:, 0] == drawn[:, 1]).all() and (drawn[:, [0, 2, 3]].sum(1) == 3).all()


# ------------------------------------------------------------------ trained systems
def test_ridge_classifiers_are_weighted_ridge_regression():
    x, labels, groups, weights = corpus(1)
    train, queries = np.arange(0, len(x), 2), np.arange(1, len(x), 2)
    train = train[~((labels[train] == 3) & (np.arange(len(train)) % 2 == 0))]     # one artist with fewer texts
    y, w = labels[train], weights[train]
    mass = np.bincount(y, weights=w, minlength=AUTHORS)
    for balance in ("none", "per artist", "against the rest"):
        got, length = ridge_classifier(x @ x.T, labels, weights, AUTHORS, train, queries, 0.5, balance)
        for l in range(AUTHORS):
            c = {"none": w, "per artist": w / mass[y] * w.sum() / AUTHORS,
                 "against the rest": np.where(y == l, w * (w.sum() - mass[l]) / mass[l], w)}[balance]
            coef = np.linalg.solve(x[train].T @ (c[:, None] * x[train]) + 0.5 * np.eye(x.shape[1]), x[train].T @ (c * (y == l)))
            np.testing.assert_allclose(got[:, l], x[queries] @ coef, atol=1e-7)
            assert abs(length[l] - np.linalg.norm(coef)) < 1e-7


def test_within_artist_whitening_divides_out_the_scatter_around_the_artists():
    x, labels, groups, weights = corpus(1)
    train = np.arange(0, len(x), 2)
    y, w = labels[train], weights[train]
    around = x[train] - np.stack([w[y == l] @ x[train][y == l] / w[y == l].sum() for l in range(AUTHORS)])[y]
    scatter = around.T @ (w[:, None] * around)
    for lam in (0.1, 3.0):
        want = unit_diagonal(x @ np.linalg.inv(scatter / lam + np.eye(x.shape[1])) @ x.T)
        np.testing.assert_allclose(within_artist_whitening(x @ x.T, labels, weights, train, lam), want, atol=1e-8)


def test_logistic_regression_reaches_the_minimum():
    x, labels, groups, weights = corpus(1)
    keep = labels < 4
    x, y, c = x[keep], labels[keep], weights[keep]
    for C in (50.0, 1e4):
        A, bias, length, steps = fit_logistic(x @ x.T, y, c, 4, C)
        W = x.T @ A
        u = x @ W + bias
        P = np.exp(u - u.max(1, keepdims=True))
        P /= P.sum(1, keepdims=True)
        P[np.arange(len(y)), y] -= 1.0
        gradient = x.T @ (c[:, None] * P) + W / C                         # zero at the minimum of the primal problem
        assert np.abs(gradient).max() < 1e-4 and np.abs((c[:, None] * P).sum(0)).max() < 1e-4 and steps > 1
        np.testing.assert_allclose(length, np.linalg.norm(W, axis=0), rtol=1e-6)


def test_the_setting_is_chosen_separately_for_songs_and_for_artists():
    tried = {0.1: {"songs": 0.3, "artists": 0.5}, 1.0: {"songs": 0.6, "artists": 0.4}, 10.0: {"songs": 0.5, "artists": 0.45}}
    best, note = choose(tried, {0.1: 0, 1.0: 1, 10.0: 2})
    assert best == {"songs": 1.0, "artists": 0.1} and note["first_or_last_of_its_grid"] == {"songs": False, "artists": True}


def test_the_reader_uses_the_right_features():
    x, labels, groups, weights = corpus(2)
    K, train = {"a": x @ x.T}, np.flatnonzero(groups % 3 != 0)
    for support in (np.ones(len(x), bool), groups % 3 != 0):
        names, F, there = reader_features(K, labels, groups, weights, AUTHORS, train, support)
        assert F.shape == (len(x), AUTHORS, 7) and there.all()
        S = compete_with_crowd(x @ x.T, np.flatnonzero(support))
        curve = log_odds_curve(S, labels, groups, train, np.random.default_rng(20260825))
        want = {name: np.zeros((len(x), AUTHORS)) for name in names}
        for q in range(len(x)):
            for l in range(AUTHORS):
                m = np.flatnonzero((labels == l) & (groups != groups[q]) & support)
                w, s = weights[m], np.sort(S[q, m])[::-1]
                want["a: fair share, competition"][q, l] = w @ S[q, m] / np.sqrt(w @ S[np.ix_(m, m)] @ w)
                want["a: fair share, cosine"][q, l] = cosine(x[q], w @ x[m])
                want["a: sum"][q, l] = w @ S[q, m]
                want["a: votes added up"][q, l] = w @ curve(S[q, m])
                want["a: nearest song"][q, l], want["a: nearest three"][q, l] = s[0], s[:3].mean()
                want["log of the number of songs"][q, l] = np.log(w.sum())
        for k, name in enumerate(names):
            u = want[name] if name.startswith("log") else zscore_rows(want[name])
            np.testing.assert_allclose(F[:, :, k], u, atol=2e-4, err_msg=name)
    rng = np.random.default_rng(8)                                        # a planted weight is found again
    X = rng.normal(size=(3000, 6, 2))
    u = X @ np.array([1.5, -0.5]) + rng.gumbel(size=(3000, 6))
    b = fit_reader(X, np.ones((3000, 6), bool), u.argmax(1), np.ones(3000))
    np.testing.assert_allclose(b, [1.5, -0.5], atol=0.15)


def test_feature_sampling_with_all_features_is_the_cosine_and_votes_add_up():
    x, labels, groups, weights = corpus(1)
    X = sparse.csr_matrix(np.maximum(x, 0))
    train, queries = np.arange(0, len(x), 2), np.arange(1, len(x), 2)
    everything = feature_sampling(X, labels, weights, AUTHORS, train, queries, 1.01, np.random.default_rng(0))      # every feature, 100 times
    profile = np.stack([weights[m] @ np.maximum(x, 0)[m] for m in (train[labels[train] == l] for l in range(AUTHORS))])
    plain = np.maximum(x, 0)[queries] @ profile.T / np.linalg.norm(profile, axis=1)
    assert np.array_equal(everything.argmax(1), plain.argmax(1))
    some = np.floor(feature_sampling(X, labels, weights, AUTHORS, train, queries, 0.3, np.random.default_rng(0)))
    assert np.all(some.sum(1) == 100) and np.any(some.max(1) < 100)
    rng, votes = np.random.default_rng(0), np.zeros((len(queries), AUTHORS), int)
    for _ in range(100):                                                  # the same draws, written out
        pick = np.flatnonzero(rng.random(X.shape[1]) < 0.3)
        a, b = np.maximum(x, 0)[queries][:, pick], profile[:, pick]
        votes[np.arange(len(queries)), (a @ (b / np.linalg.norm(b, axis=1, keepdims=True)).T).argmax(1)] += 1
    assert np.array_equal(some.astype(int), votes)


def test_support_vector_machines_with_and_without_balance():
    from discriminative_baseline_v3 import make_estimator
    x, labels, groups, weights = corpus(1)
    keep = labels < 3
    weights = weights[keep] * np.random.default_rng(2).uniform(0.5, 1.0, keep.sum())      # unequal weights
    for balanced in (True, False):
        coef, bias = fit_svm(x[keep], labels[keep], weights, 3, 1.0, balanced, 1)
        for l in range(3):
            y, w = (labels[keep] == l).astype(int), weights.copy()
            if balanced:
                w[y == 1] *= weights.sum() / 2 / weights[y == 1].sum()
                w[y == 0] *= weights.sum() / 2 / weights[y == 0].sum()
                assert abs(w[y == 1].sum() - w[y == 0].sum()) < 1e-9
            m = make_estimator("linear_svc", 1.0).fit(x[keep], y, sample_weight=w)
            np.testing.assert_allclose(coef[l], m.coef_.ravel(), atol=1e-6)
            assert abs(bias[l] - m.intercept_[0]) < 1e-6


def test_support_vector_machines_on_similarities_are_the_same_classifiers():
    from sklearn.svm import LinearSVC
    rng = np.random.default_rng(1)
    n, label_count = 200, 9                                                                # the last artist has no text
    y = np.r_[np.arange(8), rng.choice(8, n - 8, p=[.3, .2, .1, .1, .1, .1, .05, .05])]
    centre = rng.normal(size=(8, 400)) * .35
    X, Q = unit(rng.normal(size=(n, 400)) + centre[y] + 1.0), unit(rng.normal(size=(30, 400)) + centre[rng.integers(0, 8, 30)] + 1.0)
    w = 1.0 / rng.integers(1, 4, n)
    for C in (0.01, 1.0, 100.0):
        for balanced in (False, True):
            A, bias, length = fit_svm_on_similarities(X @ X.T, y, w, label_count, C, balanced)
            score = Q @ X.T @ A + bias
            for l in range(8):
                target = (y == l).astype(int)
                share = w * np.where(target == 1, w.sum() / 2 / w[y == l].sum(), w.sum() / 2 / w[y != l].sum()) if balanced else w
                m = LinearSVC(dual=False, tol=1e-9, C=C, max_iter=100000).fit(X, target, sample_weight=share)
                np.testing.assert_allclose(score[:, l], m.decision_function(Q), atol=1e-5)
                assert abs(length[l] - np.linalg.norm(m.coef_)) < 1e-5
            assert np.isneginf(score[:, 8]).all()
    coef, bias = fit_svm(X, y, w, label_count, 1.0, True, 1)
    assert np.isneginf((Q @ coef.T + bias)[:, 8]).all()
    assert np.isneginf(ridge_classifier(np.vstack([X, Q]) @ np.vstack([X, Q]).T, np.r_[y, np.zeros(30, int)], np.r_[w, np.ones(30)], label_count, np.arange(n), n + np.arange(30), 1.0)[0][:, 8]).all()


# ------------------------------------------------------------------ comparisons
def test_a_difference_counts_only_if_songs_and_artists_agree():
    rng = np.random.default_rng(5)
    labels = np.r_[np.repeat(np.arange(4), 100), np.repeat(np.arange(4, 40), 5)]
    groups, base = np.arange(len(labels)), rng.uniform(0.2, 0.4, len(labels))
    everyone, few = base + 0.1 + rng.normal(0, 0.05, len(labels)), base + np.where(labels < 4, 0.2, -0.02) + rng.normal(0, 0.05, len(labels))
    rows = compare({"base": base, "everyone": everyone, "few": few}, [("everyone", "base"), ("few", "base")], groups, np.ones(len(labels), bool), labels, 40)
    assert above(rows[0]) and rows[0]["ci95"][0] > 0.09 and rows[0]["artists_better"] >= 38
    assert rows[1]["ci95"][0] > 0 and not above(rows[1]) and rows[1]["artist_mean_difference"] < 0.02
    gain = extra_gain_of_small_catalogues(base + np.where(labels < 4, 0.1, 0.3), base, labels, np.ones(len(labels), bool), 40, np.bincount(labels) < 20)
    assert abs(gain["difference"] - 0.2) < 1e-9 and gain["ci95"][0] > 0.19


# ------------------------------------------------------------------ vectors, passages, guests
def test_long_stanzas_are_read_in_pieces():
    class Letters:                                                         # one token per letter
        def __call__(self, text, **_):
            return {"offset_mapping": [(i, i + 1) for i, c in enumerate(text) if c != " "]}
    assert pieces(Letters(), "ab cd efg", 3) == [("ab c", 3), ("d ef", 3), ("g", 1)] and pieces(Letters(), "abc", 3) == [("abc", 3)]
    seen = []

    def encode(texts):
        seen.extend(texts)
        return np.array([[1.0, 0.0] if "a" in t else [0.0, 1.0] for t in texts])
    vectors, cut = read_all(encode, Letters(), ["aaa", "bbba", "aab"], 3)
    assert cut == 1 and seen == ["aaa", "bbb", "a", "aab"]
    np.testing.assert_allclose(vectors, [[1, 0], np.array([1, 3]) / 10 ** 0.5, [1, 0]])      # weighted by length


def test_nothing_is_left_out_that_two_texts_share():
    X, v = word_vectors(["天 地", "天 人", "人 你"])
    assert set(v.get_feature_names_out()) == {"天", "人"}
    X, v = character_vectors(["天 地 only", "天 人 twice", "人 twice"])
    names = set(v.get_feature_names_out())
    assert "天" in names and "twi" in names and "地" not in names
    np.testing.assert_allclose(np.asarray(X.multiply(X).sum(1)).ravel(), 1.0, atol=1e-6)


def test_a_song_is_the_mean_of_its_unit_length_stanzas():
    v = np.array([[3.0, 0.0], [0.0, 1.0], [0.0, 5.0]])
    np.testing.assert_allclose(song_means(v, np.array([0, 0, 1]), 2), [[2 ** -0.5, 2 ** -0.5], [0, 1]])


def test_shared_passages_and_the_average_without_them():
    assert units("i don t know你好yeah") == ["i", "don", "t", "know", "你", "好", "yeah"]
    a, b, c = "今天天气很好我们一起去山上看月亮吧", "他说今天天气很好我们一起后来就走了", "今天天气很好我们完全不同的一句话"
    assert np.array_equal(shared_passages([a, b, c]), np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]], bool))
    assert not shared_passages([a, b, c], run=11).any()
    x, labels, groups, weights = corpus(2)
    S, n = x @ x.T, len(x)
    none = np.zeros((n, n), bool)
    np.testing.assert_allclose(average_without(S, none, labels, groups, weights, AUTHORS, np.arange(n)),
                               author_scores(S, labels, groups, weights, AUTHORS), atol=1e-10)
    barred = np.random.default_rng(5).random((n, n)) < 0.3
    got = average_without(S, barred, labels, groups, weights, AUTHORS, np.arange(5))
    for q in range(5):
        for l in range(AUTHORS):
            m = np.flatnonzero((labels == l) & (groups != groups[q]) & ~barred[q])
            assert abs(got[q, l] - cosine(x[q], weights[m] @ x[m])) < 1e-10 if len(m) else np.isneginf(got[q, l])


def test_guests_in_titles():
    for title in ("某某 feat. X", "某某feat.X", "某某 (ft X)", "A & B", "甲、乙", "a x b", "featuring me"):
        assert GUEST.search(title), title
    for title in ("feature", "after", "left", "extra", "某某", "xx"):
        assert not GUEST.search(title), title


# ------------------------------------------------------------------ anatomy
def test_the_share_of_variance_between_artists():
    rng = np.random.default_rng(4)
    labels = np.repeat(np.arange(300), 8)
    value = rng.normal(size=300)[labels] * np.sqrt(0.3) + rng.normal(size=len(labels)) * np.sqrt(0.7)
    assert abs(between_share(value, labels, np.arange(len(labels))) - 0.3) < 0.05
    assert between_share(rng.normal(size=len(labels)), labels, np.arange(len(labels))) < 0.03


def test_the_second_program_computes_the_same():
    x, labels, groups, weights = corpus(2)
    K = x @ x.T
    np.testing.assert_allclose(second.competition(K, 0.7), compete(K, 0.7), atol=1e-9)
    np.testing.assert_allclose(second.all_scores(K, labels, groups, weights), author_scores(K, labels, groups, weights, AUTHORS), atol=1e-9)
    texts = ["\u5c71\u6c34 on the road", "\u5c71\u6c34\u6708 the road on", "the \u6708\u6708 road road", "\u5c71 on on on \u6c34"]
    theirs, _ = character_vectors([run_together(t) for t in texts])
    ours = second.tf_idf([second.runs(t) for t in texts])
    assert ours.shape == theirs.shape
    np.testing.assert_allclose((ours @ ours.T).toarray(), (theirs @ theirs.T).toarray(), atol=1e-6)
    theirs, _ = word_vectors(texts)
    ours = second.tf_idf([second.Counter(t.split()) for t in texts])
    np.testing.assert_allclose((ours @ ours.T).toarray(), (theirs @ theirs.T).toarray(), atol=1e-6)


def test_reciprocal_ranks_share_ties():
    np.testing.assert_allclose(reciprocal_ranks(np.array([[3.0, 2.0, 1.0], [1.0, 1.0, 0.0], [0.0, 5.0, 9.0]]), np.array([0, 0, 0])), [1, 1 / 1.5, 1 / 3])
    try:
        reciprocal_ranks(np.array([[np.nan, 0.2]]), np.array([0]))
    except ValueError:
        return
    raise AssertionError("a missing score went unnoticed")


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
