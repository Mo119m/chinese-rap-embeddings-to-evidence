#!/usr/bin/env python3
"""Synthetic tests for the analyses of competing exemplars: every helper against its definition written out.

No corpus is read; all texts and vectors are made up here.

    CHINESE_RAP_CORPUS=v3 python tests/test_competing_exemplars_arms.py
"""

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
from competing_exemplars_models_v3 import ARTIST_RIDGE, LEAN, NEAREST, RHO, artist_scores, closeness, every_rule, split_into_centres  # noqa: E402
from competing_exemplars_robustness_v3 import (  # noqa: E402
    GUEST, average_without, competition_of_the_kept, edges_off, kept_songs, shared_passages, units)
import competing_exemplars_controls_v3 as controls  # noqa: E402
import competing_exemplars_second_program as second  # noqa: E402
import competing_exemplars_size_v3 as size  # noqa: E402
from competing_exemplars_size_v3 import (  # noqa: E402
    among_the_wrong, even_crowd, log_odds_curve, move_together, predicted, shrink_factor, three_numbers)
from competing_exemplars_trained_v3 import (  # noqa: E402
    choose, feature_sampling, fit_logistic, fit_reader, fit_svm, fit_svm_on_similarities, reader_features, ridge_classifier, within_artist_whitening)
from competing_exemplars_v3 import (  # noqa: E402
    above, character_vectors, compare, extra_gain_of_small_catalogues, song_means, word_vectors, wrong_authors_by_size)
from competing_exemplars_witnesses_v3 import Witnesses, expected_lead, observed_lead, switched_off, worth  # noqa: E402
from embed_as_sung_v3 import pieces, read_all  # noqa: E402
from lyrics_as_sung_v3 import run_together  # noqa: E402
from test_competing_exemplars import corpus, one_inversion_for_every_text, uneven, unit  # noqa: E402
from text_baselines_v3 import (  # noqa: E402
    bm25_artist, bm25_songs, language_model, noise_corrected, normalised, own_part_of_a_song, private_part, votes_of_songs)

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
            for k in NEAREST:                                              # None: all known songs
                assert abs(got[f"nearest {k or 'all'}"][r, l] - np.sort(s)[::-1][:k].mean()) < 1e-10
            for b in LEAN:
                e = a * np.exp(b * s / scale)
                assert abs(got[f"weighted {b:g}"][r, l] - cosine(x[q], e @ x[m])) < 1e-9
            for rho in RHO:                                               # genre -> artist -> song, normal at each level
                k = 1.0 / (a ** 2).sum()
                pull = k * rho / (k * rho + 1 - rho)                      # how far the artist's average is believed
                spread = (1 - rho) + rho * (1 - rho) / (k * rho + 1 - rho)
                expect = -np.log(spread) - ((x[q] - pull * mean) ** 2).sum() / spread
                assert abs(got[f"hierarchy {rho:g}"][r, l] - (1 + expect)) < 1e-9
    means = unit(np.stack([weights[m] @ x[m] for m in (support[labels[support] == l] for l in range(AUTHORS))]))
    both = np.vstack([x[queries], means])                                 # the artists' averages are the crowd
    for ridge in ARTIST_RIDGE:
        S2 = compete_with_crowd(both @ both.T, np.arange(len(queries), len(both)), ridge)[:len(queries), len(queries):]
        ours = got[f"artists compete {ridge:g}"]
        np.testing.assert_allclose(ours / np.linalg.norm(ours, axis=1, keepdims=True), S2 / np.linalg.norm(S2, axis=1, keepdims=True), atol=1e-8)


def test_the_hierarchy_keeps_small_differences_in_32_bits():
    """With a small share every artist's likelihood is close to that of every other. What is kept is small, too, so that 32 bits hold its differences."""
    x, labels, groups, weights = corpus(2, seed=3)
    queries, support = np.arange(0, len(x), 5), np.setdiff1d(np.arange(len(x)), np.arange(0, len(x), 5))
    got = artist_scores(x @ x.T, queries, support, labels, weights, AUTHORS)
    for rho in (RHO[0], RHO[2]):
        y = got[f"hierarchy {rho:g}"]
        assert np.abs(y).max() < 40 * rho                                                     # twice the number of known songs, and not a number close to -1
        np.testing.assert_array_equal(reciprocal_ranks(y.astype(np.float32), labels[queries]), reciprocal_ranks(y, labels[queries]))


def test_richer_pictures_get_a_setting_for_either_mean():
    """The whole program on invented songs: every setting is the best one on the development songs for its mean, and the scores are those of this setting."""
    import json
    import sys
    from contextlib import redirect_stdout
    from io import StringIO
    from tempfile import TemporaryDirectory

    import competing_exemplars_models_v3 as program
    x, labels, groups, weights = corpus(4)
    fold = np.unique(groups, return_inverse=True)[1] % 5                   # whole leakage groups
    d = {"labels": labels, "groups": groups, "weights": weights, "label_count": AUTHORS, "fold": fold}
    K = {"words": x @ x.T, "characters": unit(x[:, ::2]) @ unit(x[:, ::2]).T, "meaning": unit(x[:, 1::2]) @ unit(x[:, 1::2]).T}
    kept, arguments = program.load_spaces, sys.argv
    with TemporaryDirectory() as folder:
        program.load_spaces, sys.argv = lambda root: (d, K, None), ["models", "--private-root", folder, "--out", str(Path(folder) / "out.json")]
        try:
            with redirect_stdout(StringIO()):
                assert program.main() == 0
            out = json.loads((Path(folder) / "out.json").read_text(encoding="utf-8"))
        finally:
            program.load_spaces, sys.argv = kept, arguments
    models, develop = out["pictures_of_an_artist"], fold == 0
    for s in ("words", "characters", "meaning"):
        S, scores, known = compete_with_crowd(K[s], np.flatnonzero(fold != 0)), {}, np.flatnonzero(~develop)
        for name, v in program.every_rule(S[np.ix_(develop, known)], S[np.ix_(known, known)], labels[known], weights[known], AUTHORS, plain=K[s][np.ix_(known, known)],
                                          groups=groups[known]).items():
            rr = reciprocal_ranks(v, labels[develop])
            scores[name] = np.mean([rr[labels[develop] == l].mean() for l in np.unique(labels[develop])])
        for family in ("nearest k songs", "weighted songs", "several centres", "artists compete", "average, same choice"):
            chosen = models[s]["a_setting_for_either_mean"]["artists"]["settings"][f"{family}/competition"]
            assert abs(scores[chosen] - max(scores[o] for o in program.FAMILIES[family])) < 1e-9
    joined = models["joined"]["a_setting_for_either_mean"]
    for aim in ("songs", "artists"):
        assert joined[aim]["combinations_tried"]["nearest k songs/cosine"] == (2 * len(NEAREST)) ** 3      # with the genre's average and without it
        assert joined[aim]["systems"]["average/competition"] == models["joined"]["systems"]["average/competition"]      # nothing to choose there
    words = out["verdict"]["against_the_average_with_a_setting_for_either_mean"]
    assert set(words) == {"words", "characters", "meaning", "joined"}
    for s, of in words.items():                                            # A2: no picture better, neither over songs nor over artists
        assert set(of) == {f"{family}/{kind}" for family in program.FAMILIES if not family.startswith("average") for kind in ("cosine", "competition")}
        ahead = [rule for rule, x in of.items() if rule.endswith("/competition") and "better" in (x["songs"], x["artists"])]
        assert out["verdict"]["A2_no_richer_picture_was_found_ahead_of_the_average"][s] == (not ahead)
    for s, x in models.items():                                            # the second list: the same pictures against the average with the same choice
        for rows, against in ((x[program.AGAINST], "average"), (x[program.AGAINST_CHOICE], "average, same choice")):
            assert len(rows) == 12
            for r in rows:
                family, kind = r["system"].split("/")
                assert r["minus"] == f"{against}/{kind}" and not family.startswith("average")
                assert abs(r["mrr_difference"] - x["systems"][r["system"]]["mrr"] + x["systems"][r["minus"]]["mrr"]) < 1.6e-4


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
            assert abs(got["centres 2, one for every 5"][r, l] - max(cosine(x[q], x[here[style[here] == k]].sum(0)) for k in (0, 1))) < 1e-10
    few = np.concatenate([support[labels[support] == l][:9] for l in range(4)])       # nine songs are too few for two centres of five, not for four of two
    got = artist_scores(A, queries, few, labels, weights, 4)
    np.testing.assert_allclose(got["centres 4, one for every 5"], got["average"], atol=1e-12)
    assert np.abs(got["centres 4, one for every 2"] - got["average"]).max() > 1e-3
    np.testing.assert_allclose(got["centres 3, one for every 2"], artist_scores(A, queries, few, labels, weights, 4, only={"centres 3, one for every 2"})["centres 3, one for every 2"])


def test_several_centres_find_the_styles_after_the_competition():
    """Two styles with 100 songs each, alike by 0.3 within a style and 0.15 between. In the credits after the competition a song earns so much from
    itself that it stays where it was put; in the plain cosines the styles are found, and so they are in the credits if a song does not count in its
    own cluster. The centres are those of the credits."""
    rng, n = np.random.default_rng(1), 200
    style = np.arange(n) % 2
    x = unit(0.42 * rng.normal(size=300) + 0.42 * rng.normal(size=(2, 300))[style] + rng.normal(size=(n, 300)))
    K, known, asked = x @ x.T, np.arange(160), np.arange(160, 200)
    S = compete_with_crowd(K, known)

    def found(A, itself):
        right = (split_into_centres(A, np.ones(len(A)), 2, np.random.default_rng(0), itself) == style[:len(A)]).mean()
        return max(right, 1 - right)
    credits_ = unit_diagonal(S[np.ix_(known, known)])
    assert found(K, True) > 0.95 and found(K, False) > 0.95 and found(credits_, True) < 0.8 and found(credits_, False) > 0.95
    got = every_rule(S[np.ix_(asked, known)], S[np.ix_(known, known)], np.zeros(160, int), np.ones(160), 1, plain=K[np.ix_(known, known)])
    H = np.stack([style[known] == 0, style[known] == 1], 1).astype(float)
    want = (S[np.ix_(asked, known)] @ H / np.sqrt(np.einsum("ic,ij,jc->c", H, S[np.ix_(known, known)], H))).max(1)
    for name in ("centres 2, one for every 5", "centres up to 2, one for every 5", "centres at hand up to 2, one for every 5"):
        assert np.corrcoef(got[name][:, 0], want)[0, 1] > 0.95
    # one style only: clusters may merge, and "up to" says so
    y = unit(0.6 * rng.normal(size=300) + rng.normal(size=(60, 300)))
    assert len(set(split_into_centres(y @ y.T, np.ones(60), 4, np.random.default_rng(0)))) == 4
    assert len(set(split_into_centres(y @ y.T, np.ones(60), 4, np.random.default_rng(0), False))) < 4


def test_styles_hidden_by_what_all_songs_share():
    """All songs of a genre lean towards one of two sides, whoever wrote them, and much more so than an artist's songs towards one of two styles. In
    the plain cosines the clusters are the sides; in the credits, which are free of them, the styles are found."""
    rng, n = np.random.default_rng(3), 400
    side, style, labels = rng.choice((-1.0, 1.0), n), rng.integers(0, 2, n), np.arange(n) % 4
    x = unit(rng.normal(size=(n, 300)) + 0.8 * side[:, None] * rng.normal(size=300) + 0.45 * rng.normal(size=(4, 2, 300))[labels, style])
    K, known, asked = x @ x.T, np.arange(320), np.arange(320, n)
    S = compete_with_crowd(K, known)
    got = every_rule(S[np.ix_(asked, known)], S[np.ix_(known, known)], labels[known], np.ones(320), 4, plain=K[np.ix_(known, known)])
    H = np.zeros((320, 8))
    H[known, 2 * labels[known] + style[known]] = 1.0
    want = (S[np.ix_(asked, known)] @ H / np.sqrt(np.einsum("ic,ij,jc->c", H, S[np.ix_(known, known)], H))).reshape(-1, 4, 2).max(2)
    like = {way: np.corrcoef(got[f"centres {way}2, one for every 5"].ravel(), want.ravel())[0, 1] for way in ("", "up to ", "at hand up to ")}
    assert like["at hand up to "] > 0.99 > 0.97 > max(like[""], like["up to "]), like


def test_near_copies_hold_no_cluster_of_their_own():
    """An artist whose songs are all equally alike; ten of them stand there twice. One cluster is left, which is the average."""
    rng = np.random.default_rng(4)
    shared = 0.6 * rng.normal(size=300)
    x, new = unit(shared + rng.normal(size=(70, 300))), unit(shared + rng.normal(size=(20, 300)))
    x = np.vstack([x[:10], unit(x[:10] + 0.01 * rng.normal(size=(10, 300))), x[10:]])
    groups = np.r_[np.arange(10), np.arange(10), np.arange(10, 70)]
    weights = 1.0 / np.bincount(groups)[groups]
    A, near, labels = x @ x.T, new @ x.T, np.zeros(len(x), int)
    name = "centres up to 4, one for every 5"
    alone, together = (every_rule(near, A, labels, weights, 1, only={"average", name}, groups=g) for g in (None, groups))
    assert np.abs(alone[name] - alone["average"]).max() > 1e-3
    np.testing.assert_allclose(together[name], together["average"], atol=1e-9)


def test_closeness_to_a_cluster():
    """With the song itself and without, against the definition."""
    rng = np.random.default_rng(5)
    x = unit(0.5 * rng.normal(size=40) + rng.normal(size=(12, 40)))
    part, w = rng.integers(0, 3, size=(2, 12)), np.where(np.arange(12) < 2, 0.5, 1.0)
    for itself in (True, False):
        got = closeness(x @ x.T, w, part, 4, itself)
        for run, song, cluster in np.ndindex(2, 12, 4):
            m = np.flatnonzero((part[run] == cluster) & (itself | (np.arange(12) != song)))
            assert got[run, song, cluster] == -np.inf if not len(m) else abs(got[run, song, cluster] - cosine(x[song], w[m] @ x[m])) < 1e-9


def test_the_ends_of_a_range():
    """Every range has two ends; to take all known songs is none, because there is nothing beyond."""
    import competing_exemplars_models_v3 as program
    off = program.REMOVED
    assert program.ends_of(program.FAMILIES["nearest k songs"]) == {"nearest 3", "nearest 3" + off}
    assert program.ends_of(program.FAMILIES["hierarchy"]) == {x + o for x in ("hierarchy 0.0001", "hierarchy 0.995") for o in ("", off)}
    assert program.ends_of(program.FAMILIES["several centres"]) == {f"centres {way}{c}, one for every {p}{o}" for way in program.WAYS for c in (2, 4) for p in (5, 2) for o in ("", off)}
    for family in ("nearest song", "average", "average, same choice"):
        assert program.ends_of(program.FAMILIES[family]) == set()              # one or two settings are no range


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
    got, shared = noise_corrected(*sums, private_part(S, labels, groups, weights, AUTHORS, e), 0.5), 0
    for q in (0, 9, 33):
        for l in range(AUTHORS):
            m = np.flatnonzero((labels == l) & (groups != groups[q]))
            w = weights[m]
            length2 = w @ S[np.ix_(m, m)] @ w
            # taken off: what the songs of one leakage group have in common beyond what two songs by one artist have in common on average
            single = sum(w[i] * w[j] * (S[m[i], m[j]] - (1.0 - e)) for i in range(len(m)) for j in range(len(m)) if groups[m[i]] == groups[m[j]])
            shared += len(np.unique(groups[m])) < len(m)
            assert abs(got[q, l] - w @ S[q, m] / np.sqrt(max(length2 - single, 0.5 * length2))) < 1e-10
    assert shared                                                          # some artists do have such songs here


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


def test_the_best_setting_for_either_mean():
    """Songs and artists may want different settings; a range that ends by itself (rule switched off, "all") is not reported as too short."""
    labels = np.r_[np.zeros(8, int), 1, 2]                                                 # one artist with eight songs, two with one
    d = {"labels": np.r_[labels, labels], "fold": np.r_[np.zeros(10, int), np.ones(10, int)], "label_count": 3}

    def right_for(which):
        s = np.zeros((20, 3))
        s[np.arange(20), d["labels"]] = np.where(np.isin(d["labels"], which), 1.0, -1.0)
        return s
    options = {0: lambda: right_for([0]), 1: lambda: right_for([1, 2]), "all": lambda: right_for([])}
    kept, note, every = controls.best_setting(options, d)
    assert (note["setting"], note["for_the_mean_over_artists"]["setting"]) == (0, 1) and note["first_or_last_of_its_grid"] and not note["for_the_mean_over_artists"]["first_or_last_of_its_grid"]
    assert (kept["songs"] == right_for([0])).all() and (kept["artists"] == right_for([1, 2])).all() and set(every) == {0, 1, "all"}
    assert note["development_mrr"]["0"] == round((8 + 2 / 3) / 10, 4) and note["for_the_mean_over_artists"]["development_mrr"]["0"] == round((1 + 2 / 3) / 3, 4)
    kept, note, every = controls.best_setting(options, d, off=0, keep_all=False)
    assert note["setting"] == 0 and not note["first_or_last_of_its_grid"] and not every
    _, note, _ = controls.best_setting(dict(reversed(options.items())), d, off=1)
    assert note["first_or_last_of_its_grid"]
    _, note, _ = controls.best_setting(options, d, open_ended=False)
    assert "first_or_last_of_its_grid" not in note
    d["fold"] = np.r_[np.ones(10, int), np.zeros(10, int)]                                 # the first fold chooses, whatever is best on the others
    first, other = right_for([0]), right_for([0])
    first[10:], other[:10] = right_for([1, 2])[10:], right_for([1, 2])[:10]
    for which in ("setting", "for_the_mean_over_artists"):
        _, note, _ = controls.best_setting({1: lambda: first, 2: lambda: other}, d)
        assert (note["setting"], note["for_the_mean_over_artists"]["setting"]) == (2, 1)


def test_settings_chosen_together_for_either_mean():
    """Part 5 of the arm on corrections against every combination tried by hand."""
    x, labels, groups, weights = corpus(2)
    d, rng = {"labels": labels, "groups": groups, "weights": weights, "label_count": AUTHORS, "fold": groups % 5}, np.random.default_rng(4)
    begun = author_scores(x @ x.T, labels, groups, weights, AUTHORS)
    begun = np.where(np.isfinite(begun), begun, 0.0)
    tried = {rule: {s: {k: (begun + rng.normal(size=begun.shape) * (0.1 + 0.1 * i)).astype(np.float32) for i, k in enumerate(names)} for s in controls.SPACES}
             for rule, names in (("one rule", (1, 2, "all")), ("another rule", (0.1, 0.2)))}
    got, develop = controls.chosen_for_either_mean(tried, begun, d), d["fold"] == 0
    for rule, parts in tried.items():
        every = {}
        for a, p in parts["words"].items():
            for b, q in parts["characters"].items():
                for c, r in parts["meaning"].items():
                    every[a, b, c] = reciprocal_ranks(sum(zscore_rows(y.astype(np.float64)) for y in (p, q, r)), labels)
        for aim in controls.AIMS:
            def figure(rr):
                return rr[develop].mean() if aim == "songs" else np.mean([rr[develop & (labels == l)].mean() for l in np.unique(labels[develop])])
            best = tuple(got[aim]["settings"][rule][s] for s in controls.SPACES)
            assert abs(figure(every[best]) - max(map(figure, every.values()))) < 1e-4 and got[aim]["combinations_tried"][rule] == len(every)
            assert abs(got[aim]["development_mrr"][rule] - figure(every[best])) < 1e-4
            ends = ((1,) if rule == "one rule" else (0.1, 0.2))                            # "all" ends a range by itself
            assert got[aim]["first_or_last_of_its_grid"][rule] == [s for s, x in zip(controls.SPACES, best) if x in ends]
            assert got[aim]["systems"][rule]["mrr"] == round(float(every[best][~develop].mean()), 4)
            assert [r["minus"] for r in got[aim]["competition_minus"]] == list(tried)
    words = controls.words_of_c4({}, {"joined": got})["joined"]
    row = {aim: next(r for r in got[aim]["competition_minus"] if r["minus"] == "one rule") for aim in controls.AIMS}
    assert words["one rule"] == {"songs": controls.in_a_word(*row["songs"]["ci95"]), "artists": controls.in_a_word(*row["artists"]["artist_mean_ci95"])}
    alone = controls.words_of_c4({"words": got["songs"]}, {"words": {"artists": got["artists"]}})["words"]      # one description: the mean over songs is in part 1
    assert alone == words
    assert [controls.in_a_word(*x) for x in ((0.01, 0.02), (-0.02, -0.01), (-0.005, 0.009), (-0.02, 0.01))] == ["better", "worse", "level", "not separated"]


def test_one_setting_for_everything():
    """Part 6 of the arm on corrections: the same setting in all three descriptions. A description with fewer patterns than a setting asks for
    keeps all it has."""
    x, labels, groups, weights = corpus(2)
    d, rng = {"labels": labels, "groups": groups, "weights": weights, "label_count": AUTHORS, "fold": groups % 5}, np.random.default_rng(6)
    begun = author_scores(x @ x.T, labels, groups, weights, AUTHORS)
    tried = {rule: {s: {k: (begun + rng.normal(size=begun.shape) * 0.3).astype(np.float32) for k in names if s != "meaning" or k not in (30, 40)} for s in controls.SPACES}
             for rule, names in (("power", (0.1, 0.5, 1.0)), ("strongest patterns only", (10, 20, 30, 40, "all")))}
    develop = d["fold"] == 0
    for first in (develop, ~develop):                                                      # two settings of two folds: the first fold chooses, whatever it is
        d["fold"] = np.where(first, 0, 1)
        got = controls.one_for_everything(tried, begun, d)
        for rule, names in (("power", (0.1, 0.5, 1.0)), ("strongest patterns only", (10, 20, 30, 40, "all"))):
            every = {k: reciprocal_ranks(sum(zscore_rows(tried[rule][s]["all" if s == "meaning" and k in (30, 40) else k].astype(np.float64)) for s in controls.SPACES), labels) for k in names}
            figure = {"songs": lambda rr, m: rr[m].mean(), "artists": lambda rr, m: np.mean([rr[m & (labels == l)].mean() for l in np.unique(labels[m])])}
            for aim, what in (("songs", "mrr"), ("artists", "artist_mean_mrr")):
                seen = {k: figure[aim](rr, first) for k, rr in every.items()}
                best = got[aim]["settings"][rule]
                assert seen[best] >= max(seen.values()) - 1e-4 and set(got[aim]["development_mrr"][rule]) == set(map(str, names))
                assert all(abs(got[aim]["development_mrr"][rule][str(k)] - v) < 1e-4 for k, v in seen.items())
                assert abs(got[aim]["systems"][rule][what] - figure[aim](every[best], ~first)) < 1e-4
                assert got[aim]["first_or_last_of_its_grid"][rule] == (best in ((0.1,) if rule == "power" else (10,)))      # the power 1 switches the rule off, and nothing is left beyond all patterns
    words = controls.words_of_c4({}, {"joined": got})["joined"]
    assert set(words) == set(tried) and all(set(x) == {"songs", "artists"} for x in words.values())
    del tried["strongest patterns only"]["meaning"]["all"]                                 # a description that lacks settings and has no "all"
    try:
        controls.one_for_everything(tried, begun, d)
    except SystemExit:
        return
    raise AssertionError("settings that do not fit together must stop the program")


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
    a, e = law["words"]["cosine"]["a_artist"], law["words"]["cosine"]["e_private"]
    assert abs(out["a_further_song_lowers_the_score_beyond"]["words"] - np.sqrt(e * (e + 1)) / a) < 0.1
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


def test_a_correction_that_its_setting_switches_off_is_the_cosine_and_counts_once():
    x = corpus(2)[0]
    S = x @ x.T
    v, U = patterns(S)
    order, rank = np.arange(len(v)), int((v > 1e-6 * v[0]).sum())
    off = {"strongest patterns dropped": {"setting": 0}, "strongest patterns only": {"setting": "all"}, "power": {"setting": 1.0}}
    on = {"strongest patterns dropped": {"setting": 1}, "strongest patterns only": {"setting": 30}, "power": {"setting": 0.5}}
    assert switched_off(off) == list(off) and switched_off(on) == []
    for weight in (np.where(order < 0, 0.0, v), np.where(order < rank, v, 0.0), np.where(order < rank, np.maximum(v, 1e-12) ** 1.0, 0.0)):
        np.testing.assert_allclose(rebuilt(v, U, weight), S, atol=1e-4)          # the faintest patterns are left out of all three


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
    for C in (0.1, 50.0, 1e4):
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


def test_an_interval_comes_from_whole_leakage_groups_drawn_with_replacement():
    """The functions draw in portions and count; here every group is drawn and added up by itself, with the same random numbers."""
    import competing_exemplars_v3 as main_run
    rng = np.random.default_rng(5)
    label_count, n = 23, 260
    labels = np.sort(rng.integers(0, label_count, n))
    labels[labels == 7] = 8                                                # an artist without a song
    groups = np.arange(n)
    for a, b in rng.integers(0, n, (50, 2)):                               # groups of two and more songs, within artists and across
        groups[groups == groups[a]] = groups[b]
    asked = rng.random(n) < 0.7
    asked[labels == 3] = False                                             # an artist of whom no song is asked about
    rr = {k: 1.0 / rng.integers(1, 9, n) for k in "ab"}
    difference, kept = rr["a"] - rr["b"], main_run.REPLICATES
    main_run.REPLICATES = 300
    try:
        row = compare(rr, [("a", "b")], groups, asked, labels, label_count)[0]
    finally:
        main_run.REPLICATES = kept
    members = [np.flatnonzero(asked & (groups == g)) for g in np.unique(groups[asked])]
    artists = [difference[asked & (labels == l)].mean() for l in range(label_count) if (asked & (labels == l)).any()]
    assert max(map(len, members)) > 1 and len(artists) == 21
    draws, over_songs = np.random.default_rng(main_run.SEED), []
    for _ in range(300):
        over_songs.append(difference[np.concatenate([members[i] for i in draws.integers(0, len(members), len(members))])].mean())
    draws = np.random.default_rng(main_run.SEED)
    over_artists = [np.mean([artists[i] for i in draws.integers(0, len(artists), len(artists))]) for _ in range(300)]
    np.testing.assert_allclose(row["ci95"], np.percentile(over_songs, [2.5, 97.5]), atol=6e-5)
    np.testing.assert_allclose(row["artist_mean_ci95"], np.percentile(over_artists, [2.5, 97.5]), atol=6e-5)
    assert abs(row["mrr_difference"] - difference[asked].mean()) < 6e-5 and abs(row["artist_mean_difference"] - np.mean(artists)) < 6e-5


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


def test_the_edges_go_and_as_many_other_lines():
    songs = [[f"{s}-{i}" for i in range(n)] for s, n in enumerate((30, 11, 12, 13))]
    without, others, number = edges_off(songs, np.random.default_rng(0))
    assert number == 3 and without[1] == others[1] == songs[1]
    assert without[0] == songs[0][3:27] and without[2] == songs[2][3:9]
    for k in (0, 2, 3):
        assert len(others[k]) == len(without[k]) == len(songs[k]) - 6 and others[k] == [x for x in songs[k] if x in set(others[k])]
        assert others[k][:3] == songs[k][:3] and others[k][-3:] == songs[k][-3:]
    hook = ["a b", "c d e", "f g h i"]                                     # a song that ends with its hook: the other lines come from the hooks inside
    song = ["x one", "x two", "x three", *hook, *(f"verse {i} {'z' * i}" for i in range(9)), *hook, "last but one", *hook]
    for seed in range(5):
        (_,), (other,), _ = edges_off([song], np.random.default_rng(seed))
        gone = [x for x in set(song) for _ in range(song.count(x) - other.count(x))]
        assert sorted(x for x in gone if x in hook) == sorted(hook) and sum(x not in hook for x in gone) == 3 and other[:3] == song[:3] and other[-3:] == song[-3:]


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


def test_the_share_of_the_noise_correction_is_chosen_where_it_is_used():
    """Parts 4 and 5 of the program on catalogue sizes: the share is the best one for artists known from k songs."""
    rng, L = np.random.default_rng(7), 8
    li = np.repeat(np.arange(L), [30, 28, 26, 25, 24, 24, 6, 5])
    gi, w, fold, K = np.arange(len(li)), np.ones(len(li)), rng.integers(0, 5, len(li)), {}
    for s in size.SPACES:
        X = rng.standard_normal((len(li), 60)) + 0.5 * rng.standard_normal((L, 60))[li] + 0.3
        X /= np.linalg.norm(X, axis=1, keepdims=True)
        K[s] = X @ X.T
    d = {"labels": li, "groups": gi, "weights": w, "label_count": L, "fold": fold}
    cut, whole = size.Cutting(d, K, few_known=True), size.Cutting(d, K)
    sums = {s: author_sums(K[s], li, gi, w, L) for s in size.SPACES}
    corrected = lambda s, t: noise_corrected(*sums[s], cut.own_part[s] * sums[s][2], t)     # no two songs here share a leakage group
    for s in size.SPACES:
        assert list(cut.tried[s]) == list(size.SHARES) and cut.tried[s][cut.share[s]] == max(cut.tried[s].values())
        assert list(whole.tried[s]) == list(size.TAKEN_OFF)
        np.testing.assert_allclose(cut.whole[s, "noise-corrected average"], corrected(s, cut.share[s]))
        np.testing.assert_allclose(cut.uncut[s, "noise-corrected average"], corrected(s, cut.share_uncut[s]))
        np.testing.assert_allclose(whole.whole[s, "noise-corrected average"], corrected(s, whole.share[s]))
        np.testing.assert_allclose(whole.tried[s][whole.share[s]], reciprocal_ranks(corrected(s, whole.share[s])[fold == 0], li[fold == 0]).mean())
    # what was counted for a share is the MRR that part 4 gives with this share on the songs of the first fold
    s, seen = size.SPACES[0], set()
    for t in size.SHARES:
        cut.share[s], cut.whole[s, "noise-corrected average"] = t, corrected(s, t)
        draw, found = np.random.default_rng(size.SEED), []
        for q in np.flatnonzero(fold == 0):
            same = np.flatnonzero((li == li[q]) & (gi != gi[q]))
            order = size.one_of_every_group(same, gi, draw)
            for k in size.KNOWN if len(order) >= max(size.KNOWN) else ():
                row = cut.rows(q, li[q], order[:k], np.setdiff1d(same, order[:k]))[s, "noise-corrected average"]
                found.append(reciprocal_ranks(row[None, :], li[[q]])[0])
        np.testing.assert_allclose(cut.tried[s][t], np.mean(found))
        seen.add(round(float(np.mean(found)), 6))
    assert len(seen) > 2                                                 # the shares do make a difference


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
