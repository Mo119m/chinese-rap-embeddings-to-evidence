#!/usr/bin/env python3
"""Does training on the artists' names do better than letting the known songs compete?

PART 1, THE SAME SONGS KNOWN. A system may use the songs of four folds and the names of their artists, and it attributes the
songs of the fifth. Every system is scored on folds 1-4 with settings chosen on fold 0 (trained on folds 1-4), once by the
mean over songs and once by the mean over artists, so that each question is asked with settings chosen for it.

  cosine                  cosine with the average song of an artist
  competition             the method, ridge 1; only the four training folds compete, so the songs to be attributed are
                          as unseen as they are for a classifier
  linear SVM              one-vs-rest, squared hinge loss
  linear SVM, balanced    the same, every artist's songs given the same total weight as all other songs together
  ridge classifier        one-vs-rest least squares (kernel ridge)
  ridge classifier, balanced   the same with equal weights: per artist, or artist against the rest
  ridge classifier, over its length   the score divided by the length of the classifier's weights: a relative of the competition,
                          which scales the songs and divides by the length after whitening (wording corrected on 31 December 2026)
  logistic regression     one model for all artists (softmax), plain or with artists weighted equally
  within-artist whitening the cosine after dividing out what varies WITHIN artists (Hatch et al. 2006), full rank, ridge tuned:
                          the competition with a crowd that knows whose songs are whose
  feature sampling        Koppel, Schler and Argamon (2011), made for many candidates: 100 random subsets of the
                          features, an artist's score is how often it is the closest, ties broken by the cosine
  fine-tuned encoder      BGE-M3 fine-tuned (LoRA, contrastive loss, 64 anchors) to bring songs by one artist together,
                          one encoder per fold; its song vectors are read with the cosine and with the competition; meaning
                          only. It learned from less: from the text as typed, stanzas cut at 512 tokens, the artist's name
                          masked, without 34 of the 226 artists and without collaborations. 27 of the 5,812 test songs, which a
                          later rule moved to a lower fold, had been among the training songs of the encoder that reads them
                          here (src/competing_exemplars_tuned_encoder_v3.py leaves them out), and the text as typed often ended
                          with the title of another song by the same artist. Both can only favour this encoder
The words, runs and vectors were chosen on fold 0 for the cosine and the competition, not for the classifiers. For the SVM and
the logistic regression the JSON also records what dividing by the length of the weights does on fold 0. For every system it
records whether size is favoured: which share of the other wrong artists a wrong artist with fewer than 20 songs is ahead of
(one half: no favour).
"Joined" adds the scores of words, characters and meaning after standardising them within a song; every description keeps the setting that is
best for it alone (src/competing_exemplars_trained_together_v3.py chooses the three together).

PART 2, IS ANYTHING LEFT ON THE TABLE. Everything else known, as in the main run. A small trained reader (one weight
per feature, the same for all artists; conditional logit) sees 19 summaries of the similarities between a song and an
artist's songs: for words, characters and meaning the fair share before and after the competition, the plain sum,
the votes added up, the nearest song and the nearest three; and the catalogue size. It is trained on the songs of four
folds, with summaries in which only these four folds compete and speak, and read on the fifth, where all songs do.

READING RULES, fixed before folds 1-4 were read for this arm with these vectors.
 T1 the method is "as good as training" in a space if the interval of its MRR minus that of the trained classifier that
    is best on fold 0 stays above -0.01, and "better" if the interval is above zero;
 T2 the same question with every artist counted once (settings and classifier chosen by the mean over artists on fold 0,
    interval resampling artists);
 T3 names are said to add something on top only if the trained reader beats the joined method with both intervals (songs,
    artists) above zero; the size of the gain is reported either way.
 The fine-tuned encoder is not a classifier trained on the same vectors and stands beside these rules; its row is reported.

    CHINESE_RAP_CORPUS=v3 python src/competing_exemplars_trained_v3.py --private-root <root> --stage svm --space words --jobs 6
    (the same for characters and meaning; then --stage logistic, which uses the GPU if there is one; then)
    CHINESE_RAP_CORPUS=v3 python src/competing_exemplars_trained_v3.py --private-root <root>
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.special import logsumexp

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from competing_exemplars import (  # noqa: E402
    author_scores, author_sums, compete, compete_with_crowd, reciprocal_ranks, unit_diagonal, zscore_rows)
from competing_exemplars_size_v3 import log_odds_curve  # noqa: E402
from competing_exemplars_v3 import (  # noqa: E402
    DEVELOPMENT_FOLD, SPACES, above, artist_means, cache_key, compare, encoder_vectors, load_spaces, song_means, summary, wrong_authors_by_size)
from corpus_v3 import V3_CONTENT_SHA256  # noqa: E402
from identity_probe_v2 import FOLDS, SEED  # noqa: E402

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

OUT = ROOT / "results" / "retrieval-v3" / "competing_exemplars_trained.json"
SVM_C = {"words": (0.01, 0.1, 1.0, 10.0, 100.0), "characters": (0.01, 0.1, 1.0, 10.0, 100.0), "meaning": (0.01, 0.1, 1.0, 10.0)}      # 100 added where 10 had been the best
LOGISTIC_C = {"words": (10.0, 100.0, 1000.0, 10000.0, 100000.0), "characters": (10.0, 100.0, 1000.0, 10000.0, 100000.0),
              "meaning": (0.1, 0.3, 1.0, 3.0, 10.0, 100.0, 1000.0, 10000.0, 100000.0)}                                                     # below 10 since 1 January 2027: 10 had been the best
RIDGES = (0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0)
BALANCES = ("none", "per artist", "against the rest")
SHARES, SUBSETS = (0.05, 0.1, 0.2, 0.4, 0.6), 100                                                 # below 0.2 since 1 January 2027: 0.2 had been the best
MARGIN = 0.01


def features(folder: Path, space: str):
    """Unit-length song vectors whose cosines are the matrix of the space."""
    return encoder_vectors(folder) if space == "meaning" else sparse.load_npz(folder / f"X_{space}.npz").tocsr().astype(np.float64)


AIMS = ("songs", "artists")


def by_aim(rr, labels, label_count):
    """The two figures a setting can be chosen by: the mean over songs and the mean over artists."""
    return {"songs": round(float(rr.mean()), 4), "artists": round(float(np.nanmean(artist_means(rr, labels, label_count))), 4)}


def choose(tried, grid=None):
    """tried: setting -> by_aim(...). The best setting for either aim, and whether it lies at an end of its grid."""
    best = {aim: max(tried, key=lambda s: tried[s][aim]) for aim in AIMS}
    note = {aim: str(best[aim]) for aim in AIMS} | {"development_mrr": {str(s): x for s, x in tried.items()}}
    if grid is not None:                                                    # grid: setting -> position on its ordered axis
        ends = min(grid.values()), max(grid.values())
        note["first_or_last_of_its_grid"] = {aim: grid[best[aim]] in ends for aim in AIMS}
    return best, note


# ------------------------------------------------------------------ support vector machines
def fit_svm(X, y, w, label_count, C, balanced, jobs):
    """One binary problem per artist; returns the weights and the constants."""
    from joblib import Parallel, delayed
    from discriminative_baseline_v3 import make_estimator
    total = w.sum()
    mass = np.bincount(y, weights=w, minlength=label_count)

    def one(l):
        target = (y == l).astype(np.int64)
        if not target.any():                                               # no text to learn from
            return np.zeros(X.shape[1]), -np.inf
        weight = np.where(target == 1, total / (2 * mass[l]), total / (2 * (total - mass[l]))) * w if balanced else w
        m = make_estimator("linear_svc", C).fit(X, target, sample_weight=weight)
        return m.coef_.ravel(), float(m.intercept_[0])

    fitted = Parallel(n_jobs=jobs, backend="threading")(delayed(one)(l) for l in range(label_count))
    return np.stack([f[0] for f in fitted]), np.asarray([f[1] for f in fitted])


def fit_svm_on_similarities(K, y, w, label_count, C, balanced, rounds=100):
    """The classifiers of fit_svm, all artists at once, from the similarities K of the training texts. Quicker if texts are long.

    A weight vector is a sum of texts, X' a. With G = K + 1 (the constant counts as one more feature, as in LIBLINEAR) the
    problem is: minimise a' G a / 2 + sum c_i max(0, 1 - s_i f_i)^2 with f = G a. If the texts inside the margin were known, a
    would solve a linear system on them; the finite Newton method (Keerthi and DeCoste 2005) guesses them, solves, looks again,
    and ends at the minimum. Returns the dual coefficients A (scores = K_new,train A + constants), the constants and the lengths
    of the weight vectors. An artist without a training text has the constant -inf.
    """
    mass, total = np.bincount(y, weights=w, minlength=label_count), w.sum()
    s = np.where(y[:, None] == np.arange(label_count), 1.0, -1.0)
    c = C * np.repeat(w[:, None], label_count, 1)
    if balanced:
        c *= np.where(s > 0, total / (2 * np.maximum(mass, 1e-12)), total / (2 * (total - mass)))
    G = np.asarray(K, dtype=np.float64) + 1.0
    A, F, inside, todo = np.zeros_like(s), np.zeros_like(s), np.ones(s.shape, bool), np.flatnonzero(mass > 0)
    for _ in range(rounds):
        S, cost, I, a, f = s[:, todo], c[:, todo], inside[:, todo], A[:, todo], F[:, todo]
        x = solve_inside(G, I, 0.5 / cost, S, np.where(I, a, 0.0))
        fx = G @ x
        solved = (((S * fx < 1.0) == I) | (np.abs(S * fx - 1.0) < 1e-7)).all(0)
        d, fd = x - a, fx - f
        one, two = np.einsum("ij,ij->j", a, fd), np.einsum("ij,ij->j", d, fd)

        def slope(t):                                                       # of the loss along d: increasing, zero at its minimum
            return one + t * two - 2.0 * (cost * S * fd * np.maximum(0.0, 1.0 - S * (f + t * fd))).sum(0)
        low, high = np.zeros(len(todo)), np.ones(len(todo))
        while (short := slope(high) < 0).any() and high.max() < 1e6:
            high = np.where(short, 2 * high, high)
        for _ in range(50):
            middle = (low + high) / 2
            short = slope(middle) < 0
            low, high = np.where(short, middle, low), np.where(short, high, middle)
        t = np.where(solved, 1.0, high)
        A[:, todo], F[:, todo] = a + t * d, f + t * fd
        inside[:, todo] = S * F[:, todo] < 1.0
        todo = todo[~solved]
        if not len(todo):
            constant = A.sum(0)
            length = np.sqrt(np.maximum(np.einsum("ij,ij->j", A, F) - constant ** 2, 1e-24))
            return A, np.where(mass > 0, constant, -np.inf), length
    raise SystemExit(f"support vector machines, C {C:g}: {len(todo)} artists not solved in {rounds} rounds")


def solve_inside(G, I, ridge, s, x, steps=5000, exactness=1e-10):
    """Conjugate gradients for (G + ridge) x = s on the texts that are inside an artist's margin, zero elsewhere."""
    scale = np.where(I, 1.0 / (G.diagonal()[:, None] + ridge), 0.0)
    r = np.where(I, s - G @ x - ridge * x, 0.0)
    goal = exactness * np.sqrt(I.sum(0))
    p = scale * r
    old = np.einsum("ij,ij->j", r, p)
    for _ in range(steps):
        busy = np.flatnonzero(np.sqrt(np.einsum("ij,ij->j", r, r)) > goal)
        if not len(busy):
            return x
        q = np.where(I[:, busy], G @ p[:, busy] + ridge[:, busy] * p[:, busy], 0.0)
        step = old[busy] / np.einsum("ij,ij->j", p[:, busy], q)
        x[:, busy] += step * p[:, busy]
        r[:, busy] -= step * q
        z = scale[:, busy] * r[:, busy]
        new = np.einsum("ij,ij->j", r[:, busy], z)
        p[:, busy] = z + new / old[busy] * p[:, busy]
        old[busy] = new
    raise SystemExit("support vector machines: a linear system was not solved")


def svm_stage(private_root: Path, space: str, jobs: int) -> int:
    started = time.time()
    d, K, folder = load_spaces(private_root, (space,))
    li, w, L, fold = d["labels"], d["weights"], d["label_count"], d["fold"]
    Ks, keep, info = K[space], {}, {"key": cache_key(folder)}
    X = features(folder, space) if space == "meaning" else None            # few dimensions: LIBLINEAR on the vectors; many: on the similarities
    if X is not None and np.abs(X[:40] @ X.T - Ks[:40]).max() > 1e-5:
        raise SystemExit(f"{space}: the vectors do not give the cached similarity matrix")

    def decide(k, C, balanced):
        train, test = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
        if X is None:
            A, bias, length = fit_svm_on_similarities(Ks[np.ix_(train, train)], li[train], w[train], L, C, balanced)
            score = Ks[np.ix_(test, train)] @ A
        else:
            coef, bias = fit_svm(X[train], li[train], w[train], L, C, balanced, jobs)
            score, length = X[test] @ coef.T, np.linalg.norm(coef, axis=1)
        print(f"  {space} fold {k} C {C:g} {'balanced' if balanced else 'plain'}: {time.time() - started:.0f}s", flush=True)
        return test, score, bias, length

    for name, balanced in (("plain", False), ("balanced", True)):
        done, tried, over_length = {}, {}, {}
        for C in SVM_C[space]:
            q, sc, bias, length = decide(DEVELOPMENT_FOLD, C, balanced)
            done[C], tried[C] = (q, sc + bias), by_aim(reciprocal_ranks(sc + bias, li[q]), li[q], L)
            over_length[f"{C:g}"] = {"score": by_aim(reciprocal_ranks((sc + bias) / length, li[q]), li[q], L),
                                     "score without the constant": by_aim(reciprocal_ranks(sc / length, li[q]), li[q], L)}
        best, note = choose(tried, {C: i for i, C in enumerate(SVM_C[space])})
        for C in sorted(set(best.values())):
            out = np.zeros((len(li), L), np.float32)
            out[done[C][0]] = done[C][1]
            for k in range(FOLDS):
                if k != DEVELOPMENT_FOLD:
                    q, sc, bias, _ = decide(k, C, balanced)
                    out[q] = sc + bias
            for aim in AIMS:
                if best[aim] == C:
                    keep[f"{name}/{aim}"] = out
        info[name] = note | {"divided_by_the_length_of_the_weights_development_mrr": over_length}
    np.savez(folder / f"trained_svm_{space}.npz", info=json.dumps(info), **keep)
    print(f"{space}: {json.dumps(info)}; {time.time() - started:.0f}s", flush=True)
    return 0


# ------------------------------------------------------------------ logistic regression
def fit_logistic(K, y, c, label_count, C, rounds=200, inner=3000, exactness=1e-7):
    """Softmax regression on the vectors behind the kernel K: minimises sum c_i loss_i + |W|^2 / (2 C).

    Newton's method, led to a large C over smaller ones (at most three times as large each time), because a step from far away
    overshoots. The directions come from conjugate gradients in single precision; the loss and its slope are computed in double
    precision. It ends when a round lowers the loss by less than the share `exactness` of its value. Returns the dual
    coefficients A (scores = K_new,train A + constants), the constants, which are defined up to a common number and sum to
    zero, the lengths of the weights and the number of conjugate gradient steps.
    """
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    v, U = torch.linalg.eigh(torch.tensor(K, device=device, dtype=torch.float64))
    keep = v > 1e-9 * v[-1]
    v, U = v[keep], U[:, keep]
    Z = U * torch.sqrt(v)                                                  # K = Z Z', and Z'Z is diagonal
    Zf, t = Z.float(), torch.tensor(y, device=device)
    weight = torch.tensor(c, device=device, dtype=torch.float64)[:, None]
    wf, Y, spread = weight.float(), torch.nn.functional.one_hot(t, label_count).double(), (v / len(y)).float()[:, None]

    def look(W, b, C):
        """The loss, its slope and the probabilities."""
        F = Z @ W + b
        P = torch.softmax(F, 1)
        loss = (weight[:, 0] * (torch.logsumexp(F, 1) - F.gather(1, t[:, None])[:, 0])).sum() + (W ** 2).sum() / (2 * C)
        R = weight * (P - Y)
        return float(loss), Z.T @ R + W / C, R.sum(0), P.float()

    def direction(gW, gb, P, C, goal):
        """Hessian d = -slope, solved until the preconditioned error has fallen to `goal`."""
        curve = (wf * P * (1 - P)).sum(0)
        MW, Mb = 1 / (curve[None, :] * spread + 1 / C), 1 / torch.clamp(curve, min=1e-6)
        rW, rb = -gW.float(), -gb.float()
        dW, db, zW, zb = torch.zeros_like(rW), torch.zeros_like(rb), MW * rW, Mb * rb
        pW, pb = zW, zb
        first = old = (rW * zW).sum() + (rb * zb).sum()
        for step in range(1, inner + 1):
            D = Zf @ pW + pb
            D = wf * P * (D - (P * D).sum(1, keepdim=True))
            qW, qb = Zf.T @ D + pW / C, D.sum(0)
            far = old / ((pW * qW).sum() + (pb * qb).sum())
            dW, db, rW, rb = dW + far * pW, db + far * pb, rW - far * qW, rb - far * qb
            zW, zb = MW * rW, Mb * rb
            new = (rW * zW).sum() + (rb * zb).sum()
            if new <= goal * first:
                break
            pW, pb, old = zW + new / old * pW, zb + new / old * pb, new
        return dW.double(), db.double(), step

    W, b = torch.zeros((Z.shape[1], label_count), device=device, dtype=torch.float64), torch.zeros(label_count, device=device, dtype=torch.float64)
    path = np.geomspace(min(C, 10.0), C, 1 + max(0, int(np.ceil(np.log(C / 10.0) / np.log(3.0)))))
    taken = 0
    for now in path.tolist():
        loss, gW, gb, P = look(W, b, now)
        begin, before = max(float(gW.abs().max()), float(gb.abs().max())), float("inf")
        for _ in range(rounds):
            size = max(float(gW.abs().max()), float(gb.abs().max()))
            if before - loss <= (exactness if now == path[-1] else 1e-4) * loss:
                break
            before = loss
            dW, db, steps = direction(gW, gb, P, now, min(0.01, size / begin))
            taken += steps
            down, s = float((gW * dW).sum() + (gb * db).sum()), 1.0
            while (new := look(W + s * dW, b + s * db, now))[0] > loss + 1e-4 * s * down + 1e-12 * abs(loss) and s > 1e-6:
                s /= 2
            W, b, (loss, gW, gb, P) = W + s * dW, b + s * db, new
        else:
            raise SystemExit(f"logistic regression, C {now:g}: {rounds} rounds were not enough, slope {size:.1e}")
    b = b - b.mean()
    return ((U / torch.sqrt(v)) @ W).cpu().numpy(), b.cpu().numpy(), torch.linalg.norm(W, dim=0).cpu().numpy(), taken


def logistic_stage(private_root: Path, space: str) -> int:
    started = time.time()
    d, K, folder = load_spaces(private_root, (space,))
    li, w, L, fold = d["labels"], d["weights"], d["label_count"], d["fold"]
    Ks, done, tried, over_length, most = K[space], {}, {}, {}, 0

    def decide(k, C, equal):
        train, q = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
        c = w[train].copy()
        if equal:
            c /= np.bincount(li[train], weights=w[train], minlength=L)[li[train]]
            c *= w[train].sum() / c.sum()
        A, bias, length, taken = fit_logistic(Ks[np.ix_(train, train)], li[train], c, L, C)
        print(f"  {space} fold {k} C {C:g} {'artists weighted equally' if equal else 'plain'}: {taken} steps, {time.time() - started:.0f}s", flush=True)
        return q, Ks[np.ix_(q, train)] @ A, bias, length, taken

    grid = {(C, e): i for e in (False, True) for i, C in enumerate(LOGISTIC_C[space])}
    for setting in grid:
        q, sc, bias, length, taken = decide(DEVELOPMENT_FOLD, *setting)
        most = max(most, taken)
        done[setting], tried[setting] = (q, sc + bias), by_aim(reciprocal_ranks(sc + bias, li[q]), li[q], L)
        over_length[str(setting)] = by_aim(reciprocal_ranks((sc + bias) / length, li[q]), li[q], L)
    best, note = choose(tried, grid)
    keep = {}
    for setting in dict.fromkeys(best.values()):
        out = np.zeros((len(li), L), np.float32)
        out[done[setting][0]] = done[setting][1]
        for k in range(FOLDS):
            if k != DEVELOPMENT_FOLD:
                q, sc, bias, _, taken = decide(k, *setting)
                out[q], most = sc + bias, max(most, taken)
        for aim in AIMS:
            if best[aim] == setting:
                keep[f"scores/{aim}"] = out
    info = {"key": cache_key(folder), "scores": note | {"settings_are": "(C, artists weighted equally)", "most_steps_taken": most,
                                                        "divided_by_the_length_of_the_weights_development_mrr": over_length}}
    np.savez(folder / f"trained_logistic_{space}.npz", info=json.dumps(info), **keep)
    print(f"{space}: {json.dumps(info)}; {time.time() - started:.0f}s", flush=True)
    return 0


# ------------------------------------------------------------------ ridge classifiers, feature sampling
def ridge_classifier(K, labels, weights, label_count, train, queries, lam, balance="none"):
    """One-vs-rest least squares with targets 1 and 0 in the dual.

    balance "none": every song as it is weighted in the corpus; "per artist": every artist the same total weight in one
    regression; "against the rest": one regression per artist, the artist's songs and all others the same total weight.
    Returns the scores and the lengths of the artists' weight vectors; an artist without a training text scores -inf.
    """
    y, w = labels[train], weights[train]
    Y = np.zeros((len(train), label_count))
    Y[np.arange(len(train)), y] = 1.0
    mass = np.bincount(y, weights=w, minlength=label_count)
    k, new = K[np.ix_(train, train)], K[np.ix_(queries, train)]
    if balance in ("none", "per artist"):
        c = w if balance == "none" else w / mass[y] * w.sum() / label_count
        A = k + np.diag(lam / c)                                          # weighted ridge: (K + lam C^-1) a = y
        B = cho_solve(cho_factor(A, lower=True, overwrite_a=True, check_finite=False), Y, check_finite=False)
        return np.where(mass > 0, new @ B, -np.inf), np.sqrt(np.maximum(np.einsum("il,il->l", B, k @ B), 1e-12))
    # against the rest: negatives keep weight w, positives get w * (rest / own); a low-rank change of one inverse
    A = k + np.diag(lam / w)
    B = cho_solve(cho_factor(A, lower=True, overwrite_a=True, check_finite=False), np.eye(len(train)), check_finite=False)
    out, length = np.zeros((len(queries), label_count)), np.ones(label_count)
    for l in range(label_count):
        p = np.flatnonzero(y == l)
        if not len(p):
            out[:, l] = -np.inf
            continue
        gain = (w.sum() - mass[l]) / mass[l]
        t = lam / w[p] * (1.0 - 1.0 / gain)                               # what is taken off the diagonal
        b = B[p].sum(0)
        a = b + B[:, p] @ np.linalg.solve(np.diag(1.0 / t) - B[np.ix_(p, p)], b[p])
        out[:, l], length[l] = new @ a, np.sqrt(max(float(a @ (k @ a)), 1e-12))
    return out, length


def within_artist_whitening(K, labels, weights, train, lam):
    """Similarities after dividing out what varies within artists: K - K_r B' (B K_rr B' + lam I)^-1 B K_r', where B X_r are the
    training songs minus the average song of their artist, times the root of their weight. B = identity is the competition."""
    y, root = labels[train], np.sqrt(weights[train])
    H = np.zeros((len(train), int(labels.max()) + 1))
    H[np.arange(len(train)), y] = 1.0
    G = H * weights[train][:, None] / np.maximum(np.bincount(y, weights=weights[train], minlength=H.shape[1]), 1e-12)
    A = np.asarray(K[:, train], dtype=np.float64)
    A = (A - (A @ G) @ H.T) * root                                          # K_r B'
    R = (A[train] - H @ (G.T @ A[train])) * root[:, None]                   # B K_rr B'
    R[np.diag_indices_from(R)] += lam
    return unit_diagonal(K - A @ cho_solve(cho_factor(R, lower=True, overwrite_a=True, check_finite=False), A.T, check_finite=False))


def feature_sampling(X, labels, weights, label_count, train, queries, share, rng):
    """How often each artist is the closest over random subsets of the features; the cosine breaks ties."""
    member = sparse.csr_matrix((weights[train], (labels[train], np.arange(len(train)))), shape=(label_count, len(train)))
    P = np.asarray((member @ X[train]).todense(), dtype=np.float32)
    square = P ** 2
    Xq = X[queries].tocsr().astype(np.float32)
    plain = np.asarray(Xq @ P.T) / np.sqrt(square.sum(1))
    votes = np.zeros((len(queries), label_count))
    for _ in range(SUBSETS):
        keep = (rng.random(X.shape[1]) < share).astype(np.float32)
        part = Xq.copy()
        part.data = part.data * keep[part.indices]
        score = np.asarray(part @ P.T) / np.sqrt(np.maximum(square @ keep, 1e-12))
        found = np.flatnonzero(score.max(1) > 0)                            # a subset that leaves nothing of a song does not vote
        votes[found, score[found].argmax(1)] += 1
    return votes + np.clip(plain, 0, 0.999)


# ------------------------------------------------------------------ a trained reader on top
def reader_features(K, labels, groups, weights, label_count, train, support):
    """19 summaries per (song, artist), standardised within a song. `support` marks the songs whose artists are known: only they
    compete and speak. The log-odds curves are fitted on pairs of the songs `train`."""
    n = len(labels)
    known = np.where(support, weights, 0.0)
    rows = [np.flatnonzero((labels == l) & support) for l in range(label_count)]
    W = np.zeros((n, label_count))
    W[np.arange(n), labels] = known
    names, F, there = [], [], None

    def add(name, x):
        z = np.where(there, x, np.nan)
        z = (z - np.nanmean(z, 1, keepdims=True)) / np.maximum(np.nanstd(z, 1, keepdims=True), 1e-9)
        names.append(name)
        F.append(np.where(there, z, 0).astype(np.float32))
    for space, Ks in K.items():
        S = compete(Ks) if support.all() else compete_with_crowd(Ks, np.flatnonzero(support))
        credit, square, count = author_sums(S, labels, groups, weights, label_count, support=support)
        if there is None:
            there = count > 1e-9
        add(f"{space}: fair share, competition", credit / np.sqrt(np.maximum(square, 1e-12)))
        add(f"{space}: fair share, cosine", np.where(there, author_scores(Ks, labels, groups, weights, label_count, support=support), 0))
        add(f"{space}: sum", credit)
        G = log_odds_curve(S, labels, groups, train, np.random.default_rng(SEED))(S)
        votes = G @ W
        nearest, three = np.zeros((n, label_count)), np.zeros((n, label_count))
        for l, m in enumerate(rows):
            if not len(m):
                continue
            own = groups[:, None] == groups[m][None, :]
            votes[:, l] -= (G[:, m] * own) @ weights[m]
            x = np.sort(np.where(own, -np.inf, S[:, m]), axis=1)[:, ::-1]
            nearest[:, l] = np.where(np.isfinite(x[:, 0]), x[:, 0], 0)
            with np.errstate(all="ignore"), warnings.catch_warnings():
                warnings.simplefilter("ignore")
                three[:, l] = np.nan_to_num(np.nanmean(np.where(np.isfinite(x[:, :3]), x[:, :3], np.nan), 1))
        add(f"{space}: votes added up", votes)
        add(f"{space}: nearest song", nearest)
        add(f"{space}: nearest three", three)
    names.append("log of the number of songs")
    F.append(np.where(there, np.log(np.maximum(count, 1e-9)), 0).astype(np.float32))
    return names, np.stack(F, 2), there


def fit_reader(X, there, labels, weights, l2=1.0):
    """One weight per feature, the same for every artist (conditional logit)."""
    X = X.astype(np.float64)
    rows = np.arange(len(labels))

    def loss(b):
        u = np.where(there, X @ b, -np.inf)
        z = logsumexp(u, axis=1, keepdims=True)
        P = np.exp(u - z)
        P[rows, labels] -= 1.0
        return -(weights * (u[rows, labels] - z[:, 0])).sum() + l2 / 2 * b @ b, np.einsum("ql,qlf->f", weights[:, None] * P, X) + l2 * b
    return minimize(loss, np.zeros(X.shape[2]), jac=True, method="L-BFGS-B", options={"maxiter": 300}).x


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--private-root", type=Path, required=True)
    parser.add_argument("--stage", choices=("svm", "logistic", "compare"), default="compare")
    parser.add_argument("--space", choices=SPACES)
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    root = args.private_root.resolve()
    if args.stage != "compare":
        for space in ((args.space,) if args.space else SPACES):
            svm_stage(root, space, args.jobs) if args.stage == "svm" else logistic_stage(root, space)
        return 0

    started = time.time()
    d, K, folder = load_spaces(root)
    li, gi, w, L, fold = d["labels"], d["groups"], d["weights"], d["label_count"], d["fold"]
    n = len(li)
    key_now = cache_key(folder)
    confirm, develop = fold != DEVELOPMENT_FOLD, fold == DEVELOPMENT_FOLD
    songs = np.bincount(li, minlength=L)
    small = songs[li] < 20
    by_fold = [(np.flatnonzero(fold == k), np.flatnonzero(fold != k)) for k in range(FOLDS)]
    scores, chosen = {aim: {} for aim in AIMS}, {}                          # aim -> (space, system) -> scores

    def described_by_four_folds(S_of_fold):
        """Fair share, artists described by the training folds."""
        out = np.zeros((n, L))
        for k, (q, _) in enumerate(by_fold):
            out[q] = author_scores(S_of_fold(k), li, gi, w, L, queries=q, support=fold != k)
        return out

    def both(space, system, x):
        for aim in AIMS:
            scores[aim][space, system] = x

    def tuned(space, system, options, make, grid=None):
        """Settings chosen on fold 0 for either aim; make(k, setting) gives the scores of the songs of fold k."""
        first = {o: make(DEVELOPMENT_FOLD, o) for o in options}
        best, note = choose({o: by_aim(reciprocal_ranks(x, li[q0]), li[q0], L) for o, x in first.items()}, grid)
        for aim in AIMS:
            if aim == "artists" and best[aim] == best["songs"]:
                scores[aim][space, system] = scores["songs"][space, system]
                continue
            out = np.zeros((n, L))
            for k, (q, _) in enumerate(by_fold):
                out[q] = first[best[aim]] if k == DEVELOPMENT_FOLD else make(k, best[aim])
            scores[aim][space, system] = out
        chosen[f"{space}/{system}"] = note
    q0 = by_fold[DEVELOPMENT_FOLD][0]

    # ---------------------------------------------------------------- part 1
    for space in SPACES:
        Ks = K[space]
        both(space, "cosine", described_by_four_folds(lambda k: Ks))
        both(space, "competition", described_by_four_folds(lambda k: compete_with_crowd(Ks, by_fold[k][1])))
        for name, file, keys in (("linear SVM", "svm", ("plain", "balanced")), ("logistic regression", "logistic", ("scores",))):
            z = np.load(folder / f"trained_{file}_{space}.npz")
            info = json.loads(str(z["info"]))
            if info.pop("key") != key_now:
                raise SystemExit(f"{space}: the stored {name} scores belong to another text or other features")
            for key in keys:
                label = name + (", balanced" if key == "balanced" else "")
                chosen[f"{space}/{label}"] = info[key]
                for aim in AIMS:
                    scores[aim][space, label] = z[f"{key}/{aim}"].astype(np.float64)

        def ridge(k, setting, over_length=False):
            q, s = by_fold[k]
            x, length = ridge_classifier(Ks, li, w, L, s, q, *setting)
            return x / length if over_length else x
        plain = {(lam, "none"): i for i, lam in enumerate(RIDGES)}
        balanced = {(lam, b): i for b in BALANCES[1:] for i, lam in enumerate(RIDGES)}
        tuned(space, "ridge classifier", plain, ridge, plain)
        tuned(space, "ridge classifier, balanced", balanced, ridge, balanced)
        tuned(space, "ridge classifier, over its length", {**plain, **balanced}, lambda k, o: ridge(k, o, True), {**plain, **balanced})
        tuned(space, "within-artist whitening", RIDGES, lambda k, lam: author_scores(
            within_artist_whitening(Ks, li, w, by_fold[k][1], lam), li, gi, w, L, queries=by_fold[k][0], support=fold != k), {lam: i for i, lam in enumerate(RIDGES)})
        if space != "meaning":
            X = features(folder, space)
            tuned(space, "feature sampling", SHARES, lambda k, a: feature_sampling(X, li, w, L, by_fold[k][1], by_fold[k][0], a, np.random.default_rng(SEED)),
                  {a: i for i, a in enumerate(SHARES)})
            del X
        print(f"{space} at {time.time() - started:.0f}s", flush=True)

    # the fine-tuned encoder: one per fold, song vectors = mean of its stanza vectors, in the trainer's order, for September's songs
    owner = np.repeat(np.arange(len(d["september_stanzas"])), d["september_stanzas"])
    tuned_encoder = {}
    for k in range(FOLDS):
        v = np.load(root / "work" / "private-identity-encoder-v3" / f"fine_tuned_chunk_vectors_fold{k}_gradcache64.npy")
        if len(v) != len(owner):
            raise SystemExit("the fine-tuned vectors do not match the corpus")
        Z = song_means(v, d["september_song"][owner], n)
        tuned_encoder[k] = Z @ Z.T
    both("meaning", "fine-tuned encoder, cosine", described_by_four_folds(lambda k: tuned_encoder[k]))
    both("meaning", "fine-tuned encoder, competition", described_by_four_folds(lambda k: compete_with_crowd(tuned_encoder[k], by_fold[k][1])))
    del tuned_encoder

    trained = ("linear SVM", "linear SVM, balanced", "ridge classifier", "ridge classifier, balanced", "ridge classifier, over its length",
               "logistic regression", "within-artist whitening")
    for aim in AIMS:
        for system in ("cosine", "competition", *trained):
            scores[aim]["joined", system] = sum(zscore_rows(scores[aim][x, system]) for x in SPACES)
        scores[aim]["joined", "competition, fine-tuned encoder for meaning"] = sum(
            zscore_rows(scores[aim][x, "competition"]) for x in ("words", "characters")) + zscore_rows(scores[aim]["meaning", "fine-tuned encoder, competition"])

    table, verdict = {}, {"T1_as_good_as_training": {}, "T1_better_than_training": {}, "T2_as_good_artist_mean": {}, "T2_better_artist_mean": {}}
    for space in (*SPACES, "joined"):
        table[space] = {}
        for aim, low, rules in (("songs", "ci95", ("T1_as_good_as_training", "T1_better_than_training")),
                                ("artists", "artist_mean_ci95", ("T2_as_good_artist_mean", "T2_better_artist_mean"))):
            rr = {system: reciprocal_ranks(x, li) for (sp, system), x in scores[aim].items() if sp == space}
            rows = compare(rr, [("competition", system) for system in rr if system != "competition"], gi, confirm, li, L)
            on_fold_0 = {system: by_aim(x[develop], li[develop], L) for system, x in rr.items()}
            few_wrong = {system: wrong_authors_by_size(x[confirm], li[confirm], songs, (("few", 1, 19),))["few"]["ahead_of"]
                         for (sp, system), x in scores[aim].items() if sp == space}
            strongest = max(trained, key=lambda system: on_fold_0[system][aim])
            row = next(r for r in rows if r["minus"] == strongest)
            verdict[rules[0]][space], verdict[rules[1]][space] = row[low][0] > -MARGIN, row[low][0] > 0
            table[space][f"settings chosen for the mean over {aim}"] = {
                "systems": {system: summary(x[confirm], li[confirm], L, w[confirm], small[confirm])
                            | {"wrong_artists_with_fewer_than_20_songs_are_ahead_of": few_wrong[system]} for system, x in rr.items()},
                "development_mrr": on_fold_0, "competition_minus": rows, "strongest_trained_classifier_on_fold_0": strongest}
            print(f"\n{space}, chosen for the mean over {aim}   (strongest trained on fold 0: {strongest})", flush=True)
            for system, x in table[space][f"settings chosen for the mean over {aim}"]["systems"].items():
                r = next((r for r in rows if r["minus"] == system), None)
                print(f"   {system:46s} {x['mrr']:.4f}  R@1 {x['recall_at_1']:.4f}  artists {x['artist_mean_mrr']:.4f}  <20 {x['mrr_artists_with_fewer_than_20_songs']:.4f}"
                      f"  wrong ones {few_wrong[system]:.2f}"
                      + (f"   competition minus it {r['mrr_difference']:+.4f} {r['ci95']}  artists {r['artist_mean_difference']:+.4f} {r['artist_mean_ci95']}" if r else ""), flush=True)
    del scores

    # ---------------------------------------------------------------- part 2
    plain = sum(zscore_rows(author_scores(compete(K[s]), li, gi, w, L)) for s in SPACES)
    read, weights_of = np.zeros((n, L)), []
    for k, (q, s) in enumerate(by_fold):
        names, F, there = reader_features(K, li, gi, w, L, s, fold != k)          # trained knowing the names of four folds only
        b = fit_reader(F[s], there[s], li[s], w[s])
        _, F, there = reader_features(K, li, gi, w, L, s, np.ones(n, bool))      # read with every other song known
        read[q] = np.where(there[q], F[q].astype(np.float64) @ b, -np.inf)
        weights_of.append(b)
        del F
        print(f"  reader, fold {k}: {reciprocal_ranks(read[q], li[q]).mean():.4f} against {reciprocal_ranks(plain[q], li[q]).mean():.4f}; "
              f"{time.time() - started:.0f}s", flush=True)
    rr = {"competition, joined": reciprocal_ranks(plain, li), "trained reader": reciprocal_ranks(read, li)}
    on_top = compare(rr, [("trained reader", "competition, joined")], gi, confirm, li, L)[0]
    verdict["T3_names_add_on_top"] = above(on_top)
    print("trained reader", on_top, flush=True)
    payload = {"arm": "competing exemplars against trained systems",
               "corpus": {"content_sha256": V3_CONTENT_SHA256, "songs": n, "artists": L},
               "queries": int(confirm.sum()), "settings": chosen, "same_information": table,
               "fine_tuned_encoder_note": "learned from stanzas of the text as typed cut at 512 tokens, the artist's name masked, without 34 of the 226 artists and "
                                          "without collaborations; the songs of these artists are attributed all the same; the text as typed often ended with the "
                                          "title of another song by the same artist (src/competing_exemplars_tuned_encoder_v3.py)",
               "reader_on_top": {"systems": {s: summary(x[confirm], li[confirm], L, w[confirm], small[confirm]) for s, x in rr.items()},
                                 "difference": on_top,
                                 "mean_weight_over_folds": {a: round(float(b), 3) for a, b in zip(names, np.mean(weights_of, 0))}},
               "margin": MARGIN, "verdict": verdict,
               "privacy": "Aggregate scores only: no text, song identifier, per-artist value, vector or similarity.",
               "minutes_without_the_svm_and_logistic_stages": round((time.time() - started) / 60, 2)}
    args.out.write_bytes((json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    print(json.dumps(verdict, indent=1))
    print(f"wrote {args.out.name} in {payload['minutes_without_the_svm_and_logistic_stages']} min")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
