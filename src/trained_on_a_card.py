#!/usr/bin/env python3
"""The trained rivals calculated with PyTorch, on a graphics card if there is one.

A careful search for the settings of a support vector machine takes a few hundred fits, and with ten thousand known texts one
fit on the processor takes minutes. Nothing about the classifiers changes. `support_vector_machines` ends at the minimum that
fit_svm_on_similarities in src/competing_exemplars_trained_v3.py finds, `ridge_classifiers` solves the equations of
ridge_classifier there, and `competition` those of scores_of_the_known in src/competing_exemplars.py.
tests/test_trained_on_a_card.py compares them with these functions and with LIBLINEAR.

`support_vector_machines_on_vectors` finds the same minimum from the vectors of the texts instead of their similarities. It is for a
description with fewer numbers per text than there are texts, such as an embedding of 1,024 numbers for 13,000 texts. There the
equations between texts are badly conditioned when errors are expensive, and the other function can stop without an answer; the
equations between the numbers of a vector are few and well conditioned.

Directions are looked for in single precision. Whether an answer is right is decided in double precision.
"""

from __future__ import annotations

import numpy as np


SHARE_OF_THE_CARD = 0.7                                                      # more is never taken


def card():
    """Windows lends a program main memory when the card is full, and everything becomes many times slower. With a limit PyTorch clears away
    what it keeps for later use instead."""
    import torch
    if not torch.cuda.is_available():
        return "cpu"
    torch.cuda.set_per_process_memory_fraction(SHARE_OF_THE_CARD)
    return "cuda"


def up(x):
    """An array on the card, in double precision. It is converted there, so that the main memory holds no second copy."""
    import torch
    return torch.from_numpy(np.ascontiguousarray(x)).to(card()).to(torch.float64)


class Similarities:
    """The matrix K + 1 of the known texts; the one is the constant of the classifiers, as in LIBLINEAR.

    Kept as the deviation from the mean similarity, in double and in single precision, and a number: what all texts share is
    the strongest direction by far, and taking it out keeps the products in single precision exact enough."""

    def __init__(self, K):
        self.exact = up(K)
        mean = float(self.exact.mean())
        self.exact -= mean
        self.quick, self.level = self.exact.float(), 1.0 + mean

    def times(self, x, rows=2048):
        """In portions of 2,048 rows: long steps in double precision would make the screen stutter."""
        import torch
        return torch.cat([self.exact[i:i + rows] @ x for i in range(0, len(self.exact), rows)]) + self.level * x.sum(0)

    def quickly(self, x):
        return self.quick @ x + (self.level * x.double().sum(0)).float()

    def diagonal(self):
        return self.exact.diagonal() + self.level


def step_inside(G, inside, ridge, right, steps=600, exactness=1e-4):
    """Conjugate gradients in single precision for (G + ridge) x = right on the texts inside a margin, zero elsewhere. The columns of
    `right` have length one; the best answer after `steps` steps is good enough, because the caller looks at what is left over."""
    import torch
    scale = torch.where(inside, 1.0 / (G.diagonal().float()[:, None] + ridge), 0.0)
    x, r = torch.zeros_like(right), right.clone()
    z = scale * r
    p, old = z.clone(), (r * z).sum(0)
    for _ in range(steps):
        if not (r.norm(dim=0) > exactness).any():
            break
        q = torch.where(inside, G.quickly(p) + ridge * p, 0.0)
        far = old / torch.clamp((p * q).sum(0), min=1e-30)
        x += far * p
        r -= far * q
        z = scale * r
        new = (r * z).sum(0)
        p = z + new / torch.clamp(old, min=1e-30) * p
        old = new
    return x


def solve_inside(G, inside, ridge, s, x, exactness):
    """(G + ridge) x = s on the texts inside an author's margin, zero elsewhere; x is the first guess. Returns x and G x.

    What is left over is calculated in double precision and solved for again in single precision until it is small enough."""
    import torch
    goal = exactness * torch.sqrt(inside.sum(0).double())
    Gx, before = G.times(x), None
    for _ in range(200):
        left = torch.where(inside, s - Gx - ridge * x, 0.0)
        size = left.norm(dim=0)
        busy = torch.nonzero(size > goal)[:, 0]
        if not len(busy):
            return x, Gx
        if before is not None and float((size[busy] / before[busy]).max()) > 0.9 and float(size[busy].max()) > 10 * float(before[busy].max()):
            break
        before = size
        d = step_inside(G, inside[:, busy], ridge[:, busy].float(), (left[:, busy] / size[busy]).float()).double() * size[busy]
        x[:, busy] += d
        Gx[:, busy] += G.times(d)
    raise SystemExit("support vector machines: a linear system was not solved")


def lowest(S, cost, f, fd, one, two):
    """How far to go from the scores f along fd until the loss is lowest; half the squared length of the weights changes by one * t + two * t ** 2 / 2."""
    import torch

    def slope(t):                                                           # of the loss: increasing, zero at its minimum
        return one + t * two - 2.0 * (cost * S * fd * torch.clamp(1.0 - S * (f + t * fd), min=0.0)).sum(0)
    low, high = torch.zeros_like(one), torch.ones_like(one)
    while bool((short := slope(high) < 0).any()) and float(high.max()) < 1e6:
        high = torch.where(short, 2 * high, high)
    for _ in range(50):
        middle = (low + high) / 2
        short = slope(middle) < 0
        low, high = torch.where(short, middle, low), torch.where(short, high, middle)
    return high


def support_vector_machines(K, y, w, label_count, C, balanced, start=None, rounds=200):
    """fit_svm_on_similarities, the same arguments and answers; `start`: dual coefficients of a fit with a similar C, to begin with.
    K may be given as `Similarities`, so that several fits use one copy on the card.

    The finite Newton method (Keerthi and DeCoste 2005): guess which texts lie inside the margin, solve a linear system on them, look
    again. The first rounds solve it roughly. An author is finished when the texts found inside, after an exact solution, are those that
    were guessed; this is the minimum, wherever one began."""
    import torch
    double = {"device": card(), "dtype": torch.float64}
    mass, total = np.bincount(y, weights=w, minlength=label_count), w.sum()
    s = np.where(y[:, None] == np.arange(label_count), 1.0, -1.0)
    c = C * np.repeat(w[:, None], label_count, 1)
    if balanced:
        c *= np.where(s > 0, total / (2 * np.maximum(mass, 1e-12)), total / (2 * (total - mass)))
    G, s, c = K if isinstance(K, Similarities) else Similarities(K), up(s), up(c)
    A = torch.zeros_like(s) if start is None else up(start).clone()
    F = G.times(A)
    inside = s * F < 1.0
    todo = torch.from_numpy(np.flatnonzero(mass > 0)).to(s.device)
    for _ in range(rounds):
        S, cost, I, a, f = s[:, todo], c[:, todo], inside[:, todo], A[:, todo], F[:, todo]
        ridge = 0.5 / cost
        x, fx = solve_inside(G, I, ridge, S, torch.where(I, a, 0.0), 1e-4)
        near = torch.nonzero((((S * fx < 1.0) == I) | ((S * fx - 1.0).abs() < 1e-2)).all(0))[:, 0]
        solved = torch.zeros(len(todo), dtype=torch.bool, device=s.device)
        if len(near):                                                      # the right texts, it seems: solve exactly and look again
            xn, fn = solve_inside(G, I[:, near], ridge[:, near], S[:, near], x[:, near], 1e-10)
            x[:, near], fx[:, near] = xn, fn
            solved[near] = (((S[:, near] * fn < 1.0) == I[:, near]) | ((S[:, near] * fn - 1.0).abs() < 1e-7)).all(0)
        d, fd = x - a, fx - f
        t = torch.where(solved, 1.0, lowest(S, cost, f, fd, (a * fd).sum(0), (d * fd).sum(0)))
        A[:, todo], F[:, todo] = a + t * d, f + t * fd
        inside[:, todo] = S * F[:, todo] < 1.0
        todo = todo[~solved]
        if not len(todo):
            constant = A.sum(0)
            length = torch.sqrt(torch.clamp((A * F).sum(0) - constant ** 2, min=1e-24))
            return A.cpu().numpy(), np.where(mass > 0, constant.cpu().numpy(), -np.inf), length.cpu().numpy()
    raise SystemExit(f"support vector machines, C {C:g}: {len(todo)} authors not solved in {rounds} rounds")


class Vectors:
    """The vectors X of the known texts, each with a one behind it, the constant of the classifiers.

    Kept in coordinates in which they are as good as uncorrelated, Y = X R^-1 with R'R = X'X; weights u there are R^-1 u here, and half their
    squared length is u'Lu / 2 with L = R^-T R^-1. So the direction that all texts share does not drown the others in single precision."""

    def __init__(self, X):
        import torch
        X = up(X)
        X = torch.cat([X, torch.ones((len(X), 1), dtype=X.dtype, device=X.device)], 1)
        square, one = X.T @ X, torch.eye(X.shape[1], dtype=X.dtype, device=X.device)
        R = torch.linalg.cholesky(square + 1e-9 * square.diagonal().mean() * one, upper=True)
        self.back = torch.linalg.solve_triangular(R, one, upper=True)
        self.exact, self.length = X @ self.back, self.back.T @ self.back
        self.quick = self.exact.float()


def weights_inside(X, inside, cost, s, u, portion=8, steps=300, goal=1e-8):
    """The weights with (L + 2 Y'cY) u = 2 Y'cs over the texts inside each author's margin; the u that is given is the first guess.

    Conjugate gradients in double precision, led by a Cholesky factor in single precision. They end when the error, measured in the norm
    of the matrix, is below `goal`; then no score is wrong by more than 1.5 times as much, because the vectors have length one."""
    import torch
    out = u.clone()
    for i in range(0, u.shape[1], portion):
        at = slice(i, i + portion)
        c = torch.where(inside[:, at], 2.0 * cost[:, at], 0.0)

        def times(x):
            return X.length @ x + X.exact.T @ (c * (X.exact @ x))
        part = X.quick[None] * torch.sqrt(c).float().T[:, :, None]
        H = part.transpose(1, 2) @ part + X.length.float()
        del part
        mean = H.diagonal(dim1=1, dim2=2).mean(1, keepdim=True)
        for more in (1e-7, 1e-6, 1e-5, 1e-4, 1e-3):                          # a larger addition costs steps, not exactness
            H.diagonal(dim1=1, dim2=2).add_(more * mean)
            lead, failed = torch.linalg.cholesky_ex(H)
            if not bool(failed.any()):
                break
        else:
            raise SystemExit("support vector machines: no factor in single precision")
        del H

        def led(r):
            return torch.cholesky_solve(r.T.float()[:, :, None], lead)[:, :, 0].T.double()
        x = out[:, at].clone()
        r = X.exact.T @ (c * s[:, at]) - times(x)
        z = led(r)
        p, old = z.clone(), (r * z).sum(0)
        for _ in range(steps):
            if float(old.max()) < goal ** 2:
                break
            q = times(p)
            far = torch.where(old < goal ** 2, 0.0, old / torch.clamp((p * q).sum(0), min=1e-300))
            x += far * p
            r -= far * q
            z = led(r)
            new = (r * z).sum(0)
            p = z + new / torch.clamp(old, min=1e-300) * p
            old = new
        else:
            raise SystemExit(f"support vector machines: a linear system was not solved, {float(old.max()) ** 0.5:.1e}")
        out[:, at] = x
    return out


def support_vector_machines_on_vectors(X, y, w, label_count, C, balanced, start=None, rounds=200):
    """The classifiers of `support_vector_machines` from the vectors of the known texts: weights (numbers x authors), constants, lengths of the
    weights, and what the next fit with a similar C can `start` from. X may be given as `Vectors`. Scores: new vectors @ weights + constants.

    The same finite Newton method, with the same end: the texts found inside the margin after an exact solution are those that were guessed."""
    import torch
    mass, total = np.bincount(y, weights=w, minlength=label_count), w.sum()
    s = np.where(y[:, None] == np.arange(label_count), 1.0, -1.0)
    c = C * np.repeat(w[:, None], label_count, 1)
    if balanced:
        c *= np.where(s > 0, total / (2 * np.maximum(mass, 1e-12)), total / (2 * (total - mass)))
    X, s, c = X if isinstance(X, Vectors) else Vectors(X), up(s), up(c)
    U = torch.zeros((X.exact.shape[1], label_count), dtype=torch.float64, device=s.device) if start is None else up(start).clone()
    F = X.exact @ U
    inside = s * F < 1.0
    todo = torch.from_numpy(np.flatnonzero(mass > 0)).to(s.device)
    for _ in range(rounds):
        S, cost, I, u, f = s[:, todo], c[:, todo], inside[:, todo], U[:, todo], F[:, todo]
        best = weights_inside(X, I, cost, S, u)
        fb = X.exact @ best
        solved = (((S * fb < 1.0) == I) | ((S * fb - 1.0).abs() < 1e-7)).all(0)
        d, fd = best - u, fb - f
        t = torch.where(solved, 1.0, lowest(S, cost, f, fd, (u * (X.length @ d)).sum(0), (d * (X.length @ d)).sum(0)))
        U[:, todo], F[:, todo] = u + t * d, f + t * fd
        inside[:, todo] = S * F[:, todo] < 1.0
        todo = todo[~solved]
        if not len(todo):
            V = (X.back @ U).cpu().numpy()
            return V[:-1], np.where(mass > 0, V[-1], -np.inf), np.linalg.norm(V[:-1], axis=0), U.cpu().numpy()
    raise SystemExit(f"support vector machines, C {C:g}: {len(todo)} authors not solved in {rounds} rounds")


def ridge_classifiers(K, y, w, label_count, new, lam, balance="none"):
    """ridge_classifier, from the similarities K of the known texts and `new` of the others with them: the scores of the others and the
    lengths of the authors' weight vectors."""
    import torch
    double = {"device": card(), "dtype": torch.float64}
    mass = np.bincount(y, weights=w, minlength=label_count)
    A, new, weight = up(K), up(new), up(w)
    there, label = torch.from_numpy(mass > 0).to(A.device), torch.from_numpy(np.asarray(y, dtype=np.int64)).to(A.device)
    nothing = torch.tensor(-np.inf, **double)
    if balance in ("none", "per artist"):
        c = weight if balance == "none" else up(w / mass[y] * w.sum() / label_count)
        Y = torch.zeros((len(y), label_count), **double)
        Y[torch.arange(len(y), device=A.device), label] = 1.0
        A.diagonal().add_(lam / c)
        B = torch.cholesky_solve(Y, torch.linalg.cholesky(A, out=A))
        square = (B * (Y - lam / c[:, None] * B)).sum(0)                     # K B = Y - (lam / c) B
        return torch.where(there, new @ B, nothing).cpu().numpy(), torch.sqrt(torch.clamp(square, min=1e-12)).cpu().numpy()
    A.diagonal().add_(lam / weight)
    B = torch.cholesky_inverse(torch.linalg.cholesky(A, out=A), out=A)
    answers = torch.zeros((len(y), label_count), **double)
    length = torch.ones(label_count, **double)
    for l in np.flatnonzero(mass > 0):
        p = torch.nonzero(label == int(l))[:, 0]
        gain = (w.sum() - mass[l]) / mass[l]
        t = lam / weight[p] * (1.0 - 1.0 / gain)                            # what is taken off the diagonal
        b = B[p].sum(0)
        a = b + B[:, p] @ torch.linalg.solve(torch.diag(1.0 / t) - B[p][:, p], b[p])
        heavy = weight.clone()
        heavy[p] *= gain
        target = torch.zeros(len(y), **double)
        target[p] = 1.0
        answers[:, l], length[l] = a, torch.sqrt(torch.clamp(a @ (target - lam / heavy * a), min=1e-12))
    return torch.where(there, new @ answers, nothing).cpu().numpy(), length.cpu().numpy()


def competition(K, y, w, label_count, new, own, count=None):
    """scores_of_the_known with ridge 1 when no known text shares a leakage group with a text to be attributed. K: similarities of the
    known texts, `new`: of the others with them, `own`: of the others with themselves, `count`: how much every known text weighs in the
    crowd (even_weights), or None."""
    import torch
    double = {"device": card(), "dtype": torch.float64}
    v = torch.ones(len(y), **double) if count is None else torch.sqrt(up(count))
    M = up(K)
    M *= v[:, None]
    M *= v[None, :]
    M.diagonal().add_(1.0)
    M = torch.cholesky_inverse(torch.linalg.cholesky(M, out=M), out=M)
    W = torch.zeros((len(y), label_count), **double)
    W[torch.arange(len(y), device=M.device), torch.from_numpy(np.asarray(y, dtype=np.int64)).to(M.device)] = (
        up(w) / torch.sqrt(torch.clamp(1.0 - M.diagonal(), min=1e-12)))
    MW, there = M @ W, W.any(0)
    square = (W * W).sum(0) - (W * MW).sum(0)
    out = []
    for at in range(0, len(new), 2000):
        x = up(new[at:at + 2000]) * v
        left = up(own[at:at + 2000]) - ((x @ M) * x).sum(1)
        part = (x @ MW) / torch.sqrt(torch.clamp(square, min=1e-12)) / torch.sqrt(torch.clamp(left, min=1e-12))[:, None]
        out.append(torch.where(there, part, torch.tensor(-np.inf, **double)).cpu().numpy())
    return np.concatenate(out)
