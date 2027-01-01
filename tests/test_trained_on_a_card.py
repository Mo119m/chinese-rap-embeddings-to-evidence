"""src/trained_on_a_card.py must give the answers of the functions it stands in for. Invented numbers only.

    python tests/test_trained_on_a_card.py            (on the graphics card if there is one, otherwise on the processor)
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from competing_exemplars import even_weights, scores_of_the_known  # noqa: E402
from competing_exemplars_trained_v3 import fit_svm_on_similarities, ridge_classifier  # noqa: E402
from trained_on_a_card import card, competition, ridge_classifiers, support_vector_machines, support_vector_machines_on_vectors  # noqa: E402


def invented(seed=1, n=260, asked=40, authors=9, common=1.0):
    """Texts with much in common; the last author has none."""
    rng = np.random.default_rng(seed)
    y = np.r_[np.arange(authors - 1), rng.choice(authors - 1, n + asked - authors + 1, p=np.array([.3, .2, .1, .1, .1, .1, .05, .05]))]
    centre = rng.normal(size=(authors - 1, 300)) * .35
    X = rng.normal(size=(len(y), 300)) + centre[y] + common
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    return X, y, 1.0 / rng.integers(1, 4, len(y)), authors, np.arange(n), n + np.arange(asked)


def close(a, b, atol):
    np.testing.assert_array_equal(np.isfinite(a), np.isfinite(b))
    np.testing.assert_allclose(np.where(np.isfinite(a), a, 0), np.where(np.isfinite(b), b, 0), atol=atol)


def test_support_vector_machines_are_the_same():
    for common in (0.2, 3.0):                                               # cosines around 0 and around 0.9
        X, y, w, L, known, asked = invented(common=common)
        K, k = X @ X.T, np.ix_(known, known)
        for C in (0.01, 1.0, 30.0, 1000.0):
            for balanced in (False, True):
                A, b, length = fit_svm_on_similarities(K[k], y[known], w[known], L, C, balanced)
                A2, b2, length2 = support_vector_machines(K[k], y[known], w[known], L, C, balanced)
                close(K[np.ix_(asked, known)] @ A + b, K[np.ix_(asked, known)] @ A2 + b2, 1e-6)
                np.testing.assert_allclose(length[:-1], length2[:-1], rtol=1e-6)


def test_where_one_begins_makes_no_difference():
    X, y, w, L, known, asked = invented(seed=2)
    K = X[known] @ X[known].T
    for balanced in (False, True):
        begun, _, _ = support_vector_machines(K, y[known], w[known], L, 3.0, balanced)
        for C in (0.1, 10.0, 300.0):
            A, b, _ = support_vector_machines(K, y[known], w[known], L, C, balanced)
            A2, b2, _ = support_vector_machines(K, y[known], w[known], L, C, balanced, start=begun)
            close(X[asked] @ X[known].T @ A + b, X[asked] @ X[known].T @ A2 + b2, 1e-6)


def test_the_same_as_liblinear():
    from sklearn.svm import LinearSVC
    X, y, w, L, known, asked = invented(seed=3)
    A, b, _ = support_vector_machines((X[known] @ X[known].T).astype(np.float32), y[known], w[known], L, 10.0, False)
    score = X[asked] @ X[known].T @ A + b
    for l in range(L - 1):
        m = LinearSVC(dual=False, tol=1e-10, C=10.0, max_iter=100000).fit(X[known], y[known] == l, sample_weight=w[known])
        np.testing.assert_allclose(score[:, l], m.decision_function(X[asked]), atol=1e-4)
    assert np.isneginf(score[:, L - 1]).all()


def test_from_the_vectors_the_same():
    for common in (0.2, 3.0):
        X, y, w, L, known, asked = invented(seed=6, n=700, common=common)
        X = X[:, :60] / np.linalg.norm(X[:, :60], axis=1, keepdims=True)     # many more texts than numbers per text, as with an embedding
        K, begun = X @ X.T, None
        for balanced in (False, True):
            for C in (0.01, 1.0, 30.0, 1000.0):
                A, b, length = fit_svm_on_similarities(K[np.ix_(known, known)], y[known], w[known], L, C, balanced)
                V, b2, length2, _ = support_vector_machines_on_vectors(X[known], y[known], w[known], L, C, balanced)
                close(K[np.ix_(asked, known)] @ A + b, X[asked] @ V + b2, 1e-6)
                np.testing.assert_allclose(length[:-1], length2[:-1], rtol=1e-6)
                V, b2, _, begun = support_vector_machines_on_vectors(X[known], y[known], w[known], L, C, balanced, start=begun)
                close(K[np.ix_(asked, known)] @ A + b, X[asked] @ V + b2, 1e-6)


def test_from_the_vectors_the_same_as_liblinear():
    from sklearn.svm import LinearSVC
    X, y, w, L, known, asked = invented(seed=7, n=700)
    X = X[:, :60] / np.linalg.norm(X[:, :60], axis=1, keepdims=True)
    V, b, _, _ = support_vector_machines_on_vectors(X[known], y[known], w[known], L, 10.0, False)
    for l in range(L - 1):
        m = LinearSVC(dual=False, tol=1e-10, C=10.0, max_iter=100000).fit(X[known], y[known] == l, sample_weight=w[known])
        np.testing.assert_allclose(X[asked] @ V[:, l] + b[l], m.decision_function(X[asked]), atol=1e-4)
    assert np.isneginf(b[L - 1])


def test_the_search_finds_the_same_either_way():
    import tempfile
    from competing_exemplars_trained_together_v3 import RIDGE, SVM, Rivals
    X, y, w, L, known, asked = invented(seed=8, n=600)
    short = X[:, :50] / np.linalg.norm(X[:, :50], axis=1, keepdims=True)
    K, queries = {"words": X @ X.T, "meaning": short @ short.T}, np.r_[asked, known[:30]]
    rounds = [(np.arange(len(asked)), known), (len(asked) + np.arange(30), np.r_[known[30:], asked])]
    with tempfile.TemporaryDirectory() as one, tempfile.TemporaryDirectory() as two:
        a, b = (Rivals(K, y, w, L, queries, rounds, np.ones(len(asked), bool), Path(folder), "x", print, vectors=v)
                for folder, v in ((one, None), (two, {"meaning": short})))
        for r in (0, 1):
            for system, x, setting in ((SVM, "meaning", (3.0, "balanced")), (SVM, "words", (3.0, "balanced")), (SVM, "meaning", (30.0, "balanced")),
                                       (RIDGE, "meaning", (1.0, "none")), (SVM, "meaning", (1.0, "plain"))):
                close(a.scores(system, x, setting, r), b.scores(system, x, setting, r), 1e-3)     # similarities are kept in single precision


def test_ridge_classifiers_are_the_same():
    X, y, w, L, known, asked = invented(seed=4)
    K = X @ X.T
    for lam in (0.001, 0.03, 1.0, 30.0, 300.0):
        for balance in ("none", "per artist", "against the rest"):
            x, length = ridge_classifier(K, y, w, L, known, asked, lam, balance)
            x2, length2 = ridge_classifiers(K[np.ix_(known, known)], y[known], w[known], L, K[np.ix_(asked, known)], lam, balance)
            close(x, x2, 1e-9)
            np.testing.assert_allclose(length[:-1], length2[:-1], rtol=1e-8)


def test_the_competition_is_the_same():
    X, y, w, L, known, asked = invented(seed=5)
    K, alone = X @ X.T, np.arange(len(y))
    for even in (False, True):
        a = scores_of_the_known(K, known, y, alone, w, L, asked, even=even)
        b = competition(K[np.ix_(known, known)], y[known], w[known], L, K[np.ix_(asked, known)], K[asked, asked], even_weights(y[known]) if even else None)
        close(a, b, 1e-9)


if __name__ == "__main__":
    print(card())
    for name, test in [(k, v) for k, v in globals().items() if k.startswith("test_")]:
        test()
        print("ok", name)
