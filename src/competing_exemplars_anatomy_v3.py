#!/usr/bin/env python3
"""What does the genre share, and what is left of an artist once the songs have competed? The word space.

PART 1, THE SHARED PATTERNS. K = U diag(v) U' writes the similarity of any two songs as a sum over patterns. For the
strongest five: how much of the similarity between songs by DIFFERENT artists each one supplies, how much of it is
an artist trait (the share of its variance that lies between artists, one-way analysis of variance with one value per
leakage group), and the words that load on it. Only words used in at least 50 songs are named, no word tagged as
a name of any kind, and no credited name. An average pattern has the strength 1, before the competition and after it
(both matrices have ones on the diagonal); the strongest pattern of the credits is reported on that scale.

PART 2, HOW MUCH OF A SONG THE OTHERS CAN REBUILD. The share of song i's word profile that ridge regression on all other
songs explains, 1 - |x_i - rebuild|^2 / |x_i|^2, read from M = (K + I)^-1.

PART 3, WHAT SEPARATES AN ARTIST. For every song, the margin = its score with its own artist minus its mean score
with the other artists. The margins before and after the competition are split over the words of the song (the score
is linear in the song's words once the competition is written as a weight on words) and summed over word classes and
over words of 2, 3-5, 6-49 and 50 or more songs. The words that carry most of it are listed under the same restriction as
above, together with how many words it takes to reach half of the margin.

CHECKS. The split margins must add up to the margins computed from the similarity matrices, song by song.

    CHINESE_RAP_CORPUS=v3 python src/competing_exemplars_anatomy_v3.py --private-root <root>
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import eigsh

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from competing_exemplars import author_scores, compete, crowd_inverse, members_of  # noqa: E402
from competing_exemplars_controls_v3 import patterns  # noqa: E402
from competing_exemplars_v3 import load_spaces  # noqa: E402
from corpus_v3 import V3_CONTENT_SHA256, load_v3  # noqa: E402
from lyrics_as_sung_v3 import performers  # noqa: E402
from word_identity_anatomy_v2 import POS_GROUPS, pos_group, segment  # noqa: E402

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

OUT = ROOT / "results" / "retrieval-v3" / "competing_exemplars_anatomy.json"
COMMON, PATTERNS, WORDS, TELLING = 50, 5, 12, 40
SONGS_WITH_A_WORD = ((2, 2, "words of 2 songs"), (3, 5, "words of 3-5 songs"), (6, 49, "words of 6-49 songs"), (50, 10**9, "words of 50 or more songs"))
NAME_TAGS = ("nr", "ns", "nt", "nz")                 # persons, places, institutions, other proper names


def word_classes(words):
    """jieba's part-of-speech guess for each word alone, and whether it is tagged as a name of any kind."""
    import jieba
    import jieba.posseg as posseg
    jieba.setLogLevel(60)
    out, name = [], []
    for word in words:
        pairs = list(posseg.cut(word))
        flag = pairs[0].flag if len(pairs) == 1 else "x" if not pairs else Counter(p.flag for p in pairs).most_common(1)[0][0]
        out.append(pos_group(flag, word))
        name.append(any(p.flag.startswith(NAME_TAGS) for p in pairs))
    return np.asarray(out), np.asarray(name, bool)


def between_share(value, labels, groups):
    """Share of variance between artists: one value per (group, artist), one-way ANOVA estimate."""
    key = np.unique(np.stack([labels, groups]), axis=1, return_inverse=True)
    cell = np.bincount(key[1].ravel(), weights=value) / np.bincount(key[1].ravel())
    li = key[0][0]
    size = np.bincount(li)
    keep = size[li] > 1
    li, cell = li[keep], cell[keep]
    _, li = np.unique(li, return_inverse=True)
    size = np.bincount(li).astype(float)
    mean = np.bincount(li, weights=cell) / size
    N, a = len(cell), len(size)
    within = ((cell - mean[li]) ** 2).sum() / (N - a)
    between = (size * (mean - cell.mean()) ** 2).sum() / (a - 1)
    n0 = (N - (size ** 2).sum() / N) / (a - 1)
    var = max(0.0, (between - within) / n0)
    return float(var / (var + within))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--private-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    started = time.time()
    root = args.private_root.resolve()
    d, K, folder = load_spaces(root, ("words",))
    K = K["words"]
    li, gi, w, L = d["labels"], d["groups"], d["weights"], d["label_count"]
    n = len(li)
    X = sparse.load_npz(folder / "X_words.npz").tocsr().astype(np.float64)
    features = json.loads((folder / "X_words_names.json").read_text(encoding="utf-8"))
    df = np.asarray((X > 0).sum(0)).ravel()
    classes, is_name = word_classes(features)
    credited = set(performers(load_v3(root)[0]))
    credited |= {part for name in credited for part in (*segment(name), *name.split(" "))}
    listable = (df >= COMMON) & np.isin(classes, ["content", "function", "adverb", "english"]) & ~is_name & np.asarray([f not in credited for f in features])
    if np.abs(np.asarray((X[:50] @ X.T).todense()) - K[:50]).max() > 1e-5:
        raise SystemExit("the word vectors do not give the cached similarity matrix")
    print(f"{X.shape[1]:,} words; {time.time() - started:.0f}s", flush=True)

    # ---------------------------------------------------------------- part 1
    v, U = patterns(K)
    different = np.ones((n, n), bool)
    for l in range(L):
        m = np.flatnonzero(li == l)
        different[np.ix_(m, m)] = False
    order = np.argsort(gi, kind="stable")
    for m in np.split(order, np.flatnonzero(np.diff(gi[order])) + 1):
        different[np.ix_(m, m)] = False
    pairs = float(different.sum())
    total = float(K[different].sum() / pairs)
    shared, running = [], 0.0
    for r in range(PATTERNS):
        u = U[:, r] * np.sign(U[:, r].sum())
        part = float(v[r] * ((different @ u) @ u) / pairs)
        running += part
        load = np.asarray(X.T @ u).ravel() / np.sqrt(v[r])
        load = np.where(listable, load, 0.0)
        top = [features[i] for i in np.argsort(-load)[:WORDS] if load[i] > 0]
        low = [features[i] for i in np.argsort(load)[:WORDS] if load[i] < 0]
        shared.append({"pattern": r + 1, "strength": round(float(v[r]), 1), "strength_after_the_competition": round(float(v[r] / (v[r] + 1)), 4),
                       "share_of_similarity_between_different_artists": round(part / total, 4),
                       "between_artist_share_of_its_variance": round(between_share(u, li, gi), 4),
                       "words_on_one_side": top, "words_on_the_other_side": low})
        print(json.dumps(shared[-1], ensure_ascii=False), flush=True)
    S = compete(K)
    after = float(eigsh(S, k=1, which="LA", v0=np.ones(n), return_eigenvectors=False)[0])
    print(f"strongest pattern after the competition {after:.3f}, average {np.trace(S) / n:.3f}", flush=True)
    same = ~different
    same[np.diag_indices(n)] = False
    for m in np.split(order, np.flatnonzero(np.diff(gi[order])) + 1):
        same[np.ix_(m, m)] = False
    similarity = {k: {"different_artists": round(float(A[different].mean()), 5), "same_artist": round(float(A[same].mean()), 5),
                      "same_artist_minus_different_in_sd_of_different": round(float((A[same].mean() - A[different].mean()) / A[different].std()), 3)}
                  for k, A in (("cosine", K), ("competition", S))}
    print(similarity, flush=True)

    # ---------------------------------------------------------------- part 2
    M = crowd_inverse(K)
    m = np.diag(M)
    explained = 1.0 - 1.0 / m + (M ** 2).sum(1) / m ** 2                    # K_ii = 1: what is left over, without the penalty
    predictable = {"mean": round(float(explained.mean()), 4), "quartiles_over_songs": [round(float(x), 4) for x in np.quantile(explained, [0.25, 0.5, 0.75])]}
    print("predictable", predictable, flush=True)

    # ---------------------------------------------------------------- part 3
    names = [f"class: {c}" for c in POS_GROUPS] + [f"frequency: {name}" for _, _, name in SONGS_WITH_A_WORD]
    members = np.stack([classes == c for c in POS_GROUPS] + [(df >= lo) & (df <= hi) for lo, hi, _ in SONGS_WITH_A_WORD]).astype(float)
    group_of, by_group = np.zeros(n, int), members_of(gi)
    for g, here in enumerate(by_group):
        group_of[here] = g
    columns = X.tocsc()
    margins = {}
    # A x_j = X' (e_j - M K_j) = X' M_j (lambda = 1), the word profile of song j after the correction
    for kind in ("cosine", "competition"):
        own_scale = np.ones(n) if kind == "cosine" else 1.0 / np.sqrt(1.0 - np.diag(M))
        a = w * own_scale
        W = np.zeros((n, L))
        W[np.arange(n), li] = a
        base = K if kind == "cosine" else np.eye(n) - M
        scores = author_scores(K if kind == "cosine" else S, li, gi, w, L)
        BW = base @ W
        quad = np.einsum("il,il->l", W, BW)
        artist_words = np.asarray(X.T @ (W if kind == "cosine" else M @ W))     # words x artists
        shares, gap, by_word, grand = np.zeros(len(names)), 0.0, np.zeros(X.shape[1]), 0.0
        for i in range(n):
            idx, own, here = X.indices[X.indptr[i]:X.indptr[i + 1]], int(li[i]), by_group[group_of[i]]
            profile = artist_words[idx] / np.sqrt(quad)
            for l in np.unique(li[here]):                                       # the song's leakage group speaks for nobody
                gone = here[li[here] == l]
                coef = np.zeros(n)
                coef[gone] = a[gone]
                rest = quad[l] - 2.0 * a[gone] @ BW[gone, l] + a[gone] @ base[np.ix_(gone, gone)] @ a[gone]
                if len(gone) == (li == l).sum():
                    profile[:, l] = np.nan
                else:
                    profile[:, l] = (artist_words[idx, l] - np.asarray(columns[:, idx].T @ (coef if kind == "cosine" else M[:, gone] @ a[gone])).ravel()) / np.sqrt(rest)
            rivals = np.isfinite(profile[0]) & (np.arange(L) != own)
            c = X.data[X.indptr[i]:X.indptr[i + 1]] * own_scale[i] * (profile[:, own] - profile[:, rivals].mean(1))
            margin = float(c.sum())
            gap = max(gap, abs(margin - (scores[i, own] - scores[i, rivals].mean())))
            shares += members[:, idx] @ c
            by_word[idx] += c
            grand += margin
        if gap > 1e-6:
            raise SystemExit(f"{kind}: the word-by-word margins do not add up (gap {gap:.1e})")
        falling = np.sort(by_word)[::-1]
        order_of = [i for i in np.argsort(-by_word) if listable[i]][:TELLING]
        margins[kind] = {"mean_margin": round(grand / n, 5), "share_by_group": {k: round(float(s / grand), 4) for k, s in zip(names, shares)},
                         "largest_check_gap": float(f"{gap:.1e}"),
                         "words_needed_for_half_of_the_margin": int(np.searchsorted(np.cumsum(falling), grand / 2) + 1),
                         "words_that_carry_most": [{"word": features[i], "class": str(classes[i]), "songs": int(df[i]),
                                                    "share": round(float(by_word[i] / grand), 4)} for i in order_of]}
        print(kind, json.dumps(margins[kind], ensure_ascii=False), f"{time.time() - started:.0f}s", flush=True)

    payload = {"arm": "competing exemplars: anatomy of the word space", "corpus": {"content_sha256": V3_CONTENT_SHA256, "songs": n, "artists": L},
               "similarity_between_songs": similarity, "shared_patterns": shared, "strongest_pattern_after_the_competition": round(after, 3),
               "first_three_patterns_share_of_similarity_between_different_artists": round(sum(p["share_of_similarity_between_different_artists"] for p in shared[:3]), 4),
               "share_of_a_song_the_other_songs_can_rebuild": predictable, "margin": margins,
               "inventory": {**{c: int((classes == c).sum()) for c in POS_GROUPS}, **{name: int(((df >= lo) & (df <= hi)).sum()) for lo, hi, name in SONGS_WITH_A_WORD}},
               "privacy": f"Aggregates over all songs; the only words shown are used in at least {COMMON} songs, are not tagged as names and are no credited name.",
               "minutes": round((time.time() - started) / 60, 2)}
    args.out.write_bytes((json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    print(f"wrote {args.out.name} in {payload['minutes']} min")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
