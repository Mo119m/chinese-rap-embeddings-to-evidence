#!/usr/bin/env python3
"""The main result computed a second time, by a program written from the description in the article.

It takes from the other scripts only the songs (the text as sung), their artists, duplicate groups and folds, and the BGE-M3
vectors of the stanzas. Word counts, TF-IDF, similarities, the competition, the sums, the ranks and the averages are written
again, without scikit-learn and without src/competing_exemplars*.py, and in the plainest way: an artist's sum is added up song
by song, and for every duplicate group it is added up again without the songs of the group.

A first try, from the text of the article alone, gave the same figures for words and other ones for characters (0.3325 and
0.5485 instead of 0.3284 and 0.5506): the article did not say what happens to spaces inside runs of characters. It says so
now, and this program follows it.

Rule, fixed before the run: every MRR, over songs, over artists and over the songs of artists with fewer than 20 songs, and
every share of right first places agrees with competing_exemplars.json to four decimals.

    CHINESE_RAP_CORPUS=v3 python src/competing_exemplars_second_program.py --private-root <root>
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
from scipy import sparse

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
MAIN, OUT = (ROOT / "results" / "retrieval-v3" / f"competing_exemplars{x}.json" for x in ("", "_second_program"))
HAN = "\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\U00020000-\U0003ffff\u3007"


def words(text: str) -> Counter:
    import jieba
    jieba.setLogLevel(60)
    return Counter(w for w in jieba.lcut(text) if w.strip())


def runs(text: str) -> Counter:
    """Runs of one to three characters. A space counts as a character between two words in Latin letters or digits; next to a
    Chinese character it is dropped."""
    text = re.sub(f"(?<=[{HAN}]) | (?=[{HAN}])", "", text)
    return Counter(text[i:i + k] for k in (1, 2, 3) for i in range(len(text) - k + 1))


def tf_idf(bags) -> sparse.csr_matrix:
    """(1 + ln count) x (1 + ln((1 + texts) / (1 + texts with the feature))), features of at least two texts, length one."""
    seen = Counter()
    for bag in bags:
        seen.update(bag.keys())
    column = {f: i for i, f in enumerate(sorted(f for f, c in seen.items() if c >= 2))}
    rare = {f: 1 + math.log((1 + len(bags)) / (1 + seen[f])) for f in column}
    rows, columns, values = [], [], []
    for r, bag in enumerate(bags):
        kept = [(column[f], (1 + math.log(c)) * rare[f]) for f, c in bag.items() if f in column]
        length = math.sqrt(sum(x * x for _, x in kept))
        rows += [r] * len(kept)
        columns += [c for c, _ in kept]
        values += [x / length for _, x in kept]
    return sparse.csr_matrix((values, (rows, columns)), shape=(len(bags), len(column)))


def competition(K: np.ndarray, ridge: float = 1.0) -> np.ndarray:
    S = np.eye(len(K)) - ridge * np.linalg.inv(K + ridge * np.eye(len(K)))
    d = np.sqrt(np.diag(S))
    return S / d[:, None] / d[None, :]


def all_scores(A: np.ndarray, artist: np.ndarray, group: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """Equation (4): the sum over an artist's songs, divided by the length of that sum; the query's group never speaks."""
    out = np.empty((len(A), artist.max() + 1))
    for a in range(out.shape[1]):
        songs = np.flatnonzero(artist == a)
        out[:, a] = A[:, songs] @ weight[songs] / math.sqrt(weight[songs] @ A[np.ix_(songs, songs)] @ weight[songs])
        for g in np.unique(group[songs]):
            asked, rest = np.flatnonzero(group == g), songs[group[songs] != g]
            out[asked, a] = A[np.ix_(asked, rest)] @ weight[rest] / math.sqrt(weight[rest] @ A[np.ix_(rest, rest)] @ weight[rest])
    return out


def figures(scores, artist, test) -> dict:
    number = np.bincount(artist)
    own = scores[np.arange(len(artist)), artist]
    rr = 1.0 / (1 + (scores > own[:, None]).sum(1))
    r, a = rr[test], artist[test]
    return {"mrr": round(float(r.mean()), 4), "recall_at_1": round(float((r == 1).mean()), 4),
            "artist_mean_mrr": round(float(np.mean([r[a == x].mean() for x in np.unique(a)])), 4),
            "mrr_artists_with_fewer_than_20_songs": round(float(r[number[a] < 20].mean()), 4)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--private-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    started, root = time.time(), args.private_root.resolve()
    from songs_as_sung_v3 import population
    p = population(root)
    artist, group, test = np.asarray(p["label_index"]), np.asarray(p["group_ids"]), np.asarray(p["fold"]) != 0
    same = Counter(zip(group.tolist(), artist.tolist()))
    weight = np.asarray([1 / same[pair] for pair in zip(group.tolist(), artist.tolist())])
    stored = np.load(root / "work" / "private-competing-exemplars-v3" / "songs_bge-m3_main.npz")["song_vectors"].astype(np.float64)
    X = {"words": tf_idf([words(t) for t in p["texts"]]), "characters": tf_idf([runs(t) for t in p["texts"]]),
         "meaning": stored / np.linalg.norm(stored, axis=1, keepdims=True)}
    found, joined = {}, {"cosine": 0.0, "competition": 0.0}
    for space, x in X.items():
        K = np.asarray((x @ x.T).todense()) if sparse.issparse(x) else x @ x.T
        for rule, A in (("cosine", K), ("competition", competition(K))):
            s = all_scores(A, artist, group, weight)
            found[f"{space}/{rule}"] = figures(s, artist, test)
            joined[rule] = joined[rule] + (s - s.mean(1, keepdims=True)) / s.std(1, keepdims=True)
            print(f"  {time.time() - started:5.0f}s  {space}/{rule}: {found[f'{space}/{rule}']}", flush=True)
    found |= {f"joined/{rule}": figures(s, artist, test) for rule, s in joined.items()}
    first = json.loads(MAIN.read_text(encoding="utf-8"))
    differences = [abs(v[k] - first["confirmation"]["systems"][name][k]) for name, v in found.items() for k in v]
    payload = {"arm": "the main result computed by a second program", "corpus": {"content_sha256": first["corpus"]["content_sha256"]}, "songs": len(artist), "test_songs": int(test.sum()),
               "features": {k: int(x.shape[1]) for k, x in X.items()}, "systems": found, "numbers_compared": len(differences),
               "largest_difference_to_the_main_file": round(max(differences), 4), "verdict": {"the_two_programs_agree": max(differences) < 5e-5},
               "privacy": "Aggregate scores only.", "minutes": round((time.time() - started) / 60, 2)}
    args.out.write_bytes((json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    print(json.dumps({k: payload[k] for k in ("features", "numbers_compared", "largest_difference_to_the_main_file", "verdict", "minutes")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
