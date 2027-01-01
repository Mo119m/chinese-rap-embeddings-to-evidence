#!/usr/bin/env python3
"""Let the known songs compete for a song: is its artist easier to find? The confirmatory run.

QUESTION. Two rap songs can be close because one artist wrote both, or because both use what everybody in the
genre uses. src/competing_exemplars.py rebuilds every song from all the others at once, so that the known songs
compete for the credit and what everybody uses earns nobody any. An artist's score is the credit of the
artist's songs, fairly shared. No name is read in the competition and nothing is trained.

DESIGN. Everything was chosen on the 1,396 songs of fold 0; src/competing_exemplars_choices_v3.py recomputes the choice of
the features. The 5,812 songs of folds 1-4 are the test. Songs, artists, leakage groups and folds: src/songs_as_sung_v3.py.
  * text: the lyrics as sung (src/lyrics_as_sung_v3.py): letters and digits only, in one script and one spelling,
    without headings, without the lines that say who is performing and without the names of staff and labels at the edges of
    the lyrics, so that whoever typed a song helps as little as possible. Names inside the lyrics stay;
    src/competing_exemplars_robustness_v3.py takes them out;
  * words: TF-IDF of every word that occurs in at least two songs; characters: TF-IDF of every run of one to three
    characters that occurs in at least two songs; meaning: mean of the BGE-M3 vectors of the stanzas. Nothing else is
    left out for being rare or common;
  * cosine = the usual baseline, the cosine with the weighted average of an artist's songs; competition = the
    same after the songs have competed, ridge 1 in every space; the song's own leakage group never speaks for
    an artist;
  * joined = the sum over words, characters and meaning of the scores standardised within a song.

EARLIER LOOKS AT FOLDS 1-4, DECLARED. On 2026-12-29 the method was read once on folds 1-4 with the vectors published in
September (words and word pairs, runs of 2-5 characters, 150,000 features at most, text with its punctuation); all five
rules held in the wording of that day. The text and the features were then changed on fold 0 alone. Two reviews of the code
followed, and before this run the names of performers, staff and labels were removed from the text, stanzas were kept
apart, songs with fewer than 50 letters left were dropped, and near-copies that show only on the cleaned text joined their
groups. That run, of 30 December 2026, superseded the first one, whose numbers for R1 and R3 src/competing_exemplars_choices_v3.py keeps.

RUN AGAIN ON 1 JANUARY 2027. In the run of 30 December 471 songs still ended with the title of the next song in the source, which is by
the same artist, and that helped (src/lyrics_as_sung_v3.py). The lyrics were cleaned once more, and everything was calculated again with
the same features, the same ridge and the same rules. All scores had been read before; without the titles they are a
little lower, with both rules.

READING RULES. The questions are those of the first run; before this run R1 to R3 were made stricter: every interval has to
hold for songs (resampling leakage groups) and for artists (resampling artists), and R2 was given an interval.
 R1 In words, characters and meaning alike, competition minus cosine is above zero on folds 1-4, both intervals. Any
    space that fails is reported as a failure of the method.
 R2 (small catalogues) The gain in MRR is larger for artists with 5-19 songs than for artists with 20 or more, in words,
    characters and meaning; interval resampling artists above zero.
 R3 (joined) Joined competition beats the joined cosine, both intervals above zero.
 R4 (no help from the song itself) Leaving the song's own leakage group out of the competition as well moves the
    MRR of no space by more than 0.005.
 R5 (yes/no question) Pooled over all (song, artist) pairs, the equal error rate falls in all three.

ESTIMANDS. MRR is the mean over songs; its intervals resample leakage groups with the same weights. The artist mean
gives every artist the same weight; its intervals resample artists. Since 1 January 2027 an interval of a mean rests on 100,000
resamples (intervals(); 2,000 before), and the draws are the same for every comparison with the same number of groups or artists.

    CHINESE_RAP_CORPUS=v3 python src/embed_as_sung_v3.py --private-root <root> --encoder bge-m3     (GPU, about 5 min)
    CHINESE_RAP_CORPUS=v3 python src/competing_exemplars_v3.py --private-root <root>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.stats import rankdata
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import build_chinese_rap_downstream_retrieval_v1 as v1  # noqa: E402
from corpus_v3 import V3_CONTENT_SHA256  # noqa: E402
from identity_probe_v2 import SEED, unit_rows  # noqa: E402
from competing_exemplars import author_scores, compete, crowd_inverse, reciprocal_ranks, strict_author_scores, zscore_rows  # noqa: E402
from lyrics_as_sung_v3 import cleaning_digest, digest, run_together, stanzas_of  # noqa: E402
from songs_as_sung_v3 import FOLDER as CACHE, population, stanzas  # noqa: E402
from word_identity_anatomy_v2 import fit_words, segment  # noqa: E402

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

OUT = ROOT / "results" / "retrieval-v3" / "competing_exemplars.json"
SPACES = JOINED = ("words", "characters", "meaning")
SEPTEMBER = {"words": 0.4963, "characters": 0.4266, "meaning": 0.2997}     # raw MRR of the vectors published in September
LAMBDA = 1.0
DEVELOPMENT_FOLD = 0
VERSION = "as sung, words in 2+ songs, runs of 1-3 in 2+ songs, bge-m3 stanza means"
BANDS = (("5-9", 5, 9), ("10-19", 10, 19), ("20 or more", 20, 10**9))
REPLICATES = 100_000


# ------------------------------------------------------------------ the three descriptions of a song
def into_words(texts) -> list[str]:
    """Chinese cut into words by jieba, one space between words."""
    import jieba
    jieba.setLogLevel(60)
    return [" ".join(segment(t)) for t in texts]


def word_vectors(words):
    """TF-IDF of every word in at least two songs; `words` comes from into_words()."""
    v = TfidfVectorizer(analyzer="word", token_pattern=r"(?u)\S+", min_df=2, sublinear_tf=True, dtype=np.float32)
    return v.fit_transform(words).tocsr(), v


def character_vectors(texts, runs=(1, 3)):
    """TF-IDF of every run of characters in at least two songs; `texts` comes from run_together()."""
    v = TfidfVectorizer(analyzer="char", ngram_range=runs, min_df=2, sublinear_tf=True, dtype=np.float32)
    return v.fit_transform(texts).tocsr(), v


def cosines(X) -> np.ndarray:
    X = X.astype(np.float64)
    K = X @ X.T
    return np.asarray(K.todense() if sparse.issparse(K) else K)


def cosines_in_portions(X, rows: int = 2000) -> np.ndarray:
    """cosines(X) in single precision. The double precision is kept for `rows` texts at a time only."""
    X, out = X.astype(np.float64), np.empty((X.shape[0], X.shape[0]), np.float32)
    for at in range(0, len(out), rows):
        K = X[at:at + rows] @ X.T
        out[at:at + rows] = K.toarray() if sparse.issparse(K) else K
    return out


def check_against_september(d) -> None:
    """Labels, groups and weights recorded in September must give the raw numbers of September."""
    docs = [d["documents"][s] for s in d["songs"]]
    old = {"words": lambda: fit_words(into_words(docs))[0], "characters": lambda: v1.fit_tfidf(docs), "meaning": lambda: d["dense"]}
    for name, make in old.items():
        got = float(reciprocal_ranks(author_scores(cosines(make()), d["label_index"], d["group_ids"], d["weights"], d["label_count"]),
                                     d["label_index"]).mean())
        print(f"  check: {name} as published in September, raw MRR {got:.4f} (recorded {SEPTEMBER[name]})", flush=True)
        if abs(got - SEPTEMBER[name]) > 5e-4:
            raise SystemExit(f"{name}: the September number is not reproduced")


def build_words_and_characters(private_root: Path, folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "contract.json").unlink(missing_ok=True)
    p = population(private_root)
    check_against_september(p["september"])
    words, runs = into_words(p["texts"]), [run_together(t) for t in p["texts"]]
    features = {}
    for name, (X, v) in (("words", word_vectors(words)), ("characters", character_vectors(runs))):
        sparse.save_npz(folder / f"X_{name}.npz", X)
        (folder / f"X_{name}_names.json").write_bytes(json.dumps(list(v.get_feature_names_out()), ensure_ascii=False).encode("utf-8"))
        np.save(folder / f"K_{name}.npy", cosines(X).astype(np.float32))
        features[name] = int(X.shape[1])
        print(f"  {name}: {X.shape[1]:,} features", flush=True)
    counts = CountVectorizer(token_pattern=r"(?u)\S+", lowercase=False).fit_transform(words).tocsr()
    sparse.save_npz(folder / "counts_words.npz", counts)
    owner = np.asarray(stanzas_of(p["rows"], p["september"]["songs"])[1])      # stanzas of September's songs, for the fine-tuned encoder
    now = np.full(len(p["september"]["songs"]), -1)
    now[p["kept"]] = np.arange(len(p["kept"]))
    np.savez(folder / "meta.npz", labels=p["label_index"], groups=p["group_ids"], weights=p["weights"], fold=p["fold"],
             characters=np.asarray([len(t.replace(" ", "")) for t in runs]), words=np.asarray(counts.sum(1)).ravel(),
             september_song=now, september_stanzas=np.bincount(owner, minlength=len(now)))
    (folder / "contract.json").write_bytes((json.dumps({
        "warning": "private; derived from copyrighted lyric text. Never commit or publish.",
        "corpus_content_sha256": V3_CONTENT_SHA256, "cleaning_sha256": cleaning_digest(),
        "stanzas_sha256": digest(stanzas(private_root, p["rows"], p["songs"])),
        "songs_sha256": digest(words + runs), "features": features, "changes_to_the_songs_of_september": p["changes"], "version": VERSION}, indent=2) + "\n").encode("utf-8"))


def cache_key(folder: Path) -> str:
    """Identifies corpus, cleaning, texts and features; everything computed from them is stored under this key."""
    return hashlib.sha256((folder / "contract.json").read_bytes()).hexdigest()


def encoder_vectors(folder: Path, encoder: str = "bge-m3", version: str = "main", stanzas_sha256: str | None = None) -> np.ndarray:
    """Song vectors written by src/embed_as_sung_v3.py, refused if they belong to another text. version "main_whole": whole songs."""
    f = folder / f"songs_{encoder}_{version}.npz"
    if not f.is_file():
        raise SystemExit(f"{f.name} is missing: run src/embed_as_sung_v3.py --encoder {encoder} --version {version} first (GPU)")
    z = np.load(f)
    info = json.loads(str(z["info"]))
    text = stanzas_sha256 or json.loads((folder / "contract.json").read_text(encoding="utf-8"))["stanzas_sha256"]
    if info["corpus_content_sha256"] != V3_CONTENT_SHA256 or info.get("stanzas_sha256") != text:
        raise SystemExit(f"the stored {encoder} vectors belong to another text; run src/embed_as_sung_v3.py")
    return z["song_vectors"]


def load_spaces(private_root: Path, want=SPACES):
    """Corpus arrays and the raw cosine matrix of every space; cached privately, rebuilt when corpus, cleaning or features change."""
    folder = private_root / "work" / CACHE
    contract = folder / "contract.json"
    known = json.loads(contract.read_text(encoding="utf-8")) if contract.is_file() else {}
    if (known.get("corpus_content_sha256"), known.get("cleaning_sha256"), known.get("version")) != (V3_CONTENT_SHA256, cleaning_digest(), VERSION):
        build_words_and_characters(private_root, folder)
    z = np.load(folder / "meta.npz")
    d = {k: z[k] for k in z.files}
    d["label_count"] = int(d["labels"].max()) + 1
    return d, {name: cosines(encoder_vectors(folder)) if name == "meaning" else np.load(folder / f"K_{name}.npy").astype(np.float64)
               for name in want}, folder


def song_means(chunks, chunk_song, songs):
    keep = chunk_song >= 0
    unit = unit_rows(chunks[keep].astype(np.float64))
    out = np.zeros((songs, chunks.shape[1]))
    np.add.at(out, chunk_song[keep], unit)
    return unit_rows(out)


# ------------------------------------------------------------------ summaries
def artist_means(rr, labels, label_count):
    count = np.bincount(labels, minlength=label_count)
    return np.divide(np.bincount(labels, weights=rr, minlength=label_count), count, out=np.full(label_count, np.nan), where=count > 0)


def summary(rr, labels, label_count, weights, small):
    """`small` marks the songs of artists with fewer than 20 songs."""
    return {"mrr": round(float(rr.mean()), 4), "recall_at_1": round(float((rr == 1).mean()), 4),
            "recall_at_5": round(float((rr >= 0.2).mean()), 4),
            "artist_mean_mrr": round(float(np.nanmean(artist_means(rr, labels, label_count))), 4),
            "mrr_artists_with_fewer_than_20_songs": round(float(rr[small].mean()), 4),
            "component_weighted_mrr": round(float((rr * weights).sum() / weights.sum()), 4)}


def intervals(total, size=None):
    """sum(total) / sum(size) for every column of `total` (units x columns), and the two ends of its 95% percentile interval when the units
    are drawn with replacement. Without `size` every unit counts one. The draws depend on the number of units alone: one and the same
    difference has the same interval wherever it stands."""
    total = np.asarray(total, dtype=np.float64)
    size = np.ones(len(total)) if size is None else np.asarray(size, dtype=np.float64)
    n, rng, out = len(total), np.random.default_rng(SEED), []
    portion = max(1, 4_000_000 // n)
    for done in range(0, REPLICATES, portion):
        rows = min(portion, REPLICATES - done)
        drawn = rng.integers(0, n, (rows, n))
        drawn += n * np.arange(rows)[:, None]
        times = np.bincount(drawn.ravel(), minlength=rows * n).reshape(rows, n).astype(np.float64)      # how often every unit is drawn
        out.append((times @ total) / (times @ size)[:, None])
    low, high = np.percentile(np.concatenate(out), [2.5, 97.5], axis=0)
    return total.sum(0) / size.sum(), low, high


def ends(low, high):
    return [round(float(low), 4), round(float(high), 4)]


def compare_songs(rr, pairs, groups, mask):
    """Differences in the mean over queries, with intervals that resample leakage groups."""
    which = np.unique(groups[mask], return_inverse=True)[1]
    total = np.stack([np.bincount(which, weights=rr[left][mask] - rr[right][mask]) for left, right in pairs], 1)
    return [{"system": left, "minus": right, "mrr_difference": round(float(x), 4), "ci95": ends(lo, hi), "excludes_zero": bool(lo > 0 or hi < 0)}
            for (left, right), x, lo, hi in zip(pairs, *intervals(total, np.bincount(which)))]


def compare(rr, pairs, groups, mask, labels, label_count):
    """Paired differences and their intervals: over queries (resampling leakage groups) and over artists (resampling artists)."""
    if not pairs:
        return []
    there = np.bincount(labels[mask], minlength=label_count) > 0
    diff = np.stack([(artist_means(rr[left][mask], labels[mask], label_count) - artist_means(rr[right][mask], labels[mask], label_count))[there]
                     for left, right in pairs], 1)
    return [row | {"artist_mean_difference": round(float(x), 4), "artist_mean_ci95": ends(lo, hi),
                   "artists_better": int((one > 1e-12).sum()), "artists_worse": int((one < -1e-12).sum())}
            for row, one, x, lo, hi in zip(compare_songs(rr, pairs, groups, mask), diff.T, *intervals(diff))]


def above(row, margin=0.0):
    """Both intervals of a comparison, over songs and over artists, lie above -margin."""
    return min(row["ci95"][0], row["artist_mean_ci95"][0]) > -margin


def extra_gain_of_small_catalogues(better, worse, labels, mask, label_count, small_artist):
    """Gain in MRR of the songs of artists with few songs minus the gain of the others; artists resampled within both kinds."""
    gain = np.bincount(labels[mask], weights=(better - worse)[mask], minlength=label_count)
    count = np.bincount(labels[mask], minlength=label_count).astype(float)
    few, many = np.flatnonzero(small_artist & (count > 0)), np.flatnonzero(~small_artist & (count > 0))
    rng = np.random.default_rng(SEED)
    a, b = few[rng.integers(0, len(few), (REPLICATES, len(few)))], many[rng.integers(0, len(many), (REPLICATES, len(many)))]
    boot = gain[a].sum(1) / count[a].sum(1) - gain[b].sum(1) / count[b].sum(1)
    parts = float(gain[few].sum() / count[few].sum()), float(gain[many].sum() / count[many].sum())
    return {"gain_with_fewer_than_20_songs": round(parts[0], 4), "gain_with_20_or_more": round(parts[1], 4), "difference": round(parts[0] - parts[1], 4),
            "ci95": [round(float(x), 4) for x in np.percentile(boot, [2.5, 97.5])]}


def wrong_authors_by_size(scores, truth, sizes, bands):
    """Is a catalogue favoured for its size? For the authors who did NOT write a text, by the number of their texts: the share of the
    other wrong authors that such an author is ahead of (one half: no favour; interval over authors), and how often one of them is
    the first of the wrong authors, as a multiple of their share among the candidates (one: no favour)."""
    x = np.where(np.isfinite(scores), scores, -np.inf).astype(np.float64)
    x[np.arange(len(truth)), truth] = np.nan
    ahead = (rankdata(x, axis=1, nan_policy="omit") - 1.0) / (x.shape[1] - 2.0)
    first, per_author = np.nanargmax(x, 1), np.nanmean(ahead, 0)
    out = {}
    for name, lo, hi in bands:
        m = np.flatnonzero((sizes >= lo) & (sizes <= hi))
        if len(m):
            mean, low, high = intervals(per_author[m][:, None])
            candidates = (~np.isnan(x[:, m])).sum(1).mean() / (x.shape[1] - 1.0)
            out[name] = {"authors": int(len(m)), "ahead_of": round(float(mean[0]), 4), "ci95": ends(low[0], high[0]),
                         "first_as_a_multiple_of_their_share": round(float(np.isin(first, m).mean() / candidates), 3)}
    return out


def equal_error_rate(scores, truth):
    """Pooled over all (song, artist) pairs: the error at which false accepts equal false rejects, and the AUC."""
    s = scores.ravel()
    y = np.zeros(scores.shape, bool)
    y[np.arange(len(truth)), truth] = True
    y = y.ravel()
    order = np.argsort(-s, kind="stable")
    y = y[order]
    tp, fp = np.cumsum(y) / y.sum(), np.cumsum(~y) / (~y).sum()
    i = int(np.argmin(np.abs(fp - (1 - tp))))
    return {"equal_error_rate": round(float((fp[i] + 1 - tp[i]) / 2), 4),
            "area_under_curve": round(float(np.trapezoid(tp, fp)), 4)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--private-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    started = time.time()
    d, K, folder = load_spaces(args.private_root.resolve())
    li, gi, w, L, fold = d["labels"], d["groups"], d["weights"], d["label_count"], d["fold"]
    n = len(li)
    confirm = fold != DEVELOPMENT_FOLD
    print(f"{n:,} songs, {L} artists; {int((~confirm).sum()):,} development and {int(confirm.sum()):,} confirmation queries", flush=True)

    rr, scores, strict_shift, seconds = {}, {}, {}, {}
    for name in SPACES:
        raw = author_scores(K[name], li, gi, w, L)
        rr[f"{name}/cosine"] = reciprocal_ranks(raw, li)
        t = time.time()
        M = crowd_inverse(K[name], LAMBDA)
        S = compete(K[name], LAMBDA, M)
        seconds[name] = round(time.time() - t, 1)
        part = author_scores(S, li, gi, w, L)
        rr[f"{name}/competition"] = reciprocal_ranks(part, li)
        strict = strict_author_scores(M, LAMBDA, li, gi, w, L)
        rr[f"{name}/competition_strict"] = reciprocal_ranks(strict, li)
        scores[f"{name}/cosine"], scores[f"{name}/competition"] = raw, part
        np.save(folder / f"scores_{name}_cosine.npy", raw.astype(np.float32))
        np.save(folder / f"scores_{name}_competition.npy", part.astype(np.float32))
        strict_shift[name] = round(float(rr[f"{name}/competition_strict"][confirm].mean() - rr[f"{name}/competition"][confirm].mean()), 4)
        print(f"  {name}: {time.time() - started:.0f}s; development {rr[f'{name}/cosine'][~confirm].mean():.4f} -> "
              f"{rr[f'{name}/competition'][~confirm].mean():.4f}; confirmation {rr[f'{name}/cosine'][confirm].mean():.4f} -> "
              f"{rr[f'{name}/competition'][confirm].mean():.4f} (strict shift {strict_shift[name]:+.4f}; {seconds[name]} s)", flush=True)
        del M, S, strict
    for kind in ("cosine", "competition"):
        scores[f"joined/{kind}"] = sum(zscore_rows(scores[f"{s}/{kind}"]) for s in JOINED)
        rr[f"joined/{kind}"] = reciprocal_ranks(scores[f"joined/{kind}"], li)

    everything = (*SPACES, "joined")
    pairs = [(f"{s}/competition", f"{s}/cosine") for s in everything]
    per_artist_songs = np.bincount(li, minlength=L)
    band_of = per_artist_songs[li]
    out = {"confirmation": {}, "development": {}, "all_queries": {}, "bands": {}, "verification": {}}
    for block, mask in (("confirmation", confirm), ("development", ~confirm), ("all_queries", np.ones(n, bool))):
        out[block] = {"queries": int(mask.sum()),
                      "systems": {k: summary(v[mask], li[mask], L, w[mask], band_of[mask] < 20) for k, v in rr.items()},
                      "competition_minus_cosine": compare(rr, pairs, gi, mask, li, L)}
    for band, lo, hi in BANDS:
        mask = confirm & (band_of >= lo) & (band_of <= hi)
        out["bands"][band] = {"artists": int(((per_artist_songs >= lo) & (per_artist_songs <= hi)).sum()), "queries": int(mask.sum()),
                              "mrr": {k: round(float(v[mask].mean()), 4) for k, v in rr.items() if not k.endswith("strict")},
                              "competition_minus_cosine": compare_songs(rr, pairs, gi, mask)}
    out["extra_gain_of_small_catalogues"] = {s: extra_gain_of_small_catalogues(rr[f"{s}/competition"], rr[f"{s}/cosine"], li, confirm, L, per_artist_songs < 20)
                                             for s in everything}
    out["verification"] = {k: equal_error_rate(v[confirm], li[confirm]) for k, v in scores.items()}
    out["verification_note"] = ("Every (song, artist) pair of the confirmation folds is one yes/no trial, "
                                "one threshold for all songs and artists.")
    out["strict_crowd_shift"] = strict_shift

    by_pair = {r["system"].split("/")[0]: r for r in out["confirmation"]["competition_minus_cosine"]}
    ver = out["verification"]
    out["verdict"] = {
        "R1_competition_above_cosine_in_words_characters_meaning": {s: above(by_pair[s]) for s in JOINED},
        "R2_small_catalogues_gain_more": {s: out["extra_gain_of_small_catalogues"][s]["ci95"][0] > 0 for s in JOINED},
        "R3_joined": above(by_pair["joined"]),
        "R4_strict_crowd_within_0.005": {s: abs(v) <= 0.005 for s, v in strict_shift.items()},
        "R5_equal_error_rate_falls": {s: ver[f"{s}/competition"]["equal_error_rate"] < ver[f"{s}/cosine"]["equal_error_rate"] for s in JOINED}}
    payload = {"arm": "competing exemplars, confirmatory run",
               "corpus": {"content_sha256": V3_CONTENT_SHA256, "songs": n, "artists": L, "leakage_groups": int(len(np.unique(gi))),
                          "artists_with_fewer_than_20_songs": int((per_artist_songs < 20).sum()), "songs_per_artist_median": float(np.median(per_artist_songs)),
                          "words_per_song_median": float(np.median(d["words"])), "characters_per_song_median": float(np.median(d["characters"])),
                          "features": json.loads((folder / "contract.json").read_text(encoding="utf-8"))["features"]},
               "design": {"frozen": "2026-12-30, on fold 0 only; for earlier looks at folds 1-4 see the docstring",
                          "cleaned_once_more": "2027-01-01, after all results had been read: titles of other songs taken out of the lyrics; features, ridge and rules as before",
                          "text_and_vectors": VERSION,
                          "changes_to_the_songs_of_september": json.loads((folder / "contract.json").read_text(encoding="utf-8"))["changes_to_the_songs_of_september"], "lambda": LAMBDA, "development_fold": DEVELOPMENT_FOLD,
                          "joined": list(JOINED), "names_used_in_the_competition": False, "trained_parameters": 0,
                          "seconds_for_the_competition_on_a_laptop_cpu": seconds},
               **out,
               "privacy": "Aggregate scores only: no text, song identifier, per-artist value, vector or similarity.",
               "minutes": round((time.time() - started) / 60, 2)}
    args.out.write_bytes((json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    for s in everything:
        r = by_pair[s]
        print(f"{s:11s} {out['confirmation']['systems'][s + '/cosine']['mrr']:.4f} -> {out['confirmation']['systems'][s + '/competition']['mrr']:.4f}  "
              f"{r['mrr_difference']:+.4f} {r['ci95']}  artists {r['artist_mean_difference']:+.4f} {r['artist_mean_ci95']} "
              f"better/worse {r['artists_better']}/{r['artists_worse']}", flush=True)
    print(json.dumps(out["verdict"], indent=1))
    print(f"wrote {args.out.name} in {payload['minutes']} min")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
