#!/usr/bin/env python3
"""Which features, from which text: the choices made on the development songs, recomputed; and the first look at the test songs.

Every number of part 1 is read on the songs of fold 0, which are never used to test anything. Part 2 keeps the
first look at folds 1-4, made on 2026-12-29 with the vectors, songs and groups of September, which the confirmatory run in
src/competing_exemplars_v3.py supersedes; it recomputes the numbers behind rules R1 and R3 of that day.

PART 1. For words and for characters: which features, from which text. Always the cosine and the competition with ridge
1, so that a reader can see that the features were chosen for neither at the expense of the other; the row with the best cosine
is repeated under "best cosine". No trained classifier was consulted.
  text     as typed (the cleaned lyrics with punctuation, line breaks, headings and notes on who is performing) or as
           sung (src/lyrics_as_sung_v3.py)
  words    single words, with pairs, with triples; in at least 2 or 3 songs; with or without a cap of 150,000 features
  runs     of 1-2, 1-3, 1-4, 2-3 or 2-5 characters; the same limits
The ridge curve on fold 0 is in competing_exemplars_controls.json.

ALSO TRIED ON FOLD 0 AND DROPPED, without a record of the numbers, because nothing beat the simple rule: removing from the
words what the meaning predicts; competitions in a chain or on one joint matrix; keeping an artist's own songs from competing
with each other; a ridge that depends on the length of a lyric; artists on their own scale; products of the similarities of two
spaces; a competition restricted to songs close in meaning; similarities between stanzas instead of songs; boosted
trees on the log-odds. Leaving out the scaling of the credits changed the MRR on fold 0 by -0.002 (words), +0.002 (characters)
and -0.007 (meaning), so it stayed. Weighted songs, several centres, hierarchies, votes and a trained reader were tried as well
and are tested in their own arms.

    CHINESE_RAP_CORPUS=v3 python src/competing_exemplars_choices_v3.py --private-root <root>
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import build_chinese_rap_downstream_retrieval_v1 as v1  # noqa: E402
from competing_exemplars import author_scores, compete, reciprocal_ranks, zscore_rows  # noqa: E402
from competing_exemplars_v3 import DEVELOPMENT_FOLD, SEPTEMBER, SPACES, compare, cosines, into_words, load_spaces, summary  # noqa: E402
from corpus_v3 import V3_CONTENT_SHA256  # noqa: E402
from lyrics_as_sung_v3 import run_together, stanzas_of, whole_songs  # noqa: E402
from songs_as_sung_v3 import population  # noqa: E402
from word_identity_anatomy_v2 import fit_words  # noqa: E402

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

OUT = ROOT / "results" / "retrieval-v3" / "competing_exemplars_choices.json"
CAP = 150_000
WORDS = ((1, 2, 3, CAP), (1, 1, 3, None), (1, 1, 2, None), (1, 2, 2, None), (1, 3, 2, None))
RUNS = ((2, 5, 3, CAP), (1, 2, 2, None), (1, 3, 2, None), (1, 4, 2, None), (2, 3, 2, None), (2, 5, 2, None))
CHOSEN = {"words": "as sung, 1-1, in 2 songs", "characters": "as sung, 1-3, in 2 songs"}


def vectors(texts, kind, low, high, minimum, cap):
    rule = {"analyzer": "word", "token_pattern": r"(?u)\S+"} if kind == "words" else {"analyzer": "char"}
    return TfidfVectorizer(ngram_range=(low, high), min_df=minimum, max_features=cap, sublinear_tf=True, dtype=np.float32, **rule).fit_transform(texts).tocsr()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--private-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    started = time.time()
    root = args.private_root.resolve()
    m, K_main, _ = load_spaces(root)
    p = population(root)
    li, gi, w, L, fold = m["labels"], m["groups"], m["weights"], m["label_count"], m["fold"]
    n = len(li)
    q0 = np.flatnonzero(fold == DEVELOPMENT_FOLD)
    typed, sung = whole_songs([r["cleaned_text"] for r in stanzas_of(p["rows"], p["songs"])[0]], p["rows"], p["songs"], between="\n"), p["texts"]
    texts = {"as typed": {"words": into_words(typed), "characters": typed},
             "as sung": {"words": into_words(sung), "characters": [run_together(t) for t in sung]}}

    def read(K):
        out, z = {}, {}
        for kind, S in (("cosine", K), ("competition", compete(K))):
            sc = author_scores(S, li, gi, w, L, queries=q0)
            out[kind], z[kind] = round(float(reciprocal_ranks(sc, li[q0]).mean()), 4), zscore_rows(sc)
        return out, z

    # ---------------------------------------------------------------- part 1
    table, parts = {}, {}
    table["meaning"], parts["meaning"] = {}, {}
    table["meaning"]["as sung"], parts["meaning"] = read(K_main["meaning"])
    table["meaning"]["as typed"] = read(cosines(p["september"]["dense"][p["kept"]]))[0]
    for kind, options in (("words", WORDS), ("characters", RUNS)):
        table[kind] = {}
        for text in ("as typed", "as sung"):
            for low, high, minimum, cap in options:
                X = vectors(texts[text][kind], kind, low, high, minimum, cap)
                name = f"{text}, {low}-{high}, in {minimum} songs" + (f", at most {cap:,} features" if cap else "")
                values, z = read(cosines(X))
                table[kind][name] = {"features": int(X.shape[1]), **values}
                if name == CHOSEN[kind]:
                    parts[kind] = z
                print(f"{kind:11s} {name:52s} {X.shape[1]:>10,}  {values['cosine']:.4f} -> {values['competition']:.4f}   {time.time() - started:.0f}s", flush=True)
                del X
        table[f"best cosine, {kind}"] = max(((k, x["cosine"], x["competition"]) for k, x in table[kind].items()), key=lambda x: x[1])
    table["joined"] = {"chosen": {kind: round(float(reciprocal_ranks(sum(parts[s][kind] for s in SPACES), li[q0]).mean()), 4) for kind in ("cosine", "competition")}}
    print("joined", table["joined"], flush=True)

    # ---------------------------------------------------------------- part 2: songs, artists, groups and folds as recorded in September
    d = p["september"]
    li, gi, w, L, fold = d["label_index"], d["group_ids"], d["weights"], d["label_count"], d["fold"]
    confirm, small = fold != DEVELOPMENT_FOLD, np.bincount(li, minlength=L)[li] < 20
    first, rr = {}, {}
    total = {"cosine": 0.0, "competition": 0.0}
    old = [d["documents"][s] for s in d["songs"]]                          # stanzas joined as in September
    for name, make in (("words", lambda: fit_words(into_words(old))[0]), ("characters", lambda: v1.fit_tfidf(old)), ("meaning", lambda: d["dense"])):
        K = cosines(make())
        for kind, S in (("cosine", K), ("competition", compete(K))):
            sc = author_scores(S, li, gi, w, L)
            rr[f"{name}/{kind}"] = reciprocal_ranks(sc, li)
            total[kind] = total[kind] + zscore_rows(sc)
        if abs(float(rr[f"{name}/cosine"].mean()) - SEPTEMBER[name]) > 5e-4:
            raise SystemExit(f"{name}: the September number is not reproduced")
    rr |= {f"joined/{kind}": reciprocal_ranks(x, li) for kind, x in total.items()}
    first = {"systems": {k: summary(x[confirm], li[confirm], L, w[confirm], small[confirm]) for k, x in rr.items()},
             "competition_minus_cosine": compare(rr, [(f"{s}/competition", f"{s}/cosine") for s in (*SPACES, "joined")], gi, confirm, li, L)}
    for r in first["competition_minus_cosine"]:
        print("first look", r["system"], r["mrr_difference"], r["ci95"], flush=True)
    payload = {"arm": "competing exemplars: choices made on the development songs, and the first look at the test songs",
               "corpus": {"content_sha256": V3_CONTENT_SHA256, "songs": n, "artists": m["label_count"]},
               "development_songs": int(len(q0)), "mrr_on_fold_0": table, "chosen": CHOSEN,
               "first_look_2026_12_29_folds_1_to_4_september_vectors": {"songs": len(li), "test_songs": int(confirm.sum()), **first},
               "privacy": "Aggregate scores only: no text, song identifier, per-artist value, vector or similarity.",
               "minutes": round((time.time() - started) / 60, 2)}
    args.out.write_bytes((json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    print(f"wrote {args.out.name} in {payload['minutes']} min")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
