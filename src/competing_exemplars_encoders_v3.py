#!/usr/bin/env python3
"""Is the gain a property of one encoder? The competition on top of several neural encoders.

Every encoder reads the lyrics as sung, stanza by stanza (src/embed_as_sung_v3.py); a song is the mean of its unit-length
stanza vectors. BGE-M3 also reads every song as one text, to see what the mean of stanzas costs. Nothing is trained or tuned
here, the ridge is 1 throughout. For each encoder: the cosine, the average song subtracted, and the competition; then
words + characters + encoder, joined as in the main run. Five encoders were run first; the sixth, which was trained to
recognise authors, was added on 31 December 2026, after the results of the five had been read, under the same rules.

READING RULES, fixed before folds 1-4 were read for this arm.
 E1 the gain is not a property of one encoder if competition minus cosine is above zero, both intervals (songs, artists),
    for every encoder on folds 1-4; the encoders are named wherever this is stated;
 E2 an encoder is said to add to the wording if words + characters + encoder beats words + characters alone, all after
    the competition, both intervals above zero.

    CHINESE_RAP_CORPUS=v3 python src/competing_exemplars_encoders_v3.py --private-root <root>
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from competing_exemplars import author_scores, compete, reciprocal_ranks, unit_diagonal, zscore_rows  # noqa: E402
from competing_exemplars_v3 import DEVELOPMENT_FOLD, above, compare, cosines, encoder_vectors, load_spaces, summary  # noqa: E402
from corpus_v3 import V3_CONTENT_SHA256  # noqa: E402
from embed_as_sung_v3 import ENCODERS  # noqa: E402

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

OUT = ROOT / "results" / "retrieval-v3" / "competing_exemplars_encoders.json"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--private-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    started = time.time()
    d, K, folder = load_spaces(args.private_root.resolve(), ("words", "characters"))
    li, gi, w, L, fold = d["labels"], d["groups"], d["weights"], d["label_count"], d["fold"]
    confirm, small = fold != DEVELOPMENT_FOLD, np.bincount(li, minlength=L)[li] < 20
    runs = [(e, e, "main") for e in ENCODERS] + [("bge-m3, whole songs", "bge-m3", "main_whole")]
    stored = {name: (encoder, version) for name, encoder, version in runs if (folder / f"songs_{encoder}_{version}.npz").is_file()}
    present, absent = list(stored), [name for name, _, _ in runs if name not in stored]
    if "bge-m3" not in present:
        raise SystemExit("run src/embed_as_sung_v3.py first")

    def scored(S):
        return author_scores(S, li, gi, w, L)
    wording = {kind: sum(zscore_rows(scored(make(K[s]))) for s in K) for kind, make in (("cosine", lambda x: x), ("competition", compete))}
    rr = {f"words + characters/{kind}": reciprocal_ranks(x, li) for kind, x in wording.items()}
    checkpoints = {}
    for e in present:
        v = encoder_vectors(folder, *stored[e])
        info = json.loads(str(np.load(folder / "songs_{}_{}.npz".format(*stored[e]))["info"]))
        checkpoints[e] = {k: info[k] for k in ("checkpoint", "revision", "weights_sha256", "unit", "alone_and_in_batches", "agreement_with_the_recorded_vectors") if k in info} | {"dimensions": int(v.shape[1])}
        C = cosines(v)
        scores = {"cosine": scored(C), "competition": scored(compete(C)),
                  "average song subtracted": scored(unit_diagonal(C - C.mean(0)[None, :] - C.mean(1)[:, None] + C.mean()))}
        rr |= {f"{e}/{kind}": reciprocal_ranks(x, li) for kind, x in scores.items()}
        rr |= {f"words + characters + {e}/{kind}": reciprocal_ranks(wording[kind] + zscore_rows(scores[kind]), li) for kind in wording}
        print(f"{e} at {time.time() - started:.0f}s", flush=True)
    gain = compare(rr, [(f"{e}/competition", f"{e}/cosine") for e in present], gi, confirm, li, L)
    adds = compare(rr, [(f"words + characters + {e}/competition", "words + characters/competition") for e in present], gi, confirm, li, L)
    systems = {k: summary(x[confirm], li[confirm], L, w[confirm], small[confirm]) for k, x in rr.items()}
    for k, x in systems.items():
        print(f"   {k:52s} {x['mrr']:.4f}  R@1 {x['recall_at_1']:.4f}  artists {x['artist_mean_mrr']:.4f}", flush=True)
    for r in gain + adds:
        print(f"   {r['system']} - {r['minus']}: {r['mrr_difference']:+.4f} {r['ci95']}  artists {r['artist_mean_difference']:+.4f} {r['artist_mean_ci95']}", flush=True)
    payload = {"arm": "competing exemplars: several neural encoders", "corpus": {"content_sha256": V3_CONTENT_SHA256, "songs": len(li), "artists": L},
               "queries": int(confirm.sum()), "encoders": checkpoints, "encoders_not_run": absent, "systems": systems,
               "competition_minus_cosine": gain, "added_to_words_and_characters": adds,
               "verdict": {"E1_gain_with_every_encoder_run": all(above(r) for r in gain), "E2_adds_to_the_wording": {e: above(r) for e, r in zip(present, adds)}},
               "privacy": "Aggregate scores only: no text, song identifier, per-artist value, vector or similarity.",
               "minutes": round((time.time() - started) / 60, 2)}
    args.out.write_bytes((json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    print(json.dumps(payload["verdict"], indent=1))
    print(f"wrote {args.out.name} in {payload['minutes']} min")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
