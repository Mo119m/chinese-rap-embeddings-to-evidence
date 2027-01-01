#!/usr/bin/env python3
"""Does the scaling of the credits matter?

WHY. Step 2 of the method scales the credits so that a text earns 1 from itself: S_ij / sqrt(S_ii S_jj). The article says that this
changes little. Until now only three numbers on the development songs stood behind the sentence, written down in the header of
src/competing_exemplars_choices_v3.py (without the scaling: words -0.002, characters +0.002, meaning -0.007) and in no result file. A
reader of the manuscript pointed this out on 31 December 2026. This program gives the numbers for the test songs.

WHAT. The same rebuild and the same fair share, once with the credits as they are, S = I - (K + I)^-1, and once scaled. Without the
scaling a song that is hard to rebuild, because it has much that no other song has, weighs more in its artist's sum. The factor of
the song in question is the same for all artists and changes nothing.

READING RULE, fixed before the run.
 U1 The scaling "changes little" if the whole intervals of the difference, over songs and over artists, lie within 0.01 of zero, for
    words, characters, meaning and joined. Where they do not, the article says what the scaling changes.

With the scaling the numbers must be those of src/competing_exemplars_v3.py ("same_as_elsewhere").

    CHINESE_RAP_CORPUS=v3 python src/competing_exemplars_without_scaling_v3.py --private-root <root>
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

from competing_exemplars import author_scores, compete, crowd_inverse, reciprocal_ranks, zscore_rows  # noqa: E402
from competing_exemplars_v3 import DEVELOPMENT_FOLD, SPACES, compare, load_spaces, summary  # noqa: E402
from corpus_v3 import V3_CONTENT_SHA256  # noqa: E402

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

OUT = ROOT / "results" / "retrieval-v3" / "competing_exemplars_without_scaling.json"
OURS, WITHOUT, MARGIN = "competition", "competition, credits not scaled", 0.01
EVERYTHING = (*SPACES, "joined")


def credits_as_they_are(K, lam=1.0):
    S = -lam * crowd_inverse(K, lam)
    S[np.diag_indices_from(S)] += 1.0
    return S


def study(get, labels, groups, weights, L, fold, clock=lambda what: None):
    test, develop, small = fold != DEVELOPMENT_FOLD, fold == DEVELOPMENT_FOLD, np.bincount(labels, minlength=L)[labels] < 20
    scores = {}
    for s in SPACES:
        K = get(s)
        scores[s, OURS] = author_scores(compete(K), labels, groups, weights, L)
        scores[s, WITHOUT] = author_scores(credits_as_they_are(K), labels, groups, weights, L)
        clock(s)
    for rule in (OURS, WITHOUT):
        scores["joined", rule] = sum(zscore_rows(scores[s, rule]) for s in SPACES)
    rr = {f"{s}/{r}": reciprocal_ranks(x, labels) for (s, r), x in scores.items()}
    pairs = [(f"{s}/{WITHOUT}", f"{s}/{OURS}") for s in EVERYTHING]
    return {"development_mrr": {k: round(float(x[develop].mean()), 4) for k, x in rr.items()},
            "systems": {k: summary(x[test], labels[test], L, weights[test], small[test]) for k, x in rr.items()},
            "without_minus_with": compare(rr, pairs, groups, test, labels, L)}


def little(row):
    return bool(max(abs(x) for x in (*row["ci95"], *row["artist_mean_ci95"])) < MARGIN)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--private-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    started = time.time()
    d, K, _ = load_spaces(args.private_root.resolve())
    got = study(K.pop, d["labels"], d["groups"], d["weights"], d["label_count"], d["fold"], lambda what: print(f"  {time.time() - started:6.0f}s  {what}", flush=True))
    main_run = json.loads((OUT.parent / "competing_exemplars.json").read_text(encoding="utf-8"))["confirmation"]["systems"]
    gaps = [abs(got["systems"][f"{s}/{OURS}"][x] - main_run[f"{s}/{OURS}"][x]) for s in EVERYTHING for x in ("mrr", "recall_at_1", "artist_mean_mrr")]
    payload = {"arm": "competing exemplars: the credits without their scaling",
               "status": "asked by a reader of the manuscript on 31 December 2026, after all other results on the lyrics had been read; rule published before the run",
               "corpus": {"content_sha256": V3_CONTENT_SHA256, "songs": len(d["labels"]), "artists": d["label_count"]}, "queries": int((d["fold"] != DEVELOPMENT_FOLD).sum()), "margin": MARGIN} | got | {
               "same_as_elsewhere": {"figures_compared": len(gaps), "largest_difference": round(max(gaps), 4)},
               "verdict": {"U1_the_scaling_changes_little": {r["system"].split("/")[0]: little(r) for r in got["without_minus_with"]}},
               "privacy": "Aggregate scores only: no text, song identifier, per-artist value or vector.", "minutes": round((time.time() - started) / 60, 2)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes((json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    print(json.dumps({k: payload[k] for k in ("development_mrr", "without_minus_with", "same_as_elsewhere", "verdict")}, indent=1))
    print(f"wrote {args.out.name} in {payload['minutes']} min")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
