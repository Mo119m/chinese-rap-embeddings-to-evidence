#!/usr/bin/env python3
"""Is the artist in the list at all? Songs whose artist nobody knows.

QUESTION. Everywhere else in this folder the right artist is among the candidates. In practice a song may be by somebody
who is not. A rule that names its best candidate only if the evidence is strong enough should then say nothing.

DESIGN. Every song of folds 1-4 is asked twice.
  * known: as in the main run, all artists are candidates and the artist's other songs speak for the artist;
  * unknown: all other songs of its artist are hidden. They speak for nobody and do not take part in the competition, so
    that no score rests on anything by this artist but the song itself (the vocabulary and the weights for the rarity of a word still
    come from all songs). The other 225 artists are the candidates, and whatever name is given is wrong.
Evidence is either the score of the best candidate or its lead over the second one. For every rule and description that one
is taken which tells the two cases apart better on the songs of fold 0 (area under the curve).

MEASURES, with one threshold for all songs and artists.
  * area under the curve: the chance that there is more evidence for a song of a known artist than for one of an unknown;
  * rightly named: the share of the songs of known artists that get a name, and the right one, when the threshold lets 10% of
    the songs of unknown artists through (1% and 5% are reported beside it).
Both are computed with every song counting the same and with every artist counting the same. Intervals: 2,000 resamples of
leakage groups for the first, of artists for the second; the threshold is set anew in every resample.

On 1 January 2027 the program ran again with the newly cleaned lyrics (src/lyrics_as_sung_v3.py), and once more on the same day or the next:
the noise-corrected average, one of the two rivals, now takes less off for songs that share a leakage group without being copies
(private_part in src/text_baselines_v3.py). For that last time one comparison was added, which no rule reads: the joined score of the
competition against the cosine of words alone, the strongest of the four cosines here. A critical reading had asked whether
the difference is more than chance.

READING RULES, fixed before the run (added on 30 December 2026, after the other analyses had been read; no score of this kind
had been computed).
 O1 the competition is better at noticing that an artist is not in the list if its area under the curve is larger than that of
    the cosine, both intervals of the difference above zero, in words, characters, meaning and joined;
 O2 it names more songs rightly at 10% false alarms, both intervals above zero, in the same four.

    CHINESE_RAP_CORPUS=v3 python src/competing_exemplars_absent_v3.py --private-root <root>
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

from competing_exemplars import zscore_rows  # noqa: E402
from competing_exemplars_size_v3 import SYSTEMS, Cutting  # noqa: E402
from competing_exemplars_v3 import DEVELOPMENT_FOLD, SPACES, load_spaces  # noqa: E402
from corpus_v3 import V3_CONTENT_SHA256  # noqa: E402
from identity_probe_v2 import SEED  # noqa: E402

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

OUT = ROOT / "results" / "retrieval-v3" / "competing_exemplars_absent.json"
FALSE_ALARMS, READ_AT, RESAMPLES = (0.01, 0.05, 0.10), 0.10, 2000
EVIDENCE = ("best score", "lead over the second")


def evidence(scores):
    """The two kinds of evidence for the best candidate of every row, and who that is."""
    two = np.partition(scores, -2, axis=1)[:, -2:]
    return {"best score": two[:, 1], "lead over the second": two[:, 1] - two[:, 0]}, scores.argmax(1)


class OpenList:
    """Known and unknown songs in the order of their evidence; both measures for any weighting of the songs."""

    def __init__(self, known, right, unknown):
        n = len(known)
        value = np.concatenate([known, unknown])
        order = np.argsort(-value, kind="stable")
        self.song, self.is_unknown = np.r_[np.arange(n), np.arange(n)][order], (np.arange(2 * n) >= n)[order]
        self.right = right[self.song] & ~self.is_unknown
        self.last = np.r_[np.diff(value[order]) != 0, True]                # the last of every run of equal values

    def measures(self, weight):
        """weight: one row per resample, one column per song. Returns the area and the shares rightly named, one row per resample."""
        w = np.atleast_2d(weight).astype(float)
        w = (w / w.sum(1, keepdims=True))[:, self.song]
        alarms = np.cumsum(w * self.is_unknown, 1)[:, self.last]
        known = np.cumsum(w * ~self.is_unknown, 1)[:, self.last]
        named = np.cumsum(w * self.right, 1)[:, self.last]
        start = np.zeros((len(w), 1))
        x, y = np.concatenate([start, alarms], 1), np.concatenate([start, known], 1)
        area = (np.diff(x, axis=1) * (y[:, 1:] + y[:, :-1]) / 2).sum(1)
        out = [area]
        for rate in FALSE_ALARMS:
            allowed = (alarms <= rate + 1e-12).sum(1)                      # thresholds that let no more than this share through
            out.append(np.where(allowed > 0, named[np.arange(len(w)), np.maximum(allowed - 1, 0)], 0.0))
        return np.stack(out, 1)


def resamples(units, count, rng):
    """How often every unit is drawn, one row per resample."""
    n = int(units.max()) + 1
    return np.stack([np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(count)])[:, units]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--private-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    started = time.time()
    d, K, _ = load_spaces(args.private_root.resolve())
    li, gi, L, n = d["labels"], d["groups"], d["label_count"], len(d["labels"])
    everything, develop = (*SPACES, "joined"), d["fold"] == DEVELOPMENT_FOLD
    cut = Cutting(d, K)
    print(f"{n:,} songs, {L} artists; all scores with everybody known: {time.time() - started:.0f}s", flush=True)

    # ---------------------------------------------------------------- the artist of the song is taken out
    without = {(s, x): cut.whole[s, x].copy() for s in SPACES for x in SYSTEMS}
    for s in SPACES:
        for x in SYSTEMS[:2]:                                              # a similarity does not depend on who else is known
            without[s, x][np.arange(n), li] = -np.inf
    songs_of = [np.flatnonzero(li == l) for l in range(L)]
    for q in range(n):
        others = songs_of[li[q]]
        others = others[others != q]
        for s in SPACES:
            without[s, "competition"][q] = cut.hiding[s].scores(q, int(li[q]), others[:0], others)
        if q % 1000 == 999:
            print(f"   {q + 1:,} of {n:,} songs asked without their artist, {time.time() - started:.0f}s", flush=True)
    for x in SYSTEMS:
        without["joined", x] = sum(zscore_rows(without[s, x]) for s in SPACES)

    # ---------------------------------------------------------------- both cases in one list
    def open_list(s, x, songs, kind):
        known, best = evidence(cut.whole[s, x][songs])
        unknown, _ = evidence(without[s, x][songs])
        return OpenList(known[kind], best == li[songs], unknown[kind])

    test = np.flatnonzero(~develop)
    rng = np.random.default_rng(SEED)
    groups, artists = np.unique(gi[test], return_inverse=True)[1], np.unique(li[test], return_inverse=True)[1]
    per_artist = 1.0 / np.bincount(artists)[artists]
    draws = {"songs": resamples(groups, RESAMPLES, rng), "artists": resamples(artists, RESAMPLES, rng) * per_artist}
    point = {"songs": np.ones(len(test)), "artists": per_artist}
    names = ["area_under_curve", *(f"rightly_named_at_{100 * r:.0f}%_false_alarms" for r in FALSE_ALARMS)]
    read = names[1 + FALSE_ALARMS.index(READ_AT)]
    result, differences, verdict = {}, {}, {"O1_area_under_curve": {}, "O2_rightly_named_at_10%_false_alarms": {}}
    value, spread = {}, {}

    def minus(a, b):
        """a minus b, two pairs (description, rule), for every measure and both ways of counting; the same resamples for both."""
        return {m: {over: {"difference": round(float(value[*a, over][i] - value[*b, over][i]), 4),
                           "ci95": [round(float(v), 4) for v in np.percentile(spread[*a, over][:, i] - spread[*b, over][:, i], [2.5, 97.5])]}
                    for over in point} for i, m in enumerate(names)}
    for s in everything:
        result[s] = {}
        for x in SYSTEMS:
            kind = max(EVIDENCE, key=lambda e: open_list(s, x, np.flatnonzero(develop), e).measures(np.ones(int(develop.sum())))[0, 0])
            ranked = open_list(s, x, test, kind)
            result[s][x] = {"evidence": kind}
            for over in point:
                value[s, x, over] = ranked.measures(point[over])[0]
                spread[s, x, over] = np.concatenate([ranked.measures(part) for part in np.array_split(draws[over], 40)])
                result[s][x][f"every_{over[:-1]}_counts_the_same"] = {m: round(float(v), 4) for m, v in zip(names, value[s, x, over])}
        differences[s] = {f"competition minus {rival}": minus((s, "competition"), (s, rival)) for rival in SYSTEMS[:2]}
        head = differences[s]["competition minus cosine"]
        verdict["O1_area_under_curve"][s] = all(v["ci95"][0] > 0 for v in head[names[0]].values())
        verdict["O2_rightly_named_at_10%_false_alarms"][s] = all(v["ci95"][0] > 0 for v in head[read].values())
        for x in SYSTEMS:
            r = result[s][x]["every_song_counts_the_same"]
            print(f"  {s:10s} {x:24s} area {r[names[0]]:.4f}  rightly named " + "  ".join(f"{r[m]:.4f}" for m in names[1:]) + f"   ({result[s][x]['evidence']})", flush=True)

    payload = {"arm": "competing exemplars, songs whose artist is not in the list",
               "corpus": {"content_sha256": V3_CONTENT_SHA256, "songs": n, "artists": L},
               "design": {"test_songs": int(len(test)), "each_asked": "once with its artist known, once with all other songs of its artist hidden from the scores and from the competition",
                          "evidence_chosen_on": "fold 0", "added": "2026-12-30, after the other analyses; rules fixed before the run"},
               "systems": result, "differences": differences,
               "joined_competition_minus_cosine_of_words": minus(("joined", "competition"), ("words", "cosine")), "verdict": verdict,
               "privacy": "Aggregate scores only: no text, song identifier, per-artist value or similarity.",
               "minutes": round((time.time() - started) / 60, 2)}
    args.out.write_bytes((json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    print(json.dumps(verdict, indent=1))
    print(f"wrote {args.out.name} in {payload['minutes']} min")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
