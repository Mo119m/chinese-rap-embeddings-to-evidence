#!/usr/bin/env python3
"""Are the titles of the songs beside them still at the ends of the lyrics? Counts only, no score.

Written on 1 January 2027. In the table from which the collection was built the songs of an artist stand one below the other, and the
title of the next song had often stayed behind as the last line of a text. src/lyrics_as_sung_v3.py now takes such lines out. This program
looks at the result without the rules of that file: for every song of the study it asks whether one of its first three lines, one of its last
three lines or a line in between holds the title of the song that stands d places below it in the source table (d < 0: above).

  * A line holds a title if the title is the line or a run of its words, whatever marks, spaces or numbers stand between ("02. Title",
    "Title: Name", "Title Name"). A Chinese character counts as a word.
  * Not looked for: titles of one Chinese character or fewer than four other letters, and a title that the song shares with its neighbour.
  * Lines of more than 60 characters are left out.

How to read it. A title left behind stands one place below, at the end. An artist also sings the titles of other songs, and so some songs hold
the title of a song two, three or four places below, which is by the same artist just as often. If the place d = 1 does not stand out from
these, nothing that can be seen is left. What chance alone does is read from songs 400 to 499 places away, which are by other artists. The same
counts in the text that still has its titles show what this program can see. A language model that read the cleaning independently proposed the
count and wrote its first version.

    CHINESE_RAP_CORPUS=v3 python src/competing_exemplars_titles_left_v3.py --private-root <root>         (processor, a few minutes)
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import lyrics_as_sung_v3 as text  # noqa: E402
from corpus_v3 import V3_CONTENT_SHA256  # noqa: E402
from songs_as_sung_v3 import lines_of_songs, population  # noqa: E402

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

OUT = ROOT / "results" / "retrieval-v3" / "competing_exemplars_titles_left.json"
NEAREST, FAR, EDGE, WORDS, LONGEST = 12, range(400, 500), 3, 8, 60
WHERE = ("first three lines", "last three lines", "lines in between")
WORD = re.compile(f"[{text.HAN}]|[^\\W_{text.HAN}]+")


def long_enough(title: str) -> bool:
    return len(text.A_HAN.findall(title)) >= 2 or len(title) >= 4


def runs(line: str) -> set:
    """Every run of whole words of a line, without what stands between them."""
    words = WORD.findall(line)
    return {"".join(words[a:b]) for a in range(len(words)) for b in range(a + 1, min(len(words), a + 2 * WORDS) + 1)}


def count(lines, songs, title, nearest=NEAREST, far=FAR):
    """lines: the lines of every song listed in `songs`; title: {song: its titles} in the order of the source table. Returns how many songs hold
    the title of the song d places below, for every d, and how many are expected to hold that of a song far away."""
    order = list(title)
    at = {s: k for k, s in enumerate(order)}
    places = [d for d in range(-nearest, nearest + 1) if d]
    got, chance = {w: dict.fromkeys(places, 0) for w in WHERE}, dict.fromkeys(WHERE, 0.0)
    for s, x in zip(songs, lines):
        parts = x[:EDGE], x[EDGE:][-EDGE:], x[EDGE:-EDGE]
        held = {w: set().union(*(runs(y) for y in part if len(y) <= LONGEST)) for w, part in zip(WHERE, parts)}
        for d in places:
            if 0 <= at[s] + d < len(order):
                other = title[order[at[s] + d]] - title[s]
                for w in WHERE:
                    got[w][d] += not other.isdisjoint(held[w])
        beyond = [title[order[(at[s] + sign * d) % len(order)]] - title[s] for d in far for sign in (1, -1)]
        for w in WHERE:
            chance[w] += sum(not t.isdisjoint(held[w]) for t in beyond) / len(beyond)
    return got, chance


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--private-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    started, root = time.time(), args.private_root.resolve()
    p, title = population(root), {}
    for r in csv.DictReader(io.StringIO((root / text.SOURCE).read_bytes().decode("utf-8-sig"), newline="")):
        title.setdefault(r["song_id"], frozenset(filter(long_enough, text.titles_of(r["song_title"]))))
    counts = {}
    for name, without in (("titles kept", False), ("as sung", True)):
        got, chance = count(lines_of_songs(root, p["rows"], p["songs"], titles=without), p["songs"], title)
        counts[name] = {w: {"songs_that_hold_the_title_of_the_song_so_many_places_below": {str(d): n for d, n in got[w].items()},
                            "expected_by_chance": round(chance[w], 1)} for w in WHERE}
        print(f"{name}; {time.time() - started:.0f}s\n{'':18s}", *(f"{d:+4d}" for d in got[WHERE[0]]), "  chance")
        for w in WHERE:
            print(f"{w:18s}", *(f"{n:4d}" for n in got[w].values()), f"  {chance[w]:.1f}", flush=True)
    payload = {"arm": "competing exemplars: are the titles of the songs beside them still at the ends of the lyrics?",
               "corpus": {"content_sha256": V3_CONTENT_SHA256, "songs": len(p["songs"])},
               "looked_at": {"lines_at_either_end": EDGE, "places_above_and_below": NEAREST, "chance_from_places": [FAR[0], FAR[-1]]},
               "counts": counts, "privacy": "Counts of songs only: no line, title, name or identifier.",
               "minutes": round((time.time() - started) / 60, 2)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes((json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    print(f"wrote {args.out.name} in {payload['minutes']} min")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
