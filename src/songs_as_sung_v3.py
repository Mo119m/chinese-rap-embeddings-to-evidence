#!/usr/bin/env python3
"""The songs of the study: which count, which belong together, which are for development.

The songs, the artists, the leakage groups and the five folds are those recorded in September (songs of at least 50
letters and digits by artists with at least five such songs; songs that share a stanza or are near-copies form a leakage
group; a fold is drawn for every group). The lyrics are now read as sung (src/lyrics_as_sung_v3.py), so the same rules are
applied once more to the cleaned text:

  * a song with fewer than 50 letters and digits left is not a song, and an artist left with fewer than five songs is
    not counted;
  * near-copies that show only on the cleaned text (runs of three characters, Jaccard similarity 0.80 or more) join
    their groups; a joined group belongs to the lowest of its folds, so no song used for development is ever tested;
  * a song weighs 1/k when k songs of its leakage group are credited to the same artist.

September's groups were formed on texts that could still end with the title of another song (src/lyrics_as_sung_v3.py). Where two
songs are in one group for this reason only, they stay there: they share a fold, do not speak for each other, and share their weight if they are
by one artist, for every method alike.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import lyrics_as_sung_v3 as text  # noqa: E402
from corpus_v3 import V3_CONTENT_SHA256, load_v3  # noqa: E402
from exemplar_vs_prototype_v3 import setup  # noqa: E402
from leakage_groups_v2 import near_duplicate_pairs  # noqa: E402

FOLDER = "private-competing-exemplars-v3"
LEAST_LETTERS, LEAST_SONGS = 50, 5
SEPTEMBER_SONGS, SEPTEMBER_DEVELOPMENT = 7220, 1389
_known = {}


def cleaned_rows(private_root: Path, rows, generous: bool = False):
    """text.cleaned(), stored privately under the digests of the corpus and of the cleaning."""
    f = private_root / "work" / FOLDER / f"cleaned_{'generous' if generous else 'main'}.json"
    key = [V3_CONTENT_SHA256, text.cleaning_digest(), len(rows)]
    if f.is_file():
        stored = json.loads(f.read_text(encoding="utf-8"))
        if stored["key"] == key:
            return stored["texts"], stored["count"]
    texts, count = text.cleaned(rows, generous, text.next_titles(private_root))
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_bytes(json.dumps({"warning": "private; copyrighted lyric text. Never commit or publish.", "key": key, "texts": texts, "count": count},
                             ensure_ascii=False).encode("utf-8"))
    return texts, count


def lines_of_songs(private_root: Path, rows, songs, titles: bool = True) -> list[list[str]]:
    """The lines kept of every listed song, in the order of the page. `rows` is the whole corpus. titles=False: as they were
    before titles and headers were looked for."""
    kept, out = text.cleaned_lines(rows, False, text.next_titles(private_root), titles)[0], [[] for _ in songs]
    index = {s: i for i, s in enumerate(songs)}
    for r, lines in sorted(((r, x) for r, x in zip(rows, kept) if r["song_id"] in index), key=lambda pair: int(pair[0]["source_order"])):
        out[index[r["song_id"]]] += lines
    return out


def stanzas(private_root: Path, rows, songs, version: str = "main") -> list[str]:
    """The cleaned stanzas of the listed songs, in the order of text.stanzas_of(). `rows` is the whole corpus."""
    generous, nameless = text.VERSIONS[version]
    wanted = set(songs)
    out = [t for t, r in zip(cleaned_rows(private_root, rows, generous)[0], rows) if r["song_id"] in wanted]
    return text.without_names(out, text.performers(rows) | set(text.catalogue(private_root))) if nameless else out


def countable(letters, labels, least_letters=LEAST_LETTERS, least_songs=LEAST_SONGS) -> np.ndarray:
    """Songs with enough text by artists with enough such songs."""
    keep = np.asarray(letters) >= least_letters
    while True:
        number = np.bincount(labels[keep], minlength=labels.max() + 1)
        out = keep & (number[labels] >= least_songs)
        if (out == keep).all():
            return keep
        keep = out


def join_groups(groups, folds, pairs):
    """Groups after joining the listed pairs of songs, numbered from 0, and the lowest fold of every joined group."""
    parent = {int(g): int(g) for g in np.unique(groups)}

    def top(x):
        while parent[x] != x:
            x = parent[x]
        return x
    for a, b in pairs:
        x, y = top(int(groups[a])), top(int(groups[b]))
        parent[max(x, y)] = min(x, y)
    new = np.unique([top(int(g)) for g in groups], return_inverse=True)[1]
    lowest = np.full(new.max() + 1, folds.max() + 1)
    np.minimum.at(lowest, new, folds)
    return new, lowest[new]


def population(private_root: Path) -> dict:
    """Songs, artists, groups, weights and folds, with the text as sung of every song; `september` is the recorded setup and
    `kept` the positions in it of the songs that count."""
    key = str(private_root)
    if key in _known:
        return _known[key]
    s = setup(private_root)
    if len(s["songs"]) != SEPTEMBER_SONGS or (s["fold"] == 0).sum() != SEPTEMBER_DEVELOPMENT:
        raise SystemExit("the songs or the folds are not the recorded ones")
    rows, vectors, _ = load_v3(private_root)
    whole = text.whole_songs(stanzas(private_root, rows, s["songs"]), rows, s["songs"])
    letters = np.asarray([len(t.replace(" ", "")) for t in whole])
    kept = np.flatnonzero(countable(letters, s["label_index"]))
    runs = {str(i): whole[k].replace(" ", "") for i, k in enumerate(kept)}
    pairs = [(int(a), int(b)) for a, b in near_duplicate_pairs(runs)]
    groups = s["group_ids"][kept]
    new = [(a, b) for a, b in pairs if groups[a] != groups[b]]
    groups, fold = join_groups(groups, s["fold"][kept], new)
    names, labels = np.unique(s["label_index"][kept], return_inverse=True)
    together = np.unique(np.stack([groups, labels]), axis=1, return_inverse=True, return_counts=True)
    weights = 1.0 / together[2][together[1].ravel()]
    _known[key] = dict(songs=[s["songs"][k] for k in kept], texts=[whole[k] for k in kept], rows=rows, chunk_vectors=vectors, label_index=labels, group_ids=groups,
                       weights=weights, fold=fold, label_count=len(names), labels=[s["labels"][k] for k in names], september=s, kept=kept,
                       changes={"songs_with_fewer_than_50_letters_left": int((letters < LEAST_LETTERS).sum()), "songs_not_counted": int(len(letters) - len(kept)),
                                "artists_not_counted": int(s["label_count"] - len(names)), "pairs_of_near_copies_that_join_groups": len(new)})
    return _known[key]
