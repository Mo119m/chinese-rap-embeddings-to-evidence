#!/usr/bin/env python3
"""Public collections, read by the rules of the lyrics, so that anybody can check the method.

The first four:

  poems   OpenQTS, Tang poetry (Zenodo 21333337, CC BY-SA 4.0). Only the text of a poem is read, not its title, preface or
          notes. Parts of one series belong together.
  ci      Song ci corpus (Zenodo 17798065, CC BY 4.0). The source has lost the rare characters of some names, so that one
          label covers several poets; labels of one character and the cut names in NOT_ONE_PERSON are left out.
  news    Reuters 50-50, also called CCAT50 (UCI 217, CC BY 4.0): 50 journalists, 100 reports each. Closing lines that name a
          newsroom, a telephone number or an address are taken off, since they give the journalist away.
  forum   FICSIT, posts from Stack Exchange (Zenodo 7478179, CC BY-SA 4.0). Web addresses, HTML tags and the editor's words
          for a missing picture are taken off. The site a post was written for is its topic; a site and its "meta" site are
          one topic. Neighbouring samples can be halves of one post, see forum().

Two more, drawn after the first four had been analysed and before anything but the number of their texts was known. They test
what had been worked out on the others (src/competing_exemplars_fresh.py):

  songshi   Quan Song Shi, poems of the Song dynasty, from github.com/chinese-poetry/chinese-poetry (MIT licence, commit
            b8594f81a89752241442f2ce267d6f66f96704ee, the 255 files poet.song.*.json). All poems of 160 poets drawn at random
            among those with poems of at least 50 characters under at least five titles. Poems by one poet under one title, apart
            from the number at its end, belong together. Titles are read for nothing else. Editors' notes in brackets are left out.
  members   120 members of the forum corpus who are not among the 400 above, drawn at random among those with enough posts.
            Their last ten posts on their main topic are to be attributed; 160 others, drawn at random from all their topics and
            put in random order, can become known. How many of them are known is set by the experiment.

One more, read for the first time on 1 January 2027, after all others had been analysed (src/competing_exemplars_next_poets.py):

  songshi_next   the next 160 poets of the random order of which the 160 of songshi were the first; everything else as there.

The rules are those of the lyrics: letters and digits in one form (src/lyrics_as_sung_v3.py), texts of at least 50 letters
and digits; near-copies (runs of three characters, Jaccard similarity 0.80 or more) form a leakage group; authors with texts
in at least five such groups, as every artist of the lyrics has; five folds drawn by group. No rule for reading a collection was
changed after a score on it had been seen. Of the poems this leaves out all quatrains and all poems of eight lines of five characters;
how many texts were read and how many of them have 50 letters or digits stands in every result (texts_read and the line after it).

The archives are not part of this repository. Put them into one folder each:
    <root>/openqts/OpenQTS.zip   <root>/songci/ci_curated.db   <root>/ccat50/reuter+50+50.zip   <root>/ficsit/FICSIT.zip
    <root>/songshi/files/poet.song.0.json ... poet.song.254000.json
"""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from leakage_groups_v2 import NEAR_DUPLICATE_JACCARD, TRIGRAM, near_duplicate_pairs  # noqa: E402
from lyrics_as_sung_v3 import HAN, fold as one_form, plain  # noqa: E402
from songs_as_sung_v3 import LEAST_LETTERS, LEAST_SONGS, countable, join_groups  # noqa: E402

SEED = 20260825
FILES = {"poems": ("openqts/OpenQTS.zip", "55639d1bd2fd54bc1d0d86e4f783203b212e48a80e97c1bb7831c578dfa6e576"),
         "ci": ("songci/ci_curated.db", "fc4a848ac22eea2645b4b52ec7bb89a99036d386ee58157d0d4eeaadb368a8eb"),
         "news": ("ccat50/reuter+50+50.zip", "d1de4af0f439c9ffd097dc30ea15fb22cb015e1cbfde986bb5da0622904dbd0d"),
         "forum": ("ficsit/FICSIT.zip", "862f5d330c08626a45fa9ad90324a2f2d177b5d16895add933bb499b86fe15e3"),
         "songshi": ("songshi/files", "1806fc1aeb2fdeb1a0f5bf92f3394a75e6ac66bd22f6eb9f14f0e020ac11fed3"),
         "members": ("ficsit/FICSIT.zip", "862f5d330c08626a45fa9ad90324a2f2d177b5d16895add933bb499b86fe15e3"),
         "songshi_next": ("songshi/files", "1806fc1aeb2fdeb1a0f5bf92f3394a75e6ac66bd22f6eb9f14f0e020ac11fed3")}
FIRST_FOUR, FRESH = ("poems", "ci", "news", "forum"), ("songshi", "members")
NOT_ONE_PERSON = {
    "poems": {"無名氏", "Unknown", "四百九十六", "徐氏", "吳越人失姓名人", "吳越僧", "水神", "蜀宮群仙", "雲臺峯五女仙", "廣利王女", "明月潭龍女"},
    "ci": {"无名氏", "赵必", "赵令", "赵汝", "赵老", "王庭", "黄廷", "巫山神女"},
    "songshi": {"無名氏", "陳某", "郊廟朝會歌辭", "《靖康小雅》作者"}}
EDITORS = re.compile(r"〔[^〕]*〕|（[^）]*）|\{[^}]*\}|\[[^\]]*\]")             # notes, and characters described by their parts
PART_OF_A_SERIES = re.compile(r"\s*其[一二三四五六七八九十百○〇]+\s*$")
SPELLED_TWICE = {"荘": "莊"}
NOT_CHINESE = re.compile(f"[^{HAN}\U00020000-\U0003ffff]+")
PHONE = r"\+?\s?\(?\d{1,4}\)?(?:[-\s()+]+\d{1,8})+"
SIGN = re.compile(rf"\b(?:news?\s?r?o{{1,3}}m|news\s?desk|bureau|desk|equities|tel)\b.{{0,25}}?{PHONE}|[\w.]+@\w+\.\w+|"
                  rf"(?:--|\(\()[-\s]*(?:[a-z.]+[\s,]+){{0,3}}{PHONE}[)\s.]*$|^-+[\s\w]{{0,30}}newsroom$", re.I)
PAUSE = re.compile(r"--+|\(+|\s-(?=\s?\w)|^-|[.?!][\"')\u201d]*\s")
ADDRESS = re.compile(r"https?://\S+|www\.\S+|<[^<>\n]{1,120}>|enter image description here|enter link description here", re.I)
KNOWN, ASKED, APART = 10, 10, 5                 # forum: texts per author and topic, and the samples left out between them
FORUM_AUTHORS = 400
SONG_POETS, MEMBERS, CAN_BE_KNOWN = 160, 120, 160


def near_copies(texts, block: int = 3000) -> list[tuple[int, int]]:
    """The pairs of near_duplicate_pairs(), counted with matrix products: long English texts share too many runs of three letters
    for the search by rare runs that is quick on Chinese ones."""
    X = CountVectorizer(analyzer="char", ngram_range=(TRIGRAM, TRIGRAM), binary=True, lowercase=False, dtype=np.float32).fit_transform(texts).tocsc()
    size, common = np.asarray(X.sum(1)).ravel(), np.zeros((len(texts), len(texts)), np.float32)
    X = X[:, np.asarray(X.sum(0)).ravel() >= 2]
    for a in range(0, X.shape[1], block):
        D = X[:, a:a + block].toarray()
        common += D @ D.T
    pairs = []
    for i in range(len(texts)):
        row = common[i, i + 1:]
        pairs += [(i, i + 1 + int(j)) for j in np.flatnonzero(row >= NEAR_DUPLICATE_JACCARD * (size[i] + size[i + 1:] - row) - 1e-3)]
    return pairs


def numbered(folder: Path) -> list[Path]:
    """The files of a collection that comes in numbered parts, in the order of their numbers."""
    return sorted(folder.glob("*.json"), key=lambda f: int(re.search(r"(\d+)\.json$", f.name)[1]))


def sha256(path: Path) -> str:
    """Of a file, or of the numbered files of a folder one after another."""
    h = hashlib.sha256()
    for part in numbered(path) if path.is_dir() else [path]:
        with part.open("rb") as f:
            while block := f.read(1 << 22):
                h.update(block)
    return h.hexdigest()


def archive(root: Path, name: str) -> tuple[Path, str]:
    path, wanted = root / FILES[name][0], FILES[name][1]
    if not path.exists():
        raise SystemExit(f"{path} is missing")
    found = sha256(path)
    if wanted is not None and found != wanted:
        raise SystemExit(f"{path.name} is not the file this study used")
    return path, found


def without_desk(report: str) -> str:
    """A news report without its closing words, if they are a newsroom with its telephone number, or an address: everything
    from the last pause before them. What is left of a line that then only names the journalist goes too."""
    lines = [line.strip() for line in report.replace("\r", "").split("\n")]
    while True:
        while lines and not lines[-1]:
            lines.pop()
        found = [m for m in SIGN.finditer(lines[-1]) if len(lines[-1]) - m.start() <= 120] if lines else []
        if not found:
            return "\n".join(lines)
        stop = found[0].start()
        pauses = [m.end() for m in PAUSE.finditer(lines[-1][:stop])]
        lines[-1] = lines[-1][:pauses[-1] if pauses else 0].rstrip(" -(")
        if len(lines[-1]) <= 60 and re.match(r"--|\(\(", lines[-1]):
            lines[-1] = ""


# ------------------------------------------------------------------ the collections: texts, authors, what belongs together
def poems(path: Path):
    data = json.loads(zipfile.ZipFile(path).read("output/all_poems.json"))
    out = []
    for p in data:
        name = p["author"]["canonical"]
        if name not in NOT_ONE_PERSON["poems"]:
            for a, b in SPELLED_TWICE.items():
                name = name.replace(a, b)
            out.append((NOT_CHINESE.sub(" ", " ".join(p["poem"])), one_form(name), p["uid"].rsplit("_", 1)[0]))
    return out


def ci(path: Path):
    base = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True)
    rows = base.execute("select id, author, content from ci order by id").fetchall()
    base.close()
    return [(NOT_CHINESE.sub(" ", text), one_form(name), str(i)) for i, name, text in rows
            if name not in NOT_ONE_PERSON["ci"] and len(name) > 1]


def news(path: Path, as_published: bool = False):
    """The first half of the list is the training part of the published division, the second half its test part."""
    z = zipfile.ZipFile(path)
    out = []
    for part in ("C50train", "C50test"):
        for f in sorted(n for n in z.namelist() if n.startswith(part + "/") and n.endswith(".txt")):
            text = z.read(f).decode("cp1252", "replace")
            out.append((text if as_published else without_desk(text), f.split("/")[1], f))
    return out


def posts(z: zipfile.ZipFile):
    """member -> topic -> [(number, site, file)]; a site and its "meta" site are one topic."""
    by = defaultdict(lambda: defaultdict(list))
    for f in z.namelist():
        m = re.search(r"([^/]+)/\1_(.+)_(\d+)\.txt$", f)
        if m:
            site = re.sub(r"-stackexchange-com$|-com$", "", m[2])
            by[m[1]][re.sub(r"(^|-)meta(-|$)", "", site) or site].append((int(m[3]), m[2], f))
    return by


def in_time(samples):
    return sorted(samples, key=lambda x: (x[1], x[0]))


def drawn_for_the_forum(by, authors: int):
    """member -> the two topics with most posts, for members drawn at random among those with enough posts on two topics."""
    chosen = {}
    for a, topics in by.items():
        order = sorted(topics, key=lambda t: (-len(topics[t]), t))
        if len(order) > 1 and len(topics[order[0]]) >= KNOWN + APART + ASKED and len(topics[order[1]]) >= KNOWN:
            chosen[a] = order[:2]
    names = sorted(chosen, key=int)
    return {names[i]: chosen[names[i]] for i in np.sort(np.random.default_rng(SEED).permutation(len(names))[:authors])}, len(chosen)


def forum(path: Path, authors: int = FORUM_AUTHORS):
    """Authors drawn at random among those with enough posts on two topics. For everyone, in this order: ten texts on a second
    topic, ten texts on the first, ten later texts on the first. The last ten are attributed, once to authors known from the
    ten on the same topic, once to authors known from the ten on the other. At least five samples lie between the known and the
    later texts, since neighbouring samples may be one post cut in two."""
    z = zipfile.ZipFile(path)
    by = posts(z)
    chosen, eligible = drawn_for_the_forum(by, authors)
    out = []
    for a, two in chosen.items():
        first, second = (in_time(by[a][t]) for t in two)
        for use, picked in (("other topic", second[:KNOWN]), ("same topic", first[:KNOWN]), ("asked", first[-ASKED:])):
            for number, site, f in picked:
                out.append((ADDRESS.sub(" ", z.read(f).decode("utf-8", "replace")), a, f, use, two[1 if use == "other topic" else 0]))
    return out, {"authors_with_enough_posts_on_two_topics": eligible}


def members(path: Path, authors: int = MEMBERS, known: int = CAN_BE_KNOWN, used: int = FORUM_AUTHORS):
    """Members who are not among those of forum(). For everyone the last ten posts on the topic with most posts, to be attributed,
    then `known` posts in random order from everything else, without the five before the ten."""
    z = zipfile.ZipFile(path)
    by = posts(z)
    seen = drawn_for_the_forum(by, used)[0]
    main = {a: min(topics, key=lambda t: (-len(topics[t]), t)) for a, topics in by.items()}
    fresh = sorted((a for a, topics in by.items() if a not in seen and len(topics[main[a]]) >= ASKED + APART
                    and sum(map(len, topics.values())) >= known + APART + ASKED), key=int)
    rng, out = np.random.default_rng(SEED), []
    for i in np.sort(rng.permutation(len(fresh))[:authors]):
        a = fresh[i]
        first = in_time(by[a][main[a]])
        rest = first[:-ASKED - APART] + [x for t in sorted(by[a]) if t != main[a] for x in in_time(by[a][t])]
        for use, picked in (("asked", first[-ASKED:]), ("known", [rest[j] for j in rng.permutation(len(rest))[:known]])):
            for number, site, f in picked:
                out.append((ADDRESS.sub(" ", z.read(f).decode("utf-8", "replace")), a, f, use, site))
    return out, {"members_with_enough_posts_not_seen_before": len(fresh)}


def songshi(folder: Path, authors: int = SONG_POETS, first: int = 0):
    """All poems of poets drawn at random among those with poems of at least 50 characters under at least five titles: `authors`
    poets of the random order, from place `first` on."""
    by = defaultdict(list)
    for f in numbered(folder):
        for p in json.loads(f.read_text(encoding="utf-8")):
            if p["author"] not in NOT_ONE_PERSON["songshi"]:
                name = one_form(p["author"])
                by[name].append((NOT_CHINESE.sub(" ", EDITORS.sub(" ", " ".join(p["paragraphs"]))), name, f"{name}/{PART_OF_A_SERIES.sub('', p['title'])}"))
    enough = sorted(a for a, rows in by.items() if len({r[2] for r in rows if len(r[0].replace(" ", "")) >= LEAST_LETTERS}) >= LEAST_SONGS)
    drawn = np.sort(np.random.default_rng(SEED).permutation(len(enough))[first:first + authors])
    return [r for i in drawn for r in by[enough[i]]], {"poets_with_enough_poems": len(enough)}


READ = {"poems": poems, "ci": ci, "news": news, "forum": forum, "songshi": songshi, "members": members,
        "songshi_next": lambda folder: songshi(folder, first=SONG_POETS)}


def collection(root: Path, name: str) -> dict:
    """Texts in one form, authors, leakage groups, weights and folds of a collection; the rules of the lyrics."""
    path, digest = archive(root, name)
    found, note = READ[name](path), {}
    if isinstance(found, tuple):
        found, note = found
    texts = [plain(one_form(r[0])) for r in found]
    letters = np.asarray([len(t.replace(" ", "")) for t in texts])
    names, labels = np.unique([r[1] for r in found], return_inverse=True)
    kept = np.arange(len(texts)) if name in ("forum", "members") else np.flatnonzero(countable(letters, labels))
    if letters[kept].min() < LEAST_LETTERS:
        raise SystemExit(f"{name}: a text is too short")
    every_text, every_label = texts, labels
    while True:
        texts, labels = [every_text[i] for i in kept], np.unique(every_label[kept], return_inverse=True)[1]
        together = np.unique([found[i][2] for i in kept], return_inverse=True)[1]
        joined = [t.replace(" ", "") for t in texts]
        pairs = near_copies(joined) if name in ("news", "forum", "members") else [
            tuple(sorted((int(a), int(b)))) for a, b in near_duplicate_pairs({str(i): t for i, t in enumerate(joined)})]
        groups, _ = join_groups(together, np.zeros(len(texts), int), pairs)
        apart = np.bincount(np.unique(np.stack([labels, groups]), axis=1)[0])      # groups per author
        if apart.min() >= LEAST_SONGS:
            break
        kept = kept[apart[labels] >= LEAST_SONGS]
    fold = np.random.default_rng(SEED).permutation(groups.max() + 1)[groups] % 5
    same = np.unique(np.stack([groups, labels]), axis=1, return_inverse=True, return_counts=True)
    weights = 1.0 / same[2][same[1].ravel()]
    size = np.bincount(labels)
    out = dict(texts=texts, labels=labels, groups=groups, weights=weights, fold=fold, label_count=int(labels.max()) + 1,
               about={"archive": path.name if path.is_file() else f"{len(numbered(path))} files of {path.parent.name}", "sha256": digest, "texts": len(texts), "authors": int(labels.max()) + 1,
                      "leakage_groups": int(groups.max()) + 1, "pairs_of_near_copies": len(pairs),
                      "texts_per_author": {"smallest": int(size.min()), "median": float(np.median(size)), "largest": int(size.max())},
                      "authors_with_fewer_than_20_texts": int((size < 20).sum()),
                      "letters_per_text_median": float(np.median(letters[kept])),
                      "texts_read": len(every_text), "of_these_with_at_least_50_letters": int((letters >= LEAST_LETTERS).sum()), **note})
    if name in ("forum", "members"):
        out["use"], out["topic"] = np.asarray([r[3] for r in found]), np.asarray([r[4] for r in found])
    if name == "news":
        out["part"] = np.asarray([found[i][2].split("/")[0] for i in kept])
    return out


if __name__ == "__main__":
    for c in sys.argv[2:] or list(FILES):
        print(c, json.dumps(collection(Path(sys.argv[1]), c)["about"], ensure_ascii=False, indent=1))
