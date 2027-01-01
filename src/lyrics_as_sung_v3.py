#!/usr/bin/env python3
"""What is sung, without what the page and whoever typed it have added.

Lyrics sites are filled in by many hands. Punctuation, line breaks, half- or full-width signs, traditional or simplified
script, the spelling of "I'm", headings, notes on who is rapping, repeat signs and the names of staff belong to the page,
not to the song, and they travel with an artist whenever one person typed several of the artist's songs or the artist
keeps working with the same people. Everything here is therefore built from letters and digits alone.

  ONE FORM. Compatibility forms are folded, case is ignored, traditional characters are written as simplified ones.
  English short forms get one spelling (I'm, I’m, I m, Im -> im). Every other mark, every line break and every break
  between stanzas becomes one space.

  HEADINGS AND PERFORMERS. A line of nothing but headings ("Verse 2", "副歌", "x2"), a heading and a name ("Hook: X") or
  the names of performers is dropped. In front of a longer line a heading, a voice mark ("合：") and a performer's name
  with a colon are cut off; so are a performer's name in brackets, a translation in brackets and the repeat sign at the
  end of a line ("x2"). A performer is a credited artist of the corpus, either half of a credit in two scripts
  ("甲乙 AB"), or a name found right after a heading ("Verse 1 X").

  TITLES AND HEADERS. The source lists the songs of an artist one below the other, and where it was cut into songs, one
  text in five kept the title of the next song as its last line. Such a title is dropped, with whatever stands below it.
  So is the song's own title on top of the text, a title set off by marks from names ("Title - X", "Title (feat. X)"), a
  row of names ("X / Y") and a note of a label with a year, where they open or close a text: see between_the_titles().

  STAFF AND LABELS. A line that says what somebody did ("音频工程：X", "采样自 X") or who may use the song is dropped.
  Many pages also open or close with bare names of staff, studios and labels. They are recognised by where they stand:
  see staff_and_labels() and lyric_lines().

The lists of names are made once, from the whole corpus, and are the same for every song, and so are the rules: who is
credited with a song is never looked at. Names inside a line of lyrics stay, because they are sung. A few genuine short
lines are lost with the names: a short phrase right after a heading, or alone at the edge of several songs, that hardly
anybody else uses.

CHANGED ON 1 JANUARY 2027, after all results had been read: the rules for titles and headers are new. Until then 471 of
the 7,211 songs of the study still ended with the title of the next song, which is by the same artist, and two hundred
began with their own. All results were calculated again; src/competing_exemplars_robustness_v3.py measures what these
titles were worth (titles=False gives the text of before).

VERSIONS   main           the text of the main analysis
           no credits     goes further than is right for the main analysis: every line with a production or credit word
                          is dropped and headings are removed inside a line, which costs some genuine lyrics
           no names       main, and every performer, credited artist and entry of the 605-entry catalogue of names,
                          places and brands is removed wherever it stands (names of one character stay)
           stripped       both
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import re
import unicodedata
from bisect import bisect_right
from collections import Counter, defaultdict
from pathlib import Path

TABLE = Path(__file__).resolve().parent / "traditional_to_simplified.json"
SOURCE = Path("work") / "rap-lycis-II" / "lyrics_chunks_enriched.csv"          # private: the table from which the corpus was built
SOURCE_SHA256 = "6896e533406137d8f6fcf382ce7902083da8ce2244a776e81b9611c7937c9262"
HAN = "\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff"
L_, R_ = r"(?<![a-z])", r"(?![a-z])"

# ------------------------------------------------------------------ headings, voices, repeat signs
_PART = (L_ + r"(?:(?:pre[- ]?)?(?:hook|verse|chorus|bridge|intro|outro|interlude|refrain|ver)\s*\d*|v\s?[1-5](?!\d))(?![a-z])"
         r"|(?:副歌|主歌|间奏|前奏|尾奏|过门|桥段|合唱)\s*\d*")
_HEADING = _PART + "|" + L_ + r"(?:repeat|skit|part)\s*\d*(?![a-z0-9])|念白|独白|旁白|口白|重复|反复"
_PAGE = r"the end|end|完|结束|伴奏|live(?:版)?"
SECTION = re.compile(_HEADING)
ONLY_HEADING = re.compile(rf"^(?=.*(?:{_HEADING}|x\s*\d|\d\s*x|{_PAGE}))(?:{_HEADING}|{_PAGE}|x(?=\s*\d)|(?<=\d)\s*x|one|two|three|four|[\W\d_])+$")
HEADING_FIRST = re.compile(r"^[\W_]*(?:" + _PART + r")[\W_]*")
MARKED = re.compile(r"\d|[^\w\s]")
_VOICE = "合唱|合|男女|男声|女声|男|女|齐唱|齐|众|全体|旁白|口白|独白|念白|和声|rap|all"
VOICE = re.compile(rf"[(\[【]\s*(?:{_VOICE})\s*[)\]】]\s*:?|(?:^|(?<=\s))(?:{_VOICE})\s*:")
REPEAT = re.compile(r"[\s(\[【]*(?:重复|反复|repeat)?\s*(?:(?:(?<![a-z0-9])x|[×*✕✖])\s*\d{1,2}|(?<![a-z0-9])\d{1,2}\s*[x×*])\s*[)\]】]*\s*$")
TRANSLATION = re.compile(r"[(\[【]\s*(?:翻译|中译|中英互译)[^:()\[\]【】]{0,20}:[^)\]】]*[)\]】]?")

# ------------------------------------------------------------------ who did what
CREDIT = re.compile(
    "作词|作曲|编曲|填词|谱曲|混音|录音|制作|监制|母带|出品|发行|企划|策划|封面|演唱|原唱|和声|吉他|贝斯|鼓手|键盘|弦乐|工作室|有限公司|版权|"
    + L_ + "(?:prod|producer|produced|mix|mixed|mixing|master|mastered|mastering|arranged|arranger|composer|composed|lyrics|"
           "lyricist|recorded|recording|feat|ft|presents|studio|records)" + R_)
_ROLE = ("作词|作曲|编曲|填词|谱曲|混音|混缩|录音|录制|制作|监制|母带|出品|发行|企划|策划|统筹|封面|设计|演唱|原唱|和声|和音|合声|人声|吉他|贝斯|鼓|键盘|"
         "弦乐|萨克斯|小号|长号|口琴|音频|音序|编程|编写|剪辑|后期|鸣谢|贡献者|歌词整理|翻译|校对|改编|采样|伴奏|厂牌|"
         + L_ + "(?:prod|producers?|produced|mix|mixed|mixing|master|mastered|mastering|arranged|arranger|composers?|composed|lyrics?|lyricist|"
                "recorded|recording|engineers?|supervisor|planning|edit|editing|editor|vocals?|samples?|beat|translated|a\\s?&\\s?r|cover|artwork)" + R_)
WHO_DID_WHAT = re.compile(
    rf"^[^:]{{0,30}}(?:{_ROLE})[^:]{{0,14}}:"
    r"|^[\W_]*(?:采样自|取样自|采样于|歌词整理|sampled? from|recorded at|(?:mixed|scratch(?:ed)?|prod\.?|mv|口哨) by)"
    r"|未经.{0,16}(?:许可|授权|允许|同意).{0,8}(?:不得|禁止|请勿|严禁|勿)|(?:不得|禁止|请勿|严禁)(?:翻唱|翻录|转载|商用|盗用)|侵权必究|版权所有|获得.{0,6}授权")

# ------------------------------------------------------------------ names
A_HAN = re.compile(f"[{HAN}]")
SPACE_AT_HAN = re.compile(f"(?<=[{HAN}]) | (?=[{HAN}])")
SCRIPT_CHANGE = re.compile(f"(?<=[{HAN}])\\s*(?=[^{HAN}])|(?<=[^{HAN}])\\s*(?=[{HAN}])")
BETWEEN_NAMES = re.compile(r"[&/,、+|;:·()\[\]【】《》<>]+|" + L_ + r"(?:feat|ft|and|with)" + R_ + r"\.?|\s[和与]\s")
BEFORE_COLON = re.compile(r"^([^:]{1,80}):")
IN_BRACKETS = re.compile(r"(?<![a-z0-9])[(\[【]([^()\[\]【】]{1,40})[)\]】]\s*:?")
TITLES = {"mc", "dj", "rapper", "aka", "ar", "by", "rap", "feat", "ft"}
SPLIT = re.compile(r"[/&、,|+;:@()\[\]【】〖〗《》「」\"“”]+|\s[-–—]+\s|" + L_ + "(?:feat|ft|by)" + R_ + r"\.?")
ROW_OF_NAMES = re.compile(rf"^\s*[{HAN}]{{2,4}}(?:\s+[{HAN}]{{2,4}}){{2,}}\s*$")
IN_ANY_BRACKETS = re.compile(r"[(\[【《].*?[)\]】》]")
DASH = re.compile(r"\s[-–—]\s")
AROUND_A_TITLE = re.compile(r"[-–—_/|()\[\]【】《》「」&、]+|" + L_ + "(?:feat|ft|by|prod)" + R_ + r"\.?")
IN_A_ROW = re.compile(r"[/&、|]+|" + L_ + "(?:feat|ft)" + R_ + r"\.?")
_LABEL = "厂牌|合辑|专辑|唱片|传媒|" + L_ + "(?:records?|recordings|label|mixtape|album)" + R_
OF_A_LABEL = re.compile(rf"(?:19|20)\d\d.*(?:{_LABEL})|(?:{_LABEL}).*(?:19|20)\d\d|[©℗]")
APOSTROPHE = re.compile("(?<=[a-z])['’‘ʼʻ`′](?=[a-z])")
SHORT_FORM = re.compile(r"(?<![a-z0-9])([a-z]+) (m|t|s|re|ve|ll|d)(?![a-z0-9])")
EMOJI_SIGN = re.compile("[\ufe00-\ufe0f\u20d0-\u20ff]")
NAME_LETTERS, NAME_HAN, ORDINARY, EDGE, NEAR = 20, 6, 10, 20, 3
VERSIONS = {"main": (False, False), "no credits": (True, False), "no names": (False, True), "stripped": (True, True)}

_simplified = str.maketrans(json.loads(TABLE.read_text(encoding="utf-8"))["pairs"])


# ------------------------------------------------------------------ one form
def fold(text: str) -> str:
    """One form for every character; line breaks are kept."""
    return EMOJI_SIGN.sub("", unicodedata.normalize("NFKC", text.replace("\u00b4", "'")).casefold().translate(_simplified))


def letters(folded: str) -> str:
    return "".join(c for c in folded if unicodedata.category(c)[0] in "LNM")


def plain(folded: str) -> str:
    """Letters and digits, one space for everything else, English short forms in one spelling."""
    kept = "".join(c if unicodedata.category(c)[0] in "LNM" else " " for c in APOSTROPHE.sub("", folded))
    return SHORT_FORM.sub(r"\1\2", re.sub(r"\s+", " ", kept)).strip()


def run_together(spaced: str) -> str:
    """A cleaned text without the spaces that touch a Chinese character (for runs of characters)."""
    return SPACE_AT_HAN.sub("", spaced)


def as_long_as_a_name(folded: str) -> bool:
    return len(letters(folded)) <= NAME_LETTERS and len(A_HAN.findall(folded)) <= NAME_HAN


# ------------------------------------------------------------------ performers
def usual_words(rows) -> set:
    """The words (runs of characters between two marks) that ten or more artists use."""
    words = defaultdict(set)
    for r in rows:
        words[r["source_credit_label"]].update(plain(fold(r["cleaned_text"])).split())
    return {w for w, n in Counter(w for x in words.values() for w in x).items() if n >= ORDINARY}


def credited_names(rows) -> frozenset:
    """Every credit and, if it holds names in two scripts or several names, each of them: "甲乙 ab" -> also 甲乙 and ab."""
    out = set()
    for credit in {fold(r["source_credit_label"]) for r in rows}:
        pieces = {y.strip() for x in BETWEEN_NAMES.split(credit) for y in SCRIPT_CHANGE.split(plain(x))} | {plain(x) for x in BETWEEN_NAMES.split(credit)}
        out |= {plain(credit)} | {x for x in pieces if len(x) > 1 and x not in TITLES and not x.isdigit()}
    return frozenset(out - {""})


def performers(rows) -> frozenset:
    """Every credited artist and every name that follows a heading, letters and digits only.

    After a heading with a number or a mark ("Verse 1 X", "Hook: X") a rest of a line that is as long as a name (20
    letters, 6 of them Chinese, at most) is taken for a name or for several; after a bare heading and a space ("Hook X")
    only if it has a word that fewer than ten artists use. What ten or more artists use is never taken for a name unless
    an artist is credited under it."""
    credited = credited_names(rows)
    folded = [fold(r["cleaned_text"]) for r in rows]
    texts = [f" {plain(t)} " for t in folded]
    artists = [r["source_credit_label"] for r in rows]
    usual, after = usual_words(rows), set()
    for text in folded:
        for line in text.split("\n"):
            m = HEADING_FIRST.match(line)
            rest = line[m.end():] if m else ""
            if m and as_long_as_a_name(rest) and (MARKED.search(m[0]) or (m[0][-1].isspace() and not set(plain(rest).split()) <= usual)):
                after |= {plain(x) for x in BETWEEN_NAMES.split(rest)}
    after = {x for x in after - credited if len(x) > 1 and not SECTION.fullmatch(x)}
    used = {x: {a for a, t in zip(artists, texts) if (f" {x} " if x.isascii() else x) in t} for x in after}
    return frozenset(credited | {x for x in after if len(used[x]) < ORDINARY})


def glued(names) -> frozenset:
    return frozenset(x.replace(" ", "") for x in names)


def only_names(line: str, names) -> bool:
    """At least one performer, nothing but performers, titles such as "MC" and headings, and nobody twice (that is sung)."""
    line = SECTION.sub(" ", line)
    if letters(line) in names:
        return True
    for parts in (BETWEEN_NAMES.split(line), line.split(), SCRIPT_CHANGE.split(line)):
        parts = [x for x in map(letters, parts) if x and x not in TITLES]
        if parts and len(set(parts)) == len(parts) and all(x in names for x in parts):
            return True
    return False


# ------------------------------------------------------------------ one line
def one_line(line: str, names=frozenset(), generous: bool = False) -> str:
    """What is left of a folded line; "" if it holds nothing that is sung. `names` are performers without spaces."""
    line = TRANSLATION.sub(" ", line)
    if WHO_DID_WHAT.search(line) or (generous and CREDIT.search(line)):
        return ""
    while True:
        before = line
        if ONLY_HEADING.match(line):
            return ""
        line = REPEAT.sub("", VOICE.sub(" ", line))
        if names:
            line = IN_BRACKETS.sub(lambda m: " " if only_names(m[1], names) else m[0], line)
        m = HEADING_FIRST.match(line)
        if m and (MARKED.search(m[0]) or only_names(line[m.end():], names)):
            line = line[m.end():]
            if as_long_as_a_name(line):
                return ""
        if names:
            if only_names(line, names):
                return ""
            m = BEFORE_COLON.match(line)
            if m and only_names(m[1], names):
                line = line[m.end():]
        if line == before:
            return (SECTION.sub(" ", line) if generous else line) if letters(line) else ""


def sung(text: str, names=frozenset(), generous: bool = False) -> str:
    """A text cleaned line by line, without the rule for staff and labels, which needs all songs."""
    return plain(" ".join(one_line(line, names, generous) for line in fold(text).split("\n")))


# ------------------------------------------------------------------ titles and headers
def titles_of(title: str) -> frozenset:
    """How a title may stand above or below a text: whole, without what is in brackets, and without what follows a dash."""
    whole = fold(title)
    bare = IN_ANY_BRACKETS.sub(" ", whole)
    return frozenset(filter(None, (letters(whole), letters(bare), letters(DASH.split(bare)[0]))))


def next_titles(private_root: Path) -> dict:
    """For every song of the source the titles of the two songs that stand below it there, whoever is credited with them."""
    raw = (private_root / SOURCE).read_bytes()
    if hashlib.sha256(raw).hexdigest() != SOURCE_SHA256:
        raise SystemExit("the source table is not the recorded one")
    title = {}
    for r in csv.DictReader(io.StringIO(raw.decode("utf-8-sig"), newline="")):
        title.setdefault(r["song_id"], titles_of(r["song_title"]))
    order = list(title)
    return {s: frozenset().union(*(title[o] for o in order[k + 1:k + 3])) for k, s in enumerate(order)}


def is_title(line: str, titles, names) -> bool:
    """One of the titles, alone or cut off by marks from parts that are names or as long as names."""
    if letters(line) in titles:
        return True
    parts = [x for x in map(letters, AROUND_A_TITLE.split(line)) if x]
    return any(x in titles for x in parts) and all(x in titles or x in names or as_long_as_a_name(x) for x in parts)


def is_row_of_names(line: str, names) -> bool:
    """Two or more parts as long as names with a slash or "feat" between them, a performer among them."""
    parts = [x for x in map(letters, IN_A_ROW.split(line)) if x]
    return len(parts) > 1 and any(x in names for x in parts) and all(x in names or as_long_as_a_name(x) for x in parts)


def between_the_titles(lines, own, following, names) -> tuple[int, int]:
    """The first line of a song that is kept and the first below it that is not.

    Only the three lines at either end are looked at. At the end the title of a song that follows is dropped with all
    that stands below it; on top the song's own title, once. Rows of names and notes of labels go at either end."""
    first, end = 0, len(lines)
    for i in range(max(0, end - NEAR), end):
        if is_title(lines[i], following, names):
            end = i
            break
    for _ in range(NEAR):
        if end and (is_row_of_names(lines[end - 1], names) or OF_A_LABEL.search(lines[end - 1])):
            end -= 1
    titled = False
    for _ in range(NEAR):
        if first < end and not titled and is_title(lines[first], own, names):
            first, titled = first + 1, True
        elif first < end and (is_row_of_names(lines[first], names) or OF_A_LABEL.search(lines[first])):
            first += 1
    return first, end


# ------------------------------------------------------------------ staff and labels
def parts_of(line: str) -> list[str]:
    """The names a line may consist of: split at slashes, commas, brackets, "by", "feat", and a row of Chinese names at its spaces."""
    parts = [x for x in SPLIT.split(line) if letters(x)]
    return [plain(y) for x in parts for y in (x.split() if ROW_OF_NAMES.match(x) else [x])]


def short(line: str) -> bool:
    return all(as_long_as_a_name(x) for x in parts_of(line))


def edges(lines) -> set:
    """The runs of short lines from both ends of a song, 20 lines at most."""
    out = set()
    for order in (range(len(lines)), range(len(lines) - 1, -1, -1)):
        for step, i in enumerate(order):
            if step == EDGE or not short(lines[i]):
                break
            out.add(i)
    return out


def staff_and_labels(songs, same, usual) -> tuple[frozenset, frozenset]:
    """songs: name -> lines of a song; same: name -> one name for all copies of a song; usual: words ten or more artists use.

    A part of a short line stands alone. It is a CREDIT if it stands alone at the edge of two or more different songs and
    is met inside the lines between the edges in no more songs than that (three or more songs: in at most twice as many).
    It is a SIGNATURE if it stands alone in three or more different songs, is met inside other lines in no more songs than
    that, and either stands at the edge of three or has a word that fewer than ten artists use. Two songs that share a
    tenth of their longer lines count as one. Returns credits (signatures among them) and signatures."""
    at_edge, alone, inner, starts, owner, position = defaultdict(set), defaultdict(set), [], [], [], 0
    longer = {}
    for s, lines in songs.items():
        edge = edges(lines)
        longer[s] = {letters(line) for line in lines if not short(line)}
        for i, line in enumerate(lines):
            if short(line):
                for x in parts_of(line):
                    alone[x].add(s)
                    if i in edge:
                        at_edge[x].add(s)
            if i not in edge:
                entry = f" {plain(line)} \n"
                inner.append(entry)
                starts.append(position)
                owner.append(s)
                position += len(entry)
    text = "".join(inner)

    def different(members) -> int:
        kept = []
        for s in sorted(members):
            if all(same[s] != same[o] and 10 * len(longer[s] & longer[o]) <= min(len(longer[s]), len(longer[o])) for o in kept):
                kept.append(s)
        return len(kept)

    def met_inside(x, limit) -> int:
        """In how many songs a line between the edges holds x and more than x; counting stops above the limit."""
        probe, found, at = (f" {x} " if x.isascii() else x), set(), -1
        while len(found) <= limit:
            at = text.find(probe, at + 1)
            if at < 0:
                break
            k = bisect_right(starts, at) - 1
            if inner[k] != f" {x} \n" and x not in parts_of(inner[k]):
                found.add(same[owner[k]])
        return len(found)
    credits, signatures = set(), set()
    for x, there in alone.items():
        n = different(there) if len(x) > 1 and len(there) > 1 else 0
        if n < 2:
            continue
        m = different(at_edge.get(x, ()))
        inside = met_inside(x, max(2 * m, n))
        if m >= 2 and inside <= (2 * m if m >= 3 else m):
            credits.add(x)
        if n >= 3 and inside <= n and (m >= 3 or not set(x.split()) <= usual):
            signatures.add(x)
    return frozenset(credits | signatures), frozenset(signatures)


def lyric_lines(lines, credits, signatures) -> list[bool]:
    """For every line of a song: is it kept?

    A line of signatures is dropped wherever it stands. At either end of the song the block of short lines that reaches
    from the edge to a credit is dropped if lines with a credit make up half of it or more: the names and the title
    between them belong to the page as well."""
    parts = [parts_of(line) for line in lines]
    marked = [any(x in credits for x in p) for p in parts]
    keep = [not (p and all(x in signatures for x in p)) for p in parts]
    for order in (list(range(len(lines))), list(range(len(lines) - 1, -1, -1))):
        found = block = 0
        for step, i in enumerate(order, 1):
            if step > EDGE or not (marked[i] or short(lines[i])):
                break
            found += marked[i]
            if marked[i] and 2 * found >= step:
                block = step
        for i in order[:block]:
            keep[i] = False
    return keep


def without_names(texts, names) -> list[str]:
    """Cleaned texts without the names: whatever stands between the parts of a name; Latin names as whole words, with or
    without a possessive s."""
    rules = []
    for name in sorted({plain(fold(x)) for x in names}, key=lambda x: (-len(x), x)):
        parts = name.split()
        if sum(map(len, parts)) > 1:
            rule = " ?".join(map(re.escape, parts))
            rule = (r"(?<![a-z0-9])" if name[0].isascii() else "") + rule + (r"s?(?![a-z0-9])" if name[-1].isascii() else "")
            rules.append((parts[0] if len(parts[0]) > 1 else parts[-1], re.compile(rule)))
    out = []
    for text in texts:
        for part, rule in rules:
            if part in text:
                text = rule.sub(" ", text)
        out.append(re.sub(r"\s+", " ", text).strip())
    return out


# ------------------------------------------------------------------ the corpus
def digest(texts) -> str:
    h = hashlib.sha256()
    for t in texts:
        h.update(t.encode("utf-8") + b"\0")
    return h.hexdigest()


def cleaning_digest() -> str:
    """Changes whenever this file or the table of characters changes."""
    return hashlib.sha256(Path(__file__).read_bytes() + TABLE.read_bytes()).hexdigest()


def catalogue(private_root: Path) -> list[str]:
    """The surfaces of the catalogue of names, places and brands."""
    with (private_root / "work" / "lexicon_arm_everything.csv").open(encoding="utf-8-sig") as handle:
        return sorted({r["entity"].strip() for r in csv.DictReader(handle) if (r.get("entity") or "").strip()})


def copies(rows) -> dict:
    """One name for all versions of a song that share a stanza or were found to be near-copies when the corpus was built."""
    parent = {}

    def top(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for r in rows:
        for key in ("song_duplicate_group_id", "text_component_id"):
            if r.get(key):
                parent[top((key, r[key]))] = top(r["song_id"])
    return {s: top(s) for s in {r["song_id"] for r in rows}}


_done = {}


def cleaned_lines(rows, generous: bool = False, following=None, titles: bool = True) -> tuple[list[list[str]], dict]:
    """The lines kept of every row, and what was dropped. `rows` must be the whole corpus: staff and labels are found by
    comparing songs. `following` comes from next_titles(). titles=False: titles and headers are not looked for."""
    key = (digest(r["cleaned_text"] for r in rows), generous, following is not None, titles)
    if key not in _done:
        names = glued(performers(rows))
        by_song, own = defaultdict(list), {}
        for i, r in enumerate(rows):
            by_song[r["song_id"]].append((int(r["source_order"]), i))
            own.setdefault(r["song_id"], titles_of(r.get("song_title") or ""))
        songs, count, touched, before_the_next = {}, Counter(), set(), set()

        def without_titles(s, lines):
            if not titles:
                return lines
            below = (following or {}).get(s, frozenset())
            first, end = between_the_titles([x for _, x in lines], own[s], below, names)
            if any(is_title(x, below, names) for _, x in lines[end:]):
                before_the_next.add(s)
            if first or end < len(lines):
                count["lines_of_titles_and_headers"] += len(lines) - (end - first)
                touched.add(s)
            return lines[first:end]
        for s, members in by_song.items():
            songs[s] = []
            for _, i in sorted(members):
                for raw in filter(letters, fold(rows[i]["cleaned_text"]).split("\n")):
                    count["lines"] += 1
                    left = one_line(raw, names, generous)
                    if left:
                        songs[s].append((i, left))
                    else:
                        count["lines_of_headings_performers_and_roles"] += 1
                        touched.add(s)
            songs[s] = without_titles(s, songs[s])
        credits, signatures = staff_and_labels({s: [x for _, x in lines] for s, lines in songs.items()}, copies(rows), usual_words(rows))
        kept = [[] for _ in rows]
        for s, lines in songs.items():
            sung_by_somebody = []
            for pair, keep in zip(lines, lyric_lines([x for _, x in lines], credits, signatures)):
                if keep:
                    sung_by_somebody.append(pair)
                else:
                    count["lines_of_staff_labels_and_titles"] += 1
                    touched.add(s)
            for i, line in without_titles(s, sung_by_somebody):           # once more: staff may have stood outside a title
                kept[i].append(line)
        _done[key] = kept, {**count, "songs_that_ended_with_the_title_of_the_next": len(before_the_next), "songs_with_a_dropped_line": len(touched),
                            "songs": len(songs), "names_of_performers": len(names), "names_of_staff_and_labels": len(credits)}
    return _done[key]


def cleaned(rows, generous: bool = False, following=None, titles: bool = True) -> tuple[list[str], dict]:
    """The text of every row, cleaned, and what was dropped; see cleaned_lines()."""
    lines, count = cleaned_lines(rows, generous, following, titles)
    return [plain(" ".join(x)) for x in lines], count


def stanzas_of(rows, songs):
    """The rows of the listed songs in corpus order, and for each the position of its song in the list."""
    index = {s: i for i, s in enumerate(songs)}
    chosen = [r for r in rows if r["song_id"] in index]
    return chosen, [index[r["song_id"]] for r in chosen]


def stanza_texts(private_root: Path, rows, songs, version: str = "main") -> list[str]:
    """The cleaned stanzas of the listed songs, in the order of stanzas_of(). `rows` is the whole corpus."""
    generous, nameless = VERSIONS[version]
    wanted = set(songs)
    texts = [t for t, r in zip(cleaned(rows, generous, next_titles(private_root))[0], rows) if r["song_id"] in wanted]
    return without_names(texts, performers(rows) | set(catalogue(private_root))) if nameless else texts


def whole_songs(stanzas, rows, songs, between: str = " ") -> list[str]:
    """One text per song: its stanzas in the order of the page with a space (or a line break) between them."""
    parts = [[] for _ in songs]
    for text, row, song in zip(stanzas, *stanzas_of(rows, songs)):
        if text:
            parts[song].append((int(row["source_order"]), text))
    return [between.join(t for _, t in sorted(p)) for p in parts]
