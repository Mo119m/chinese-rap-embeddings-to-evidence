#!/usr/bin/env python3
"""Synthetic tests for the cleaning of the lyrics and for the rules that say which songs count.

No corpus is read; every line and every name is made up here.

    CHINESE_RAP_CORPUS=v3 python tests/test_lyrics_as_sung.py
"""

import os
import sys
from pathlib import Path

import numpy as np

os.environ.setdefault("CHINESE_RAP_CORPUS", "v3")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))

from lyrics_as_sung_v3 import (  # noqa: E402
    cleaned, copies, glued, lyric_lines, parts_of, performers, run_together, staff_and_labels, stanzas_of, sung, whole_songs, without_names)
from songs_as_sung_v3 import countable, join_groups  # noqa: E402


# ------------------------------------------------------------------ one form
def test_typing_habits_disappear():
    a = "（Hook）\nI don’t know, 你 好！\nVerse 1:\n合：天 地 （Yeah）"
    b = "[Chorus]\nI don't know,你好\n天地(yeah)"
    assert run_together(sung(a)) == run_together(sung(b)) == "i dont know你好天地yeah", (sung(a), sung(b))
    assert sung(b) == "i dont know 你好 天地 yeah"                          # a mark or a break leaves one space
    assert {sung(x) for x in ("I'm here", "I’m here", "I´m here", "I m here", "Im here", "im  here!", "ＩＭ　ＨＥＲＥ")} == {"im here"}
    assert sung("愛說謊的後來 因爲什麽 走囉") == sung("爱说谎的后来 因为什么 走啰")
    assert sung("discover the verses\nintro duce") == "discover the verses intro duce"    # a heading is a whole word
    assert sung("བོད་སྐད") == "བོད སྐད"                                     # vowel signs of other scripts stay
    assert sung("我爱你❤️") == "我爱你"                                    # no invisible sign is left of an emoji


def test_headings_go_in_every_script_and_lyrics_stay():
    for line in ("间奏", "間奏", "Ｈｏｏｋ", "Verse 2", "[Verse two]", "x2", "(X 2)", "重复 x2", "重複", "獨白", "Pre-Hook:", "V1", "The End", "(完)"):
        assert sung(line + "\n你好") == "你好", line
    for line in ("hook me up to you", "v8引擎的声音", "重复的日子没有尽头", "part of me"):
        assert sung(line + "\n你好") == line + " 你好", line
    assert sung("我们一起走 x2\n你好（重复×3）") == "我们一起走 你好"          # a repeat sign at the end of a line
    assert sung("we go up (翻译：我们向上走)\n你好") == "we go up 你好"


# ------------------------------------------------------------------ who performs
def test_lines_that_say_who_performs_are_dropped_and_names_inside_the_lyrics_stay():
    names = glued({"某某甲", "mc test"})
    for line in ("某某甲", "【某某甲】", "某某甲：", "某某甲/MC Test", "feat. MC Test", "某某甲 mc-test", "Verse 1：某某甲", "[Hook: Somebody Else]", "Hook 某某甲",
                 "VERSE 1 (ＭＣ Ｔｅｓｔ)"):
        assert sung(line + "\n你好", names) == "你好", line
    assert sung("某某甲：天黑了请你闭上眼睛", names) == "天黑了请你闭上眼睛"
    assert sung("Verse 1: 今天的天气真好我们一起出去走走", names) == "今天的天气真好我们一起出去走走"
    assert sung("我是某某甲来自这里\nMC Test on the mic", names) == "我是某某甲来自这里 mc test on the mic"
    assert sung("mc test mc test\n你好", names) == "mc test mc test 你好"    # a name said twice is sung


def row(artist, text, song="s", order=0, **more):
    return {"source_credit_label": artist, "cleaned_text": text, "song_id": song, "source_order": order, **more}


def test_performers_are_credited_artists_and_names_after_headings():
    crowd = [row(f"artist {i}", "yeah let us go\nhook me up to you") for i in range(12)]
    rows = crowd + [row("MC Test", "Verse 1: 某某甲\nHook 路人乙\nHook: yeah\nBridge: let us go\n你好"), row("测试丙 Third", "你好")]
    found = performers(rows)
    assert {"mc test", "某某甲", "路人乙", "artist 3", "测试丙", "third"} <= found
    assert not {"yeah", "let us go", "me up to you", "你好"} & found        # what ten artists use is a word, not a name


def test_the_version_without_credits_also_drops_credit_words():
    a = "作词：某某\nVerse one 天地\n录音 mixing by someone\n錄音 某某\n你好"
    assert sung(a) == "verse one 天地 录音 mixing by someone 录音 某某 你好"       # "role: name" goes in every version
    assert sung(a, generous=True) == "one 天地 你好"
    for line in ("混音工程师：某某", "Mixed by Somebody", "采样自 Some Song", "未经许可不得翻唱或使用", "Beat Prod: X"):
        assert sung(line + "\n你好") == "你好", line


def test_names_disappear_whatever_the_spelling():
    raw = ["我是测试人甲 从小镇来", "ＭＣ Ｔｅｓｔ, MC-Test and mctest on the mic", "我是測試人甲", "contest is not test", "住在東門町"]
    out = without_names([sung(t) for t in raw], ["測試人甲", "MC Test", "小镇", "东门町", "x"])
    assert out == ["我是 从 来", "and on the mic", "我是", "contest is not test", "住在"], out


# ------------------------------------------------------------------ staff and labels at the edges
LONG = ["这一句歌词写得很长不会是名字{}", "we keep on walking through the night number {}", "另外一句很长的歌词放在中间{}"]


def song(k, before=(), after=(), middle="你好"):
    return [*before, *(line.format(k) for line in LONG), middle, *(line.format(k + 100) for line in LONG), *after]


def test_names_that_stand_alone_at_the_edge_of_several_songs_are_credits():
    assert parts_of("somebody / big studio") == ["somebody", "big studio"] and parts_of("王小明 李小红 张小刚") == ["王小明", "李小红", "张小刚"]
    songs = {"a": song(1, before=("some title", "big studio")), "b": song(2, after=("big studio", "only here")), "c": song(3, before=("one night",)),
             "d": song(4, before=("one night",)), "e": song(5) + ["tonight is one night of many that we sing about"] + song(6),
             "f": song(7) + ["there is one night left before the end of the year"] + song(8),
             "g": song(9) + ["give me one night and i will give you the whole world"] + song(10)}
    same = {s: s for s in songs}
    credits, signatures = staff_and_labels(songs, same, usual=set("你好 tonight is one night of many that we sing about".split()))
    assert "big studio" in credits and "one night" not in credits and "only here" not in credits     # words that are sung elsewhere stay
    kept = {s: [x for x, k in zip(lines, lyric_lines(lines, credits, signatures)) if k] for s, lines in songs.items()}
    assert kept["a"] == song(1)                                            # the title between the edge and the credit goes as well
    assert kept["b"] == song(2) and kept["c"] == songs["c"] and kept["e"] == songs["e"]
    copy = {**songs, "b": songs["a"]}                                      # one song in two versions is one song, not two
    assert "big studio" not in staff_and_labels(copy, {s: "a" if s == "b" else s for s in copy}, set())[0]


def test_a_signature_goes_wherever_it_stands():
    songs = {k: song(i, before=("crew xy",) if k == "a" else ()) for i, k in enumerate("abc")}
    for k in "bc":
        songs[k].insert(4, "crew xy")
    credits, signatures = staff_and_labels(songs, {s: s for s in songs}, usual=set())
    assert "crew xy" in signatures
    for lines in songs.values():
        assert all(x != "crew xy" for x, k in zip(lines, lyric_lines(lines, credits, signatures)) if k)
    assert "你好" in signatures                                            # so would any short line be, unless ten artists use its words
    assert "你好" not in staff_and_labels(songs, {s: s for s in songs}, usual={"你好"})[1]


def test_the_whole_corpus_is_cleaned_song_by_song():
    page = ["\n".join(song(k, middle=f"短句{k}")) for k in range(5)]
    rows = [row("MC Test", "big studio\n" + page[1], "a"), row("MC Test", "Verse 2\n" + page[2], "a", 1),
            row("甲乙", page[3] + "\nbig studio", "b"), row("甲乙", "MC Test", "b", 1), row("甲乙", page[4], "c")]
    texts, count = cleaned(rows)
    assert all("big studio" not in t and "verse" not in t for t in texts) and texts[3] == ""
    assert [texts[0], texts[1], texts[2], texts[4]] == [sung(page[k]) for k in (1, 2, 3, 4)] and count["lines_of_staff_labels_and_titles"] == 2 and count["lines_of_headings_performers_and_roles"] == 2
    assert count["songs"] == 3 and count["songs_with_a_dropped_line"] == 2


def test_versions_of_one_song_are_found_from_the_corpus_columns():
    same = copies([row("x", "", "a", song_duplicate_group_id="1"), row("x", "", "b", song_duplicate_group_id="1", text_component_id="7"),
                   row("x", "", "c", text_component_id="7"), row("x", "", "d")])
    assert same["a"] == same["b"] == same["c"] != same["d"]


def test_a_song_keeps_its_stanzas_apart_and_in_order():
    rows = [{"song_id": s, "source_order": o} for s, o in (("b", 2), ("a", 0), ("b", 10), ("b", 1), ("c", 0))]
    chosen, owner = stanzas_of(rows, ["a", "b"])
    assert [r["song_id"] for r in chosen] == ["b", "a", "b", "b"] and owner == [1, 0, 1, 1]
    assert whole_songs(["we go", "hello", "", "yeah"], rows, ["a", "b"]) == ["hello", "yeah we go"]
    assert whole_songs(["x", "y", "z", "u"], rows, ["a", "b"], between="\n") == ["y", "u\nx\nz"]


# ------------------------------------------------------------------ the songs of the study
def test_songs_and_artists_that_are_left_with_too_little_do_not_count():
    labels = np.repeat(np.arange(4), [6, 5, 5, 2])
    letters = np.full(18, 60)
    letters[[0, 6]] = 10                                                   # artist 0 keeps five songs, artist 1 only four
    assert np.array_equal(countable(letters, labels, 50, 5), np.r_[0, [1] * 5, [0] * 5, [1] * 5, [0] * 2].astype(bool))


def test_joined_groups_take_the_lowest_fold():
    groups, folds = np.array([0, 0, 3, 5, 7, 7]), np.array([4, 4, 2, 0, 1, 1])
    new, fold = join_groups(groups, folds, [(1, 2), (3, 2)])               # groups 0, 3 and 5 become one
    assert np.array_equal(new, [0, 0, 0, 0, 1, 1]) and np.array_equal(fold, [0, 0, 0, 0, 1, 1])
    same, unchanged = join_groups(groups, folds, [])
    assert np.array_equal(same, [0, 0, 1, 2, 3, 3]) and np.array_equal(unchanged, folds)


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
