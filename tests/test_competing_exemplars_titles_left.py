"""Titles of neighbouring songs at the ends of a text (src/competing_exemplars_titles_left_v3.py). Invented lines only."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from competing_exemplars_titles_left_v3 import WHERE, count, long_enough, runs  # noqa: E402
from lyrics_as_sung_v3 import titles_of  # noqa: E402

FIRST, LAST, BETWEEN = WHERE


class TitleTests(unittest.TestCase):
    def setUp(self):
        self.title = {f"s{k}": titles_of(t) for k, t in enumerate(("Night Bus", "春天里", "Hold On (Live)", "春天里 (Remix)", "爱", "Morning - demo", "abc", "Last Train"))}
        self.songs = list(self.title)
        self.plain = [[f"line {k} {j}" for j in range(9)] for k in range(len(self.songs))]

    def got(self, lines, **how):
        return count(lines, self.songs, self.title, **({"nearest": 3, "far": range(4, 5)} | how))[0]

    def test_runs_of_whole_words(self):
        self.assertTrue({"holdon", "春天", "里"} <= runs("02. hold-on / 春 天里"))
        self.assertNotIn("hold", runs("holding on"))                            # part of a word is no title
        self.assertEqual(runs("... !"), set())

    def test_nothing_is_found_where_nothing_is(self):
        for of in self.got(self.plain).values():
            self.assertEqual(set(of.values()), {0})

    def test_every_place_is_counted_by_itself(self):
        lines = [list(x) for x in self.plain]
        lines[0][-1] = "02. 春天里"                                              # the next title, with a number
        lines[1][-3] = "hold on: somebody"                                       # the next title without its bracket, third line from the end
        lines[1][4] = "i say hold on now"                                        # the same title inside
        lines[5][0] = "春天里 remix"                                             # two places above, on top
        lines[7][-4] = "morning"                                                 # two places above, but the fourth line from the end
        got = self.got(lines)
        self.assertEqual({d: n for d, n in got[LAST].items() if n}, {1: 2, 3: 1})            # song 0 also holds the short form of the title three below
        self.assertEqual({d: n for d, n in got[FIRST].items() if n}, {-2: 1})
        self.assertEqual({d: n for d, n in got[BETWEEN].items() if n}, {1: 1, -2: 1})

    def test_own_titles_and_short_ones_do_not_count(self):
        lines = [list(x) for x in self.plain]
        lines[1][-1] = "春天里"                                                  # its own title, which the song two below shares in short form
        lines[3][-1] = "爱"                                                      # the next title, too short to look for
        lines[5][-1] = "abc"
        title = {s: frozenset(filter(long_enough, t)) for s, t in self.title.items()}
        got, _ = count(lines, self.songs, title, 3, range(4, 5))
        self.assertEqual(set(got[LAST].values()), {0})
        self.assertEqual([long_enough(x) for x in ("爱", "春天", "abc", "abcd")], [False, True, False, True])

    def test_chance_comes_from_songs_far_away(self):
        lines = [list(x) for x in self.plain]
        lines[0][-1] = "last train"                                              # seven below or one above, as the table is read in a circle
        _, chance = count(lines, self.songs, self.title, 3, range(1, 3))
        self.assertAlmostEqual(chance[LAST], 1 / 4)                              # one of the four places looked at
        self.assertEqual(chance[FIRST], 0)


if __name__ == "__main__":
    unittest.main()
