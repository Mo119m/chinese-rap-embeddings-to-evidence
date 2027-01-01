#!/usr/bin/env python3
"""Parts 4, 5, 7 and 8 of the program on catalogue sizes, calculated once more from the definitions on invented songs.

Nothing of the program is used for the second calculation but its constants: credits are worked out in the space of the features, sums
artist by artist, lists are ranked one by one. Only the order of the random draws is the same.

    CHINESE_RAP_CORPUS=v3 python tests/test_competing_exemplars_few_known.py
"""

import io
import json
import os
import sys
import tempfile
from contextlib import redirect_stdout
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
from scipy import sparse

import competing_exemplars_size_v3 as size  # noqa: E402
import competing_exemplars_v3 as main_run  # noqa: E402
from text_baselines_v3 import private_part  # noqa: E402

KNOWN, SPACES = (1, 2, 3, 5, 10, 20), ("words", "characters", "meaning")
NOISE, AFTER, CENTRED = "noise-corrected average", "competition, then noise-corrected average", "average song subtracted"


# ------------------------------------------------------------------ invented songs
def invented(sizes, seed, features=70, strength=0.5):
    """labels, leakage groups, weights, folds, number of different words; the features of every song in three descriptions. The first songs of some
    artists are near-copies, have only a part in common, or share their group with a song of somebody else."""
    rng, L = np.random.default_rng(seed), len(sizes)
    labels = np.repeat(np.arange(L), sizes)
    n, start = len(labels), np.r_[0, np.cumsum(sizes)[:-1]]
    copies = [[start[0], start[0] + 1], [start[1], start[1] + 1, start[1] + 2], [start[2], start[1] + 3]]
    partly = [[start[2] + 1, start[2] + 2], [start[L - 1], start[L - 1] + 1]]
    groups = np.arange(n)
    for m in copies + partly:
        groups[m] = m[0]
    weights = 1.0 / np.asarray([((groups == g) & (labels == l)).sum() for g, l in zip(groups, labels)])
    fold = rng.integers(0, 5, n)[groups]
    X = {}
    for s in SPACES:
        x = strength * rng.standard_normal((L, features))[labels] + rng.standard_normal((n, features)) + 0.4
        for m, alike in [(m, 0.97) for m in copies] + [(m, 0.5) for m in partly]:
            for j in m[1:]:
                x[j] = alike * x[m[0]] + (1 - alike) * x[j]
        X[s] = x / np.linalg.norm(x, axis=1, keepdims=True)
    mixed = rng.permutation(n)
    return ({"labels": labels[mixed], "groups": groups[mixed], "weights": weights[mixed], "fold": fold[mixed], "label_count": L,
             "different_words": rng.integers(20, 400, n)}, {s: x[mixed] for s, x in X.items()})


# ------------------------------------------------------------------ the definitions
def credits(X, crowd):
    """Every text rebuilt from the crowd with the ridge 1, seen from the features: x' (I + C'C)^-1 y, scaled to one."""
    C = X[crowd]
    S = X @ np.linalg.inv(np.eye(X.shape[1]) + C.T @ C) @ X.T
    return S / np.sqrt(np.outer(np.diag(S), np.diag(S)))


def centred(X, known):
    x = X - X[known].mean(0)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    return x @ x.T


def of_one_artist(S, labels, groups, songs):
    """One minus the mean similarity of two of these songs by one artist, every artist weighing the same; 0 without such a pair."""
    means = []
    for l in np.unique(labels[songs]):
        pairs = [S[i, j] for i in songs for j in songs if labels[i] == labels[j] == l and groups[i] != groups[j]]
        if pairs:
            means.append(np.mean(pairs))
    return 1.0 - np.mean(means) if means else 0.0


def square_and_singles(S, songs, votes, groups, e):
    """The squared length of an artist's sum, and what single songs add to it (None for e: not asked)."""
    single = 0.0
    for g in np.unique(groups[songs]) if e is not None else ():
        m = groups[songs] == g
        single += votes[m] @ S[np.ix_(songs[m], songs[m])] @ votes[m] - (1.0 - e) * votes[m].sum() ** 2
    return votes @ S[np.ix_(songs, songs)] @ votes, single


def score(S, q, songs, votes, length, share=0.0):
    """Song q against an artist known from `songs`: credits over the length of the sum, at most `share` of its square taken off for what single songs add."""
    square, single = length
    return S[q, songs] @ votes / np.sqrt(max(square - single, (1.0 - share) * square)) if len(songs) else -np.inf


def rank(row, truth):
    others = np.delete(row, truth)
    return 1.0 / (1.0 + (others > row[truth]).sum() + (others == row[truth]).sum() / 2)


def standardised(row):
    ok = np.isfinite(row)
    return np.where(ok, (row - row[ok].mean()) / row[ok].std(), -np.inf)


def one_of_every_group(songs, groups, rng):
    out = []
    for j in rng.permutation(songs):
        if groups[j] not in groups[out]:
            out.append(int(j))
    return np.asarray(out, int)


def check_rows(rows, rr, artists, want):
    """The pairs, the difference over songs and the one over artists. rr: (rule, k) -> one value a song."""
    assert [(r["system"], r["minus"]) for r in rows] == [(f"{s}/{x}/{k}", f"{s}/{y}/{k}") for s, x, y, k in want]
    for r, (_, x, y, k) in zip(rows, want):
        gap = rr[x, k] - rr[y, k]
        assert abs(r["mrr_difference"] - gap.mean()) < 5.1e-5
        assert abs(r["artist_mean_difference"] - np.mean([gap[artists == l].mean() for l in np.unique(artists)])) < 5.1e-5


def holds(rows, k, rivals):
    """Both intervals above zero against every rival at k."""
    mine = [r for r in rows if r["system"].endswith(f"/{k}") and r["minus"].split("/")[1] in rivals]
    assert len(mine) == len(rivals)
    return all(min(r["ci95"][0], r["artist_mean_ci95"][0]) > 0 for r in mine)


# ------------------------------------------------------------------ the tests
def test_what_single_songs_add():
    d, X = invented([9, 8, 7, 6], 1)
    S, li, gi, w, e = X["words"] @ X["words"].T, d["labels"], d["groups"], d["weights"], 0.9
    some, queries = np.random.default_rng(0).random(len(li)) < 0.8, np.arange(0, len(li), 2)
    for support, asked in ((None, None), (some, queries)):
        got = private_part(S, li, gi, w, 4, e, asked, support)
        for row, q in enumerate(range(len(li)) if asked is None else asked):
            for l in range(4):
                want = 0.0
                for g in np.unique(gi[(li == l) & (gi != gi[q])]):
                    m = np.flatnonzero((li == l) & (gi == g) & (True if support is None else support))
                    want += w[m] @ S[np.ix_(m, m)] @ w[m] - (1 - e) * w[m].sum() ** 2
                assert abs(got[row, l] - want) < 1e-12
    alone = private_part(S, li, np.arange(len(li)), np.ones(len(li)), 4, e)            # no shared groups: e for every song but the one in question
    for q in (0, 5):
        for l in range(4):
            assert abs(alone[q, l] - e * ((li == l).sum() - (li[q] == l))) < 1e-12


def test_one_artist_cut_to_few_songs():
    """Parts 4 and 5: shares, curves, comparisons, the wrong artists."""
    d, X = invented([27, 25, 24, 23, 8, 6], 3)
    li, gi, w, L, fold, n = d["labels"], d["groups"], d["weights"], d["label_count"], d["fold"], len(d["labels"])
    K = {s: x @ x.T for s, x in X.items()}
    with redirect_stdout(io.StringIO()):
        cut = size.Cutting(d, K, few_known=True)
        block, helps = size.known_from_few_songs(d, cut, 0.0)
        wrong, fair, on_top, held_back = size.wrong_artists(d, cut, 0.0)
    json.dumps([block, helps, wrong, fair, on_top, held_back], allow_nan=False)
    everybody, develop = np.arange(n), np.flatnonzero(fold == 0)
    whole, e = {s: credits(X[s], everybody) for s in SPACES}, {s: of_one_artist(K[s], li, gi, develop) for s in SPACES}

    lengths = {}

    def row(s, rule, q, artist, known, share, S=None):
        """Song q against everybody; `artist` is known from `known` only, one vote each (None: from everything, as all others are)."""
        S, out = (K[s] if rule != "competition" else whole[s] if S is None else S), np.empty(L)
        for l in range(L):
            songs = np.flatnonzero((li == l) & (gi != gi[q])) if l != artist else known
            votes, name = w[songs] if l != artist else np.ones(len(songs)), (s, rule, l, gi[q])
            if rule == "competition" or l == artist:
                length = square_and_singles(S, songs, votes, gi, e[s] if rule == NOISE else None)
            else:                                                            # the same for every cut of another artist
                length = lengths[name] = lengths.get(name) or square_and_singles(S, songs, votes, gi, e[s] if rule == NOISE else None)
            out[l] = score(S, q, songs, votes, length, share if rule == NOISE else 0.0)
        return out

    def rows(q, artist, known, share):
        crowd = everybody if artist is None else np.setdiff1d(everybody, [j for j in np.flatnonzero(li == artist) if j != q and j not in known])
        out = {}
        for s in SPACES:
            S = None if artist is None else credits(X[s], crowd)
            out |= {(s, x): row(s, x, q, artist, known, share[s], S) for x in size.SYSTEMS}
        return out | {("joined", x): sum(standardised(out[s, x]) for s in SPACES) for x in size.SYSTEMS}

    # the share is the best one where the right artist is cut, and another one the best with all songs known
    distinct = np.asarray([len(np.unique(gi[li == l])) for l in range(L)])
    s = "words"
    rng, found = np.random.default_rng(size.SEED), {t: [] for t in size.SHARES}
    for q in develop:
        order = one_of_every_group(np.flatnonzero((li == li[q]) & (gi != gi[q])), gi, rng)
        if len(order) >= 20:
            base = {t: row(s, NOISE, q, None, None, t) for t in size.SHARES}
            for k in KNOWN:
                length = square_and_singles(K[s], order[:k], np.ones(k), gi, e[s])
                for t in size.SHARES:
                    base[t][li[q]] = score(K[s], q, order[:k], np.ones(k), length, t)
                    found[t].append(rank(base[t], li[q]))
    found = {t: np.mean(x) for t, x in found.items()}
    for t, x in found.items():
        assert abs(block["development_mrr_of_every_share_where_the_artist_is_cut"][s][str(t)] - x) < 5.1e-5
    assert block["noise_correction_takes_off_at_most"][s] == max(size.SHARES, key=found.get)
    uncut = {t: np.mean([rank(row(s, NOISE, q, None, None, t), li[q]) for q in develop]) for t in size.SHARES}
    assert block["with_all_songs_known_it_takes_off_at_most"][s] == max(size.SHARES, key=uncut.get)

    # part 4
    asked = np.flatnonzero((fold != 0) & (distinct[li] >= 21))
    assert block["songs_attributed"] == len(asked) and block["artists"] == 4
    rng, rr = np.random.default_rng(size.SEED), {(s, x, k): np.zeros(len(asked)) for s in (*SPACES, "joined") for x in size.SYSTEMS for k in (*KNOWN, "all")}
    for i, q in enumerate(asked):
        for _ in range(size.DRAWS):
            order = one_of_every_group(np.flatnonzero((li == li[q]) & (gi != gi[q])), gi, rng)
            for k in KNOWN:
                for (s, x), v in rows(q, li[q], order[:k], cut.share).items():
                    rr[s, x, k][i] += rank(v, li[q]) / size.DRAWS
        for (s, x), v in rows(q, None, None, cut.share_uncut).items():
            rr[s, x, "all"][i] = rank(v, li[q])
    for s in (*SPACES, "joined"):
        mine, table = {(x, k): v for (t, x, k), v in rr.items() if t == s}, block["curves"][s]
        for (x, k), v in mine.items():
            assert abs(table["mrr"][x][str(k)] - v.mean()) < 5.1e-5, (s, x, k)
        check_rows(table["competition_minus"], mine, li[asked], [(s, "competition", x, k) for k in (*KNOWN, "all") for x in ("cosine", NOISE)])
        good = [k for k in KNOWN if holds(table["competition_minus"], k, ("cosine", NOISE))]
        assert helps[s]["holds_at"] == good and helps[s]["at_5_known_songs"] == (5 in good)

    # part 5
    rng, who, got = np.random.default_rng(size.SEED), [], {}
    for q in asked:
        l = int(rng.choice([a for a in range(L) if distinct[a] >= 21 and a not in li[gi == gi[q]]]))
        who.append(l)
        order = one_of_every_group(np.flatnonzero(li == l), gi, rng)
        for k in (*KNOWN, "all"):
            for (s, x), v in (rows(q, None, None, cut.share_uncut) if k == "all" else rows(q, l, order[:k], cut.share)).items():
                others = np.delete(v, [l, li[q]])
                above = (others > v[l]).sum() + (others == v[l]).sum() / 2
                got.setdefault((s, x, k), []).append((1 - above / len(others), 1 / (1 + above)))
    who, by_chance = np.asarray(who), np.mean([1 / r for r in range(1, L)])
    for (s, x, k), v in got.items():
        want = np.mean([np.asarray(v)[who == l].mean(0) for l in np.unique(who)], 0)
        cell = wrong["one_wrong_artist_cut_to_k_songs"]["curves"][s][x][str(k)]
        assert abs(cell["ahead_of"] - want[0]) < 5.1e-5 and abs(cell["mrr_among_the_wrong"] - want[1]) < 5.1e-5, (s, x, k)
        if k == 5:
            assert fair[s][x] == (0.45 < cell["ci95"][0] and cell["ci95"][1] < 0.55)
            assert on_top[s][x] == (cell["mrr_ci95"][0] > by_chance) and held_back[s][x] == (cell["mrr_ci95"][1] < by_chance)


def test_nobody_to_favour():
    """Parts 7 and 8: draws, lots, shares, all five rules, comparisons, verdicts, and who comes first among the wrong artists."""
    d, X = invented([24, 23, 26, 25, 22, 7, 24, 23], 5)
    K = {s: x @ x.T for s, x in X.items()}
    distinct = np.asarray([len(np.unique(d["groups"][d["labels"] == l])) for l in range(8)])
    often = np.flatnonzero(distinct >= 21)
    assert 5 not in often and len(often) >= 6
    songs = np.flatnonzero(np.isin(d["labels"], often))
    li, gi, fold, text, L = np.searchsorted(often, d["labels"][songs]), d["groups"][songs], d["fold"][songs], d["different_words"][songs], len(often)
    X = {s: x[songs] for s, x in X.items()}
    rng, drawn = np.random.default_rng(size.SEED), []
    for _ in range(size.LOTS):
        order = np.stack([one_of_every_group(np.flatnonzero(li == l), gi, rng)[:20] for l in range(L)])
        drawn.append((order, rng.permutation(L), [j for j in range(len(li)) if gi[j] not in gi[order]]))
    for equal in (True, False):
        with redirect_stdout(io.StringIO()):
            block, better, both_sides = size.nobody_to_favour(d, K, equal, 0.0)
        json.dumps([block, better, both_sides], allow_nan=False)

        def rounds():
            for draw, (order, lot, free) in enumerate(drawn):
                for turn in range(6):
                    number = np.full(L, KNOWN[turn]) if equal else np.asarray([KNOWN[(lot[l] + turn) % 6] for l in range(L)])
                    yield draw, number, [order[l, :number[l]] for l in range(L)], free

        def sides(known):
            """description -> rule without correction -> similarities, and the lengths of the artists' sums"""
            every, out = np.concatenate(known), {}
            for s in SPACES:
                out[s] = {}
                for x, S in (("cosine", X[s] @ X[s].T), (CENTRED, centred(X[s], every)), ("competition", credits(X[s], every))):
                    e = of_one_artist(S, li, gi, every)
                    out[s][x] = S, [square_and_singles(S, m, np.ones(len(m)), gi, e) for m in known]
            return out

        def against(side, q, known, share):
            S, length = side
            return np.asarray([score(S, q, m, np.ones(len(m)), a, share) for m, a in zip(known, length)])

        tried = {(s, x, t): [] for s in SPACES for x in (NOISE, AFTER) for t in size.SHARES}
        for _, number, known, free in rounds():
            side = sides(known)
            for q in free:
                if fold[q] == 0:
                    for s, x, t in tried:
                        tried[s, x, t].append(rank(against(side[s]["cosine" if x == NOISE else "competition"], q, known, t), li[q]))
        share = {}
        for s in SPACES:
            for x in (NOISE, AFTER):
                mean = {t: np.mean(tried[s, x, t]) for t in size.SHARES}
                share[s, x] = max(size.SHARES, key=mean.get)
                assert all(abs(block["development_mrr_of_every_share"][f"{s}/{x}"][str(t)] - v) < 5.1e-5 for t, v in mean.items())
            assert block["noise_correction_takes_off_at_most"][s] == share[s, NOISE]
            assert block["noise_correction_after_the_competition_takes_off_at_most"][s] == share[s, AFTER]

        rr, first, kinds, of_draw = {}, {}, ("least", "middle", "most") if equal else tuple(str(k) for k in KNOWN), {}
        for draw, number, known, free in rounds():
            side, words = sides(known), np.asarray([text[m].sum() for m in known])
            third = np.argsort(np.argsort(words, kind="stable")) * 3 // L
            for q in free:
                if fold[q] == 0:
                    continue
                v = {}
                for s in SPACES:
                    for x in ("cosine", CENTRED, "competition"):
                        v[s, x] = against(side[s][x], q, known, 0.0)
                    v[s, NOISE], v[s, AFTER] = against(side[s]["cosine"], q, known, share[s, NOISE]), against(side[s]["competition"], q, known, share[s, AFTER])
                v |= {("joined", x): sum(standardised(v[s, x]) for s in SPACES) for x in size.RULES}
                for (s, x), row in v.items():
                    rr.setdefault((s, x, int(number[li[q]])), {}).setdefault(q, []).append(rank(row, li[q]))
                    if not equal or number[0] == 5:
                        of_draw.setdefault((s, x), [{} for _ in drawn])[draw].setdefault(q, []).append(rr[s, x, int(number[li[q]])][q][-1])
                    if not equal or number[0] == 5:
                        kind = [kinds[third[l]] if equal else str(number[l]) for l in range(L)]
                        best = max((l for l in range(L) if l != li[q]), key=lambda l: row[l])
                        for name in kinds:
                            hit = first.setdefault((s, x, name), [0.0, 0.0])
                            hit[0] += kind[best] == name
                            hit[1] += sum(kind[l] == name for l in range(L) if l != li[q]) / (L - 1)
        asked, lucks = sorted(rr["words", "cosine", 5]), []
        assert block["songs_attributed"] == len(asked) and block["draws"] == size.LOTS and block["artists"] == L
        assert block["free_of_favour"].startswith("every number" if equal else "only the mean of all numbers together")
        assert abs(block["mean_number_of_draws_in_which_a_song_is_attributed"] - np.mean([len(rr["words", "cosine", 5][q]) for q in asked])) < 0.051
        for s in (*SPACES, "joined"):
            mine = {(x, k): np.asarray([np.mean(rr[s, x, k][q]) for q in asked]) for x in size.RULES for k in KNOWN}
            mine |= {(x, "all numbers"): np.mean([mine[x, k] for k in KNOWN], 0) for x in size.RULES}
            table, sizes = block["curves"][s], (*KNOWN, "all numbers")
            for (x, k), v in mine.items():
                assert abs(table["mrr"][x][str(k)] - v.mean()) < 5.1e-5, (equal, s, x, k)
            check_rows(table["competition_minus"], mine, li[asked], [(s, "competition", x, k) for k in sizes for x in ("cosine", CENTRED, NOISE)])
            check_rows(table["competition_then_noise_correction_minus"], mine, li[asked], [(s, AFTER, x, k) for k in sizes for x in (NOISE, "competition")])
            for x in ("cosine", CENTRED, NOISE):
                gaps, left = [{q: np.mean(a[q]) - np.mean(b[q]) for q in a} for a, b in zip(of_draw[s, "competition"], of_draw[s, x])], []
                for out in range(len(drawn)):                                # every draw left out once
                    found = {}
                    for draw, gap in enumerate(gaps):
                        for q, v in gap.items():
                            if draw != out:
                                found.setdefault(q, []).append(v)
                    artists = [[np.mean(v) for q, v in found.items() if li[q] == l] for l in range(L)]
                    left.append((np.mean([np.mean(v) for v in found.values()]), np.mean([np.mean(v) for v in artists if v])))
                got = block["standard_error_that_the_luck_of_the_draws_leaves_in_the_competition_minus"][s][x]
                for name, values in zip(("mrr_difference", "artist_mean_difference"), zip(*left)):
                    luck = (np.var(values) * (len(drawn) - 1)) ** 0.5
                    assert abs(got[name] - luck) < 5.1e-5, (equal, s, x, name, got[name], luck)
                    lucks.append(luck)
            at, name = (5, "at_5_known_songs") if equal else ("all numbers", "over_all_numbers")
            for verdict, rows, rivals in ((better, table["competition_minus"], ("cosine", CENTRED, NOISE)), (both_sides, table["competition_then_noise_correction_minus"], (NOISE,))):
                good = [k for k in (sizes if equal else ["all numbers"]) if holds(rows, k, rivals)]      # part 8 is free of favour only as a whole
                assert verdict[s]["holds_at"] == good and verdict[s][name] == (at in good)
                assert equal or set(verdict[s]["a_rival_is_ahead_at"]) <= {"all numbers"}
            for x in size.RULES:
                for name in kinds:
                    hit, chance = first[s, x, name]
                    got = block["first_among_the_wrong_artists_as_a_multiple_of_their_share"][s][x][name]
                    assert abs(got - hit / chance) < 0.0051, (equal, s, x, name)
        assert np.mean(np.asarray(lucks) > 1e-4) > 0.5                       # the invented draws do differ
        if equal:                                                            # one song of everybody: nothing to correct
            assert all(block["curves"][s]["mrr"]["cosine"]["1"] == block["curves"][s]["mrr"][NOISE]["1"] for s in (*SPACES, "joined"))


def test_what_is_read_from_the_comparisons():
    """Who is ahead at which number of songs, from comparisons made up for the purpose."""
    row = lambda x, k, songs, artists: {"system": f"words/competition/{k}", "minus": f"words/{x}/{k}", "ci95": songs, "artist_mean_ci95": artists}
    up, down, open_ = [0.01, 0.02], [-0.02, -0.01], [-0.01, 0.01]
    rows = [row("cosine", 1, up, up), row(NOISE, 1, down, down), row("cosine", 5, up, up), row(NOISE, 5, up, up),
            row("cosine", 10, up, open_), row(NOISE, 10, down, open_), row("cosine", "all numbers", down, down), row(NOISE, "all numbers", up, up)]
    sizes = (1, 5, 10, "all numbers")
    got = size.reading(rows, "words", "competition", ("cosine", NOISE), sizes, 5)
    assert got == {"at_5_known_songs": True, "holds_at": [5], "a_rival_is_ahead_at": {"1": [NOISE], "all numbers": ["cosine"]}}, got
    assert size.reading(rows, "words", "competition", (NOISE,), sizes, "all numbers") == {
        "over_all_numbers": True, "holds_at": [5, "all numbers"], "a_rival_is_ahead_at": {"1": [NOISE]}}


def test_one_part_does_not_undo_another():
    """Two parts run side by side on one file: what the other one has added in the meantime stays."""
    d, X = invented([6, 6, 6], 2)
    K = {s: x @ x.T for s, x in X.items()}
    with tempfile.TemporaryDirectory() as folder:
        folder, out = Path(folder), Path(folder) / "size.json"
        sparse.save_npz(folder / "X_words.npz", sparse.csr_matrix(np.ones((len(d["labels"]), 4))))
        corpus = {"content_sha256": size.V3_CONTENT_SHA256, "songs": len(d["labels"]), "artists": 3}
        write = lambda x: out.write_text(json.dumps(x), encoding="utf-8")
        curves = {"words": {"mrr": {"cosine": {"3": 0.1, "5": 0.2}}}}
        cuts = {"words": {"cosine": {"3": {"ahead_of": 0.3}, "5": {"ahead_of": 0.4}}}}
        write({"corpus": corpus, "verdict": {"Z1": 1, "Z3_x": 0, "Z5_x": 5}, "known_songs": {"noise_correction_takes_off_at_most": 0.9, "curves": curves},
               "wrong_artists": {"one_wrong_artist_cut_to_k_songs": {"curves": cuts}}})

        def other_part(d, K, equal, started):
            now = json.loads(out.read_text(encoding="utf-8"))
            if equal:
                now["added"], now["verdict"]["Z3_x"] = "in the meantime", 3
            write(now)
            return f"equal {equal}", {"words": 7}, {"words": 8}

        saved = size.load_spaces, size.nobody_to_favour, sys.argv
        size.load_spaces, size.nobody_to_favour = (lambda root: (d, K, folder)), other_part
        sys.argv = ["size", "--private-root", str(folder), "--part", "7", "--out", str(out)]
        try:
            with redirect_stdout(io.StringIO()):
                assert size.main() == 0
            assert list(d["different_words"]) == [4] * len(d["labels"])
            got = json.loads(out.read_text(encoding="utf-8"))
            assert got["added"] == "in the meantime" and got["every_artist_known_from_the_same_number_of_songs"] == "equal True"
            assert got["number_of_known_songs_drawn_by_lot"] == "equal False" and got["verdict"]["Z3_x"] == 3
            assert {k[:2] for k in got["verdict"]} == {"Z1", "Z3", "Z5", "Z7", "Z8"} and len(got["verdict"]) == 7
            kept = {"noise_correction_takes_off_at_most": 0.9, "right_artist_cut_to_5_songs_mrr": {"words": {"cosine": 0.2}},
                    "wrong_artist_cut_to_5_songs": {"words": {"cosine": {"ahead_of": 0.4}}}, "verdict": {"Z3_x": 3, "Z5_x": 5}}
            assert got["run_before_parts_7_and_8"] == kept and size.on_record(got | {"known_songs": {}}) == kept          # once kept, never changed
            assert size.on_record({}) is None and size.on_record({"known_songs": {"with_all_songs_known_it_takes_off_at_most": 1}}) is None
            write(got | {"corpus": corpus | {"songs": 1}})
            try:
                size.main()
            except SystemExit as stop:
                assert "another corpus" in str(stop)
            else:
                raise AssertionError("a file of another corpus was accepted")
        finally:
            size.load_spaces, size.nobody_to_favour, sys.argv = saved


if __name__ == "__main__":
    keep = main_run.REPLICATES, size.LOTS
    main_run.REPLICATES, size.LOTS = 2000, 3                               # fewer resamples and draws: the same programs, sooner done
    try:
        for name, test in sorted(globals().items()):
            if name.startswith("test_") and callable(test):
                test()
                print("ok", name, flush=True)
    finally:
        main_run.REPLICATES, size.LOTS = keep
