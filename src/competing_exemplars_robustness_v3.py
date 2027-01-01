#!/usr/bin/env python3
"""Is it the writing, or something else that travels with an artist?

Six things could make songs by one artist alike without being style: the habits of whoever typed the lyrics, left-over
headings and credit words, names (artists name themselves and their friends), guests, passages an artist uses
twice, and topics. The main analysis already uses the lyrics as sung: letters and digits only, no headings, no lines that say
who is performing, no staff or labels at the edges. Here the text is taken back to how it was typed, and then stripped
further, and everything is recomputed from each version (the versions are defined in src/lyrics_as_sung_v3.py).

PART 1, VERSIONS OF THE TEXT
  as sung                       the main analysis
  as typed                      the lyrics of the page with their punctuation, line breaks, script, headings, notes on who is
                                performing and the titles of the next songs, same rules otherwise
  no headings, no credit words  as sung; also every line with a production or credit word dropped and headings removed
                                inside a line, which costs some genuine lyrics (words and characters only); because words go
                                before titles are looked for, a few titles stay here that the text as sung has lost
  no names                      as sung; every credited name, every name found after a heading and every surface of the
                                605-entry catalogue of names, places and brands removed (words and characters only)
  titles kept                   as sung was before 1 January 2027: titles at the edges, above all the title of the next song of
                                the source, which is by the same artist, are not looked for (words and characters only)
  no edges                      as sung; of every song with at least twelve lines the first three and the last three are
                                dropped as well, for that is where page content would stand that no rule has found (words
                                and characters only)
  six other lines less          for comparison: six lines from between those are dropped instead, each of them, like the line at
                                the edge that it stands for, sung once or more than once in the song, and about as long
  stripped                      no headings, no credit words and no names; the embedding of meaning is recomputed on this
                                text as well
  stripped, no guests           songs whose title marks a collaboration are not attributed and speak for no artist
  stripped, no shared passage   for every song to be attributed, every song that shares with it a run of eight units (a
                                unit is one Chinese character or one Latin word) speaks for no artist

PART 2, TOPIC. For every song to be attributed, every artist, the right one included, loses the 25, 50 or 75% of the songs
that are closest in MEANING to it (cosine of the BGE-M3 vectors); the words of the rest are then compared as before. Losing songs
costs something in itself, so the same number of songs is also removed at random.

SONGS THAT ARE LEFT OUT DO NOT COMPETE. In the first run of this arm (30 December 2026) they did: they spoke for no artist,
but stayed in the crowd. A silent song by the right artist is as good a source for the song in question as the artist's other
songs are, takes credit from them, and this credit is lost (src/competing_exemplars.py). This was noticed on the public
collections, after all results of the first run had been read. Now the songs that are left out are gone for the competition as
well; the rules below are unchanged, and what the first design gives is kept in the JSON under "left_out_songs_still_compete".

PART 3, SHORT AND LONG LYRICS. The main result by thirds of lyric length.

READING RULES, fixed before the run.
 B1 the gain does not come from these cues if competition minus cosine is above zero, both intervals (songs, artists), in
    every version and space;
 B2 recognition does not rest on them if the joined method on the stripped text keeps at least nine tenths of its
    value on the text as sung;
 B3 the gain in words does not rest on songs on the same topic alone if competition minus cosine stays above zero, both
    intervals, when the closest half is gone; the result for 75% and the random cuts are reported next to it;
 B4 (written on 1 January 2027, before these versions were run) no page content that matters is left at the edges if,
    for words and for characters, the competition loses at most 0.005 more by the first three and the last three lines than
    by six other lines (the whole interval over songs). The versions were added when the titles of other songs had been
    found at the end of 471 songs (src/lyrics_as_sung_v3.py). In the first draft the six other lines were drawn at random. A
    language model that read the programs independently showed on invented songs that this rule would have been passed with the titles still
    there: a line at the end is often sung once more inside the song and is missed less. Therefore the other lines are now of
    the same kind, and both cuts are also made in the text with its titles kept. The rule says something only if they are
    noticed there, that is, if the edges cost the competition more with the titles than without them (whole interval over songs).

    CHINESE_RAP_CORPUS=v3 python src/embed_as_sung_v3.py --private-root <root> --encoder bge-m3 --version stripped    (GPU, about 5 min)
    CHINESE_RAP_CORPUS=v3 python src/competing_exemplars_robustness_v3.py --private-root <root>
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
from scipy import sparse

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from competing_exemplars import (  # noqa: E402
    HiddenTexts, author_scores, compete, compete_with_crowd, crowd_inverse, members_of, reciprocal_ranks, zscore_rows)
from competing_exemplars_v3 import (  # noqa: E402
    DEVELOPMENT_FOLD, SPACES, above, character_vectors, compare, cosines, encoder_vectors, into_words, load_spaces, summary, word_vectors)
from corpus_v3 import V3_CONTENT_SHA256  # noqa: E402
from identity_probe_v2 import SEED  # noqa: E402
from lyrics_as_sung_v3 import (  # noqa: E402
    catalogue, digest, fold as one_form, glued, is_title, letters, next_titles, performers, plain, run_together, stanzas_of, titles_of, whole_songs)
from songs_as_sung_v3 import cleaned_rows, lines_of_songs, population, stanzas  # noqa: E402
from training_data_audit_v3 import FEAT  # noqa: E402

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

OUT = ROOT / "results" / "retrieval-v3" / "competing_exemplars_robustness.json"
RUN = 8
CUTS = (0.25, 0.5, 0.75)
GUEST = re.compile(FEAT.pattern, re.I | re.A)            # re.A: "feat" counts as a word also where a Chinese character touches it
CLEANED = {"no headings, no credit words": "no credits", "no names": "no names", "stripped": "stripped"}
KEPT, EDGES, OTHERS, EDGE, LEAST_LINES = "titles kept", "no edges", "six other lines less", 3, 12
CONTROL = ("titles kept, no edges", "titles kept, six other lines less")           # would B4 have noticed the titles?


def edges_off(songs, rng, edge=EDGE, least=LEAST_LINES):
    """songs: the lines of every song. Returns the songs without `edge` lines at either end, the same songs without as many lines from
    between those, and how many songs are long enough for it; shorter ones stay whole. Every line at an edge has its counterpart: a line
    that is, like it, sung once or more than once in the song and, of these, the closest in length (if there is none, the closest in length)."""
    without, others, number = [], [], 0
    for lines in songs:
        if len(lines) < least:
            without.append(lines)
            others.append(lines)
            continue
        number += 1
        long, often = [len(letters(x)) for x in lines], [lines.count(x) > 1 for x in lines]
        inner, gone = [int(i) for i in edge + rng.permutation(len(lines) - 2 * edge)], set()
        for i in (*range(edge), *range(len(lines) - edge, len(lines))):
            left = [j for j in inner if j not in gone]
            gone.add(min([j for j in left if often[j] == often[i]] or left, key=lambda j: abs(long[j] - long[i])))
        without.append(lines[edge:-edge])
        others.append([x for i, x in enumerate(lines) if i not in gone])
    return without, others, number


def units(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+|[^\sa-z0-9]", text)


def shared_passages(texts, run=RUN) -> np.ndarray:
    """True where two texts have a run of `run` consecutive units in common."""
    row, key = [], []
    for i, t in enumerate(texts):
        u = units(t)
        grams = {hash(tuple(u[j:j + run])) for j in range(len(u) - run + 1)}
        row.extend([i] * len(grams))
        key.extend(grams)
    _, col, count = np.unique(np.asarray(key, dtype=np.int64), return_inverse=True, return_counts=True)
    keep = count[col] > 1
    B = sparse.csr_matrix((np.ones(int(keep.sum()), np.float32), (np.asarray(row)[keep], col[keep])), shape=(len(texts), len(count)))
    out = np.asarray((B @ B.T).todense()) > 0
    np.fill_diagonal(out, False)
    return out


def average_without(S, barred, labels, groups, weights, label_count, queries):
    """Cosine with the average song when each query has its own list of songs that may not be used."""
    out = np.full((len(queries), label_count), -np.inf)
    for l in range(label_count):
        m = np.flatnonzero((labels == l) & (weights > 0))
        if not len(m):
            continue
        a = (~barred[np.ix_(queries, m)] & (groups[None, m] != groups[queries][:, None])) * weights[m][None, :]
        num, length2 = (a * S[np.ix_(queries, m)]).sum(1), ((a @ S[np.ix_(m, m)]) * a).sum(1)
        good = a.sum(1) > 0
        out[good, l] = num[good] / np.sqrt(np.maximum(length2[good], 1e-12))
    return out


def kept_songs(closeness, cut, labels, groups, queries, label_count):
    """keep[r, j]: song j is left for query r after each artist has lost the `cut` share of songs that are closest to the query."""
    keep = np.zeros((len(queries), len(labels)), bool)
    for l in range(label_count):
        m = np.flatnonzero(labels == l)
        allowed = groups[None, m] != groups[queries][:, None]
        key = np.where(allowed, closeness[np.ix_(queries, m)], -np.inf)
        rank = np.argsort(np.argsort(-key, axis=1, kind="stable"), axis=1, kind="stable")
        keep[:, m] = allowed & (rank >= np.floor(cut * allowed.sum(1))[:, None])
    return keep


def competition_of_the_kept(K, keep, labels, weights, label_count, queries, lam=1.0, device=None):
    """The three steps when every query has its own list of songs that exist for it. One inversion per query, in single precision,
    on the GPU if there is one; the values are right up to a factor for every query."""
    import torch
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    Kt = torch.as_tensor(np.asarray(K, np.float32), device=device)
    W = torch.zeros((len(labels), label_count), device=device)
    W[torch.arange(len(labels)), torch.as_tensor(labels)] = torch.as_tensor(np.asarray(weights, np.float32), device=device)
    out = np.full((len(queries), label_count), -np.inf)
    for r, q in enumerate(np.asarray(queries).tolist()):
        j = torch.as_tensor(np.flatnonzero(keep[r]), device=device)
        A = Kt[j][:, j]
        A.diagonal().add_(lam)
        M = torch.cholesky_inverse(torch.linalg.cholesky(A))
        a = W[j] / (1.0 - lam * M.diagonal()).clamp_min(1e-7).sqrt()[:, None]
        Ma = M @ a
        square = (a * a).sum(0) - lam * (a * Ma).sum(0)
        score = (Kt[q, j] @ Ma) / square.clamp_min(1e-12).sqrt()
        out[r] = torch.where(a.any(0), score, torch.full_like(score, -torch.inf)).double().cpu().numpy()
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--private-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    root = args.private_root.resolve()
    started = time.time()
    m, K_main, folder = load_spaces(root)
    p = population(root)
    rows, songs = p["rows"], p["songs"]
    li, gi, w, L, fold = m["labels"], m["groups"], m["weights"], m["label_count"], m["fold"]
    n = len(li)
    small = np.bincount(li, minlength=L)[li] < 20
    typed = whole_songs([r["cleaned_text"] for r in stanzas_of(rows, songs)[0]], rows, songs, between="\n")
    texts, stanzas_sha256 = {"as typed": typed}, {}
    for arm, version in CLEANED.items():
        parts = stanzas(root, rows, songs, version)
        texts[arm], stanzas_sha256[arm] = whole_songs(parts, rows, songs), digest(parts)
    title, below, names = {r["song_id"]: r["song_title"] for r in rows}, next_titles(root), glued(performers(rows))
    before_the_change = lines_of_songs(root, rows, songs, titles=False)
    *cut, long_enough = edges_off(lines_of_songs(root, rows, songs), np.random.default_rng(SEED))
    for arm, x in zip((KEPT, EDGES, OTHERS, *CONTROL), (before_the_change, *cut, *edges_off(before_the_change, np.random.default_rng(SEED))[:2])):
        texts[arm] = [plain(" ".join(lines)) for lines in x]
    titles = {"counted": "songs of this study whose text of 30 December 2026 ended or began so; under cleaning_of_the_whole_corpus all songs count, before staff is dropped",
              "songs_that_ended_with_the_title_of_the_next": sum(is_title(x[-1], below[s], names) for s, x in zip(songs, before_the_change)),
              "songs_that_began_with_their_own": sum(is_title(x[0], titles_of(title[s]), names) for s, x in zip(songs, before_the_change)),
              "songs_whose_text_has_changed": sum(a != b for a, b in zip(texts[KEPT], p["texts"]))}
    print("titles", titles, flush=True)
    size = {arm: np.asarray([len(letters(one_form(t))) for t in x]) for arm, x in texts.items()}
    kept = {"as sung": round(float(m["characters"].sum() / size["as typed"].sum()), 4),
            **{arm: round(float(size[arm].sum() / size["as typed"].sum()), 4) for arm in (*CLEANED, KEPT, EDGES, OTHERS, *CONTROL)}}
    shortest = int(size["stripped"].min())
    print(f"texts ready, letters kept {kept}, shortest song {shortest}; {time.time() - started:.0f}s", flush=True)
    if shortest < 1:
        raise SystemExit("a song has no text left")
    meaning = {"as typed": p["september"]["dense"][p["kept"]], "stripped": encoder_vectors(folder, version="stripped", stanzas_sha256=stanzas_sha256["stripped"])}

    def matrices(arm):
        """The cosine matrices of a version of the text; one version is held in memory at a time."""
        if arm == "as sung":
            return dict(K_main)
        runs = texts[arm] if arm == "as typed" else [run_together(t) for t in texts[arm]]
        K = {"words": cosines(word_vectors(into_words(texts[arm]))[0]), "characters": cosines(character_vectors(runs)[0])}
        if arm in meaning:
            K["meaning"] = cosines(meaning[arm])
        return K

    guests = np.asarray([bool(GUEST.search(one_form(title[s]))) for s in songs])
    alone = w.copy()                                                      # weights once the collaborations are gone
    alone[guests] = 0.0
    for g in members_of(gi):
        for l in np.unique(li[g]):
            own = g[(li[g] == l) & ~guests[g]]
            alone[own] = 1.0 / max(1, len(own))
    barred = shared_passages([run_together(t) for t in texts["stripped"]])
    same = li[:, None] == li[None, :]
    apart = gi[:, None] != gi[None, :]
    passages = {"run_of_units": RUN, "share_of_pairs_by_one_artist": round(float(barred[same & apart].mean()), 5),
                "share_of_pairs_by_different_artists": round(float(barred[~same & apart].mean()), 6),
                "songs_that_lose_at_least_one_song": round(float((barred & apart).any(1).mean()), 4)}
    print("shared passages", passages, f"{time.time() - started:.0f}s", flush=True)

    confirm = np.flatnonzero(fold != DEVELOPMENT_FOLD)
    solo = confirm[~guests[confirm] & (np.bincount(li, weights=alone, minlength=L)[li[confirm]] >= 2 - 1e-9)]
    plan = {"as sung": ("as sung", confirm, w, None), "as typed": ("as typed", confirm, w, None),
            "no headings, no credit words": ("no headings, no credit words", confirm, w, None), "no names": ("no names", confirm, w, None),
            **{arm: (arm, confirm, w, None) for arm in (KEPT, EDGES, OTHERS, *CONTROL)},
            "stripped": ("stripped", confirm, w, None), "stripped, no guests": ("stripped", solo, alone, None),
            "stripped, no shared passage": ("stripped", confirm, w, barred)}
    arms, held, before, after, first_design, by_version = {}, None, {}, {}, {}, {}
    for arm, (version, q, weight, bar) in plan.items():
        if version != held:
            before, after = {}, {}
            before, held = matrices(version), version
            after = {space: compete(Ks) for space, Ks in before.items()}
        scores, still = {}, {}
        for space in before:
            if bar is not None:
                scores[f"{space}/cosine"] = average_without(before[space], bar, li, gi, weight, L, q)
                hiding = HiddenTexts(crowd_inverse(before[space]), 1.0, li, gi, weight, L)
                scores[f"{space}/competition"] = np.stack([hiding.without(int(i), np.flatnonzero(bar[i] & (gi != gi[i]))) for i in q])
                still[space] = average_without(after[space], bar, li, gi, weight, L, q)
                del hiding
                continue
            scores[f"{space}/cosine"] = author_scores(before[space], li, gi, weight, L, queries=q, support=weight > 0)
            everybody = author_scores(after[space], li, gi, weight, L, queries=q, support=weight > 0)
            if (weight > 0).all():
                scores[f"{space}/competition"] = everybody
            else:
                still[space] = everybody
                scores[f"{space}/competition"] = author_scores(compete_with_crowd(before[space], np.flatnonzero(weight > 0)), li, gi, weight, L, queries=q, support=weight > 0)
        if "meaning/cosine" in scores:
            for kind in ("cosine", "competition"):
                scores[f"joined/{kind}"] = sum(zscore_rows(scores[f"{s}/{kind}"]) for s in SPACES)
        rr = {k: reciprocal_ranks(x, li[q]) for k, x in scores.items()}
        if arm in ("as sung", KEPT, EDGES, OTHERS, *CONTROL):
            by_version |= {f"{k}/{arm}": x for k, x in rr.items()}
        if still:
            still["joined"] = sum(zscore_rows(still[s]) for s in SPACES)
            first_design[arm] = {f"{s}/competition": round(float(reciprocal_ranks(x, li[q]).mean()), 4) for s, x in still.items()}
            print(f"{arm}: if the songs left out still compete {first_design[arm]}", flush=True)
        pairs = [(k, k.replace("/competition", "/cosine")) for k in rr if k.endswith("/competition")]
        arms[arm] = {"queries": int(len(q)), "systems": {k: summary(x, li[q], L, weight[q], small[q]) for k, x in rr.items()},
                     "competition_minus_cosine": compare(rr, pairs, gi[q], np.ones(len(q), bool), li[q], L)}
        print(f"{arm} ({len(q):,} songs) at {time.time() - started:.0f}s", flush=True)
        for r in arms[arm]["competition_minus_cosine"]:
            s = r["system"].split("/")[0]
            print(f"   {s:11s} {arms[arm]['systems'][s + '/cosine']['mrr']:.4f} -> {arms[arm]['systems'][s + '/competition']['mrr']:.4f}   "
                  f"{r['mrr_difference']:+.4f} {r['ci95']}  artists {r['artist_mean_difference']:+.4f} {r['artist_mean_ci95']}", flush=True)
    here, now = [f"{s}/{kind}" for s in ("words", "characters") for kind in ("cosine", "competition")], "edges minus other lines"
    for k in here:
        by_version |= {f"{k}/{now}": by_version[f"{k}/{EDGES}"] - by_version[f"{k}/{OTHERS}"], f"{k}/{now}, titles kept": by_version[f"{k}/{CONTROL[0]}"] - by_version[f"{k}/{CONTROL[1]}"]}
    worth, edges, control, noticed = (compare(by_version, [(f"{k}/{a}", f"{k}/{b}") for k in here], gi[confirm], np.ones(len(confirm), bool), li[confirm], L)
                                      for a, b in ((KEPT, "as sung"), (EDGES, OTHERS), CONTROL, (f"{now}, titles kept", now)))
    for r in (*worth, *edges, *control, *noticed):
        print(f"   {r['system']:34s} minus {r['minus']:44s} {r['mrr_difference']:+.4f} {r['ci95']}  artists {r['artist_mean_difference']:+.4f} {r['artist_mean_ci95']}", flush=True)
    whole = arms["as sung"]["systems"]["joined/competition"]["mrr"]
    bare = arms["stripped"]["systems"]["joined/competition"]["mrr"]
    # ---------------------------------------------------------------- parts 2 and 3
    del before, after, barred
    everywhere, S = fold != DEVELOPMENT_FOLD, {"cosine": K_main["words"], "competition": compete(K_main["words"])}
    chance = np.random.default_rng(SEED).random((n, n)).astype(np.float32)
    rr = {f"{kind}/nothing removed": reciprocal_ranks(author_scores(S[kind], li, gi, w, L), li) for kind in S}
    names = ["nothing removed"]

    def placed(scores):
        out = np.zeros(n)
        out[confirm] = reciprocal_ranks(scores, li[confirm])
        return out
    first_design["topic"] = {}
    for how, closeness in (("closest in meaning", K_main["meaning"]), ("at random", chance)):
        for share in CUTS:
            names.append(f"{share:.0%} removed, {how}")
            keep = kept_songs(closeness, share, li, gi, confirm, L)
            gone = np.ones((n, n), bool)
            gone[confirm] = ~keep
            rr[f"cosine/{names[-1]}"] = placed(average_without(S["cosine"], gone, li, gi, w, L, confirm))
            rr[f"competition/{names[-1]}"] = placed(competition_of_the_kept(K_main["words"], keep, li, w, L, confirm))
            first_design["topic"][names[-1]] = round(float(placed(average_without(S["competition"], gone, li, gi, w, L, confirm))[confirm].mean()), 4)
            print(f"   {names[-1]} at {time.time() - started:.0f}s; if the songs removed still compete {first_design['topic'][names[-1]]}", flush=True)
            del keep, gone
    topic = {name: {**{kind: round(float(rr[f"{kind}/{name}"][everywhere].mean()), 4) for kind in S}, **row}
             for name, row in zip(names, compare(rr, [(f"competition/{x}", f"cosine/{x}") for x in names], gi, everywhere, li, L))}
    for name, x in topic.items():
        print(f"   {name:36s} {x['cosine']:.4f} -> {x['competition']:.4f}  {x['mrr_difference']:+.4f} {x['ci95']}  artists {x['artist_mean_difference']:+.4f} "
              f"{x['artist_mean_ci95']}   {time.time() - started:.0f}s", flush=True)
    del S, chance
    scores = {f"{s}/{kind}": author_scores(K_main[s] if kind == "cosine" else compete(K_main[s]), li, gi, w, L) for s in SPACES for kind in ("cosine", "competition")}
    for kind in ("cosine", "competition"):
        scores[f"joined/{kind}"] = sum(zscore_rows(scores[f"{s}/{kind}"]) for s in SPACES)
    rr = {k: reciprocal_ranks(x, li) for k, x in scores.items()}
    third, length = np.digitize(m["characters"], np.quantile(m["characters"], [1 / 3, 2 / 3])), {}
    for t, name in enumerate(("shortest third", "middle third", "longest third")):
        mask = everywhere & (third == t)
        length[name] = {"queries": int(mask.sum()), "median_characters": int(np.median(m["characters"][third == t])),
                        "mrr": {k: round(float(x[mask].mean()), 4) for k, x in rr.items()},
                        "competition_minus_cosine": compare(rr, [(f"{s}/competition", f"{s}/cosine") for s in (*SPACES, "joined")], gi, mask, li, L)}
        print("  ", name, length[name]["mrr"], flush=True)

    payload = {"arm": "competing exemplars: is it the writing", "corpus": {"content_sha256": V3_CONTENT_SHA256, "songs": n, "artists": L},
               "cleaning_of_the_whole_corpus": cleaned_rows(root, rows)[1],
               "removed": {"names_of_performers": len(performers(rows)), "catalogue_surfaces": len(catalogue(root)), "share_of_letters_kept": kept,
                           "songs_marked_as_collaborations": int(guests.sum()), "shared_passages": passages,
                           "titles": titles, "edges": {"lines_at_either_end": EDGE, "songs_with_enough_lines": long_enough}},
               "versions": {k: x for k, x in arms.items() if k not in CONTROL}, "titles_kept_minus_as_sung": worth, "edges_minus_other_lines": edges,
               "the_same_with_the_titles_kept": {"edges_minus_other_lines": control, "minus_the_difference_without_titles": noticed}, "topic": topic, "lyric_length": length,
               "left_out_songs_still_compete": {"note": "design of the first run, 2026-12-30: MRR of the competition when songs that speak for nobody stay in the crowd", **first_design},
               "verdict": {"B1_gain_in_every_version_and_space": all(above(r) for k, a in arms.items() if k not in CONTROL for r in a["competition_minus_cosine"]),
                           "B2_share_of_the_joined_score_kept": round(bare / whole, 4), "B2_at_least_nine_tenths": bare >= 0.9 * whole,
                           "B3_gain_in_words_without_the_closest_half": above(topic["50% removed, closest in meaning"]),
                           "B4_no_page_content_that_matters_at_the_edges": all(r["ci95"][0] > -0.005 for r in edges if "/competition/" in r["system"]),
                           "B4_would_have_noticed_the_titles": all(r["ci95"][1] < 0 for r in noticed if "/competition/" in r["system"])},
               "privacy": "Aggregate scores and counts only: no text, title, name, song identifier, per-artist value, vector or similarity.",
               "minutes": round((time.time() - started) / 60, 2)}
    args.out.write_bytes((json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    print(json.dumps(payload["verdict"], indent=1))
    print(f"wrote {args.out.name} in {payload['minutes']} min")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
