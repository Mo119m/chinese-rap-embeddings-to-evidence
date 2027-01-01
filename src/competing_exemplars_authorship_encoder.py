#!/usr/bin/env python3
"""An encoder that was trained to recognise authors. Does the competition help it, too, and is it better than BGE-M3?

Written on 31 December 2026, after the lyrics and all public collections had been scored with the other descriptions, to answer
a question that every reader will ask. No score of this encoder had been computed when the rules below were written, and
nothing in the method or in the other programs is changed by what it shows.

THE ENCODER. Blablablab/multilingual-style-representation (Kim, Zhang and Jurgens, EMNLP 2025, arXiv 2509.16531) is
XLM-RoBERTa-large, trained on texts by more than 4.5 million authors in 36 languages until two texts by one author lie close
together. Its English texts come from Reddit, Stack Exchange, mailing lists, newspapers and other sources, its Chinese ones from
Wikipedia. Two things have to be kept in mind. The forum and the members are from Stack Exchange, so the encoder may have been
trained on posts by some of these very people. And it was trained on texts as they were typed, while every description here is
made from letters and digits without capitals and punctuation. So it reads the three English collections twice: in that one
form like the others, and as typed, with everything the others are not shown.

On the lyrics it is one more encoder in src/competing_exemplars_encoders_v3.py, read by the rules E1 and E2 there. Here it meets
the six public collections, in the design "not trained" of src/competing_exemplars_public.py (news, forum, poems, ci, songshi) and
with the six numbers of known posts of src/competing_exemplars_fresh.py (members, the mean of the six). These joined scores are
compared: words + characters; the same with BGE-M3, the joined score used everywhere; the same with this encoder instead.
Words, characters and BGE-M3 are scored again on the way; "same_as_elsewhere" says how far they are from the published numbers.

READING RULES, fixed before the run; what is said of this encoder is read for both forms of the texts where there are two.
 K1 the competition helps this encoder in a collection if competition minus cosine is above zero, both intervals (texts, authors);
    read for the crowd as it is and for an even crowd;
 K2 an encoder adds to the wording in a collection if words + characters + encoder is better than words + characters, both intervals
    above zero, everything after the competition with an even crowd (which is the crowd as it is where all authors have equally many
    texts); read for BGE-M3 and for this encoder;
 K3 this encoder is better, or worse, than BGE-M3 as the third description where both intervals of the difference between the two
    joined scores, again with an even crowd, are on one side of zero.

The even crowd was scored again on 1 January 2027. Where all other texts of a collection are known, its limit had counted the text
in question for its author, which tells a little about the answer (rule E1 in src/competing_exemplars_strict_limit.py). Now only the
other texts are counted, and the text in question takes part with the weight one (scores_with_an_even_crowd in
src/competing_exemplars.py). Since that day, too, intervals come from 100,000 resamples instead of 2,000, and the noise correction may
also take nothing off and takes less off for texts that share a leakage group without being copies (private_part in
src/text_baselines_v3.py). The rules are read as they were written.

    python src/competing_exemplars_authorship_encoder.py --root <folder of the archives> --stage embed --models <folder>     (GPU, once)
    python src/competing_exemplars_authorship_encoder.py --root <folder of the archives>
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

from competing_exemplars import reciprocal_ranks, zscore_rows  # noqa: E402
from competing_exemplars_fresh import SETS_THE_RIVALS, SIZES, one_vote, places  # noqa: E402
from competing_exemplars_public import EVEN, LIMIT, UNTRAINED, describe, tasks_of, untrained  # noqa: E402
from competing_exemplars_v3 import above, artist_means, compare, cosines  # noqa: E402
from lyrics_as_sung_v3 import digest, fold as one_form, plain  # noqa: E402
from public_corpora import READ, SEED, archive, collection  # noqa: E402

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

RESULTS = ROOT / "results" / "retrieval-v3"
OUT = RESULTS / "competing_exemplars_authorship_encoder.json"
ENCODER = "multilingual-authorship"
COLLECTIONS = ("news", "forum", "members", "poems", "ci", "songshi")
ENGLISH = ("news", "forum", "members")
FORMS = {"authorship": "", "authorship as typed": " as typed"}                       # description -> what is added to the name of its file
WORDING, WITH_BGE = "words + characters", "joined"
JOINED = {WORDING: ("words", "characters"), WITH_BGE: ("words", "characters", "meaning")} | {f"joined, {form}": ("words", "characters", form) for form in FORMS}


# ------------------------------------------------------------------ texts and vectors
def in_two_forms(root: Path, name: str, texts) -> dict:
    """The texts of a collection in the one form and, if they are English, as typed, in the same order."""
    if name not in ENGLISH:
        return {"authorship": texts}
    found, typed = READ[name](archive(root, name)[0]), []
    for r in found[0] if isinstance(found, tuple) else found:
        if len(typed) < len(texts) and plain(one_form(r[0])) == texts[len(typed)]:
            typed.append(r[0])
    if len(typed) != len(texts):
        raise SystemExit(f"{name}: a text was not found again")
    return {"authorship": texts, "authorship as typed": typed}


def file_of(root: Path, name: str, form: str) -> Path:
    return root / "vectors" / f"{name}{FORMS[form]}_{ENCODER}.npz"


def embed(root: Path, models: Path | None, only) -> int:
    from embed_as_sung_v3 import BATCHES_AGREE, ENCODERS, MARGIN, load_encoder, read_all
    encode, tokenizer, info = load_encoder(ENCODER, models)
    for name in only:
        for form, texts in in_two_forms(root, name, collection(root, name)["texts"]).items():
            begun = time.time()
            some = [texts[i] for i in np.random.default_rng(0).choice(len(texts), 256, replace=False)]
            same = float(np.median((np.concatenate([encode([t]) for t in some]) * encode(some)).sum(1)))
            if same < BATCHES_AGREE:
                raise SystemExit(f"{name}: the vector of a text depends on its batch: {same}")
            vectors, cut = read_all(encode, tokenizer, texts, ENCODERS[ENCODER]["window"] - MARGIN)
            np.savez(file_of(root, name, form), vectors=vectors,
                     info=json.dumps(info | {"texts_sha256": digest(texts), "read_in_pieces": cut, "alone_and_in_batches": round(same, 6)}))
            print(f"{name}{FORMS[form]}: {len(texts):,} texts, {cut} in pieces, {time.time() - begun:.0f}s", flush=True)
    return 0


def vectors_of(root: Path, name: str, form: str, texts):
    f = file_of(root, name, form)
    if not f.is_file():
        raise SystemExit(f"{f.name} is missing: run with --stage embed first (GPU)")
    z = np.load(f)
    info = json.loads(str(z["info"]))
    if info["texts_sha256"] != digest(texts):
        raise SystemExit(f"{f.name} belongs to other texts")
    return z["vectors"], {k: info[k] for k in ("checkpoint", "revision", "weights_sha256", "window")}


# ------------------------------------------------------------------ what is asked, and the answers
def questions(name: str, c: dict) -> dict:
    """task -> its questions. A question: the texts that exist, which of them are attributed, which may speak, their weights, and
    which of the attributed only set the rivals' settings. One question per task, for the members one for each number of known posts."""
    labels, groups, L = c["labels"], c["groups"], c["label_count"]
    if name != "members":
        every = np.arange(len(labels))
        return {name + task: [(every, queries, support, c["weights"], develop)] for task, (queries, support, develop) in tasks_of(c).items()}
    place, asked, known = places(labels, c["use"]), np.flatnonzero(c["use"] == "asked"), c["use"] == "known"
    start, out = np.random.default_rng(SEED).permutation(L), []
    for turn in range(len(SIZES)):
        number = np.asarray(SIZES)[(start + turn) % len(SIZES)]
        at = np.concatenate([asked, np.flatnonzero(known & (place < number[labels]))])
        support = np.arange(len(at)) >= len(asked)
        out.append((at, np.arange(len(asked)), support, one_vote(labels[at], groups[at], support), place[asked] % SETS_THE_RIVALS == 0))
    return {name: out}


def scored(X: dict, c: dict, asked: list, clock=lambda what: None):
    """The reciprocal rank of the right author for every attributed text, in every description and joined, the mean over the
    questions; which texts these are; and which of them count in the results."""
    labels, groups, L = c["labels"], c["groups"], c["label_count"]
    found = [{} for _ in asked]
    for s, x in X.items():
        K = cosines(x).astype(np.float32)
        for out, (at, queries, support, weights, develop) in zip(found, asked):
            part = (K if len(at) == len(K) else K[np.ix_(at, at)]).astype(np.float64)
            rules = untrained(part, labels[at], groups[at], weights, L, queries, support, develop)[0]
            out |= {(s, r): v.astype(np.float32) for r, v in rules.items()}
        del K
        clock(s)
    total = {}
    for out, (at, queries, *_) in zip(found, asked):
        for name, parts in JOINED.items():
            if all(s in X for s in parts):
                out |= {(name, r): sum(zscore_rows(out[s, r].astype(np.float64)) for s in parts) for r in UNTRAINED}
        for k, v in out.items():
            total[k] = total.get(k, 0.0) + reciprocal_ranks(v, labels[at][queries]) / len(asked)
    at, queries, _, _, develop = asked[0]
    return {f"{s}/{r}": v for (s, r), v in total.items()}, at[queries], ~develop


def block(X, c, asked, clock):
    rr, where, test = scored(X, c, asked, clock)
    truth, L, sizes = c["labels"][where], c["label_count"], np.bincount(c["labels"], minlength=c["label_count"])
    few = test & (sizes[truth] < 20)
    systems = {k: {"mrr": round(float(x[test].mean()), 4), "author_mean_mrr": round(float(np.nanmean(artist_means(x[test], truth[test], L))), 4)}
               | ({"mrr_authors_with_fewer_than_20_texts": round(float(x[few].mean()), 4)} if few.any() else {}) for k, x in rr.items()}
    forms = [f for f in FORMS if f in X]
    pairs = [(f"{s}/{r}", f"{s}/cosine") for f in forms for s in (f, f"joined, {f}") for r in ("competition", EVEN)]
    against = [(WITH_BGE, WORDING)] + [p for f in forms for p in ((f"joined, {f}", WORDING), (f"joined, {f}", WITH_BGE), (f, "meaning"), (f, "words"))]
    pairs += [(f"{a}/{r}", f"{b}/{r}") for a, b in against for r in ("cosine", "competition", EVEN)]
    return {"attributed": int(test.sum()), "authors": L, "questions": len(asked), "systems": systems,
            "differences": compare(rr, pairs, c["groups"][where], test, truth, L)}


# ------------------------------------------------------------------ reading
def side(row) -> str:
    low, high = min(row["ci95"][0], row["artist_mean_ci95"][0]), max(row["ci95"][1], row["artist_mean_ci95"][1])
    return "better" if low > 0 else "worse" if high < 0 else "not separated"


def verdict(blocks: dict) -> dict:
    def row(t, a, b):
        return next(r for r in blocks[t]["differences"] if (r["system"], r["minus"]) == (a, b))
    forms = {t: [f for f in FORMS if f"{f}/cosine" in b["systems"]] for t, b in blocks.items()}
    return {"K1_competition_helps_this_encoder": {t: {f: {r: above(row(t, f"{f}/{r}", f"{f}/cosine")) for r in ("competition", EVEN)} for f in forms[t]} for t in blocks},
            "K2_adds_to_words_and_characters": {t: {"BGE-M3": above(row(t, f"{WITH_BGE}/{EVEN}", f"{WORDING}/{EVEN}"))} |
                                                   {f: above(row(t, f"joined, {f}/{EVEN}", f"{WORDING}/{EVEN}")) for f in forms[t]} for t in blocks},
            "K3_this_encoder_in_the_place_of_BGE_M3": {t: {f: side(row(t, f"joined, {f}/{EVEN}", f"{WITH_BGE}/{EVEN}")) for f in forms[t]} for t in blocks}}


def as_published() -> dict:
    """The MRR of the descriptions that other programs have scored in the same design."""
    public = json.loads((RESULTS / "competing_exemplars_public.json").read_text(encoding="utf-8"))["part_1"]
    fresh = json.loads((RESULTS / "competing_exemplars_fresh.json").read_text(encoding="utf-8"))
    found = {t: b["not_trained"] for t, b in public.items()} | {"songshi": fresh["part_1_song_poems"]["not_trained"], "members": fresh["part_2_members"]["systems"]}
    return {t: {k: x["mrr"] for k, x in systems.items()} for t, systems in found.items()}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--stage", choices=("embed", "score"), default="score")
    parser.add_argument("--models", type=Path, help="folder with checkpoints that are not in the Hugging Face cache")
    parser.add_argument("--only", nargs="*", choices=COLLECTIONS, default=COLLECTIONS)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    root, started = args.root.resolve(), time.time()
    if args.stage == "embed":
        return embed(root, args.models, args.only)

    def clock(what):
        print(f"  {time.time() - started:6.0f}s  {what}", flush=True)
    blocks, elsewhere, apart, checkpoint = {}, as_published(), {}, {}
    for name in args.only:
        c = collection(root, name)
        X = describe(root, name, c["texts"])
        for form, texts in in_two_forms(root, name, c["texts"]).items():
            X[form], checkpoint = vectors_of(root, name, form, texts)
        for task, asked in questions(name, c).items():
            blocks[task] = block(X, c, asked, lambda s: clock(f"{task}, {s}"))
            shared = [k for k in blocks[task]["systems"] if k in elsewhere[task]]
            apart[task] = {"systems": len(shared), "largest_difference": round(max(abs(blocks[task]["systems"][k]["mrr"] - elsewhere[task][k]) for k in shared), 4)}
            clock(f"{task}: compared; against the published numbers {apart[task]}")
    payload = {"arm": "competing exemplars with an encoder that was trained to recognise authors, on public collections", "limit_of_an_even_crowd": LIMIT,
               "encoder": checkpoint, "collections": blocks, "same_as_elsewhere": apart, "verdict": verdict(blocks),
               "privacy": "Aggregate scores of public texts; no text is repeated.", "minutes": round((time.time() - started) / 60, 2)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes((json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    for t, b in blocks.items():
        print(t)
        for k, x in b["systems"].items():
            if k.split("/")[1] in ("cosine", "competition", EVEN):
                print(f"   {k:60s} {x['mrr']:.4f} / {x['author_mean_mrr']:.4f}")
    print(json.dumps(payload["verdict"], ensure_ascii=False, indent=1))
    print(f"wrote {args.out.name} in {payload['minutes']} min")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
