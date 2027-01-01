#!/usr/bin/env python3
"""Fine-tuning the encoder, and letting the songs compete: what does each add when both encoders read the same text?

In September 2026 the encoder BGE-M3 was fine-tuned to bring songs by one artist together (src/train_identity_encoder_v3.py: LoRA,
contrastive loss, 64 anchors), one adapter per fold, trained without the songs of that fold. It learned from the text as typed
with the artist's name masked, without 34 of the 226 artists and without collaborations. The comparison with trained systems
(src/competing_exemplars_trained_v3.py) used its vectors of that text, while every other system there reads the lyrics as sung. As the
text as typed holds more clues (competing_exemplars_robustness.json), a lead of the fine-tuned encoder in that file may come from the
text and not from the training. This was noticed when its results were read (30 December 2026). Here the published and the
fine-tuned encoder read the same text:

  as sung                 the lyrics as every other system reads them; only here can they be joined with words and characters
  as typed, name masked   the text the adapter was trained on, stanzas cut at 512 tokens, the vectors recorded in September

A song is the mean of its unit-length stanza vectors. Four folds are known and speak and compete, the fifth is attributed, folds
1-4 are scored. Groups that were joined after September moved some songs to a lower fold, so that the adapter of their new fold may
have been trained on them; these songs and their near-copies are not scored. (Until 1 January 2027 the near-copies were.) The adapters
are those of September: they learned from the text as it was before the titles of other songs were taken out of it
(src/lyrics_as_sung_v3.py). Each was trained once, and the intervals say nothing about another training run.

The text as typed often ends with the title of the next song in the source, which is nearly always by the same artist. An adapter that
learned from such a text has read the title of a song that it may have to attribute, under the right name. This can only favour the
fine-tuned encoder. N1 and N3 are therefore read once more without the songs whose title stands in the last three lines of a text from
which their adapter learned. (Added on 1 January 2027, before that day's run, after a language model that read the programs independently had pointed it
out.) The rows on the text as typed read these titles themselves.

SEEN BEFORE these rules were written: with the text as typed, the fine-tuned encoder reached 0.2575 with the cosine and 0.3966 after the
competition, and 0.5953 joined with words and characters as sung; the published encoder on the text as sung 0.2456 and 0.2933. No number
of the published encoder on the typed and masked text with four folds known, and none of the fine-tuned encoder on the text as sung.

READING RULES. "Above" means that both intervals of the difference, over songs and over artists, lie above zero.
 N1 fine-tuning helps, for a text and a way of comparing (cosine, competition), if fine-tuned minus published is above;
 N2 the competition helps the fine-tuned encoder if competition minus cosine is above, on each text;
 N3 the fine-tuned encoder adds to the joined score if words + characters + fine-tuned minus words + characters + published is above, all
    after the competition and on the lyrics as sung; the same difference to words + characters alone is reported.

    CHINESE_RAP_CORPUS=v3 python src/competing_exemplars_tuned_encoder_v3.py --private-root <root> --stage embed     (GPU)
    CHINESE_RAP_CORPUS=v3 python src/competing_exemplars_tuned_encoder_v3.py --private-root <root>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from competing_exemplars import author_scores, compete_with_crowd, reciprocal_ranks, zscore_rows  # noqa: E402
from competing_exemplars_v3 import DEVELOPMENT_FOLD, above, compare, encoder_vectors, load_spaces, song_means, summary  # noqa: E402
from corpus_v3 import V3_CONTENT_SHA256  # noqa: E402
from embed_as_sung_v3 import ENCODERS, MARGIN, read_all  # noqa: E402
from embed_as_sung_v3 import song_means as means_of_stanzas  # noqa: E402
from finetune_cue_masking_v3 import MAX_LENGTH, MODEL_ID, MODEL_REVISION, TAG, setup  # noqa: E402
from identity_probe_v2 import unit_rows  # noqa: E402
from lyrics_as_sung_v3 import digest, fold as one_form, glued, is_title, letters, performers, stanzas_of, titles_of  # noqa: E402
from songs_as_sung_v3 import FOLDER, population, stanzas  # noqa: E402

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

OUT = ROOT / "results" / "retrieval-v3" / "competing_exemplars_tuned_encoder.json"
FOLDS = 5
RECORDED = "private-identity-encoder-v3"
MADE = "tuned_encoder_as_sung.npz"
CHECKED, MEDIAN_AGREES = 128, 0.999
TEXTS = ("as sung", "as typed, name masked")
ENCODERS_COMPARED = ("published", "fine-tuned")


def adapter_digest(folder: Path) -> str:
    return hashlib.sha256(b"".join(p.read_bytes() for p in sorted(folder.iterdir()) if p.is_file())).hexdigest()


def agreement(a, b) -> dict:
    same = (unit_rows(np.asarray(a, np.float64)) * unit_rows(np.asarray(b, np.float64))).sum(1)
    out = {"compared": int(len(same)), "median": round(float(np.median(same)), 6), "lowest": round(float(same.min()), 6)}
    if out["median"] < MEDIAN_AGREES:
        raise SystemExit(f"recorded vectors are not reproduced: {out}")
    return out


def embed_stage(root: Path) -> None:
    """Song vectors of the lyrics as sung from the five adapters; stored privately."""
    import torch
    from peft import PeftModel
    from transformers import AutoModel, AutoTokenizer
    if not torch.cuda.is_available():
        raise SystemExit("a CUDA device is needed")
    started, d = time.time(), population(root)
    owner = np.asarray(stanzas_of(d["rows"], d["songs"])[1])
    texts = stanzas(root, d["rows"], d["songs"], "main")
    filled = np.flatnonzero([len(t) > 0 for t in texts])
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
    base = AutoModel.from_pretrained(MODEL_ID, revision=MODEL_REVISION).to("cuda").eval()
    folders = [root / "work" / RECORDED / f"lora_fold{k}{TAG}" for k in range(FOLDS)]
    model = PeftModel.from_pretrained(base, str(folders[0]), adapter_name="fold0")
    for k in range(1, FOLDS):
        model.load_adapter(str(folders[k]), adapter_name=f"fold{k}")
    model.to("cuda").eval()

    def encode(batch, window=ENCODERS["bge-m3"]["window"], size=16):
        """Unit vectors in the order of the texts; read from the longest to the shortest to save padding."""
        order, out = np.argsort([-len(t) for t in batch]), None
        for a in range(0, len(batch), size):
            some = order[a:a + size]
            tokens = tokenizer([batch[i] for i in some], padding=True, truncation=True, max_length=window, return_tensors="pt").to("cuda")
            with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                hidden = model(**tokens).last_hidden_state[:, 0]
            v = torch.nn.functional.normalize(hidden.float(), dim=-1).cpu().numpy()
            out = np.zeros((len(batch), v.shape[1]), np.float32) if out is None else out
            out[some] = v
        return out

    # the published encoder must give the vectors of the main run, and every adapter the vectors recorded in September
    recorded, checks = encoder_vectors(root / "work" / FOLDER), {}
    probe = np.sort(np.random.default_rng(0).choice(len(d["songs"]), CHECKED, replace=False))
    at = filled[np.isin(owner[filled], probe)]
    with model.disable_adapter():
        v = read_all(encode, tokenizer, [texts[i] for i in at], ENCODERS["bge-m3"]["window"] - MARGIN)[0]
    checks["published encoder, songs as sung"] = agreement(means_of_stanzas(v, owner[at], len(d["songs"]))[probe], recorded[probe])
    before = setup(root)["chunk_text"]
    out, made_by = {}, []
    for k in range(FOLDS):
        model.set_adapter(f"fold{k}")
        some = np.random.default_rng(k).choice(len(before), CHECKED, replace=False)
        old = np.load(root / "work" / RECORDED / f"fine_tuned_chunk_vectors_fold{k}{TAG}.npy", mmap_mode="r")
        checks[f"adapter of fold {k}, stanzas as typed, name masked"] = agreement(encode([before[i] for i in some], MAX_LENGTH), old[some])
        v, cut = read_all(encode, tokenizer, [texts[i] for i in filled], ENCODERS["bge-m3"]["window"] - MARGIN)
        out[f"fold{k}"] = means_of_stanzas(v, owner[filled], len(d["songs"])).astype(np.float32)
        made_by.append(adapter_digest(folders[k]))
        print(f"fold {k}: {len(filled):,} stanzas, {cut} read in pieces; {checks[f'adapter of fold {k}, stanzas as typed, name masked']}; {time.time() - started:.0f}s", flush=True)
    info = {"model": f"{MODEL_ID}@{MODEL_REVISION}", "adapters_sha256": made_by, "corpus_content_sha256": V3_CONTENT_SHA256, "stanzas_sha256": digest(texts),
            "checks": checks, "warning": "private; vectors of copyrighted text. Never commit or publish."}
    np.savez(root / "work" / FOLDER / MADE, info=json.dumps(info), **out)
    print(json.dumps(checks, indent=1))


def titles_read(p, labels, fold):
    """True for the songs whose title stands in the last three lines of a text as typed, by the same artist, from which their adapter learned."""
    title, typed, names = {}, defaultdict(list), glued(performers(p["rows"]))
    for r in sorted(p["rows"], key=lambda r: int(r["source_order"])):
        title.setdefault(r["song_id"], titles_of(r["song_title"]))
        typed[r["song_id"]] += filter(letters, one_form(r["cleaned_text"]).split("\n"))
    last, learned = [typed[s][-3:] for s in p["songs"]], p["september"]["fold"][p["kept"]]
    return np.asarray([any(is_title(line, title[s], names) for o in np.flatnonzero((labels == labels[q]) & (learned != fold[q])) for line in last[o])
                       for q, s in enumerate(p["songs"])])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--private-root", type=Path, required=True)
    parser.add_argument("--stage", choices=("embed", "compare"), default="compare")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    root = args.private_root.resolve()
    if args.stage == "embed":
        embed_stage(root)
        return 0
    started = time.time()
    d, K, folder = load_spaces(root)
    li, gi, w, L, fold = d["labels"], d["groups"], d["weights"], d["label_count"], d["fold"]
    n, p = len(li), population(root)
    changed = p["september"]["fold"][p["kept"]] != fold
    moved = np.isin(gi, gi[changed])
    tested = (fold != DEVELOPMENT_FOLD) & ~moved
    small = np.bincount(li, minlength=L)[li] < 20
    made = np.load(folder / MADE)
    info = json.loads(str(made["info"]))
    if info["corpus_content_sha256"] != V3_CONTENT_SHA256 or info["stanzas_sha256"] != digest(stanzas(root, p["rows"], p["songs"], "main")):
        raise SystemExit("the stored vectors belong to another text")
    if info["adapters_sha256"] != [adapter_digest(root / "work" / RECORDED / f"lora_fold{k}{TAG}") for k in range(FOLDS)]:
        raise SystemExit("the stored vectors come from other adapters")
    owner = np.repeat(np.arange(len(d["september_stanzas"])), d["september_stanzas"])

    def vectors(text, encoder, k):
        if text == "as sung":
            return encoder_vectors(folder) if encoder == "published" else made[f"fold{k}"].astype(np.float64)
        name = "frozen_masked_chunk_vectors_fold{}.npy" if encoder == "published" else "fine_tuned_chunk_vectors_fold{}" + TAG + ".npy"
        v = np.load(root / "work" / RECORDED / name.format(k))
        if len(v) != len(owner):
            raise SystemExit("the recorded vectors do not match the corpus")
        return song_means(v, d["september_song"][owner], n)

    scores = {}

    def attribute(name, cosines_of_fold):
        for rule in ("cosine", "competition"):
            scores[f"{name}/{rule}"] = np.zeros((n, L))
        for k in range(FOLDS):
            q, s = np.flatnonzero(fold == k), np.flatnonzero(fold != k)
            C = cosines_of_fold(k)
            for rule in ("cosine", "competition"):
                scores[f"{name}/{rule}"][q] = author_scores(C if rule == "cosine" else compete_with_crowd(C, s), li, gi, w, L, queries=q, support=fold != k)

    for space in ("words", "characters"):
        attribute(space, lambda k: K[space])
    for text in TEXTS:
        for encoder in ENCODERS_COMPARED:
            def cosines_of_fold(k):
                Z = vectors(text, encoder, k)
                return Z @ Z.T
            attribute(f"{text}/{encoder}", cosines_of_fold)
            print(f"{text}, {encoder}: {time.time() - started:.0f}s", flush=True)
    for rule in ("cosine", "competition"):
        both = sum(zscore_rows(scores.pop(f"{s}/{rule}")) for s in ("words", "characters"))
        scores[f"words + characters/{rule}"] = both
        for encoder in ENCODERS_COMPARED:
            scores[f"words + characters + {encoder}/{rule}"] = both + zscore_rows(scores[f"as sung/{encoder}/{rule}"])
    rr = {k: reciprocal_ranks(x, li) for k, x in scores.items()}
    del scores
    pairs = [(f"{t}/fine-tuned/{r}", f"{t}/published/{r}") for t in TEXTS for r in ("cosine", "competition")]
    pairs += [(f"{t}/{e}/competition", f"{t}/{e}/cosine") for t in TEXTS for e in ENCODERS_COMPARED]
    pairs += [(f"words + characters + fine-tuned/{r}", f"words + characters + published/{r}") for r in ("cosine", "competition")]
    pairs += [(f"words + characters + {e}/competition", "words + characters/competition") for e in ENCODERS_COMPARED]
    rows = compare(rr, pairs, gi, tested, li, L)
    row = {(r["system"], r["minus"]): r for r in rows}
    had_read = titles_read(p, li, fold)
    without = compare(rr, pairs, gi, tested & ~had_read, li, L)
    left = {(r["system"], r["minus"]): r for r in without}
    verdict = {"N1_fine_tuning_helps": {f"{t}/{r}": above(row[f"{t}/fine-tuned/{r}", f"{t}/published/{r}"]) for t in TEXTS for r in ("cosine", "competition")},
               "N2_competition_helps_the_fine_tuned_encoder": {t: above(row[f"{t}/fine-tuned/competition", f"{t}/fine-tuned/cosine"]) for t in TEXTS},
               "N3_fine_tuning_adds_to_the_joined_score": above(row["words + characters + fine-tuned/competition", "words + characters + published/competition"]),
               "fine_tuned_encoder_adds_to_words_and_characters": above(row["words + characters + fine-tuned/competition", "words + characters/competition"]),
               "without_the_songs_whose_title_an_adapter_had_read": {
                   "N1_fine_tuning_helps": {f"{t}/{r}": above(left[f"{t}/fine-tuned/{r}", f"{t}/published/{r}"]) for t in TEXTS for r in ("cosine", "competition")},
                   "N3_fine_tuning_adds_to_the_joined_score": above(left["words + characters + fine-tuned/competition", "words + characters + published/competition"])}}
    table = {k: summary(x[tested], li[tested], L, w[tested], small[tested]) for k, x in rr.items()}
    for k, x in table.items():
        print(f"   {k:52s} {x['mrr']:.4f}  artists {x['artist_mean_mrr']:.4f}  <20 {x['mrr_artists_with_fewer_than_20_songs']:.4f}")
    for r in rows:
        print(f"   {r['system']} - {r['minus']}: {r['mrr_difference']:+.4f} {r['ci95']}  artists {r['artist_mean_difference']:+.4f} {r['artist_mean_ci95']}")
    payload = {"arm": "competing exemplars: a fine-tuned encoder on equal terms", "corpus": {"content_sha256": V3_CONTENT_SHA256, "songs": n, "artists": L},
               "queries": int(tested.sum()), "songs_not_scored_because_their_fold_changed": int((moved & (fold != DEVELOPMENT_FOLD)).sum()),
               "near_copies_among_them_whose_own_fold_did_not_change": int((moved & ~changed & (fold != DEVELOPMENT_FOLD)).sum()),
               "known": "the songs of the other four folds; only they compete", "encoder": {"model": info["model"], "checks": info["checks"]},
               "systems": table, "differences": rows, "verdict": verdict,
               "songs_whose_title_an_adapter_had_read": int((had_read & tested).sum()), "differences_without_them": without,
               "privacy": "Aggregate scores only: no text, song identifier, per-artist value, vector or similarity.",
               "minutes_without_the_embedding": round((time.time() - started) / 60, 2)}
    args.out.write_bytes((json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    print(json.dumps(verdict, indent=1))
    print(f"wrote {args.out.name} in {payload['minutes_without_the_embedding']} min")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
