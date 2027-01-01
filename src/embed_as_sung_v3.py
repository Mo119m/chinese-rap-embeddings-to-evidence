#!/usr/bin/env python3
"""Song vectors of the lyrics as sung, from several encoders.

The text comes from src/lyrics_as_sung_v3.py (version main or stripped), the songs from src/songs_as_sung_v3.py. A song is the
mean of its unit-length stanza vectors, or, with --unit song, the vector of the whole lyrics read at once. A text that is
longer than the window of an encoder is read in pieces, and its vector is their mean weighted by length, so that every
encoder reads all of the lyrics. Nothing is trained here.

ENCODERS   bge-m3               general multilingual encoder (dense vectors), the one used throughout; window 2,048 tokens
           gte-large-zh         general Chinese encoder; window 512 tokens
           mstyledistance       multilingual encoder trained to represent style, not content; window 512 tokens
           qwen3-embedding-0.6b, harrier-oss-v1-0.6b   general multilingual encoders of 2025 and 2026 built on a language
                                model, read from the last token, in the 16-bit numbers they are published in; window
                                2,048 tokens; no instruction is put before a text
           multilingual-authorship   encoder trained on texts by 4.5 million authors in 36 languages to place texts by one
                                author close together (Kim, Zhang and Jurgens, EMNLP 2025); window 512 tokens. Added on
                                31 December 2026, after the results of the others had been read
Every checkpoint is pinned by revision and by the SHA-256 of its weights. An encoder must give 256 stanzas the same
vectors whether they are read one by one or in batches (median cosine 0.999); the figure is kept with the vectors. Where a
recorded run on the published text exists (bge-m3, mstyledistance), 256 untouched stanzas are embedded again first and must
give the recorded vectors.
September's style vectors were computed in the 16-bit numbers of that checkpoint, which round a vector by as much as
0.005 in cosine; they are now computed in 32 bits (CPU and GPU then agree to six digits), so for them the worst of the
256 may differ by 0.01, the median may not.

    CHINESE_RAP_CORPUS=v3 python src/embed_as_sung_v3.py --private-root <root> --encoder bge-m3 --version main
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from corpus_v3 import V3_CONTENT_SHA256  # noqa: E402
from identity_probe_v2 import unit_rows  # noqa: E402
from lyrics_as_sung_v3 import digest, stanzas_of, whole_songs  # noqa: E402
from songs_as_sung_v3 import FOLDER, population, stanzas  # noqa: E402

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

ENCODERS = {
    "bge-m3": {"repo": "BAAI/bge-m3", "revision": "5617a9f61b028005a4858fdac845db406aefb181", "weights": "pytorch_model.bin",
               "sha256": "b5e0ce3470abf5ef3831aa1bd5553b486803e83251590ab7ff35a117cf6aad38", "window": 2048, "batch": 8},
    "gte-large-zh": {"repo": "thenlper/gte-large-zh", "revision": "64c364e579de308104a9b2c170ca009502f4f545", "weights": "model.safetensors",
                     "sha256": "b76b3c6111f02e4e0fab4a620fff21531d364b3e09de536df12ed9d8c75dfb34", "window": 512, "batch": 32},
    "mstyledistance": {"repo": "StyleDistance/mstyledistance", "revision": "d66ed25e48225a503b21a65bc804caf06c886f96", "weights": "model.safetensors",
                       "sha256": "57827687b77bd6aba053f9b29c37d68aee340792d2106f0586d4f82f3179cb02", "window": 512, "batch": 32},
    "qwen3-embedding-0.6b": {"repo": "Qwen/Qwen3-Embedding-0.6B", "revision": "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3", "weights": "model.safetensors",
                             "sha256": "0437e45c94563b09e13cb7a64478fc406947a93cb34a7e05870fc8dcd48e23fd", "window": 2048, "batch": 8, "dtype": "bfloat16"},
    "harrier-oss-v1-0.6b": {"repo": "microsoft/harrier-oss-v1-0.6b", "revision": "f9b9dc8d367d443f2479d27aa5d8d2850c0774ee", "weights": "model.safetensors",
                            "sha256": "6bb124227f33c3dbf7fbbd38119b2afa8be959e93666d3c9be7142b66708b66c", "window": 2048, "batch": 8, "dtype": "bfloat16"},
    "multilingual-authorship": {"repo": "Blablablab/multilingual-style-representation", "revision": "b0147bbf450424fe72c8525fcc02e2e39e3a4024",
                                "weights": "model.safetensors", "sha256": "cbb24a685c48e578eb4509ffe230b951e5eb40dac6299ef53f67ec956ff73f0a",
                                "window": 512, "batch": 32},
}
AGREEMENT = {"bge-m3": {"median": 0.9995, "lowest": 0.999}, "mstyledistance": {"median": 0.9995, "lowest": 0.99}}
BATCHES_AGREE = 0.999
MARGIN = 12                                  # places kept free in the window for special tokens and for cutting a word


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def pieces(tokenizer, text: str, room: int):
    """The text cut after every `room` tokens, with the number of tokens in each piece."""
    at = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True, truncation=False, verbose=False)["offset_mapping"]
    return [(text[at[a][0]:at[min(a + room, len(at)) - 1][1]], min(room, len(at) - a)) for a in range(0, len(at), room)]


def read_all(encode, tokenizer, texts, room: int):
    """One unit vector per text, long texts in pieces; and how many texts were cut."""
    cut = [pieces(tokenizer, t, room) for t in texts]
    flat = [(t, n, i) for i, parts in enumerate(cut) for t, n in parts]
    vectors = np.concatenate([encode([t for t, _, _ in flat[a:a + 2048]]) for a in range(0, len(flat), 2048)])
    out = np.zeros((len(texts), vectors.shape[1]))
    np.add.at(out, [i for _, _, i in flat], vectors * np.asarray([n for _, n, _ in flat], np.float64)[:, None])
    return unit_rows(out), sum(len(c) > 1 for c in cut)


def song_means(vectors, owner, songs):
    out = np.zeros((songs, vectors.shape[1]))
    np.add.at(out, owner, unit_rows(vectors.astype(np.float64)))
    return unit_rows(out)


def load_encoder(name, models: Path | None = None):
    """A function from texts to unit vectors, the tokenizer, and what identifies the checkpoint. No instruction is put before a
    text. The checkpoint is taken from the folder <models>/<name of the repository> if there is one, else from the local cache."""
    import torch
    from huggingface_hub import snapshot_download
    if not torch.cuda.is_available():
        raise SystemExit("a CUDA device is needed: half precision on the GPU is part of the recorded bge-m3 run")
    spec = ENCODERS[name]
    path = models / spec["repo"].split("/")[1] if models else Path()
    if not (models and path.is_dir()):
        path = Path(snapshot_download(spec["repo"], revision=spec["revision"], local_files_only=True))
    weights = sha256_file(path / spec["weights"])
    if weights != spec["sha256"]:
        raise SystemExit(f"{name}: the weights on disk are not the pinned ones")
    if name == "bge-m3":
        from FlagEmbedding import BGEM3FlagModel
        model = BGEM3FlagModel(str(path), use_fp16=True, devices="cuda")

        def encode(texts):
            return unit_rows(np.asarray(model.encode(texts, batch_size=spec["batch"], max_length=spec["window"])["dense_vecs"], np.float32))
    else:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer(str(path), device="cuda", model_kwargs={"dtype": getattr(torch, spec.get("dtype", "float32"))})
        model.max_seq_length = spec["window"]

        def encode(texts):
            return unit_rows(model.encode(texts, batch_size=spec["batch"], normalize_embeddings=True, show_progress_bar=False,
                                          convert_to_tensor=True).float().cpu().numpy())
    return encode, model.tokenizer, {"checkpoint": spec["repo"], "revision": spec["revision"], "weights_sha256": weights,
                                     "window": spec["window"], "gpu": torch.cuda.get_device_name(0)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--private-root", type=Path, required=True)
    parser.add_argument("--encoder", choices=tuple(ENCODERS), required=True)
    parser.add_argument("--version", choices=("main", "stripped"), default="main")
    parser.add_argument("--unit", choices=("stanza", "song"), default="stanza")
    parser.add_argument("--models", type=Path, help="folder with checkpoints that are not in the Hugging Face cache")
    args = parser.parse_args()
    root = args.private_root.resolve()
    folder = root / "work" / FOLDER
    folder.mkdir(parents=True, exist_ok=True)
    started = time.time()

    d = population(root)
    rows, recorded = d["rows"], d["chunk_vectors"]
    if args.encoder == "mstyledistance":
        recorded = np.load(root / "work" / "private-style-embedding-v3" / "mstyledistance_chunk_vectors.npy")
    chosen, owner = stanzas_of(rows, d["songs"])
    owner = np.asarray(owner)
    texts = stanzas(root, rows, d["songs"], args.version)
    from_stanzas = digest(texts)
    if args.unit == "song":                                               # the stanzas of a song read as one text, a line for each
        texts = whole_songs(texts, rows, d["songs"], between="\n")
        owner = np.arange(len(texts))
    filled = np.flatnonzero([len(t) > 0 for t in texts])
    if np.bincount(owner[filled], minlength=len(d["songs"])).min() < 1:
        raise SystemExit("a song has no text left")
    print(f"  {len(texts):,} texts, {len(texts) - len(filled)} empty; {time.time() - started:.0f}s", flush=True)

    encode, tokenizer, info = load_encoder(args.encoder, args.models)
    some = [texts[i] for i in np.random.default_rng(0).choice(filled, min(256, len(filled)), replace=False)]
    same = (np.concatenate([encode([t]) for t in some]) * encode(some)).sum(1)
    info["alone_and_in_batches"] = {"median": round(float(np.median(same)), 6), "lowest": round(float(same.min()), 6)}
    if np.median(same) < BATCHES_AGREE:
        raise SystemExit(f"the vector of a text depends on its batch: {info['alone_and_in_batches']}")
    if args.encoder in AGREEMENT:
        wanted = {id(r) for r in chosen}
        at = np.asarray([i for i, r in enumerate(rows) if id(r) in wanted])
        probe = np.random.default_rng(0).choice(at, 256, replace=False)
        same = (encode([rows[i]["cleaned_text"] for i in probe]) * unit_rows(recorded[probe].astype(np.float32))).sum(1)
        info["agreement_with_the_recorded_vectors"] = {"median": round(float(np.median(same)), 6), "lowest": round(float(same.min()), 6)}
        if any(info["agreement_with_the_recorded_vectors"][k] < v for k, v in AGREEMENT[args.encoder].items()):
            raise SystemExit(f"the recorded vectors are not reproduced: {info}")
    vectors, cut = read_all(encode, tokenizer, [texts[i] for i in filled], ENCODERS[args.encoder]["window"] - MARGIN)
    info |= {"corpus_content_sha256": V3_CONTENT_SHA256, "stanzas_sha256": from_stanzas, "unit": args.unit, "texts_read": len(filled), "texts_read_in_pieces": cut,
             "warning": "private; vectors of copyrighted text. Never commit or publish."}
    name = f"{args.encoder}_{args.version}" + ("_whole" if args.unit == "song" else "")
    np.savez(folder / f"songs_{name}.npz", song_vectors=song_means(vectors, owner[filled], len(d["songs"])),
             info=json.dumps(info))
    print(json.dumps(info, ensure_ascii=False))
    print(f"wrote {name} in {time.time() - started:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
