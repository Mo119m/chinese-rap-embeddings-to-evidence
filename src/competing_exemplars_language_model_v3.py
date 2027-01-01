#!/usr/bin/env python3
"""A pretrained language model trained to name the artist: the classifier that many would try first today.

WHY. The trained classifiers of src/competing_exemplars_trained_together_v3.py see words, characters and the vectors of an encoder that
stays as it is. Two readers of the manuscript missed a language model that is fine-tuned on the labels. They asked on 31 December
2026, after all other results on the lyrics had been read.

WHAT. Chinese RoBERTa with whole-word masking (hfl/chinese-roberta-wwm-ext, 12 layers), all weights trained, with one output per artist. It
reads the lyrics as sung, the text from which words and characters are taken. A song is cut into as few pieces of equal length as
fit into the window of 512 places. Every song has the weight it has everywhere (1/m if m songs of its leakage group are credited
to the same artist), shared by its pieces. As in the other comparison with training, a system knows the songs of four folds and
attributes the fifth.

  training    cross-entropy; AdamW with weight decay 0.01, dropout 0.1, batches of 16 pieces, gradients cut to length 1. The
              learning rate rises during the first tenth of the steps and then falls in a straight line, to zero at the end
  scoring     as trained: the logarithm of an artist's probability, averaged over the pieces of a song;
              over its length: the output without its constant, divided by the length of the artist's weights, averaged over the
              pieces. This needs no further training and is meant for classes with few examples (Kang et al. 2020)
  settings    chosen on fold 0 after training on folds 1 to 4, once for the mean over songs and once for the mean over artists, among
              everything that is tried:
              1. the learning rate: 2e-5, 5e-5, 1e-4, and on while the best lies at an end; 10 passes over the songs;
              2. every artist with the same total weight, not all songs alike: from the best learning rates on to their neighbours;
              3. pauses: the texts mark the end of a line by a space, which the model does not see. With the best settings so far a space
                 between two Chinese characters is made a comma;
              4. 20 passes instead of 10 with the best settings so far. The loss of every pass is in the result, to show whether there
                 was still something to learn;
              and always the pass after which training stops and the way of scoring.
              A learning rate with which the training diverges counts as the worst setting
  chance      the chosen settings are trained twice more on fold 0 with other random numbers. Songs and artists are drawn again for
              the intervals, trainings are not; the development figures show how much a training changes by chance

The competition has nothing to choose. It knows the same songs of four folds.

READING RULES, fixed before the run, each for the mean over songs and again for the mean over artists, with the settings chosen for it.
 L1 The competition with the three descriptions joined is "as good" as this language model if the interval of its MRR minus that of the
    model stays above -0.01, and "better" if it is above zero (as rule J1 of the other comparison).
 L2 The same for the competition on words alone.
 L3 The language model as the third description: its standardised scores are added to those of the competition for words and for
    characters, in the place of the embedding. "better" or "worse" than the embedding there if the interval of the difference is
    above or below zero, otherwise "not separated".
 L4 The strongest trained system that we can put together: classifiers on words and on characters, support vector machines or ridge classifiers
    of the other comparison, joined with the language model; their settings, and which of the two kinds, by the development songs. The
    competition with the three descriptions joined, and the competition on words and characters joined with the language model, are
    each read against it as in L1.
 A reading is called narrow if an end of its interval lies within 0.005 of the limit that decides it (-0.01 or zero; for L3 zero), because
 the intervals do not contain the chance in training.

    CHINESE_RAP_CORPUS=v3 python src/competing_exemplars_language_model_v3.py --private-root <root>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from competing_exemplars import author_scores, compete_with_crowd, reciprocal_ranks, zscore_rows  # noqa: E402
from competing_exemplars_trained_together_v3 import LOW, RIDGE, SVM, Rivals, chosen_together, going_on  # noqa: E402
from competing_exemplars_trained_together_v3 import named as classifier_named  # noqa: E402
from competing_exemplars_trained_v3 import AIMS, MARGIN, by_aim  # noqa: E402
from competing_exemplars_v3 import DEVELOPMENT_FOLD, SPACES, cache_key, compare, load_spaces, summary  # noqa: E402
from corpus_v3 import V3_CONTENT_SHA256  # noqa: E402
from embed_as_sung_v3 import sha256_file  # noqa: E402
from identity_probe_v2 import FOLDS, SEED  # noqa: E402
from songs_as_sung_v3 import population  # noqa: E402

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

OUT = ROOT / "results" / "retrieval-v3" / "competing_exemplars_language_model.json"
MODEL = {"repo": "hfl/chinese-roberta-wwm-ext", "revision": "5c58d0b8ec1d9014354d691c538661bf00bfdb44", "weights": "pytorch_model.bin",
         "sha256": "1ded5a5a1c7841dee6e47942f7b5bf2bcf6f73ff19197580f852f7f638f86b35"}
ROOM, BATCH, PASSES, LONG, WARM, SHARE_OF_THE_CARD = 510, 16, 10, 20, 0.1, 0.7
RECIPE = "summary layer, dropout 0.1, weight decay 0.01, gradients cut to 1, pieces share the weight of a song, two ways of scoring"   # change it with the code: kept files are found by it
OTHER_SEEDS, CLOSE = (SEED + 1000, SEED + 2000), 0.005
RATES, FIRST_RATES = (5e-6, 1e-5, 2e-5, 5e-5, 1e-4, 2e-4), (2e-5, 5e-5, 1e-4)
SCORINGS = ("as trained", "over its length")
TUNED, JOINED, WORDS, THIRD, TWO, TRAINED = ("fine-tuned language model", "competition, joined", "competition, words", "competition on words and characters, with the language model",
                                             "competition on words and characters", "trained classifiers on words and characters, with the language model")


# ------------------------------------------------------------------ texts
def with_pauses(text):
    """A comma for every space between two Chinese characters; spaces beside other letters stay."""
    return re.sub("(?<=[\u4e00-\u9fff]) (?=[\u4e00-\u9fff])", "\uff0c", text)


def cut(tokens, room=ROOM):
    """The tokens of a song in as few pieces as fit, all of about the same length."""
    return np.array_split(np.asarray(tokens, dtype=np.int64), max(1, -(-len(tokens) // room)))


def batches(lengths, size, rng=None):
    """Places of pieces, pieces of similar length together. With rng in random order, otherwise by length."""
    if rng is None:
        order = np.argsort(lengths, kind="stable")
        return [order[a:a + size] for a in range(0, len(order), size)]
    order, out = rng.permutation(len(lengths)), []
    for a in range(0, len(order), 50 * size):
        block = order[a:a + 50 * size]
        block = block[np.argsort(lengths[block], kind="stable")]
        out += [block[b:b + size] for b in range(0, len(block), size)]
    return [out[i] for i in rng.permutation(len(out))]


class Texts:
    """All songs as pieces with the special tokens around them. owner[p]: the song of piece p."""

    def __init__(self, tokens, first, last, empty, room=ROOM):
        parts = [cut(t, room) for t in tokens]
        self.pieces = [np.concatenate([[first], p, [last]]) for song in parts for p in song]
        self.owner = np.repeat(np.arange(len(parts)), [len(song) for song in parts])
        self.lengths, self.number, self.empty = np.asarray([len(p) for p in self.pieces]), np.asarray([len(song) for song in parts]), empty

    def batch(self, at, device):
        ids = torch.full((len(at), int(self.lengths[at].max())), self.empty, dtype=torch.long)
        mask = torch.zeros_like(ids)
        for r, p in enumerate(at):
            ids[r, :self.lengths[p]], mask[r, :self.lengths[p]] = torch.from_numpy(self.pieces[p]), 1
        return ids.to(device), mask.to(device)


# ------------------------------------------------------------------ the model
class Namer(torch.nn.Module):
    """A language model with one output per artist, on top of its summary of the text."""

    def __init__(self, body, artists):
        super().__init__()
        self.body, self.drop, self.head = body, torch.nn.Dropout(0.1), torch.nn.Linear(body.config.hidden_size, artists)
        torch.nn.init.normal_(self.head.weight, std=0.02)
        torch.nn.init.zeros_(self.head.bias)

    def summary(self, ids, mask):
        return self.body(input_ids=ids, attention_mask=mask).pooler_output

    def forward(self, ids, mask):
        return self.head(self.drop(self.summary(ids, mask)))


def says(model, texts, asked, device):
    """(way of scoring, song, artist): the scores of the songs `asked`, means over their pieces."""
    model.eval()
    place = np.full(len(texts.number), -1)
    place[asked] = np.arange(len(asked))
    at = np.flatnonzero(place[texts.owner] >= 0)
    W = model.head.weight.detach().float()
    out = np.zeros((2, len(asked), len(W)), np.float64)
    with torch.no_grad():
        for b in batches(texts.lengths[at], 64):
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
                h = model.summary(*texts.batch(at[b], device))
            h = h.float()
            two = torch.stack([torch.log_softmax(h @ W.T + model.head.bias.detach().float(), 1), h @ W.T / W.norm(dim=1)]).cpu().numpy()
            for way in (0, 1):
                np.add.at(out[way], place[texts.owner[at[b]]], two[way])
    return (out / texts.number[asked][None, :, None]).astype(np.float32)


def weights_of_pieces(texts, labels, weights, artists, known, balanced):
    """What every piece counts in training; 1 on average over the pieces of the songs `known`, 0 for all others."""
    w = np.zeros(len(labels))
    w[known] = weights[known]
    if balanced:
        w = w / np.maximum(np.bincount(labels, weights=w, minlength=artists), 1e-12)[labels]
    piece = (w / texts.number)[texts.owner]
    return piece / piece[w[texts.owner] > 0].mean()


class Diverged(SystemExit):
    pass


def fit(body, texts, labels, weights, artists, known, asked, rate, balanced, file, passes=PASSES, until=None, device="cuda", size=BATCH, seed=SEED, clock=None, go_on=False):
    """Trains on the songs `known`. Returns the scores of the songs `asked` after every pass, (pass, way of scoring, song, artist), and the
    average loss of every pass.

    body: a function that gives the language model as it was published. until: how many of the passes are needed; the learning rate falls as
    if all were made. What has been done is kept in `file` after every pass, so that a run that was broken off goes on from there.
    On a processor it ends with the same numbers; on a card with nearly the same, because sums there depend on the order of adding. go_on: if
    the training diverges, all further passes get equal scores for all artists, which is as bad as chance; otherwise the program stops."""
    until, done, state, part = until or passes, *(file.with_name(file.name + end) for end in (".npz", ".state", ".part"))    # not with_suffix: "0.0001" has a point

    def mine(name):
        if str(name) != file.name:
            raise SystemExit(f"{file.name} holds what was calculated for {name}")
    if done.exists():
        with np.load(done) as kept:
            mine(kept["name"])
            if len(kept["scores"]) >= until:
                return kept["scores"], kept["loss"]
    torch.manual_seed(seed)
    model = Namer(body(), artists).to(device)
    plain = [p for name, p in model.named_parameters() if name.endswith("bias") or "LayerNorm" in name]
    others = [p for name, p in model.named_parameters() if not (name.endswith("bias") or "LayerNorm" in name)]
    optimiser = torch.optim.AdamW([{"params": others, "weight_decay": 0.01}, {"params": plain, "weight_decay": 0.0}], lr=rate)
    count = weights_of_pieces(texts, labels, weights, artists, known, balanced)
    at, scores, losses = np.flatnonzero(count > 0), [], []
    steps = -(-len(at) // size) * passes
    if state.exists():
        old = torch.load(state, map_location="cpu", weights_only=False)
        mine(old["name"])
        model.load_state_dict(old["model"])
        optimiser.load_state_dict(old["optimiser"])
        scores, losses = old["scores"], old["loss"]
        del old
    for turn in range(len(scores), until):
        rng, step, total = np.random.default_rng([seed, turn]), turn * (steps // passes), 0.0
        torch.manual_seed(seed + 1 + turn)
        model.train()
        for b in batches(texts.lengths[at], size, rng):
            for g in optimiser.param_groups:
                g["lr"] = rate * min((step + 1) / (WARM * steps), (steps - step) / ((1 - WARM) * steps))
            p = at[b]
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
                out = model(*texts.batch(p, device))
            each = torch.nn.functional.cross_entropy(out.float(), torch.from_numpy(labels[texts.owner[p]]).long().to(device), reduction="none")
            loss = (each * torch.from_numpy(count[p]).float().to(device)).mean()
            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimiser.step()
            total, step = total + loss.detach(), step + 1
        total = float(total) / (steps // passes)
        now = says(model, texts, asked, device) if np.isfinite(total) else None
        if now is None or not np.isfinite(now).all():
            if not go_on:
                raise Diverged(f"{file.name}: the training diverged in pass {turn + 1}")
            scores += [np.zeros((2, len(asked), artists), np.float32)] * (until - turn)
            losses += [float("nan")] * (until - turn)
            if clock:
                clock(f"{file.name}: diverged in pass {turn + 1}")
            break
        scores.append(now)
        losses.append(total)
        torch.save({"name": file.name, "model": model.state_dict(), "optimiser": optimiser.state_dict(), "scores": scores, "loss": losses}, part)
        os.replace(part, state)
        if clock:
            clock(f"{file.name}: pass {turn + 1} of {passes}, loss {total:.3f}")
    del model, optimiser
    scores, losses = np.stack(scores), np.asarray(losses)
    with open(part, "wb") as f:
        np.savez(f, name=file.name, scores=scores, loss=losses)
    os.replace(part, done)
    if until == passes:
        state.unlink(missing_ok=True)
    return scores, losses


def published():
    """The tokenizer of the language model and a function that gives the model itself; the weights must be the pinned ones."""
    from huggingface_hub import snapshot_download
    from transformers import AutoModel, AutoTokenizer
    folder = Path(snapshot_download(MODEL["repo"], revision=MODEL["revision"], local_files_only=True))
    if sha256_file(folder / MODEL["weights"]) != MODEL["sha256"]:
        raise SystemExit("the weights on disk are not the pinned ones")

    def body():
        model, loaded = AutoModel.from_pretrained(folder, dtype=torch.float32, output_loading_info=True)
        if loaded["missing_keys"]:
            raise SystemExit(f"weights that the file does not have: {loaded['missing_keys']}")
        return model
    return AutoTokenizer.from_pretrained(folder), body


# ------------------------------------------------------------------ settings
def named(setting):
    rate, balanced, pauses, passes, turn, scoring = setting
    return (f"learning rate {rate:g}, {'every artist the same weight' if balanced else 'all songs alike'}, {'pauses as commas' if pauses else 'no pauses'}, "
            f"{turn} of {passes} passes, {scoring}")


def searched(run, truth, artists, ladder=RATES, first=FIRST_RATES, passes=PASSES, more=LONG):
    """run(rate, balanced, pauses, passes) -> scores of the development songs after every pass. Returns {setting: {aim: MRR}} for everything that
    was tried, in the order of the docstring."""
    tried = {}

    def figure(*recipe):
        x = run(*recipe)
        found = {(*recipe, turn + 1, way): by_aim(reciprocal_ranks(x[turn, i], truth), truth, artists) for turn in range(len(x)) for i, way in enumerate(SCORINGS)}
        tried.update(found)
        return {aim: max(v[aim] for v in found.values()) for aim in AIMS}

    def best():
        return sorted({max(tried, key=lambda s: tried[s][aim]) for aim in AIMS})
    alike = going_on(lambda rate: figure(rate, False, False, passes), ladder, first)
    going_on(lambda rate: figure(rate, True, False, passes), ladder, sorted({max(alike, key=lambda r: alike[r][aim]) for aim in AIMS}))
    for rate, balanced in sorted({s[:2] for s in best()}):
        figure(rate, balanced, True, passes)
    for recipe in sorted({s[:3] for s in best()}):
        figure(*recipe, more)
    return tried


def narrow(ends, limits):
    """Could a little chance in training turn the reading?"""
    return min(abs(end - limit) for end in ends for limit in limits) < CLOSE


def with_trained_classifiers(rivals, model, truth, artists):
    """Trained classifiers on words and on characters joined with the language model. model: aim -> its scores for all songs. For either aim the
    settings of both classifiers are chosen together on the development songs, and then which kind. Returns {aim: scores}, notes."""
    at, out, notes = rivals.rounds[0][0], {}, {}
    for aim in AIMS:
        found = {}
        for system in (SVM, RIDGE):
            Z = {s: {o: zscore_rows(rivals.scores(system, s, o, 0)) for o in rivals.settings[system]} for s in rivals.K} | {TUNED: {"chosen": zscore_rows(model[aim][at])}}
            found[system] = chosen_together(Z, truth[at], artists)[0][aim]
        system = max(found, key=lambda k: found[k][1])
        setting = {s: found[system][0][s] for s in rivals.K}
        out[aim] = sum(zscore_rows(rivals.everywhere(system, s, o)) for s, o in setting.items()) + zscore_rows(model[aim])
        notes[aim] = {"kind": system, "development_mrr": {k: x[1] for k, x in found.items()}} | {s: classifier_named(system, o) for s, o in setting.items()}
    return out, notes


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--private-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    started, root = time.time(), args.private_root.resolve()
    if not torch.cuda.is_available():
        raise SystemExit("a CUDA device is needed")
    torch.cuda.set_per_process_memory_fraction(SHARE_OF_THE_CARD)
    d, K, folder = load_spaces(root)
    li, gi, w, L, fold = d["labels"], d["groups"], d["weights"], d["label_count"], d["fold"]
    n, songs = len(li), np.bincount(li, minlength=L)
    songs_of = population(root)
    if not (np.array_equal(songs_of["label_index"], li) and np.array_equal(songs_of["fold"], fold) and np.allclose(songs_of["weights"], w)):
        raise SystemExit("texts and similarities are not in the same order")
    confirm, small = fold != DEVELOPMENT_FOLD, songs[li] < 20

    def clock(what):
        print(f"  {time.time() - started:6.0f}s  {what}", flush=True)
    tokenizer, body = published()
    texts = {pauses: Texts(tokenizer([with_pauses(x) if pauses else x for x in songs_of["texts"]], add_special_tokens=False, truncation=False, verbose=False)["input_ids"],
                           tokenizer.cls_token_id, tokenizer.sep_token_id, tokenizer.pad_token_id) for pauses in (False, True)}
    clock(f"{n:,} songs in {len(texts[False].pieces):,} pieces, with pauses {len(texts[True].pieces):,}")
    who = hashlib.sha256()
    for x in (*(np.concatenate(t.pieces) for t in texts.values()), li, w, fold):
        who.update(np.ascontiguousarray(x).tobytes())
    key = hashlib.sha256(json.dumps([cache_key(folder), MODEL, RECIPE, ROOM, BATCH, WARM, SEED, who.hexdigest()], sort_keys=True).encode()).hexdigest()[:12]
    keep = folder / "language-model"
    keep.mkdir(exist_ok=True)

    def run(k, rate, balanced, pauses, passes, until=None, seed=SEED):
        """Trained on all folds but k; scores of the songs of fold k and the losses."""
        file = keep / f"{key}_fold{k}_{rate:g}_{'balanced' if balanced else 'alike'}_{'pauses' if pauses else 'plain'}_{passes}_{seed}"
        return fit(body, texts[pauses], li, w, L, np.flatnonzero(fold != k), np.flatnonzero(fold == k), rate, balanced, file, passes, until, seed=seed, clock=clock, go_on=k == DEVELOPMENT_FOLD)
    tried = searched(lambda *recipe: run(DEVELOPMENT_FOLD, *recipe)[0], li[~confirm], L)
    chosen = {aim: max(tried, key=lambda s: tried[s][aim]) for aim in AIMS}
    clock(json.dumps({aim: named(s) for aim, s in chosen.items()}))
    by_chance = {aim: {SEED: tried[s][aim]} for aim, s in chosen.items()}
    for seed in OTHER_SEEDS:
        for aim, s in chosen.items():
            last = max(o[4] for o in chosen.values() if o[:4] == s[:4])
            x = run(DEVELOPMENT_FOLD, *s[:4], until=last, seed=seed)[0]
            by_chance[aim][seed] = by_aim(reciprocal_ranks(x[s[4] - 1, SCORINGS.index(s[5])], li[~confirm]), li[~confirm], L)[aim]
    clock(f"trained again with other random numbers: {json.dumps(by_chance)}")

    tuned, losses = {aim: np.zeros((n, L)) for aim in AIMS}, {}
    for k in (DEVELOPMENT_FOLD, *(k for k in range(FOLDS) if k != DEVELOPMENT_FOLD)):
        for recipe in sorted({s[:4] for s in chosen.values()}):
            last = max(s[4] for s in chosen.values() if s[:4] == recipe)
            x, loss = run(k, *recipe, until=None if k == DEVELOPMENT_FOLD else last)
            for aim, s in chosen.items():
                if s[:4] == recipe:
                    tuned[aim][fold == k] = x[s[4] - 1, SCORINGS.index(s[5])]
                    if k == DEVELOPMENT_FOLD:
                        losses[aim] = [round(float(v), 3) for v in loss]
    for state in keep.glob(f"{key}_*.state"):                                                            # large, and no longer needed
        state.unlink()
    rounds = [(np.flatnonzero(fold == k), np.flatnonzero(fold != k)) for k in (DEVELOPMENT_FOLD, *(k for k in range(FOLDS) if k != DEVELOPMENT_FOLD))]
    rivals = Rivals({s: K[s].astype(np.float32) for s in ("words", "characters")}, li, w, L, np.arange(n), rounds, np.ones(len(rounds[0][0]), bool), folder / "together",
                    hashlib.sha256(json.dumps(cache_key(folder), sort_keys=True).encode()).hexdigest()[:12], clock)       # the fits kept by the other comparison
    trained, kinds = with_trained_classifiers(rivals, tuned, li, L)
    clock(f"with trained classifiers: {json.dumps(kinds)}")
    ours = {s: np.zeros((n, L)) for s in SPACES}
    for k in range(FOLDS):
        q, known = np.flatnonzero(fold == k), np.flatnonzero(fold != k)
        for s in SPACES:
            ours[s][q] = author_scores(compete_with_crowd(K[s], known), li, gi, w, L, queries=q, support=fold != k)
    clock("competition")

    z = {s: zscore_rows(x) for s, x in ours.items()}
    table, verdict, close = {}, {}, {}
    for aim, low in LOW.items():
        rr = {name: reciprocal_ranks(x, li) for name, x in {
            JOINED: z["words"] + z["characters"] + z["meaning"], WORDS: ours["words"], TUNED: tuned[aim], TWO: z["words"] + z["characters"],
            THIRD: z["words"] + z["characters"] + zscore_rows(tuned[aim]), TRAINED: trained[aim]}.items()}
        rows = {(r["system"], r["minus"]): r for r in compare(rr, [(JOINED, TUNED), (WORDS, TUNED), (THIRD, JOINED), (THIRD, TWO), (JOINED, TRAINED), (THIRD, TRAINED)], gi, confirm, li, L)}
        for rule, mine, rival in (("L1", JOINED, TUNED), ("L2", WORDS, TUNED), (f"L4, {JOINED}", JOINED, TRAINED), (f"L4, {THIRD}", THIRD, TRAINED)):
            row = rows[mine, rival]
            verdict[f"{rule}, mean over {aim}"] = {"as_good": row[low][0] > -MARGIN, "better": row[low][0] > 0}
            close[f"{rule}, mean over {aim}"] = narrow(row[low][:1], (-MARGIN, 0))
        row = rows[THIRD, JOINED]
        verdict[f"L3, mean over {aim}"] = "better" if row[low][0] > 0 else "worse" if row[low][1] < 0 else "not separated"
        close[f"L3, mean over {aim}"] = narrow(row[low], (0,))
        table[f"settings chosen for the mean over {aim}"] = {
            "setting": named(chosen[aim]), "one_of_the_last_three_passes": chosen[aim][4] > chosen[aim][3] - 3, "training_loss_by_pass_on_fold_0": losses[aim],
            "development_mrr_with_other_random_numbers": {str(seed): x for seed, x in by_chance[aim].items()}, "trained_classifiers": kinds[aim], "systems": {name: summary(x[confirm], li[confirm], L, w[confirm], small[confirm]) for name, x in rr.items()},
            "development_mrr": {name: by_aim(x[~confirm], li[~confirm], L) for name, x in rr.items()}, "differences": list(rows.values())}
        print(f"\nchosen for the mean over {aim}: {named(chosen[aim])}; with other random numbers {by_chance[aim]}")
        for name, x in table[f"settings chosen for the mean over {aim}"]["systems"].items():
            print(f"   {name:72s} {x['mrr']:.4f}  R@1 {x['recall_at_1']:.4f}  artists {x['artist_mean_mrr']:.4f}  <20 {x['mrr_artists_with_fewer_than_20_songs']:.4f}")
        for row in rows.values():
            print(f"   {row['system']} minus {row['minus']}: {row['mrr_difference']:+.4f} {row['ci95']}  artists {row['artist_mean_difference']:+.4f} {row['artist_mean_ci95']}", flush=True)

    payload = {"arm": "competing exemplars against a language model fine-tuned to name the artist",
               "corpus": {"content_sha256": V3_CONTENT_SHA256, "songs": n, "artists": L}, "queries": int(confirm.sum()),
               "status": "asked by two readers of the manuscript on 31 December 2026, after all other results on the lyrics had been read; rules published before the run",
               "model": MODEL | {"pieces": len(texts[False].pieces), "pieces_with_pauses": len(texts[True].pieces), "room": ROOM, "batch": BATCH, "recipe": RECIPE, "gpu": torch.cuda.get_device_name(0)},
               "development_mrr": {named(s): x for s, x in tried.items()}, "first_or_last_learning_rate": {aim: s[0] in (min(t[0] for t in tried), max(t[0] for t in tried)) for aim, s in chosen.items()},
               "same_information": table, "margin": MARGIN, "verdict": verdict, "narrow": close,
               "privacy": "Aggregate scores only: no text, song identifier, per-artist value, vector or weight.", "minutes_of_the_last_start": round((time.time() - started) / 60, 2)}
    args.out.write_bytes((json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    print(json.dumps({"verdict": verdict, "narrow": close}, indent=1))
    print(f"wrote {args.out.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
