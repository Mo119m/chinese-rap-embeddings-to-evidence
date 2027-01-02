"""The whole controls program on invented songs: the file holds, for either mean, the scores of the setting that is best for this mean on the first fold."""
import json
import sys
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy import sparse

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "src")]
import competing_exemplars_controls_v3 as program  # noqa: E402
from competing_exemplars import author_scores, author_sums, reciprocal_ranks, unit_diagonal, zscore_rows  # noqa: E402
from test_competing_exemplars import unit  # noqa: E402
from text_baselines_v3 import noise_corrected, own_part_of_a_song, private_part  # noqa: E402


def test_controls_keep_the_scores_of_either_setting_apart():
    rng, sizes = np.random.default_rng(1), np.array([5, 5, 6, 6, 7, 8, 10, 14, 20, 30, 45, 60])
    L, labels = len(sizes), np.repeat(np.arange(len(sizes)), sizes)
    x = 0.33 * rng.normal(size=(L, 400))[labels] + rng.normal(size=(len(labels), 400))
    x = unit(x + 14.0 * np.abs(rng.normal(size=(len(labels), 4)) + 0.6 * rng.normal(size=(L, 4))[labels]) @ unit(rng.normal(size=(4, 400))))
    groups, weights = np.arange(len(labels)), np.ones(len(labels))
    fold = np.arange(len(labels)) % 5
    first = np.r_[0, np.cumsum(sizes)[:-1]]
    for a in first[4:]:                                                      # songs 0 and 5 of these artists have a part in common: one leakage group, one vote
        groups[a + 5], weights[[a, a + 5]], fold[a + 5] = groups[a], 0.5, fold[a]
        x[a + 5] = unit((x[a] + x[a + 5])[None])[0]
    d = {"labels": labels, "groups": groups, "weights": weights, "label_count": L, "fold": fold}
    parts = {"words": x, "characters": unit(x[:, ::2]), "meaning": unit(x[:, 1::2])}
    K = {s: v @ v.T for s, v in parts.items()}
    counts = rng.poisson(0.4 + 1.5 * rng.random((L, 90))[labels] ** 4) + (np.arange(90) < 3)
    kept, arguments = (program.load_spaces, program.encoder_vectors, program.DROP), sys.argv
    with TemporaryDirectory() as folder:
        folder = Path(folder)
        sparse.save_npz(folder / "counts_words.npz", sparse.csr_matrix(counts.astype(np.float32)))
        for s in ("words", "characters"):
            sparse.save_npz(folder / f"X_{s}.npz", sparse.csr_matrix(parts[s]))
        program.load_spaces, program.encoder_vectors = lambda root: (d, {s: k.copy() for s, k in K.items()}, folder), lambda f: parts["meaning"]
        program.DROP = (0, 1, 3, 10, 30)                                      # fewer than there are songs here
        sys.argv = ["controls", "--private-root", str(folder), "--out", str(folder / "out.json")]
        try:
            with redirect_stdout(StringIO()):
                assert program.main() == 0
        finally:
            (program.load_spaces, program.encoder_vectors, program.DROP), sys.argv = kept, arguments
        out = json.loads((folder / "out.json").read_text(encoding="utf-8"))
    test, differ, joined = fold != 0, 0, dict.fromkeys(program.POWER, 0.0)
    for s in parts:
        v, U = np.linalg.eigh(K[s])
        v, U = np.maximum(v[::-1], 0.0), U[:, ::-1]
        there = v > 1e-6 * v[0]
        make = {"strongest patterns dropped": lambda k: np.where(np.arange(len(v)) < k, 0.0, v), "power": lambda p: np.where(there, np.maximum(v, 1e-12) ** p, 0.0)}
        joined = {p: x + zscore_rows(author_scores(unit_diagonal((U * make["power"](p)) @ U.T), labels, groups, weights, L)) for p, x in joined.items()}
        sums = author_sums(K[s], labels, groups, weights, L)
        private = private_part(K[s], labels, groups, weights, L, own_part_of_a_song(K[s], labels, groups, np.flatnonzero(fold == 0)))
        for rule in (*make, "noise-corrected average"):
            note = out["other_corrections"][s]["settings_chosen_on_fold_0"][rule]
            pair = note["setting"], note["for_the_mean_over_artists"]["setting"]
            differ += pair[0] != pair[1]
            for setting, got, what in ((pair[0], out["other_corrections"][s]["systems"][rule], "mrr"), (pair[1], out["a_setting_for_either_mean"][s]["artists"]["systems"][rule], "artist_mean_mrr")):
                y = noise_corrected(*sums, private, setting) if rule not in make else author_scores(unit_diagonal((U * make[rule](setting)) @ U.T), labels, groups, weights, L)
                rr = reciprocal_ranks(y, labels)
                want = rr[test].mean() if what == "mrr" else np.mean([rr[test & (labels == a)].mean() for a in range(L) if (test & (labels == a)).any()])
                assert abs(got[what] - want) < 6e-5, (s, rule, setting, what, got[what], want)
    assert differ                                                            # else nothing would have been tested
    one = out["one_setting_for_everything"]["songs"]                         # the same power in all three descriptions, chosen on the first fold
    rr = {p: reciprocal_ranks(x, labels) for p, x in joined.items()}
    assert all(abs(one["development_mrr"]["power"][str(p)] - x[~test].mean()) < 6e-5 for p, x in rr.items())
    p = one["settings"]["power"]
    assert rr[p][~test].mean() > max(x[~test].mean() for x in rr.values()) - 1e-4 and abs(one["systems"]["power"]["mrr"] - rr[p][test].mean()) < 6e-5
    assert set(out["verdict"]["C5_one_setting_for_everything_competition_is"]) == set(one["settings"]) == set(out["a_setting_for_either_mean"]["joined"]["songs"]["settings"])
    tried = out["other_corrections"]["words"]["settings_chosen_on_fold_0"]["competition, then noise-corrected average"]["development_mrr"]
    assert list(tried)[-2:] == ["0.95", "0.98"]
    assert set(out["a_setting_for_either_mean"]["joined"]["songs"]["first_or_last_of_its_grid"]) == set(out["a_setting_for_either_mean"]["joined"]["songs"]["settings"])
    return differ


if __name__ == "__main__":
    print("ok; rules with two different settings:", test_controls_keep_the_scores_of_either_setting_apart())
