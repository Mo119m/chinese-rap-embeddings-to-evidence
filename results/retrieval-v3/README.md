# Every headline experiment, rerun on corpus v3 (build 1.3.0)

Corpus v3 is corpus v2 with credit blocks, copied titles, track lists, HTML remnants,
production-credit residue and two television-episode transcripts removed from the lyric
text (`results/cleaned-corpus-v3/`): 24,237 chunks, 7,379 songs, content digest
`cd51bf69…`. The semantic vectors are a local BGE-M3 run over the v3 text (fp16, pinned
revision `5617a9f6`, weights `b5e0ce34`; contract in the private embedding run). Every
CPU experiment was produced on 2026-09-10 by the same scripts as `results/retrieval-v2/`,
run with `CHINESE_RAP_CORPUS=v3`; the GPU experiments (surprisal, layer-wise probe,
fine-tuning) followed between 2026-09-11 and 2026-09-14. The protocol is unchanged throughout:
leave-group-out label profiles, 7,220 queries over 226 labels in 5,875 leakage groups,
per-(group, label) weight one, paired group bootstrap (2,000 replicates, seed 20260825).
`MANIFEST_1.3.0.json` records each file's digest and the build it was computed on.

Three earlier v3 builds existed. 1.0.0 and 1.1.0 deleted lyrics and their numbers were
never published. 1.2.0 was published for one day (commits `1310271`–`bda1d1b`); against
it every number here moves by 0.1–0.5 points in the same direction, and no contrast
changes sign or significance except one noted below. The v2 numbers are quoted for
direction only: the population differs by 171 songs and the text of 3,876 chunks.

## The three spaces (`three_spaces.json`, `identity_spaces.json`)

| system | v3 MRR | v2 MRR |
|---|---|---|
| semantic, BGE-M3 song mean | 0.2997 | 0.3181 |
| lexical, character 2–5-grams | 0.4266 | 0.4503 |
| lexical, jieba words | **0.4963** | 0.5188 |
| jieba words, 605-surface catalogue stripped | 0.4878 | 0.5113 |
| jieba words, other-script lines dropped | 0.4978 | — |
| rhyme form, strict | 0.0954 | 0.0967 |
| rhyme form with finals | 0.1105 | 0.1128 |
| label-frequency prior | 0.0188 | 0.0188 |
| fusion semantic + character | 0.4464 | 0.4756 |

Paired contrasts: character − semantic +0.133 [+0.123, +0.144]; words − character +0.071
[+0.064, +0.079]; catalogue-stripped − words −0.009 [−0.011, −0.007]; other-script lines
dropped − words +0.001 [−0.000, +0.003] (on 1.2.0 this was +0.003 with the interval
clear of zero; on 1.3.0 it is not — the one contrast the build changed); rhyme strict −
prior +0.077.

Reading. The ordering words > characters > semantic > rhyme form is unchanged. (Corrected 2026-12-30: a
qualification of 2026-09-21, that characters lead under a trained classifier, is withdrawn. It rested on a damaged word matrix;
words lead there too, 0.600 against 0.541. See "A discriminative classifier against the prototype".) Every
text-bearing space lost about two points to the cleaning and the rhyme space lost
nothing: the credit lines were worth about two points of MRR in every space, which is
exactly the cheap signal the cleaning was meant to remove. The 1,300 lines in Uyghur,
Tibetan, Korean, Mongolian and kana are not a cheap identity signal in the word space:
dropping them changes nothing measurable.

## Is identity absent from the semantic space, or hidden? (`identity_probe.json`)

| transform of BGE-M3 song vectors | v3 MRR | v2 MRR |
|---|---|---|
| none | 0.2997 | 0.3181 |
| centred | 0.2967 | 0.3136 |
| total whitening | 0.3996 | 0.4316 |
| within-author whitening | **0.4164** | 0.4494 |
| within-author whitening, permuted labels | 0.3983 | 0.4306 |
| fusion with characters, no whitening | 0.4464 | 0.4756 |
| fusion with characters, within-author whitening | 0.5128 | 0.5436 |
| lexical SVD-1024, none / total / within | 0.3735 / 0.4856 / 0.4921 | 0.3933 / 0.5114 / 0.5183 |
| whitened lexical SVD + whitened semantic | 0.5551 | 0.5871 |

Held-out labels (15%): none 0.2658 → total whitening 0.4072 → within-author whitening
0.3813; seen labels under within-author whitening 0.3814. The label-free part of the gain
transfers to unseen labels; the label-specific part does not.

**Six held-out draws** (`heldout_label_redraw.json`, `src/heldout_label_redraw_v3.py`, 2026-09-20).
The transfer reading above rests on one draw of 34 labels, fixed by seed and shared by every
fold. Five further draws were taken as disjoint blocks of 34 labels each (seeds 20260918 to
20260922; 22 labels are never held out), each transform fitted on the seen labels' songs only
as the probe does, and the held-out labels' queries scored against all 226 profiles. Draw 0
reproduces the probe's numbers (gaps at most 0.00004). Rule, fixed before the run: the
label-free part transfers if total whitening minus none is positive with the interval clear
of zero in every draw; the label-specific part does not transfer if within-author minus total
whitening is not positive in at least five of six draws.

| draw (seed) | queries | none | total | within-author | seen, within-author | total − none | within − total | seen − unseen |
|---|---|---|---|---|---|---|---|---|
| 0 (20260825) | 1,041 | 0.2658 | 0.4072 | 0.3813 | 0.3814 | +0.138 [+0.114, +0.160] | -0.026 [-0.034, -0.018] | +0.002 [-0.005, +0.009] |
| 1 (20260918) | 932 | 0.2724 | 0.4614 | 0.4433 | 0.4323 | +0.187 [+0.163, +0.213] | -0.018 [-0.025, -0.010] | -0.011 [-0.018, -0.004] |
| 2 (20260919) | 1,211 | 0.3390 | 0.4679 | 0.4484 | 0.4499 | +0.124 [+0.103, +0.145] | -0.019 [-0.027, -0.013] | +0.001 [-0.006, +0.009] |
| 3 (20260920) | 1,156 | 0.3505 | 0.4719 | 0.4545 | 0.4446 | +0.114 [+0.093, +0.137] | -0.018 [-0.026, -0.010] | -0.009 [-0.016, -0.001] |
| 4 (20260921) | 1,158 | 0.2631 | 0.4202 | 0.4092 | 0.4016 | +0.151 [+0.130, +0.174] | -0.011 [-0.018, -0.004] | -0.008 [-0.016, +0.000] |
| 5 (20260922) | 983 | 0.2825 | 0.4312 | 0.4111 | 0.4042 | +0.149 [+0.124, +0.173] | -0.021 [-0.029, -0.012] | -0.008 [-0.016, +0.001] |

Spread over the six draws: unseen none 0.263–0.350,
total whitening 0.407–0.472,
within-author 0.381–0.455;
total − none +0.114 to +0.187
(sd 0.026); within − total
-0.026 to
-0.011 (sd
0.005). Readings:
the label-free part transfers (6 of 6 draws clear of zero) and the
label-specific part does not (6 of 6 negative and clear of zero). On unseen labels
the label-fitted whitening is below the label-free one in every draw, by 0.011 to 0.026. The
seen-label space is not reliably ahead of the unseen one on the same queries: the contrast is
clear of zero in 2 of 6 draws, both times negative. The single-draw levels vary
(none 0.263 to 0.351 across draws) but the two readings do not.

## Where the word signal sits (`word_identity_anatomy.json`, `common_word_curve.json`)

Unigrams alone 0.5117 (bigrams alone 0.4114); the commonest document-frequency quartile
alone 0.4951, the rarest quartile undefined (empty repertoires) and removable without loss
(0.4980 against 0.4963 with it); the second and third quartiles alone 0.2319 and 0.3449.
By part of speech: content words alone 0.3820, function words alone 0.2622, English tokens
alone 0.3251, person/place names alone 0.2382, numerals 0.1233, punctuation 0.1636;
removing English costs 0.033, removing content words 0.029, removing function words
0.004. Common-word ladder (unigram-only fit, all 49,424 unigrams 0.5112): top 50 words
0.1772, top 100 0.2320, top 200 0.2960, top 500 0.3670, top 1,000 0.4123, top 2,000
0.4447, top 5,000 0.4733, top 10,000 0.4929, top 20,000 0.5102. Stripping the 605-surface
catalogue moves every rung by at most 0.009.

## Where the character signal sits (`lexical_identity_anatomy.json`)

Only 2-grams 0.4131, 3-grams 0.3888, 4-grams 0.3401, 5-grams 0.2887; only Han n-grams with
a less common character 0.4238; only function-character strings 0.2777; only Latin 0.3070;
only boundary-crossing 0.2558; only digit or punctuation 0.1844 (full model 0.4266).

## Representation unit (`representation_unit.json`, `word_space_probe.json`)

Whitening chunk vectors before averaging beats whitening the song mean, 0.4271 vs 0.4164;
chunk max-sim is worse than the song mean (0.2805 vs 0.2997). Character unigrams 0.4141,
2–3-grams 0.4159, 4–5-grams 0.3504, words 0.4963. Word SVD-1024: none 0.4411, total
whitening 0.5479, within-author whitening 0.5426; **whitened words + chunk-whitened
semantic 0.5854** (R@1 0.479, R@10 0.780), the best system on v3 (v2 0.6082); the same
fusion without whitening 0.4894 (v2 0.5153).

## Whole song against the stanza mean (`whole_song_embedding.json`)

Every semantic number represents a song as the mean of its stanza vectors. The stanza is the
source file's own unit: 3,649 of the 7,379 song records are a single stanza, the rest a
median of three. The alternative not tried before is to embed the song once as one text:
stanzas joined by newlines in source order, the same pinned BGE-M3 through FlagEmbedding at
fp16, `max_length` 8,192 (median song 574 tokens, two songs over the limit). Two checks come
first. A one-stanza song is the same text as its stanza, and its whole-song vector matches the
recorded chunk vector for all 3,649 (minimum cosine 0.99994). The stanza mean reproduces the
recorded 0.2997 and 0.4164 exactly. The two representations of a song agree at a median
cosine of 0.962 (10th percentile 0.867).

| | stanza mean | whole song | whole − mean |
|---|---|---|---|
| cosine | 0.2997 | 0.3218 | +0.022 [+0.016, +0.028] |
| total whitening | 0.3996 | 0.3943 | −0.006 [−0.012, +0.001] |
| within-author whitening | 0.4164 | 0.4122 | −0.005 [−0.011, +0.002] |
| fused with words, raw | 0.4894 | 0.4901 | +0.000 [−0.004, +0.004] |
| fused with words, within-author whitened | 0.5371 | 0.5323 | −0.004 [−0.009, +0.001] |

By the rule written before the run (switch only if the whole song beats the stanza mean after
within-author whitening with an interval clear of zero, and is not worse raw) the stanza mean
stands. By number of stanzas, which is where any difference must come from:

| stanzas | queries | cosine: mean → whole | whole − mean | whitened: mean → whole | whole − mean |
|---|---|---|---|---|---|
| 1 | 3,524 | 0.3035 → 0.3134 | +0.011 [+0.005, +0.017] | 0.3952 → 0.4043 | +0.008 [+0.001, +0.014] |
| 2 | 1,391 | 0.3291 → 0.3473 | +0.015 [−0.002, +0.032] | 0.4656 → 0.4575 | −0.009 [−0.026, +0.009] |
| 3–5 | 1,010 | 0.2979 → 0.3179 | +0.019 [+0.001, +0.039] | 0.4447 → 0.4186 | −0.025 [−0.046, −0.004] |
| 6 or more | 1,295 | 0.2594 → 0.3203 | +0.061 [+0.042, +0.080] | 0.3991 → 0.3802 | −0.017 [−0.038, +0.001] |
| 2 or more | 3,696 | 0.2962 → 0.3298 | +0.032 [+0.021, +0.043] | 0.4366 → 0.4198 | −0.016 [−0.027, −0.006] |

One-stanza queries move only because the label profiles and the whitening are built from
every song. For songs of two or more stanzas the two readings point opposite ways. Read by raw
cosine, averaging loses identity, the more stanzas the more (+0.061 for the whole song at six
or more): a mean of many unit vectors in an anisotropic space is pulled toward the shared
direction. Read after within-author whitening, the reading every semantic conclusion here
rests on, the stanza mean holds more identity than the whole-song embedding (−0.016 [−0.027,
−0.006]): the spread of stanza vectors that the mean keeps is what whitening uses, and one pass
over the whole song does not recover it. So averaging stanzas does not throw away identity the
encoder could otherwise give; it only hides part of it from raw cosine, which whitening
already corrects. The raw semantic number is conservative by 0.022, and the word space stays
ahead of either representation (whole song whitened − words −0.093 [−0.103, −0.083]). What this
does not measure is meaning for its own sake: the task is identity, and the two representations
agree closely enough (median cosine 0.962) that they are not different readings of the songs.

## A label as a centre, and the scorer's dependence on label size (`exemplar_vs_prototype.json`, `label_size_calibration.json`)

Every published number scores a held-out song against one profile per label, the normalised
weighted sum of the label's other songs: a prototype. Two questions about that choice were
asked on 2026-09-18, each with its reading rule fixed before the run.

**Exemplar scoring** (`src/exemplar_vs_prototype_v3.py`). Exemplar theory keeps every
instance: a query belongs with the label holding the song nearest to it. Four exemplar scorers
were run in four spaces, leave-group-out throughout: the nearest remaining song; the mean of
the three best near-duplicate components (a component is a (group, label) set scored by its
best member); the protocol-weighted mean cosine over the remaining songs; and the nearest song
among at most four components in a fixed seeded order, which removes the extra chances a large
label gets under a maximum. The prototype reproduces its published number in every space
(gaps 0.000) and wins everywhere:

| space | prototype | nearest song | top-3 components | mean cosine | nearest of at most 4 components |
|---|---|---|---|---|---|
| semantic, raw | 0.2997 | 0.1547 | 0.1618 | 0.1046 | 0.0825 |
| semantic, within-author whitened | 0.4164 | 0.3394 | 0.4048 | 0.3224 | 0.1846 |
| words, raw TF-IDF | 0.4963 | 0.3573 | 0.4404 | 0.3450 | 0.2247 |
| word SVD-1024, whitened | 0.5426 | 0.3408 | 0.4250 | 0.4218 | 0.2268 |

Nearest song minus prototype: −0.142 [−0.151, −0.133], −0.075 [−0.083, −0.067], −0.143
[−0.152, −0.134] and −0.207 [−0.216, −0.199]. By the rule (both the nearest song and the
size-matched nearest song must beat the prototype with intervals clear of zero) the prototype
stands in all four spaces. A label is closer to one centre than to a set of separable styles (but see the attention family
below, where a query-weighted mixture beats the centre); in the raw semantic space the nearest song is a topic neighbour. After
whitening the three best components come within 0.01 of the prototype (−0.010 [−0.017,
−0.003]): whitening is what makes the centre findable from few instances.

### Between a centre and a cloud: attention over a label's songs (`attention_exemplar.json`, `src/attention_exemplar_v3.py`)

The fixed exemplar rules above lost to the prototype; they are the ends of a family. Here a
query attends to each remaining song of a label with weight w_s·exp(β·cos(q, x_s)) (w_s the
protocol's component weight) and the label is scored by cosine with the attended profile. β = 0
is exactly the published prototype (checked against the protocol's scorer, gap 9e-16 dense,
4e-7 sparse, and reproducing every published MRR); as β grows the profile collapses onto the
query's nearest song of the label. β for each test fold is the grid value with the best MRR on
the other four folds' queries. Rule, fixed before the run: attention improves on the prototype
in a space if the fold-selected system minus the prototype is positive with the interval clear
of zero. The vectorised scorer equals a brute-force loop (gap ≤ 6e-16).

| space | β 0 (prototype) | 1 | 2 | 5 | 10 | 20 | 50 | 100 | β chosen | selected | selected − prototype |
|---|---|---|---|---|---|---|---|---|---|---|---|
| semantic, raw | 0.2997 | 0.3061 | 0.3138 | 0.3351 | 0.3557 | 0.3569 | 0.3095 | 0.2331 | 20 | 0.3569 | +0.058 [+0.051, +0.065] |
| semantic, within-label whitened | 0.4164 | 0.4289 | 0.4355 | 0.4496 | 0.4484 | 0.4357 | 0.3940 | 0.3709 | 5, 10 | 0.4481 | +0.034 [+0.029, +0.038] |
| jieba words | 0.4963 | 0.4992 | 0.5011 | 0.5047 | 0.5093 | 0.5139 | 0.4952 | 0.3611 | 20 | 0.5139 | +0.017 [+0.013, +0.021] |
| character 2–5-grams | 0.4266 | 0.4302 | 0.4333 | 0.4404 | 0.4436 | 0.4391 | 0.3997 | 0.3061 | 10 | 0.4436 | +0.017 [+0.013, +0.020] |
| word SVD-1024, whitened | 0.5426 | 0.5457 | 0.5456 | 0.5414 | 0.5209 | 0.5004 | 0.4431 | 0.3968 | 1, 2 | 0.5450 | +0.002 [+0.000, +0.004] |

Reading: attention improves on the prototype in all five spaces. In every space MRR rises from
β = 0 to an interior maximum and falls toward the nearest-song end, and the five folds choose
nearly the same β, so the optimum is a property of the space, not of a fold. A credited label is
identified best neither as one average nor as its nearest song, but as a mixture weighted toward
the songs that resemble the query. The gain is largest in the raw semantic space (+0.058),
where attention to a label's songs close in content to the query partly substitutes for
whitening; after whitening it is +0.034; in the surface spaces +0.017; in the whitened word SVD
+0.002. This is the one-parameter, unlearned form of attention pooling over a set; a learned
aggregator is the natural next step.

### Each label's own scatter: label-specific covariance (`label_specific_covariance.json`, `src/label_specific_covariance_v3.py`)

PLDA and the two-covariance model assume one within-label covariance for every label and lost to
the cosine prototype; the whitening-directions analysis showed labels scatter along their own
directions. A hierarchical model lets each label keep its own covariance, shrunk toward the
pooled one because a label has few songs (regularised discriminant analysis): Σ_l = λσ²I +
(1 − λ)S_l in the within-label whitened spaces, σ² the pooled within-label variance of the
training folds, μ_l and S_l the weighted mean and covariance of the label's songs outside the
query's leakage group, and the label scored by the Gaussian log-likelihood of the query. λ = 1
is one shared isotropic model (Euclidean distance to the label mean). λ is chosen per fold on
the other folds' queries. The computation is exact through the n_l × n_l Gram matrix; it equals
the explicit 1,024 × 1,024 computation (relative gap 4e-14), and the cosine prototype reproduces 0.4164 and
0.5426. Rule, fixed before the run: label-specific covariance helps if the selected λ minus
λ = 1 is positive with the interval clear of zero.

| space | cosine prototype | λ 1 (shared) | 0.9 | 0.7 | 0.5 | 0.3 | 0.1 | λ chosen | selected − shared | selected − cosine prototype |
|---|---|---|---|---|---|---|---|---|---|---|
| semantic, within-label whitened | 0.4164 | 0.4028 | 0.4272 | 0.4238 | 0.4192 | 0.4116 | 0.3970 | 0.9 | +0.025 [+0.019, +0.031] | +0.015 [+0.009, +0.021] |
| word SVD-1024, whitened | 0.5426 | 0.5429 | 0.5187 | 0.5084 | 0.5036 | 0.4973 | 0.4863 | 1 | +0.000 [+0.000, +0.000] | -0.000 [-0.004, +0.004] |

Readings: in the whitened semantic space label-specific covariance helps, and with λ = 0.9 in
every fold it is the first generative model in this study to beat the cosine prototype (PLDA
lost by 0.021). In the whitened word space a shared covariance is enough: λ = 1 in every fold,
level with the cosine prototype. In the semantic space each label's own directions of variation
carry identity beyond its mean; in the word space, after whitening, they do not.

**Label size** (`src/label_size_calibration_v3.py`). The exemplar run's breakdown by label size
showed that the prototype's word-over-semantic lead is not uniform. Under the protocol's
scorer, by songs per label (paired group bootstrap within the band):

| songs per label (labels, queries) | raw words | raw semantic | words − semantic | whitened word SVD | whitened semantic | words − semantic |
|---|---|---|---|---|---|---|
| 5–9 (19, 149) | 0.096 | 0.160 | −0.064 [−0.116, −0.014] | 0.325 | 0.340 | −0.015 [−0.074, +0.043] |
| 10–19 (33, 477) | 0.274 | 0.281 | −0.007 [−0.042, +0.029] | 0.453 | 0.415 | +0.038 [+0.005, +0.071] |
| 20–49 (171, 6,356) | 0.529 | 0.301 | +0.228 [+0.217, +0.238] | 0.557 | 0.414 | +0.143 [+0.132, +0.154] |
| 50 or more (3, 238) | 0.440 | 0.402 | +0.038 [−0.084, +0.158] | 0.556 | 0.507 | +0.049 [−0.054, +0.151] |

The cause is in the scorer. The prototype divides a query's dot product by the profile's norm,
and the norm of a mean of n unit vectors carries sampling noise: ||m||² = ||μ||² + s²/n, with
s² the within-label variance of one song. On the training folds s² is 0.36 in the raw semantic
space and 1.00 in the word space, whose sparse unit rows barely overlap, so a small label's word
profile is inflated far more than its semantic profile and its scores deflated accordingly. Two
scorers from the speaker-recognition back-end remove the dependence without a tuned parameter:
Z-normalisation, which standardises each label's scores by the impostor scores of training-fold
songs of other labels, and a noise-corrected prototype that divides by
sqrt(max(||m||² − s²/n, ||m||²/4)) instead of ||m||. The floor binds for no query–label pair in
the raw semantic space, 9% of pairs in the raw word space, 6–9% in the whitened semantic space
and 2–3% in the whitened word SVD. Rule, fixed before the run: an ordering is size-robust under
a scorer if the contrast is positive with the interval clear of zero in every band with at least
ten labels and one hundred queries (the three-label band is reported but does not count).

| scorer | raw words | raw semantic | whitened word SVD | whitened semantic | raw words − semantic | whitened words − semantic |
|---|---|---|---|---|---|---|
| prototype (the protocol) | 0.4963 | 0.2997 | 0.5426 | 0.4164 | size-dependent: fails at 5–9 and 10–19 | size-dependent: fails at 5–9 |
| Z-normalised | 0.4868 | 0.2100 | 0.5577 | 0.4144 | size-robust: +0.206 [+0.135, +0.278], +0.230, +0.283 | size-dependent: +0.004 [−0.058, +0.066] at 5–9, +0.032 [−0.003, +0.066] at 10–19 |
| noise-corrected | 0.5394 | 0.2635 | 0.5291 | 0.3902 | size-dependent: +0.029 [−0.045, +0.102] at 5–9, then +0.203, +0.285 | size-robust: +0.147 [+0.069, +0.225], +0.061, +0.148 |

Under Z-normalisation the raw word space identifies labels of every size alike (0.539, 0.551,
0.476 and 0.606 across the four bands), while the raw semantic space loses 0.092 [0.086, 0.098]
overall: its 20–49-song band falls from 0.301 to 0.193 as its small bands rise from 0.160 and
0.281 to 0.333 and 0.321, so part of the raw semantic score under the prototype is a
large-label advantage (averaged profiles sit nearer the centre of an anisotropic space and
score high against everything). Whitening removes that advantage on its own: Z-normalisation
moves the whitened spaces by −0.002 and +0.008. The noise-corrected prototype raises the raw
word space by +0.034 [+0.027, +0.041] to 0.539, the sampling inflation of sparse profile norms
having held it down, and lowers every other space.

Reading. The protocol's prototype scorer disadvantages labels with few songs, most in sparse
spaces. For the 52 labels with fewer than twenty songs (626 queries) the published raw word
lead does not hold under it, and at five to nine songs the raw semantic space leads. Under a
calibrated scorer the raw word lead holds in every band (Z-normalisation) or in every band but
the smallest (noise-corrected); the whitened word lead among small labels is established under
one calibration and not the other. Both calibrations leave the whitened spaces nearly where
they were. The headline ordering is therefore a result for labels with twenty songs or more
under the protocol's own scorer, and a result for all sizes only under calibrated scoring; the
paper should carry a label-size panel and a label-macro estimand beside the query-weighted one.
Both calibrations were added after the exemplar breakdown had been seen, with their reading rule
fixed before they were run; which of the two to headline is not pre-specified, and both are
reported.

Added 2026-09-21, after the classifier baseline put characters ahead of words (an error, corrected on
2026-12-30: words lead there too), and run before it was read: the character space joins the calibration. Character MRR under the prototype,
Z-normalisation and the noise-corrected prototype: 0.4266, 0.3266 and 0.4591. Words minus
characters by songs per label:

| songs per label | prototype | Z-normalised | noise-corrected |
|---|---|---|---|
| 5–9 | -0.017 [-0.044, +0.009] | +0.204 [+0.139, +0.266] | +0.041 [-0.006, +0.090] |
| 10–19 | +0.013 [-0.011, +0.037] | +0.128 [+0.099, +0.158] | +0.033 [+0.007, +0.060] |
| 20–49 | +0.077 [+0.070, +0.085] | +0.161 [+0.153, +0.169] | +0.087 [+0.080, +0.095] |
| 50 or more (3 labels) | +0.071 [+0.008, +0.138] | +0.201 [+0.138, +0.269] | +0.095 [+0.022, +0.167] |

By the rule, words over characters is size-dependent; fails in bands ['5-9', '10-19'] under the prototype,
size-robust under Z-normalisation and size-dependent; fails in bands ['5-9'] under the noise-corrected
prototype. Every profile-based scorer, calibrated or not, puts words ahead where labels have
twenty songs or more; a trained classifier puts words ahead as well (corrected 2026-12-30).

## Chunk-level replication (`chunk_level_replication.json`)

At the chunk level (23,848 chunks, each scored on its own): semantic 0.1876, characters
0.2593, words 0.2960, fusion 0.3012; the ordering holds and the song mean of the chunk
scores recovers 0.2509 / 0.3462 / 0.3948.

## Label-permutation null (`label_permutation_null.json`)

Ten permutations of the label column: semantic 0.032–0.035, characters 0.035–0.040, words
0.036–0.040, against 0.2997 / 0.4266 / 0.4963 observed and a prior of 0.019.

## Semantic arm of the neutralisation test (`semantic_neutralisation.json`)

BGE-M3 vectors of the catalogue-stripped v3 text against the original: none 0.2917 vs
0.2997 (−0.008 [−0.011, −0.004]); total whitening 0.3853 vs 0.3996 (−0.014);
within-author whitening 0.4037 vs 0.4164 (−0.013). The identity the semantic model keeps
is not the names.

## Two-covariance model, assumption ablation (`two_covariance_ablation.json`)

The model predicts the ordering of transforms and roughly twice their size. Four arms
resample songs as label mean + residual, each component either Gaussian (from the fitted
covariances) or the real vectors reassigned across labels:

| arm | none | total whitening | within-author whitening |
|---|---|---|---|
| observed | 0.2997 | 0.3996 | 0.4164 |
| Gaussian means + Gaussian residuals | 0.632 | 0.999 | 1.000 |
| real means + Gaussian residuals | 0.629 | 0.993 | 0.993 |
| Gaussian means + real residuals | 0.621 | 0.971 | 0.993 |
| real means + real residuals, reassigned across labels | 0.595 | 0.944 | 0.949 |

No arm meets the observed value, so the error is in neither marginal. What every arm still
assumes is that a song's residual is exchangeable across labels; reassigning real residuals
to random labels is what all four share, and it doubles the MRR.

## What whitening presses, and label-specific scatter (`whitening_directions.json`)

**The pressed directions are topic and register.** The top eight eigenvectors of the
within-label covariance of BGE-M3 song vectors, with the jieba words (document frequency
≥ 50 songs) whose TF-IDF weight correlates most with a song's coordinate:

| direction | within-variance share | between share along it | one end | other end |
|---|---|---|---|---|
| 1 | 4.5% | 0.25 | 却 爱 回忆 你 离开 | 你们 说唱 兄弟 老子 他们 rapper |
| 2 | 2.5% | 0.15 | 啊 天下 江湖 天地 儿 剑 | i me you my |
| 3 | 2.2% | 0.31 | 人 也 是 自己 了 的 | i you me my the it |
| 4 | 2.0% | 0.21 | 天地 江湖 家乡 与 山河 天下 | i me 自己 他们 you |
| 5 | 1.6% | 0.20 | the to 世界 自己 梦想 | 你 说 爱 你 的 |
| 6 | 1.4% | 0.18 | 钱 他 她 买 吃 了 | 你 的 英雄 flow 说唱 |
| 7 | 1.3% | 0.15 | 钱 money 每天 烦恼 买 | 被 却 cypher 谁 了 |
| 8 | 1.2% | 0.14 | 说唱 自己 梦想 生活 音乐 | like 杀 my 地狱 敌人 |

Love song vs. braggadocio, wuxia register vs. English, Chinese vs. English, money vs.
solitude, aspiration vs. violence. Along them 69–86% of the variance is within-label,
against 90.6% over the whole space: these axes carry somewhat more label information than
average — some rappers favour a register — and whitening gives that up for the identity
in the small directions. On 1.2.0 direction 6 ended in production-credit residue; the
1.3.0 cleaning was written from that observation and the residue axis is gone.

**Label scatter is direction-specific.** For the 189 labels with ≥ 15 songs, the leading
SVD direction of each label's own residuals; the null reassigns the real residuals to
random labels (the two-covariance model's assumption), 20 draws:

| | observed | null (mean ± sd) |
|---|---|---|
| median \|cos\| between labels' leading directions | 0.271 | 0.456 ± 0.010 |
| share of a label's residual variance in the pooled top-10 directions | 0.193 | 0.192 ± 0.0005 |
| share in the label's own top-10 directions | 0.553 | 0.514 ± 0.0006 |

The directions along which a rapper's songs vary are the rapper's own; the pooled
covariance explains a real label's scatter no better than a random one's.

## PLDA scoring against whitened cosine (`plda_scoring.json`)

| scorer | MRR | R@1 | R@10 |
|---|---|---|---|
| cosine (reference) | 0.2997 | 0.2019 | 0.4911 |
| within-label whitening, cosine | **0.4164** | 0.3179 | 0.6026 |
| PLDA, simultaneously diagonalised | 0.3926 | 0.2974 | 0.5747 |
| PLDA, both covariances diagonal | 0.2961 | 0.1994 | 0.4889 |
| PLDA with a label-specific within scale | 0.2817 | 0.2061 | 0.4217 |

PLDA − cosine +0.095; PLDA − whitened cosine −0.021 [−0.026, −0.016]; diagonal − PLDA
−0.098; label-scale − PLDA −0.110. The between-label signal lives in about 166 of 1,024
whitened dimensions. The model's own scorer does not reach the heuristic, the independence
assumption alone costs the whole gain, and a per-label scale makes it worse: labels differ
in the directions of their scatter, not its size (measured above).

## Does 'not names' depend on NER recall? (`candidate_union_neutralisation.json`)

| stripped from the word space | surfaces | share of text | MRR | vs words |
|---|---|---|---|---|
| nothing | — | — | 0.4963 | — |
| the reviewed catalogue | 605 | 2.0% | 0.4881 | −0.008 [−0.011, −0.006] |
| + every proposed named surface in ≤ 2% of songs (could be names) | 5,419 | 5.4% | 0.4743 | −0.022 [−0.026, −0.019] |
| only proposed named surfaces in > 2% of songs (ordinary words) | 514 | 14.2% | 0.4766 | −0.020 |
| every proposed named surface | 5,915 | 16.8% | 0.4603 | −0.036 |
| + every proposed rap-culture term | 8,132 | 17.4% | 0.4583 | −0.038; terms alone −0.002 [−0.004, −0.000] |

Removing every name-shaped surface the NER ever considered — nine times the catalogue —
costs two points of fifty; what neither NER arm ever saw lives in the rare quartile, which
carries nothing. The finding does not rest on NER recall.

## One language model per label (`ngram_language_model_attribution.json`)

Interpolated character n-gram models per label (orders 1–5, fixed weights, add-0.5 unigram
floor, 1.1 M five-grams), the query scored by mean log-probability per character with its
leakage group subtracted: orders 1–3 0.3773, orders 1–5 0.3928 (R@1 0.297, R@10 0.575),
against 0.4266 for character TF-IDF (−0.033 [−0.041, −0.025]) and 0.4963 for words
(−0.104). The generative model class does not close the gap; the word space's lead is not
an artefact of TF-IDF weighting.

## A purpose-built style embedding as a fourth space (`style_embedding_space.json`)

mStyleDistance (xlm-roberta-base trained on GPT-4 sentence pairs that keep content and
change one of forty style features, Simplified Chinese among its nine languages; pinned
release `d66ed25e`; never trained on lyrics):

| space | MRR | R@1 | R@10 |
|---|---|---|---|
| style, cosine | 0.0536 | 0.0150 | 0.1119 |
| style, within-label whitening | 0.2073 | 0.1248 | 0.3720 |
| semantic, within-label whitening | 0.4164 | 0.3179 | 0.6026 |
| words | 0.4963 | 0.4029 | 0.6715 |
| whitened style + words | 0.4120 | | |
| whitened semantic + words | 0.5371 | | |
| whitened style + whitened semantic + words | 0.5178 | | |

Whitened style − whitened semantic −0.208 [−0.219, −0.197]; adding the style space to the
semantic + words fusion −0.022 [−0.028, −0.016]. The model covers Chinese, so language is
not the reason; its own authorship-verification scores are modest by design (ROC-AUC
0.60–0.73 on PAN languages), and its forty features are generic sentence-level dimensions.
Within those limits: the generic style dimensions such embeddings encode are not what
identifies a rapper.

## Regional variety inside the common-word signal (`dialect_marker_identity.json`)

A hand-compiled catalogue of function words, particles and pronouns for seven varieties
(published in the JSON) marks 0.55% of word tokens; 28 of 226 labels lean to a variety by
the rule in the file (16 Southwestern Mandarin, 6 Cantonese, 3 Northeastern, 3 Beijing).
Removing every marker token from the word space: 0.4957 vs 0.4963 (−0.001 [−0.002,
+0.001]); markers alone undefined. Among the word space's wrong top-1 answers whose true
label leans to a variety, the wrong label leans to the same variety 26.1% of the time
against 4.9% if wrong labels were random (×5.4); with every marker token removed, 24.7%
against 4.8% (×5.1). Per label, leaving any one out keeps the enrichment between 4.8× and
5.3×, but one variety carries it: the sixteen Southwestern Mandarin labels are confused with
each other 27–71% of the time in most cases, while the Cantonese, Northeastern and Beijing
labels (3–6 each) sit near zero. The regional variety is carried by the broad distribution
of ordinary words, not by a shortlist of dialect words; part of the common-word identity is
a shared language variety, established for the largest regional scene in the corpus and
open for the others. The lean is derived from the text alone, never from biography.

## Identity among content rivals (`content_rival_test.json`)

For each query the frozen semantic space names the K labels closest to it in content; every
space ranks the true label within that set. The frozen space's own row is a function of its
full rank and is the floor, not a test.

| space | all 226 labels | among 5 rivals (chance 0.408) | among 10 (0.275) | among 25 (0.148) |
|---|---|---|---|---|
| frozen semantic (defines the rivals) | 0.2997 | 0.3716 | 0.3296 | 0.3069 |
| semantic, within-label whitening | 0.4164 | 0.5897 | 0.5305 | 0.4755 |
| character 2–5-grams | 0.4266 | 0.6308 | 0.5593 | 0.4898 |
| jieba words | **0.4963** | **0.6765** | **0.6142** | 0.5530 |
| whitened semantic + words (fusion) | 0.5371 | 0.6571 | 0.6100 | **0.5677** |

Among 5 rivals: words − whitened semantic +0.095 [+0.086, +0.104]; words − characters
+0.048; fusion − words −0.023 [−0.030, −0.016]; among 25 rivals fusion − words +0.011
[+0.003, +0.018]. With subject held roughly constant the word space still names the label
first more than half the time; the fusion that wins over all labels loses to words alone
when every candidate shares the subject and wins again as candidates diversify: part of
what the semantic component contributes to identity is content.

**Correction, 2026-09-21.** These rivals are chosen by the semantic space, which handicaps the
semantic family. Under rivals chosen by word topics or by characters the whitened semantic space
leads the word space instead; see "Content rivals under other rival definitions" below. The
table stands as computed; the reading that the word space is the stronger one among content
rivals does not.

## Word choice against a language model's expectation (`lexical_choice_surprisal.json`)

A Chinese masked language model trained on standard written Mandarin and never on this
corpus (`hfl/chinese-roberta-wwm-ext`, pinned) scored how expected every word the rapper
used was, with the whole word masked and its lyric line as context: 3,670,476 scored word
instances, median 4.17 nats. Each arm rebuilds the word space from a subset of those
instances and scores it under the unchanged protocol. Arms use unigram word TF-IDF, because
an arm keeps word instances without their neighbours. A first, uncommitted pass used the
protocol's unigram-plus-bigram vectorizer, whose bigrams inside a band joined words that
were never adjacent; it was replaced before any number here was written. On all scored
words the unigram space gives 0.5126, above the protocol's unigram-plus-bigram 0.4963. That
is a sensitivity observation; the headline system is not re-chosen on it.

**Global bands.** Quartiles of surprisal, equal token mass each:

| band | nats | MRR | word types | median corpus frequency of its tokens | catalogue share |
|---|---|---|---|---|---|
| 1, most expected | 0.00–1.30 | 0.2007 | 11,080 | 12,981 | 0.2% |
| 2 | 1.30–4.17 | 0.2852 | 29,610 | 3,071 | 0.5% |
| 3 | 4.17–6.85 | 0.3232 | 63,975 | 415 | 1.5% |
| 4, least expected | 6.85–29.1 | 0.4541 | 90,396 | 129 | 2.6% |

Expected half 0.3182, unexpected half 0.5025: −0.184 [−0.193, −0.174]. Read alone this says
identity lives in surprising choices, but a band mixes two things: which words sit in it
(rare, long, Latin-script and name-like words are surprising wherever they occur) and how
each word is used. Four controls pull them apart.

| control | lower half | upper half | lower − upper | random halves of the same blocks |
|---|---|---|---|---|
| global halves | 0.3182 | 0.5025 | −0.184 [−0.193, −0.174] | — |
| catalogue surfaces removed | 0.3171 | 0.4942 | −0.176 [−0.186, −0.167] | — |
| within each word | 0.3767 | 0.4440 | −0.065 [−0.073, −0.057] | +0.003 [−0.005, +0.011] |
| within each word and line-context decile | 0.3731 | 0.4200 | −0.047 [−0.055, −0.039] | −0.002 [−0.010, +0.006] |
| the same with 20 strata | 0.3668 | 0.4150 | −0.048 [−0.056, −0.039] | +0.005 [−0.003, +0.013] |
| within each word, line-context decile and line position | 0.3670 | 0.4156 | −0.048 [−0.056, −0.041] | +0.000 [−0.008, +0.008] |

- **Names do not carry it.** Removing the 605 reviewed catalogue surfaces moves the halves by
  less than 0.01.
- **Most of the global gap is vocabulary.** Split within each word, so both halves hold the
  same 62,413 words at the same frequencies, the gap falls from 0.184 to 0.065. The within-word
  quartiles still rise in order: 0.2578, 0.2981, 0.3130, 0.3415 (fourth − first +0.083
  [+0.074, +0.092]).
- **Part of the within-word gap is the line, not the word.** A word's surprising uses sat in
  more unusual lines (mean surprisal of the other words of the line 4.88 against 3.93 nats).
  Splitting inside deciles of that line context balances it (4.41 against 4.36) and leaves
  −0.047; twenty strata give the same.
- **Not the rhyme slot.** After the line-context split, the surprising uses still sat at a
  line's end more often (14.1% against 11.3%), where the model has no context to the right.
  Splitting inside line position as well balances that (11.3% both) and leaves −0.048.
- **Not document length.** Both stratified halves give a median song 202–203 tokens, and 30
  and 31 songs have fewer than 20.
- **Not a few rappers, and not dialect** (`who_carries_the_within_word_gap`, strictest split,
  upper minus lower). Of the 174 labels with at least 20 queries, 74% gain, median +0.049.
  Leaving any one label out keeps the gap between +0.047 and +0.049. By the variety a
  label's lyrics lean to (the rule of the dialect experiment, which reproduces its published
  counts): without the 16 Southwestern Mandarin labels +0.048 [+0.040, +0.056]; the 198
  labels leaning to no variety alone +0.046 [+0.038, +0.055].
- **Real, but not a free feature** (`usage_tagged_words`). On the same split, every word
  instance was also written as a token tagged with its half. Tagged by usage beats the same
  tagging by the random coin, +0.011 [+0.007, +0.015], so the tags carry information. Added
  beside the plain words, usage tags beat random tags by only +0.003 [+0.001, +0.006]. Any
  tagging thins the counts, and the plain words stay ahead of both (words 0.4915, words
  plus usage tags 0.4682).

Reading, at the tier it supports: the same word, at the same frequency and in an equally
unusual line, identifies the rapper better in the uses a standard-Mandarin model expects
least. That is a within-word effect of about 0.05 MRR between halves, spread across most
rappers, on top of a larger effect of which words a rapper uses; it says where in a word's
uses identity concentrates, and adds almost nothing once the word counts are known. What it
is not yet: a claim about intent or
creativity. The model's expectation is standard written Mandarin's, so "unexpected" means
unexpected for that register, and the context is one line.

## Identity at every layer of BGE-M3 (`layerwise_identity_probe.json`)

Every semantic number above reads one vector: the final layer's [CLS] state, which BGE-M3
was trained to make useful for retrieval by meaning. Probing work on BERT-style encoders
puts surface and lexical information low in the stack and more abstract information higher
(Jawahar, Sagot and Seddah 2019; Tenney, Das and Pavlick 2019). So the script was written
with a prediction: if identity here is word use, it should be most readable low in the
stack and fade toward the retrieval head. The pinned checkpoint was run once over every
chunk with all 25 hidden states, keeping each layer's [CLS] state and its attention-masked
token mean, and every layer was scored under the unchanged protocol, raw and after
within-author whitening cross-fitted over the five folds. Two checks come first. The final
[CLS], normalised, matches the recorded embedding run chunk by chunk (minimum cosine 0.9996,
none below 0.999). Scored, it reproduces the recorded MRRs (0.2998 against 0.2997, and
0.4164 against 0.4164).

| layer | [CLS] cosine | [CLS] whitened | mean-pooled cosine | mean-pooled whitened | mean cosine of random chunk pairs, [CLS] / mean |
|---|---|---|---|---|---|
| 0 | 0.0244 | 0.0244 | 0.1256 | 0.3621 | 1.000 / 0.694 |
| 4 | 0.1242 | 0.3478 | 0.1493 | 0.3795 | 0.991 / 0.930 |
| 8 | 0.1003 | 0.3354 | 0.1267 | 0.3883 | 0.986 / 0.945 |
| 12 | 0.0949 | 0.3454 | 0.1130 | 0.3806 | 0.982 / 0.907 |
| 16 | 0.0747 | 0.3370 | 0.1031 | 0.3427 | 0.982 / 0.859 |
| 18 | 0.0676 | 0.2711 | 0.0894 | 0.3313 | 0.969 / 0.838 |
| 20 | 0.1522 | 0.2904 | 0.0804 | 0.3331 | 0.977 / 0.846 |
| 22 | 0.2459 | 0.3741 | 0.0832 | 0.3624 | 0.876 / 0.892 |
| 23 | 0.2799 | 0.4061 | 0.1268 | 0.3643 | 0.706 / 0.905 |
| 24 | **0.2998** | **0.4164** | 0.2075 | 0.4013 | 0.496 / 0.719 |

Every other layer and pooling is below the final [CLS] under the same transform, each
interval excluding zero. The closest is the final layer's token mean after whitening,
−0.016 [−0.023, −0.010]. The best lower layer is the token mean at layer 8, −0.028
[−0.037, −0.018]. Both poolings dip between layers 16 and 20.

The prediction failed. Read by a linear map, BGE-M3 holds the most label identity at the
output it was trained to produce, not below it. Layer 0's token mean is a dense bag of
subword embeddings and whitens to 0.362, while a 1,024-dimensional SVD of the word TF-IDF
space whitens to 0.548. So the distance between the semantic encoder and the word space
is not a matter of which layer is read, and not of vector width. What the final layer does
is hide what it holds: its raw cosine is 0.30, and whitening lifts it to 0.42.

Limits: one encoder, a linear readout, and chunk vectors averaged into songs. The hidden
states are stored in float16, which limits the nearly constant [CLS] states of layers 0–2
and not the token means. The [CLS] state of a lower layer is not yet a summary of the
chunk, so for "low in the stack" the token mean is the fair reading.

**A second encoder** (`layerwise_identity_probe_chinese_roberta_wwm_ext.json`):
`hfl/chinese-roberta-wwm-ext`, a Chinese BERT-base trained only as a masked language model,
never for retrieval. It reads at most 512 tokens, which truncates 4,773 chunks. It has no
recorded run, so neither check applies, and its contrasts are against its own final token
mean.

| layer | [CLS] whitened | mean-pooled cosine | mean-pooled whitened |
|---|---|---|---|
| 0 | 0.0244 | 0.1291 | 0.3564 |
| 3 | 0.3407 | 0.1285 | 0.3665 |
| 6 | 0.3514 | 0.1143 | 0.3651 |
| 9 | 0.3652 | 0.1373 | 0.3637 |
| 12 | 0.3634 | 0.1957 | **0.3744** |

Its whitened curve is nearly flat. Every layer's token mean lies between 0.356 and 0.374,
the final layer is the highest, and layers 4, 5, 8 and 11 are inside its interval. So the
prediction fails for an encoder never trained for retrieval as well: identity is about
equally readable by a linear map at every depth, and across these two encoders a whitened
token mean stays between 0.33 and 0.40. What BGE-M3 adds is its final [CLS] summary, 0.416
after whitening.

**A second retrieval encoder** (`layerwise_identity_probe_gte_large_zh.json`):
`thenlper/gte-large-zh`, a BERT-large trained for Chinese retrieval (Alibaba's GTE), read
officially as the final [CLS] state, normalised; its 512-token limit truncates 4,773 chunks.
It has no recorded run, so stage 1 checks its final [CLS] against the model's own
sentence-transformers pipeline on 64 seeded chunks: minimum cosine 0.9998, none below 0.999.
Contrasts are against its final [CLS].

| layer | [CLS] cosine | [CLS] whitened | mean-pooled cosine | mean-pooled whitened |
|---|---|---|---|---|
| 0 | 0.0244 | 0.0244 | 0.0864 | 0.3383 |
| 4 | 0.1569 | 0.3180 | 0.1596 | 0.3363 |
| 8 | 0.1875 | 0.3329 | 0.1547 | 0.3422 |
| 12 | 0.1872 | 0.3303 | 0.1573 | 0.3552 |
| 14 | 0.1782 | 0.3287 | 0.1571 | **0.3597** |
| 18 | 0.1317 | 0.3307 | 0.1157 | 0.2986 |
| 22 | 0.2039 | 0.3146 | 0.1219 | 0.2880 |
| 24 | **0.2270** | 0.3117 | 0.1636 | 0.2956 |

Here the curve has the shape the prediction expected. The official reading whitens to 0.312,
and most of the other readings beat it with intervals clear of zero: the token mean of layer
14 by +0.047 [+0.037, +0.056], the [CLS] of layer 17 by +0.031 [+0.022, +0.039], layer 0's
token mean by +0.026 [+0.016, +0.036]. The token means fall from layer 14 to the top (0.360
to 0.296): in this encoder the retrieval head is where the least identity is readable.

Across the three encoders, then. Raw cosine is low everywhere, never above 0.30 at any layer
of any model against 0.496 for the words. Within-author whitening lifts every reading, by
+0.12 for BGE-M3's final [CLS] and +0.09 for gte's. Where in the stack identity is most
readable is a property of the encoder, not of encoders: BGE-M3 holds the most at its
retrieval head, gte-large-zh holds the most in its middle token means and the least at its
head, and the masked-LM-only model is flat. So the earlier sentence that an encoder holds the
most identity "at the output it was trained to produce" is true of BGE-M3 and false of gte.
BGE-M3 is the stronger identity encoder at every reading (best whitened 0.416 against
0.360), and the word space whitened at the same width stays ahead of all three (0.548).
Limits: linear readouts, song means of chunk vectors, float16 stores, and two of the three
encoders truncate 4,773 chunks at 512 tokens.

## Contrastive fine-tuning, fold 0 (`identity_encoder_fold0*.json`, `identity_encoder_analysis_fold0*.json`)

**Baseline** (`identity_encoder_fold0.json`): LoRA on BGE-M3, eight anchors a step, a positive
from another leakage group, two content-controlled hard negatives per anchor, label strings
masked, lr 2e-4, two epochs (3,828 steps). Scored on the test fold (1,187 queries) and on the
34 labels never trained on (1,041 queries); whitening is fitted on the training folds.

| system | test fold | unseen labels |
|---|---|---|
| frozen BGE-M3, masked text | 0.2947 | 0.2419 |
| fine-tuned | 0.2565 | 0.1777 |
| frozen + within-author whitening | 0.4013 | 0.3361 |
| fine-tuned + within-author whitening | 0.4133 | 0.3365 |
| words | 0.5145 | 0.4233 |
| fine-tuned fused with words | 0.5198 | 0.4112 |

| contrast | test fold | unseen labels |
|---|---|---|
| fine-tuned − frozen | −0.041 [−0.061, −0.020] | −0.065 [−0.085, −0.045] |
| whitened fine-tuned − whitened frozen | +0.014 [−0.010, +0.036] | +0.002 [−0.019, +0.025] |
| fine-tuned fused with words − words | +0.006 [−0.005, +0.018] | −0.014 [−0.026, −0.001] |

The chunk vectors show what training did. The frozen space has a mean pairwise cosine of
0.495 and a participation ratio of 132; the tuned space 0.800 and 26, and a chunk's median
cosine to its own frozen vector is 0.62. Training moved the space a long way and narrowed
it, and after whitening it holds what the whitened frozen space already held.

Reading, and its limit: with eight anchors a step, contrastive fine-tuning added nothing
detectable beyond a within-author whitening of the frozen encoder, and on unseen labels its
raw space made the word space slightly worse (the whitened fusions are in the GradCache
table below). That is a result about this configuration, not proof
that fine-tuning cannot help; batch size is the obvious untested variable (below). The 1.2.0
run's whitened lead (0.4189 vs 0.3839) does not replicate on 1.3.0. Fold-level numbers are
not paired across builds: a group's fold is drawn over the sorted group list, seven groups
left the corpus, and the 1.2.0 test fold had 1,205 queries.

**Momentum queue** (`identity_encoder_fold0_moco.json`): a 4,096-vector queue filled by an
exponential moving average of the LoRA weights (m 0.999), lr 5e-5. Test fold 0.1331, unseen
labels 0.0882; whitened 0.3091 and 0.2499, 0.090 and 0.081 below the whitened frozen space.
Its vectors have a mean pairwise cosine of 0.941 and a participation ratio of 7.0, and a
chunk's median cosine to its frozen vector is 0.20: a dimensional collapse. The training
guard missed it because it read the mean cosine of 32 vectors in train mode, which stayed
near 0.8. Review of the code then found the design flawed. MoCo compares each query with
keys that all come from the momentum encoder; here the positives came from the live encoder
and only the queue from the momentum encoder, so the loss could fall by moving live vectors
away from the queue. The learning rate also differed from the baseline by a factor of four.
The run therefore says nothing about whether more negatives help, and is kept only so the
failure stays on record, beside the earlier live-encoder queue that collapsed to one point
(`identity_encoder_fold0_queue4096.json`, 1.2.0). Fused with the words, its whitened space
falls 0.062 below the whitened frozen fusion on both scopes.

**Next, with its reading fixed before it runs.** Both queue designs are replaced by an exact
64-anchor batch (GradCache, Gao et al. 2021): every vector in the denominator comes from the
current encoder and the gradient is computed in chunks. Before launch the chunked gradient
was checked against the direct one on a 32-sequence batch in chunks of 12
(`identity_encoder_grad_cache_check_gradcache.json`): with dropout off the two losses agree
to six decimals and the gradients have cosine 0.99996 (relative difference 0.9%); with
dropout on, the second pass reproduces the first pass's vectors exactly. The run uses 64
anchors a step in chunks of 32, lr 2e-4 and two epochs as before (so about 480 steps), and
the trainer now records an eval-mode probe's participation ratio every 50 steps. The
decision rule: the fine-tuning line shows learned identity beyond linear whitening only if
the whitened fine-tuned space beats the whitened frozen space on the unseen labels with an
interval excluding zero. Otherwise the conclusion is that, within this compute budget,
contrastive adaptation adds nothing detectable beyond a linear whitening of the frozen space.

**Run-to-run variation, found while adding checkpoints.** The first GradCache launch was
stopped at step 250 of 480 and left no output, so the trainer now saves and resumes
(`--checkpoint-every`, `--resume`). Testing that on 20-step runs showed something that bears
on every fine-tuning number here: two identical, uninterrupted launches are not reproducible
on this GPU. After 20 steps their learned LoRA update (the `lora_B` matrices, which start at
zero) differed by 49% in relative norm, and Adam's first moment by 67%, with the data order
and every RNG state identical. A run stopped at step 10 and resumed differed from an
uninterrupted one by 42% and 61%, inside that spread, so resuming adds nothing beyond it. That
first test ran from scratch scripts; the check is now in the repo
(`tools/check_trainer_resume_v3.py`, report `identity_encoder_resume_check.json`), and its run
on 2026-09-14 gave 44% and 59% between two uninterrupted runs and 45% and 59% for the resumed
one, with the data order and every RNG state identical, and passed. The bootstrap intervals
above cover the sampling of queries, not the variation between training runs. One rule is therefore added before any GradCache result exists,
and it only makes the reading stricter: a pass on one launch counts only once a second launch
repeats it.

**First GradCache launch** (`identity_encoder_fold0_gradcache64.json`,
`identity_encoder_analysis_fold0_gradcache64.json`): 480 steps without interruption; the
largest change of a vector between the two GradCache passes was 0.0.

| system | 8 anchors, test fold | 8 anchors, unseen labels | 64 anchors, test fold | 64 anchors, unseen labels |
|---|---|---|---|---|
| frozen, masked text | 0.2947 | 0.2419 | 0.2947 | 0.2419 |
| fine-tuned | 0.2565 | 0.1777 | 0.2802 | 0.2066 |
| frozen + within-author whitening | 0.4013 | 0.3361 | 0.4013 | 0.3361 |
| fine-tuned + within-author whitening | 0.4133 | 0.3365 | 0.4412 | 0.3721 |
| words | 0.5145 | 0.4233 | 0.5145 | 0.4233 |
| whitened frozen fused with words | 0.5361 | 0.4546 | 0.5361 | 0.4546 |
| whitened fine-tuned fused with words | 0.5448 | 0.4577 | 0.5513 | 0.4767 |

| contrast | 8 anchors, test fold | 8 anchors, unseen labels | 64 anchors, test fold | 64 anchors, unseen labels |
|---|---|---|---|---|
| fine-tuned − frozen | −0.041 [−0.061, −0.020] | −0.065 [−0.085, −0.045] | −0.015 [−0.033, +0.004] | −0.035 [−0.052, −0.017] |
| whitened fine-tuned − whitened frozen | +0.014 [−0.010, +0.036] | +0.002 [−0.019, +0.025] | +0.041 [+0.020, +0.062] | +0.039 [+0.019, +0.060] |
| whitened fine-tuned with words − whitened frozen with words | +0.009 [−0.009, +0.027] | +0.005 [−0.013, +0.024] | +0.016 [+0.001, +0.032] | +0.024 [+0.006, +0.042] |
| whitened fine-tuned with words − words | +0.026 [+0.007, +0.044] | +0.034 [+0.014, +0.054] | +0.033 [+0.015, +0.050] | +0.052 [+0.033, +0.073] |

By the rule written before the run, this launch passes: the whitened tuned space beats the
whitened frozen space on the 34 unseen labels, +0.039 [+0.019, +0.060], and on the test fold,
+0.041. With eight anchors the same contrast was +0.002, so batch size was the variable that
mattered. The gain carries into the kind of system this project builds: fused with the
words, the whitened tuned space beats the whitened frozen space fused with the words, +0.024
[+0.006, +0.042] on unseen labels. Read raw, the tuned space is still below the frozen one
(−0.035 on unseen labels), so what it learned, like what the frozen space holds, has to be
read through the whitening. Its participation ratio is 40.6, against 26 for the 8-anchor run
and 132 for the frozen space; mean pairwise cosine 0.798; a chunk's median cosine to its
frozen vector 0.66.

**Second launch, another training seed** (`identity_encoder_fold0_gradcache64_seed2.json`,
`identity_encoder_analysis_fold0_gradcache64_seed2.json`): the same configuration with
`--train-seed 20260826`, which moves the LoRA initialisation, batch order and dropout and
leaves the folds, held-out labels and probe unchanged. The first launch used the project seed,
20260825, before the flag existed. The second was stopped once for a game and resumed from its
step-90 checkpoint, and its process was suspended by standby for eleven hours and continued;
neither changes what is computed.

| | seed 20260825 | seed 20260826 |
|---|---|---|
| fine-tuned, test fold / unseen labels | 0.2802 / 0.2066 | 0.2890 / 0.2177 |
| fine-tuned + within-author whitening | 0.4412 / 0.3721 | 0.4443 / 0.3841 |
| whitened fine-tuned fused with words | 0.5513 / 0.4767 | 0.5610 / 0.4891 |
| whitened fine-tuned − whitened frozen, unseen labels | +0.039 [+0.019, +0.060] | +0.050 [+0.031, +0.070] |
| the same, test fold | +0.041 [+0.020, +0.062] | +0.045 [+0.024, +0.066] |
| whitened fine-tuned with words − whitened frozen with words, unseen labels | +0.024 [+0.006, +0.042] | +0.037 [+0.021, +0.054] |
| whitened fine-tuned with words − words, unseen labels | +0.052 [+0.033, +0.073] | +0.066 [+0.044, +0.087] |
| participation ratio; mean pairwise cosine | 40.6; 0.798 | 47.0; 0.773 |

Both launches pass, so by both rules written before the results the reading holds. With a
64-anchor batch, contrastive fine-tuning learns label identity beyond what a within-author
whitening of the frozen encoder reveals; it transfers to labels never trained on; and fused
with the words it adds to them more than the whitened frozen space does. Linear whitening is
not the ceiling of the semantic encoder. The two launches differ by 0.011 on the main
unseen-label contrast, the first measure of run-to-run spread, well inside both intervals.
Limits: fold 0 only and two seeds. Raw cosine on the tuned space is still below the frozen
space (−0.025 on unseen labels for the second seed), so the learned identity, like the frozen
space's, is read through the whitening, and the word space alone stays ahead of the whitened
tuned space. The analysis first fused only raw spaces with the words, which is why the
baseline reading above spoke of the word space getting worse; the whitened fusions were added
and every fold-0 run rescored, with every earlier number unchanged.

**The other folds, one launch each** (`identity_encoder_fold{k}_gradcache64.json`,
`identity_encoder_analysis_fold{k}_gradcache64.json`, project seed, same configuration; the
34 held-out labels are the same in every fold, the test fold changes). Rows are added as
folds finish; the rule is the one above.

| fold | test queries | whitened tuned − whitened frozen, test | the same, unseen labels | whitened tuned with words − whitened frozen with words, unseen | whitened tuned with words − words, unseen | participation ratio |
|---|---|---|---|---|---|---|
| 0 | 1,187 | +0.041 [+0.020, +0.062] | +0.039 [+0.019, +0.060] | +0.024 [+0.006, +0.042] | +0.052 [+0.033, +0.073] | 40.6 |
| 0, seed 2 | 1,187 | +0.045 [+0.024, +0.066] | +0.050 [+0.031, +0.070] | +0.037 [+0.021, +0.054] | +0.066 [+0.044, +0.087] | 47.0 |
| 1 | 1,239 | +0.048 [+0.030, +0.067] | +0.030 [+0.012, +0.048] | +0.014 [−0.001, +0.030] | +0.039 [+0.018, +0.060] | 50.5 |
| 2 | 1,284 | +0.049 [+0.030, +0.066] | +0.020 [+0.003, +0.039] | +0.014 [−0.002, +0.032] | +0.040 [+0.019, +0.062] | 43.0 |
| 3 | 1,237 | +0.047 [+0.027, +0.066] | +0.028 [+0.008, +0.048] | +0.017 [−0.002, +0.036] | +0.047 [+0.026, +0.069] | 46.1 |
| 4 | 1,232 | +0.025 [+0.006, +0.043] | +0.029 [+0.011, +0.049] | +0.016 [−0.001, +0.033] | +0.036 [+0.015, +0.058] | 35.7 |

Fold 1 (stopped three times for a game and resumed from its checkpoints at steps 190, 280 and
420) passes the rule: +0.030 on the unseen labels with the interval clear of zero. Its
whitened fusion with the words beats the whitened frozen fusion on the test fold (+0.026
[+0.010, +0.042]) but on the unseen labels its interval touches zero (+0.014 [−0.001,
+0.030]); against the words alone it is clear (+0.039). Fold 2 (450 steps; resumed once from
step 30 after the machine went into standby) passes too, with the smallest unseen-label margin
so far, +0.020 [+0.003, +0.039]; its test-fold gain is as large as the others (+0.049), and
its fusion pattern is fold 1's (+0.021 [+0.007, +0.035] on the test fold, +0.014 [−0.002,
+0.032] on the unseen labels, +0.040 against the words alone). Fold 3 (474 steps, no
interruption) passes, +0.028 [+0.008, +0.048]; it is the first fold where the raw tuned space
is not below the frozen one on the test fold (+0.005 [−0.012, +0.022]), and the first where
the fusion gain over the whitened frozen fusion misses on the test fold as well (+0.015
[−0.001, +0.031]; unseen +0.017 [−0.002, +0.036]; against the words alone +0.047). Fold 4
(478 steps; resumed from checkpoints at steps 50, 130 and 370 after two stops for a game and
one for battery power) passes, +0.029 [+0.011, +0.049], with the smallest test-fold gain,
+0.025 [+0.006, +0.043].

All five folds pass the rule written before the first run: unseen-label gains of +0.020 to
+0.039 with one launch per fold (+0.050 on fold 0's second seed), test-fold gains of +0.025 to
+0.049. Pooled over the five test folds, so that each of the 6,179 songs of the 192 seen
labels is scored once as an out-of-fold query under the adapter that never saw its fold:

| pooled over the five test folds | MRR |
|---|---|
| frozen, masked text | 0.284 |
| fine-tuned | 0.273 |
| frozen + within-author whitening | 0.384 |
| fine-tuned + within-author whitening | 0.425 |
| words | 0.509 |
| whitened frozen fused with words | 0.523 |
| whitened fine-tuned fused with words | 0.543 |

The pooled numbers are query-weighted means of the per-fold values and carry no interval:
the folds are disjoint query sets scored under different adapters. The fusion gain over the
whitened frozen fusion is significant in fold 0 (both scopes, both seeds) and on the test
folds of 1, 2 and 4, and not on the unseen labels of folds 1 to 4 (+0.014 to +0.017, each
interval touching zero); against the words alone it is significant everywhere, +0.036 to
+0.066 on the unseen labels. Reading: with a 64-anchor batch, contrastive adaptation learns
identity beyond within-author whitening in every fold, and the learned part transfers to
labels never trained on. Fused with the words it beats the words alone everywhere and the
whitened frozen fusion on seen labels; on unseen labels that last margin is small and not
established. The raw tuned space stays below the frozen one in four folds of five.

**What the fine-tune learned, part A: description** (`finetune_learned_identity.json`,
`src/finetune_learned_identity_v3.py`). For each fold the tuned and frozen song vectors are
whitened on the fold's training songs; the whitened MRRs reproduce the analysis files in every
fold. The new part of the tuned space is what a ridge regression from the whitened frozen
vectors, fitted on the training songs, does not predict.

| over the five folds | test fold | unseen labels |
|---|---|---|
| R² of the whitened tuned vectors from the whitened frozen ones | 0.29–0.31 | 0.32–0.34 |
| MRR of the new part alone | 0.196–0.215 | 0.230–0.250 |
| MRR of random vectors, same protocol | 0.025–0.029 | 0.026–0.029 |
| linear CKA with the word TF-IDF space: frozen raw → tuned raw | 0.39–0.41 → 0.26–0.29 | 0.39 → 0.25–0.28 |
| linear CKA with the word space: frozen whitened → tuned whitened | 0.66–0.69 → 0.66–0.69, +0.004 to +0.008 each fold | 0.66–0.67 → 0.67–0.68, +0.007 to +0.010 each fold |

Among the 50 words most correlated with each of the six leading directions of the new part,
42–55% are English (Latin-script) tokens and 6–9% function words; for the whitened frozen space
the figures are 37–45% and 13–16%. The English share is higher and the function-word share lower
in every fold.

Reading, descriptive only. Fine-tuning reorganised the space (about a third of it linear in the
frozen one) and added identity that no linear map of the whitened frozen space supplies. Its
leading new directions lean toward English tokens. After whitening, its geometry is very slightly
closer to the word space; raw, it is further from it. None of this says what the added identity
rests on: correlation with English tokens is not dependence on them, which part B tests by masking.

A first version of part A removed from each space its ridge prediction from the word space and
compared what was left. It was dropped after one fold, before its result was used: a regression
from words to vectors fitted on songs of the same labels learns "this label's words, this
label's direction" and so strips seen-label identity whether or not the spaces share information
(fold 0: whitened frozen 0.401 → 0.143 on the test fold, 0.336 → 0.337 on unseen labels, at an
out-of-sample R² of 0.01).

A related methods note found while checking it: a word SVD fitted on the training songs only
projects out-of-sample queries onto directions of other songs, while label profiles are built
mostly from in-sample songs. In fold 0 that lowers the whitened word SVD on the test fold from
0.582 (SVD fitted on all songs, which uses no labels) to 0.561 (fitted on the training folds, as
in `word_space_probe.json`). The published word-SVD numbers are therefore conservative.

**What the fine-tune learned, part B: masking query words** (`finetune_cue_masking.json`,
`src/finetune_cue_masking_v3.py`). Each fold's query songs (its test-fold songs and the 1,041
songs of the 34 unseen labels) are re-encoded by the fold's adapter and by the same model with the
adapter disabled, with one kind of word replaced by the tokenizer's mask token: English tokens
(jieba words containing a Latin letter) or the 100 Han words found in the most songs. A control
replaces other words of the same chunk, chosen at random. Label profiles stay unmasked, and
whitening is fitted on the unmasked training songs. Dependence is the tuned model's advantage over
the frozen one under the control minus that advantage under masking the kind of word, with a group
bootstrap interval per fold. The rule, written before the first run: the advantage rests on a kind
of word if dependence clears zero in at least four of five folds, and does not if it fails to in at
least four.

Checks in every fold: 256 unmasked query chunks reproduce the saved vectors of both models (minimum
cosine 1.000); every masked encoding stored by an earlier run reproduces from the rebuilt texts on 64
chunks (minimum cosine 1.000); stage 2 rebuilds every masked text and matches stage 1's digests; the unmasked MRRs
equal the analysis files (gap 0.000).

The design grew four times, each step recorded in the script before the result it could affect:

1. After fold 0's word counts and before any masked MRR: English-dominated chunks have too few
   other words for a full control. The rule is also applied to the songs whose every chunk has a
   full control, and a reading is kept only when all songs and those songs agree.
2. After fold 0's result: a control can remove the advantage by itself, which leaves nothing for
   dependence to show. A reading other than "rests on" is marked uninformative unless the advantage
   under the control clears zero in at least four folds.
3. After folds 0–2 with the word-matched control, before any token-matched MRR: the masked words
   differ in length from their controls (table below). A control matched in model tokens was added,
   and an overall reading is stated only when the word- and token-matched controls agree.
4. After all five folds with those two, before any single-token MRR: every common Han word is one
   model token, so the token-matched control masks fewer words and places fewer mask tokens. A
   control of as many words drawn only from one-token words matches words, mask tokens and, for the
   common words, model tokens. A token-matched "rests on" is attributed to the words only if this
   control also gives an informative "rests on".

| per fold (7,051–8,060 query chunks) | words masked | model tokens | characters |
|---|---|---|---|
| English tokens | 182,191–192,226 (16%) | 224,391–236,686 | 668,386–706,716 |
| word-matched control | 154,767–163,301 | 191,559–202,548 | 235,715–248,383 |
| token-matched control | 153,201–163,763 | 189,355–202,360 | 232,970–248,199 |
| single-token control | 150,182–158,166 | 150,182–158,166 | 200,754–210,645 |
| 100 common Han words | 373,387–386,235 (33%) | 373,387–386,235 | 422,053–436,122 |
| word-matched control | 368,992–381,454 | 519,861–536,556 | 807,411–833,687 |
| token-matched control | 267,649–277,427 | 374,539–387,603 | 586,782–607,762 |
| single-token control | 336,868–347,887 | 336,868–347,887 | 665,271–685,792 |

English controls fall short of their target mostly in English-dominated chunks.

**Both encoders lean on English tokens.** Masking them lowers MRR more than masking the control
words, in every fold, under every control, for both models: on the test folds by +0.097 to +0.132
for the frozen encoder and +0.115 to +0.151 for the tuned one, on the unseen labels by +0.061 to
+0.079 and +0.056 to +0.102. Masking the common Han words lowers MRR no more than the single-token
control (frozen, test folds: −0.024 to −0.000), which removes about 1.6 times their characters.

**Dependence of the tuned advantage** (unmasked advantage +0.025 to +0.049 on the test folds,
+0.020 to +0.039 on the unseen labels):

| test folds | all songs: dependence, folds clear of zero | songs with a full control |
|---|---|---|
| English, word-matched | +0.011 to +0.033, 3 of 5 | +0.016 to +0.041, 4 of 5 (923–1,004 songs) |
| English, token-matched | +0.014 to +0.040, 2 of 5 | +0.020 to +0.043, 4 of 5 (914–989 songs) |
| English, single-token | +0.009 to +0.030, 2 of 5 | +0.022 to +0.029, 5 of 5 (880–959 songs) |
| common Han, word-matched | −0.002 to +0.008, 0 of 5; the control alone removes the advantage in 4 folds | −0.003 to +0.012, 0 of 5 |
| common Han, token-matched | +0.011 to +0.029, 4 of 5; the advantage survives the control in 5 folds | +0.009 to +0.031, 4 of 5 |
| common Han, single-token | +0.005 to +0.012, 0 of 5; the control alone removes the advantage in 3 folds | −0.002 to +0.022, 0 of 5 (624–677 songs) |

Readings by the rules above:

- **English tokens, test folds:** "depends on the songs whose control is short", under all three
  controls. All 30 fold estimates are positive. Dependence clears zero in 4, 4 and 5 folds among the
  three quarters of test songs with a full control, and in 2–3 folds over all songs.
- **Common Han words, test folds:** the word- and token-matched controls disagree. The single-token
  control shows no dependence in any fold, so the token-matched dependence could come from the
  number of mask tokens rather than from the words.
- **Unseen labels:** uninformative for both kinds of word under all three controls. Masking a sixth
  of the words at random (the English controls) already takes the advantage below significance in two
  or three folds, and a third (the common-word controls) in four or five. English dependence clears
  zero only in folds 3 and 4, and not under every control. The unseen-label queries are the same 1,041
  songs in every fold, so these five results share their queries.

Reading. On labels it was trained on, the fine-tune's extra identity leans on English tokens beyond
their amount, whether amount is counted in words, model tokens or mask tokens, in the songs where a
full control can be built. This matches part A's English-leaning directions, but the rule does not
state it for all songs. There is no evidence that the extra identity rests on the common Han words:
a dependence that the token-matched control showed disappeared once mask tokens were matched as
well. What the part that transfers to new labels rests on, this test cannot say. Limits: a mask
token starts a new tokenizer piece, so masked texts can be longer in model tokens than the original
(masking the common words adds about 14 tokens per chunk). For the 1,091–1,148 chunks per fold
that reach the 512-token limit, masking changes how much of the end the model reads.

## Robustness of the headline ordering (2026-09-20 and 2026-09-21)

Analyses asked for by a simulated review of the manuscript plan. Each script reproduces the
published numbers before scoring anything new, fixes its reading rule in its docstring before
the run, and has a synthetic test under `tests/` that checks its scorers against brute-force
definitions without the corpus.

### Resampling the labels: the two-stage bootstrap and the label-macro estimand (`estimand_two_stage.json`, `src/estimand_two_stage_v3.py`)

Every interval published on corpus v3 resamples leakage groups and reads the
component-weighted MRR, which conditions on the 226 labels and lets a label with a hundred songs
count twenty times a label with five. The retrieval builder's own design, used on corpus v2 and
never run on v3, reads the label-macro MRR (component-weighted mean within a label, then the
plain mean over labels) under a paired two-stage bootstrap: labels drawn with replacement, then
each drawn label's components drawn with replacement (5,000 replicates, seed 20260825). The script
calls the builder's own `component_metric_values` and `run_bootstrap` through the constant
redirect `build_downstream_retrieval_v2` uses. Checks: all nine systems reproduce their
published query-weighted MRR (gap 0.0000) and, where published, their component-weighted MRR;
the three group-bootstrap contrasts already published on these ranks reproduce with their
intervals; the builder's component tensors equal the script's component means (gap 0) and its
point estimate equals the label-macro of the ranks (gap 1e-16). Rule, fixed before the run: a
contrast is established under label resampling if its two-stage 95% interval for the
label-macro MRR difference excludes zero.

| system | MRR, query-weighted | component-weighted | label-macro [two-stage 95%] | R@1, query-weighted | R@1, label-macro |
|---|---|---|---|---|---|
| semantic, raw | 0.2997 | 0.2979 | 0.2831 [0.258, 0.308] | 0.2019 | 0.1936 |
| characters, raw | 0.4266 | 0.4310 | 0.3765 [0.343, 0.410] | 0.3342 | 0.2947 |
| words, raw | 0.4963 | 0.5020 | 0.4316 [0.395, 0.468] | 0.4029 | 0.3481 |
| semantic, total whitening | 0.3996 | 0.3968 | 0.3924 [0.367, 0.417] | 0.3062 | 0.3006 |
| semantic, within-label whitening | 0.4164 | 0.4136 | 0.4062 [0.380, 0.431] | 0.3179 | 0.3101 |
| semantic, within-label whitening on permuted labels | 0.3983 | 0.3958 | 0.3919 [0.367, 0.416] | 0.3051 | 0.3011 |
| word SVD-1024, within-label whitening | 0.5426 | 0.5452 | 0.5121 [0.481, 0.543] | 0.4334 | 0.4039 |
| semantic, chunks whitened then averaged | 0.4271 | 0.4247 | 0.4174 [0.391, 0.443] | 0.3266 | 0.3205 |
| fusion of the two whitened spaces | 0.5854 | 0.5846 | 0.5608 [0.531, 0.589] | 0.4794 | 0.4581 |

| contrast | component-weighted MRR, group bootstrap | label-macro MRR, two-stage | label-macro R@1, two-stage | reading |
|---|---|---|---|---|
| words, raw − characters, raw (confirmatory) | +0.0711 [+0.0643, +0.0785] | +0.0551 [+0.0409, +0.0692] | +0.0534 [+0.0374, +0.0695] | established |
| characters, raw − semantic, raw (confirmatory) | +0.1331 [+0.1229, +0.1435] | +0.0935 [+0.0698, +0.1182] | +0.1011 [+0.0765, +0.1265] | established |
| words, raw − semantic, raw (confirmatory) | +0.2042 [+0.1944, +0.2142] | +0.1486 [+0.1201, +0.1767] | +0.1545 [+0.1255, +0.1836] | established |
| semantic, within-label whitening − semantic, total whitening (confirmatory) | +0.0168 [+0.0142, +0.0195] | +0.0137 [+0.0094, +0.0180] | +0.0095 [+0.0035, +0.0154] | established |
| semantic, within-label whitening − semantic, within-label whitening on permuted labels (confirmatory) | +0.0179 [+0.0153, +0.0205] | +0.0143 [+0.0093, +0.0191] | +0.0090 [+0.0017, +0.0159] | established |
| word SVD-1024, within-label whitening − semantic, within-label whitening (confirmatory) | +0.1316 [+0.1217, +0.1418] | +0.1059 [+0.0835, +0.1278] | +0.0938 [+0.0684, +0.1188] | established |
| fusion of the two whitened spaces − words, raw (confirmatory) | +0.0826 [+0.0746, +0.0898] | +0.1292 [+0.1067, +0.1525] | +0.1101 [+0.0872, +0.1334] | established |
| word SVD-1024, within-label whitening − semantic, chunks whitened then averaged (supplementary) | +0.1205 [+0.1108, +0.1305] | +0.0947 [+0.0720, +0.1164] | +0.0834 [+0.0574, +0.1084] | established |
| fusion of the two whitened spaces − word SVD-1024, within-label whitening (supplementary) | +0.0394 [+0.0329, +0.0461] | +0.0487 [+0.0360, +0.0615] | +0.0542 [+0.0378, +0.0711] | established |

All 9 of 9 contrasts are established under label resampling, the seven confirmatory ones
included; the two resamplings agree on every sign. The two-stage intervals are 1.6 to 3.0
times as wide as the group-bootstrap ones, which is the between-label variation the group
bootstrap holds fixed. Label-macro levels sit below the query-weighted ones in every space
(words 0.4316 against 0.4963, characters 0.3765 against 0.4266, semantic 0.2831 against
0.2997), most in the sparse spaces: labels with few songs score lower under the prototype
scorer, as the label-size section shows, and the label-macro estimand gives them equal weight.
The margins that were thin under group resampling stay clear of zero: within-label minus total
whitening +0.0137 [+0.0094, +0.0180], and within-label minus the permuted-label null +0.0143
[+0.0093, +0.0191]. The fusion's lead over the raw word space is larger under the label-macro
estimand (+0.129 against +0.083), consistent with the label-size section, where the whitened
spaces lose far less than the raw word space among labels with few songs.

### Fusion weights fitted inside the training folds (`fusion_weights_nested.json`, `src/fusion_weights_nested_v3.py`)

Every published fusion averages the two spaces' row-wise z-scores with weight 0.5, never tuned
and never tested. Here the weight w of the word space (grid 0.00 to 1.00 in steps of 0.05) is
chosen for each test fold on its training folds only, from inner scores whose SVD and whitening
were fitted on the three folds outside both the test fold and the training fold being scored,
and then applied to the test fold's published scores. Nine published numbers are reproduced
first (the four raw spaces under both published rank policies for rhyme, the fold-wise spaces
0.5426 and 0.4271, the fusions 0.4894 and 0.5854); fused(0.5) is bitwise the published
expression. Rules, fixed before the run: a fusion adds to its better component if the
fitted-weight fusion minus that component is positive with the interval clear of zero; rhyme
adds nothing beyond the surface if words + rhyme minus words is not; the published equal weight
"exceeds honest weighting", "is conservative" or "stands" by the sign of fitted minus equal.

| pair | better component | equal weight (published) | fitted weight | w chosen per fold | fitted − better component | fitted − equal | w chosen on the test fold itself − fitted (description) |
|---|---|---|---|---|---|---|---|
| whitened word SVD + chunk-whitened semantic (the published best system) | 0.5426 | 0.5854 | 0.5908 | 0.65, 0.60, 0.60, 0.60, 0.60 | +0.0455 [+0.0399, +0.0511] | +0.0061 [+0.0034, +0.0088] | +0.0011 [-0.0007, +0.0029] |
| raw words + raw semantic | 0.4963 | 0.4894 | 0.5040 | 0.75, 0.75, 0.75, 0.70, 0.70 | +0.0074 [+0.0039, +0.0107] | +0.0156 [+0.0119, +0.0195] | +0.0014 [-0.0002, +0.0030] |
| raw words + raw characters | 0.4963 | 0.4835 | 0.4964 | 0.85, 0.85, 0.85, 0.80, 0.95 | +0.0001 [-0.0019, +0.0022] | +0.0134 [+0.0100, +0.0171] | +0.0018 [+0.0001, +0.0033] |
| raw words + strict rhyme form (7,117 covered songs) | 0.4940 | 0.4170 | 0.4940 | 0.90, 0.85, 0.95, 0.85, 0.85 | +0.0002 [-0.0021, +0.0025] | +0.0776 [+0.0717, +0.0839] | +0.0029 [+0.0009, +0.0049] |

Readings. The published best system was not selected on the evaluation queries: a weight
fitted without them gives 0.5908 against the published 0.5854, so the published number is
conservative, and choosing the weight on the test fold itself would add +0.0011 [−0.0007,
+0.0029], an interval that includes zero. The fusion
adds 0.046 to the whitened word space. Raw words with raw semantic adds to the words under a
fitted weight (+0.007) where the published equal-weight fusion fell below them (−0.008). Words
with characters adds nothing. Rhyme adds nothing beyond the surface: words + rhyme minus words
is +0.0002 [−0.0021, +0.0025] with the weight fitted, so the redundancy reading no longer rests
on an untuned equal weight, under which the rhyme space simply dragged the fusion down (−0.077).
In every pair the fitted weight favours the word space (0.60 to 0.95).

### Cosine Delta and the TF-IDF configuration (`cosine_delta_and_tfidf_grid.json`, `src/cosine_delta_and_tfidf_grid_v3.py`)

Two questions a stylometry reviewer asks. (A) How does Delta, the field's standard
most-frequent-word method (Burrows 2002; Evert et al. 2017), compare with the word TF-IDF space
under the same leave-group-out protocol? MFW lists at six sizes fixed in advance are counted by
document frequency over the training-fold songs, relative frequencies of the word space's own
jieba unigrams (punctuation tokens included) are z-scored with means and deviations fitted on
the training folds, and each query is scored against its label's leave-group-out mean. (B) Does
the word-over-character ordering depend on the untuned TF-IDF configuration? A grid of
vocabulary caps, n-gram ranges and sublinear or raw term frequency is searched per test fold on
its training-fold queries only, and the chosen cell scores the test fold; the published cells
and an inductive variant (vocabulary and idf fitted on the training folds only) are reported
beside it. Checks first: the protocol code and the grid's own published cells reproduce 0.4266
and 0.4963; the count-matrix TF-IDF equals sklearn's within 6e-8; the vectorised scorers equal
the protocol's and a brute-force Burrows loop. Rules, fixed before the run: Delta matches the
word space if its best size reaches 0.4963 − 0.02; the ordering is configuration-robust if
inner-selected words minus inner-selected characters is positive with the interval clear of zero.

| MFW | 100 | 300 | 500 | 1000 | 2000 | 5000 |
|---|---|---|---|---|---|---|
| Cosine Delta (z-scored relative frequencies) | 0.2008 | 0.2622 | 0.2868 | 0.3116 | 0.3322 | 0.3543 |
| Cosine Delta, unit rows | 0.2117 | 0.2785 | 0.3015 | 0.3340 | 0.3519 | 0.3761 |
| Burrows's Delta | 0.1498 | 0.1271 | 0.0983 | 0.0837 | 0.0619 | 0.0427 |
| share of a song's tokens covered (fold 0) | 0.36 | 0.50 | 0.56 | 0.63 | 0.71 | 0.80 |

Reading A: Delta does not match the word space: cosine_delta is best at 5000 MFW with 0.3543, below 0.4763. Best size minus words: Cosine Delta
-0.150 [-0.159, -0.141], with unit rows -0.128 [-0.137, -0.119]. Both cosine
curves are still rising at 5,000 words, the largest size fixed, so the verdict holds for these
sizes only; Burrows's Delta falls as the list grows. Songs are a few hundred tokens long and
Delta was built for texts of thousands of words, where z-scores of rarer words are stable; the
comparison is for Delta under this protocol, on the word space's own tokens.

| system | characters | words | words − characters |
|---|---|---|---|
| published configuration | 0.4266 | 0.4963 | +0.0711 [+0.0643, +0.0785] |
| selected on training folds | 0.4388 | 0.5112 | +0.0708 [+0.0647, +0.0771] |
| published configuration, inductive idf | 0.4214 | 0.4928 | +0.0726 [+0.0657, +0.0800] |
| selected, inductive idf | 0.4356 | 0.5102 | +0.0729 [+0.0668, +0.0793] |
| best cell with raw term frequency (description) | 0.3244 | 0.3246 | +0.0009 [-0.0069, +0.0090] |

Reading B: configuration-robust (inner-selected words minus inner-selected characters +0.0708 [+0.0647, +0.0771]); the inductive contrast
agrees. The same cell was chosen in all five folds: `ngram 1-3 | max_features 150000 | sublinear_tf true` for characters and
`ngram 1 | max_features 150000 | sublinear_tf true` for words. The published configurations are not the best of their grids:
selection on training folds gains +0.0127 [+0.0084, +0.0170] for words and
+0.0129 [+0.0080, +0.0183] for characters, so the published word and character numbers are
slightly conservative. Fitting the idf inductively costs 0.001 to 0.005. Outside the rule, added
after a first run: with raw instead of sublinear term frequency both spaces lose about a third of
their MRR and the word lead disappears (+0.0009 [-0.0069, +0.0090]). Every sublinear word cell
scores above every sublinear character cell (0.4940 or more against 0.4388 or less), so the
ordering needs repeated words damped, which is what sublinear tf does.

### A discriminative classifier against the prototype (`discriminative_baseline.json`, `src/discriminative_baseline_v3.py`)

Every published system scores a query against a label's mean profile. The standard
authorship-attribution baseline is instead a linear classifier trained on the songs. Per space,
one-vs-rest linear SVM and logistic regression (liblinear primal solvers, the protocol's
component weights as sample weights) are trained on the four training folds and score the test
fold; C is chosen per fold from {0.1, 1, 10} on two halves of the training folds. Because a
classifier sees only training-fold songs while the published prototype builds profiles from all
other songs, the rule compares it with the prototype built from the training folds alone (fold
prototype). Checks first: the published prototype reproduces 0.4266 / 0.4963 / 0.2997 / 0.4164
with R@1; the fold prototype equals the protocol's scorer when all songs are available; the
one-vs-rest loop equals sklearn's native one on a 30-label subset. Rule, fixed before the run: a
space reads by its better classifier, which beats the prototype if its MRR minus the fold
prototype's is positive with the interval clear of zero. Added after a reviewer's inner-split
probe (no test fold scored in the TF-IDF spaces), description only: logistic regression on the
wider grid {10, 100, 1000}, and a qualifier when the selected C sits on a grid edge in every fold.

| space | published prototype (all songs) | fold prototype | linear SVM | logistic regression | logistic regression, wide grid (description) | SVM − fold prototype |
|---|---|---|---|---|---|---|
| character 2–5-grams | 0.4266 | 0.3993 | 0.5414 | 0.4558 | 0.4967 | +0.139 [+0.132, +0.147] |
| jieba words | 0.4963 | 0.4720 | 0.5998 | 0.4988 | 0.5514 | +0.124 [+0.117, +0.132] |
| semantic, raw | 0.2997 | 0.2883 | 0.3719 | 0.3443 | 0.3496 | +0.085 [+0.078, +0.092] |
| semantic, within-label whitened | 0.4164 | 0.3923 | 0.3699 | 0.3632 | 0.3560 | -0.020 [-0.025, -0.015] |

Correction, 2026-12-30. Until this day the row for words was wrong: 0.3791, 0.4823, 0.4129 and 0.4534 instead of
0.4720, 0.5998, 0.4988 and 0.5514. `as_float64()` in `src/discriminative_baseline_v3.py` made a copy that still shared its column indices
with the matrix it was given, and sorted them there. The values of the word matrix then stood at the wrong words, for the fold
prototype and for every classifier. The function now copies the indices as well, a test covers it, and the whole
comparison was run again. The other three spaces came out as before. The statement drawn from the wrong row, that characters lead
words under a trained classifier, is withdrawn.

Readings: the SVM beats the fold prototype in the character (+0.139), word (+0.124) and raw
semantic (+0.085) spaces; in the whitened semantic space it loses (−0.020), with its C on the
lower grid edge in every fold, so that reading is one of the grid. The SVM chose C = 1 in every
fold for characters and for the raw semantic space, inside the grid, and C = 10, the upper edge, in every fold for words, where a wider
grid might find more. Logistic regression chose the top of its grid in
every fold and space, and the top of the wide grid (1,000) in the two TF-IDF spaces, so it is not
at its optimum anywhere; the SVM is the classifier that carries the reading.

Space orderings (adjacent contrasts, paired group bootstrap):
- published prototype: words > characters > semantic_whitened > semantic_raw; words − characters +0.071 [+0.064, +0.079]; characters − semantic_whitened +0.017 [+0.007, +0.028]; semantic_whitened − semantic_raw +0.116 [+0.107, +0.124].
- fold prototype: words > characters > semantic_whitened > semantic_raw; words − characters +0.073 [+0.067, +0.081]; characters − semantic_whitened +0.014 [+0.004, +0.025]; semantic_whitened − semantic_raw +0.104 [+0.095, +0.112].
- linear SVM: words > characters > semantic_raw > semantic_whitened; words − characters +0.058 [+0.052, +0.065]; characters − semantic_raw +0.172 [+0.163, +0.182]; semantic_raw − semantic_whitened +0.001 [-0.005, +0.007].

Reading. The word space leads the character space under every scorer: the published prototype, the fold prototype
(0.4720 against 0.3993) and the linear SVM (0.5998 against 0.5414, +0.058 [+0.052, +0.065]). Building
profiles from the training folds instead of all other songs costs the word prototype 0.024 and the character
prototype 0.027. Whitening is what lets cosine read identity
out of the semantic space, but a linear classifier reads it from the raw vectors directly (0.372
raw against 0.370 whitened, a difference of +0.001 [−0.005, +0.007]). What holds under every
scorer is that the lexical surface identifies the credited label far better than the semantic
content, and that the semantic space holds more identity than raw cosine shows.

### Repeated passages within a label (`within_label_repeats.json`, `src/within_label_repeats_v3.py`)

Leave-group-out removes the query's leakage group, not the label's other songs that share a
hook with it. A detector joins two same-label songs when their normalised texts share a
30-character run; it must find every whole-chunk match of the label-identity audit's rule
(0 of 319 missed). 601 same-label pairs share a passage, 351 of them already
inside one leakage group. Arm (a) merges the rest into leakage groups (5,875 → 5,691
groups, largest 27 → 42, no label lost). Arm (b) strips every line that recurs in two or more
leakage groups of a label from all of that label's songs (14,826 line occurrences, 2.2% of
characters, 2,254 songs; 20 songs fall below the length rule); the recorded chunk vectors cannot
be re-embedded on the CPU, so the semantic space is bracketed by dropping only emptied chunks
(favours the semantic space) or every touched chunk (favours the surface).

| | words | characters | semantic | words − characters | characters − semantic | words − semantic |
|---|---|---|---|---|---|---|
| published | 0.4963 | 0.4266 | 0.2997 | +0.071 [+0.064, +0.079] | +0.133 [+0.123, +0.143] | +0.204 [+0.194, +0.214] |
| (a) merged groups | 0.4780 | 0.4066 | 0.2918 | +0.074 [+0.067, +0.081] | +0.120 [+0.110, +0.130] | +0.193 [+0.183, +0.203] |
| (b) stripped lines, emptied chunks dropped | 0.4596 | 0.3864 | 0.2940 | +0.074 [+0.067, +0.081] | +0.099 [+0.088, +0.109] | +0.172 [+0.162, +0.183] |
| (b) stripped lines, touched chunks dropped | | | 0.2699 | | +0.122 [+0.112, +0.132] | +0.196 [+0.186, +0.207] |

Reading, by the rule: not driven by repeated passages. Repeats are worth 0.02 to 0.04 of MRR in the
surface spaces and under 0.01 in the semantic space, and the ordering does not move. Outside the
rule: with recurrent lines stripped the whitened semantic space (0.4069) passes the character
space (0.3864) under the bracket that favours it (-0.014 [-0.024, -0.003]) and not under the other
(+0.027 [+0.016, +0.038]), so the characters-over-whitened-semantic margin is within what repeated lines carry.

### Label names, collaborations, near-identical rivals and the leakage threshold (`label_mask_sensitivity.json`, `src/label_mask_sensitivity_v3.py`)

The fine-tuning pipeline masks a song's own label string; the headline spaces did not. Arms,
each rerunning the raw spaces under the unchanged protocol after reproducing 0.2997 / 0.4266 /
0.4963: every label string of the corpus (240 strings of two characters or more) removed from
every chunk with the trainer's `mask_label`, longest first (5,892 occurrences of 193 strings
in 3,277 of 23,848 chunks, 13.7%; 2,371 own-label and 3,521 other-label mentions; the
audit's 1,610 self-naming chunks reproduced exactly); the 592 songs whose title marks a collaboration
removed as queries and profile members, groups rebuilt (the audit's count reproduced; the rule
reads the private title column and nothing else); queries dropped when any of their chunks has
cosine above 0.99 with a chunk of another label (1,767 queries by the audit's definition, 39 when the
rival must lie outside the query's own leakage group); leakage groups rebuilt at trigram Jaccard
0.70 and 0.90 instead of 0.80. Rule, fixed before the run: the ordering is robust to an arm if
every pairwise contrast stays positive with its interval clear of zero.

| arm | queries | words | characters | semantic | words − characters | characters − semantic | words − semantic |
|---|---|---|---|---|---|---|---|
| published | 7,220 | 0.4963 | 0.4266 | 0.2997 | +0.071 [+0.064, +0.079] | +0.133 [+0.123, +0.143] | +0.204 [+0.194, +0.214] |
| every label string masked | 7,218 | 0.4803 | 0.4116 | 0.2842 | +0.070 [+0.063, +0.077] | +0.134 [+0.124, +0.144] | +0.204 [+0.194, +0.214] |
| collaboration-titled songs excluded | 6,625 | 0.4914 | 0.4209 | 0.2925 | +0.071 [+0.064, +0.079] | +0.133 [+0.123, +0.144] | +0.205 [+0.194, +0.215] |
| queries with a near-identical rival chunk dropped | 5,453 | 0.5333 | 0.4547 | 0.3182 | +0.078 [+0.070, +0.087] | +0.140 [+0.129, +0.151] | +0.218 [+0.206, +0.229] |
| the same, rival outside the query's leakage group | 7,181 | 0.4968 | 0.4272 | 0.2997 | +0.071 [+0.064, +0.078] | +0.134 [+0.124, +0.143] | +0.205 [+0.194, +0.215] |
| leakage threshold 0.70 | 7,220 | 0.4950 | 0.4252 | 0.2993 | +0.071 [+0.065, +0.079] | +0.132 [+0.122, +0.142] | +0.203 [+0.194, +0.213] |
| leakage threshold 0.90 | 7,220 | 0.4980 | 0.4281 | 0.2995 | +0.071 [+0.065, +0.078] | +0.135 [+0.125, +0.145] | +0.206 [+0.196, +0.216] |

Readings: robust to every arm. For the semantic column under label masking the masked chunks were
re-embedded on the GPU with the pinned BGE-M3 (2026-09-21), after the run reproduced the recorded
vectors on 256 unmasked chunks (minimum cosine 0.999985); masking every name costs the semantic space
0.016. It costs the word space 0.016 and the character space 0.015: names are a
small part of the surface signal, which agrees with the name-neutralisation arms above. The
near-identical-rival arm shows that most such chunks sit inside the query's own leakage group,
which the protocol already holds out.

### Content rivals under other rival definitions (`content_rivals_labelfree.json`, `src/content_rivals_labelfree_v3.py`)

The published content-rival test takes each query's rivals from the frozen semantic space, so
the semantic family is judged on the labels it finds hardest. The published file is reproduced
first (every level, top-1 and contrast with its interval, worst gap 0.0000); rivals are then
redefined by a fold-wise 50-topic NMF on word counts (vocabulary, idf and topics fitted on the
training folds, no label in the model) and by the character space (excluded from the contrasts
it judges). The three definitions pick different rivals (mean Jaccard overlap of the 10-rival
sets 0.15, 0.16 and 0.17). Rule, fixed before the run: the word space's advantage over
the whitened semantic space among rivals is "not an artefact of the rival definition" only if
it is positive with the interval clear of zero under both new definitions at K = 5, 10 and 25.

| rivals defined by | K | words | whitened semantic | characters | frozen semantic | whitened semantic + words | words − whitened semantic |
|---|---|---|---|---|---|---|---|
| frozen semantic space (published) | 5 | 0.676 | 0.590 | 0.631 | 0.372 | 0.657 | +0.095 [+0.086, +0.104] |
| frozen semantic space (published) | 10 | 0.614 | 0.530 | 0.559 | 0.330 | 0.610 | +0.092 [+0.082, +0.102] |
| frozen semantic space (published) | 25 | 0.553 | 0.475 | 0.490 | 0.307 | 0.568 | +0.086 [+0.076, +0.096] |
| 50-topic NMF on word counts, fold-wise, label-free | 5 | 0.648 | 0.711 | 0.638 | 0.575 | 0.726 | -0.055 [-0.064, -0.046] |
| 50-topic NMF on word counts, fold-wise, label-free | 10 | 0.585 | 0.633 | 0.560 | 0.483 | 0.663 | -0.040 [-0.049, -0.030] |
| 50-topic NMF on word counts, fold-wise, label-free | 25 | 0.532 | 0.545 | 0.491 | 0.392 | 0.599 | -0.005 [-0.015, +0.005] |
| character space | 5 | 0.581 | 0.678 | 0.483 | 0.545 | 0.663 | -0.091 [-0.099, -0.081] |
| character space | 10 | 0.539 | 0.611 | 0.450 | 0.464 | 0.616 | -0.064 [-0.073, -0.053] |
| character space | 25 | 0.512 | 0.537 | 0.432 | 0.384 | 0.576 | -0.017 [-0.027, -0.007] |

Reading, by the rule: definition-dependent; the contrast fails in all six cells of the two new
definitions, where the whitened semantic space leads the word space by 0.005 to 0.091 (the
interval reaches zero only among 25 topic rivals). A rival
test handicaps the family of evidence that chooses its rivals: semantic rivals are the labels
the semantic spaces confuse, and rivals chosen by topics of words or by characters are the labels
the surface spaces confuse. No definition available here is neutral, since the topic model is
itself built from word counts (note added to the script after the run). Read together, the three
definitions say the two families are complementary: each separates the labels the other
confuses, and the whitened fusion is the best or second-best system in every cell. The published
sentence that the word space "still names the label first more than half the time" with subject
held constant holds only for semantically chosen rivals and is withdrawn as evidence that the
word space is the stronger one among content rivals. Over all 226 labels nothing changes (words
0.4963, whitened semantic 0.4164). Text-distortion arm (Stamatatos 2018), as description: keeping only
the 500 most frequent training-fold words (55% of word tokens) and replacing the rest with one
placeholder leaves 0.3848 of the word space's 0.4963 over all labels.

## Training-data audit for the identity encoder (`training_data_audit.json`)

Tokens per chunk median 76, p90 603, 3,669 over 512; all 226 labels have at least two
leakage groups; 592 songs (8.2%) carry a collaboration title; 1,610 chunks (6.6%) name
their own label; a chunk's nearest content rival (another label) is closer than its nearest
same-label chunk in 91.0% of cases (median cosine 0.725 vs 0.663).

## A note on estimands, and what it does and does not change (2026-09-23)

A pre-submission audit of our own scripts found a reporting inconsistency that runs through
almost every arm in this directory, and it is recorded here rather than silently repaired,
because the numbers themselves are not wrong - only their juxtaposition is.

Three estimands are in play. **Query-weighted** MRR gives each of the 7,220 queries weight one.
**Component-weighted** MRR gives each (leakage group, label) component weight one, which is what
the protocol's per-song weights implement. **Label-macro** MRR takes the component-weighted mean
within each label and then the plain mean over the 226 labels.

The convention, now stated explicitly: in every JSON in this directory, a system's `mrr` field is
**query-weighted** unless its name says otherwise, while every interval produced by
`paired_group_bootstrap` - that is, every `paired_contrasts` entry, and its `mrr_difference`
point estimate - is **component-weighted**. Both are correct, and each `mrr_difference` is
consistent with its own interval. What a reader must not do is subtract two printed `mrr` levels
and expect the published `mrr_difference`: those are two different estimands.

`estimand_two_stage.json` records both for the nine headline systems, so the size of the
discrepancy is measurable rather than a worry:

| system | query-weighted | component-weighted | gap | label-macro | gap |
|---|---|---|---|---|---|
| fusion of the two whitened spaces | 0.5854 | 0.5846 | -0.0008 | 0.5608 | -0.0246 |
| word SVD-1024, within-label whitening | 0.5426 | 0.5452 | +0.0026 | 0.5121 | -0.0305 |
| words, raw | 0.4963 | 0.5020 | +0.0057 | 0.4316 | -0.0647 |
| semantic, chunks whitened then averaged | 0.4271 | 0.4247 | -0.0024 | 0.4174 | -0.0097 |
| characters, raw | 0.4266 | 0.4310 | +0.0044 | 0.3765 | -0.0501 |
| semantic, within-label whitening | 0.4164 | 0.4136 | -0.0028 | 0.4062 | -0.0102 |
| semantic, total whitening | 0.3996 | 0.3968 | -0.0028 | 0.3924 | -0.0072 |
| semantic, within-label whitening on permuted labels | 0.3983 | 0.3958 | -0.0025 | 0.3919 | -0.0064 |
| semantic, raw | 0.2997 | 0.2979 | -0.0018 | 0.2831 | -0.0166 |

| contrast | component-weighted difference | query-weighted difference | gap | role |
|---|---|---|---|---|
| words, raw - characters, raw | +0.0711 | +0.0697 | +0.0014 | confirmatory |
| characters, raw - semantic, raw | +0.1331 | +0.1269 | +0.0062 | confirmatory |
| words, raw - semantic, raw | +0.2042 | +0.1966 | +0.0076 | confirmatory |
| semantic, within-label whitening - semantic, total whitening | +0.0168 | +0.0168 | +0.0000 | confirmatory |
| semantic, within-label whitening - semantic, within-label whitening on permuted labels | +0.0179 | +0.0181 | -0.0002 | confirmatory |
| word SVD-1024, within-label whitening - semantic, within-label whitening | +0.1316 | +0.1262 | +0.0054 | confirmatory |
| fusion of the two whitened spaces - words, raw | +0.0826 | +0.0891 | -0.0065 | confirmatory |
| word SVD-1024, within-label whitening - semantic, chunks whitened then averaged | +0.1205 | +0.1155 | +0.0050 | supplementary |
| fusion of the two whitened spaces - word SVD-1024, within-label whitening | +0.0394 | +0.0427 | -0.0033 | supplementary |

So the two estimands differ by at most **0.0057** on a level and **0.0076** on a
difference, across the nine headline systems. For the large contrasts this is immaterial: the
word-minus-semantic gap of 0.0076 sits on an effect of 0.20. For a small effect it is not
immaterial at all, and three published claims are in that range and are flagged here:

- `label_specific_covariance.json` prints `mrr_selected` 0.4272 and `mrr_cosine_prototype` 0.4164,
  a query-weighted gap of 0.0108, beside the paired contrast +0.0149 [+0.0088, +0.0212], which is
  component-weighted. The 0.0041 between them is the estimand, not an error. The claim - that a
  label-specific covariance model beats cosine - holds under both.
- `attention_exemplar.json` reports +0.0022 [+0.0003, +0.0042] for the selected temperature in
  whitened word SVD. That effect is smaller than the estimand gap on the headline contrasts, so
  it must not be compared across estimands, and the whole beta curve rather than the selected
  arm is the object to read (see the note on selection below).
- `temperature_scale.json` declares a non-inferiority margin of 0.005 and applies it to
  component-weighted differences, which is internally consistent; its per-space `mrr` levels are
  query-weighted, so they must not be subtracted to reconstruct the margin test.

On selection. The per-fold "selected" hyper-parameter in these arms is chosen on the other four
folds' queries, but the folds are query folds over the same 226 labels, the same leave-group-out
profiles and the same candidate set, so the other-folds curve is nearly the full-sample curve:
in characters, fold 0's other-folds MRR at beta = 10 is 0.4436 against a full-sample 0.4436. A
selected arm is therefore descriptive, not held out, and the whole parameter curve is the
primary object. This costs nothing: every interior temperature already carries its own interval
clear of zero (characters +0.0135 at beta 5, +0.0167 at 10, +0.0121 at 20), so the attention
result stands at a pre-specified temperature and does not depend on the selection.

## Is the attention temperature a cosine scale? (`temperature_scale.json`, 2026-09-22)

`src/temperature_scale_v3.py`, with `tests/test_temperature_scale.py` for its scorers without the corpus.

The attention arm swept a fixed grid of temperatures in `a_s = w_s exp(beta cos(q, x_s))` and the
temperature that won differs by a factor of 20 across the five spaces. A temperature is not a free number: beta multiplies
a cosine, so it carries the units of one over a cosine. If the spread is only a units effect, the
dimensionless product `beta* sigma` should be far more nearly constant than `beta*`, and a scorer
that sets `beta(q, l) = c / sigma(q, l)` with one global `c` should do what the per-space tuned grid
does with no per-space tuning at all. `sigma(q, l)` is the component-weighted sd of the query's
cosines to label `l`'s songs outside the query's leakage group, so it needs no labels at scoring time.

Rules, fixed in the docstring before the run: the dimensionless reading holds if the spread of
`beta* * median sigma` across the five spaces is below 2, is *reduced but not constant* below 5, and
**fails** above 5; the one-constant scorer is non-inferior to the per-space tuned beta in a space if
the whole 95% interval of the difference lies above -0.005 (a margin declared in advance, so that
a scorer that simply lacks power cannot pass). `c` is chosen per fold on the other folds' queries
averaged over the five spaces; the tuned beta is chosen per fold the same way, on the same grid the
attention arm used. The per-pair rule is primary; a per-query variant that scales by the sd of the
query's cosines to the whole candidate pool, ignoring the label, is the secondary arm.

Checks: `c = 0` reproduces the published prototype in all five spaces (largest gap 3e-05) and is
bit-for-bit the prototype scorer (largest gap 0); the vectorised per-pair scorer equals a
brute-force loop on six query-label pairs per space (largest gap 2.2e-16), and `sigma(q, l)` from the
block loop equals a direct computation on the same pairs (gap 0).

| space | median sigma(q, l) | median own-label mean cosine | beta* | beta* x sigma |
|---|---|---|---|---|
| words, raw | 0.0118 | 0.0331 | 20 | 0.236 |
| characters, raw | 0.0165 | 0.0342 | 10 | 0.165 |
| semantic, within-label whitening | 0.0395 | 0.0194 | 5 | 0.198 |
| word SVD-1024, within-label whitening | 0.0508 | 0.0506 | 1 | 0.051 |
| semantic, raw | 0.0520 | 0.6507 | 20 | 1.040 |

**The pre-declared reading fails.** The product spans 20.39 times, which is not an improvement on
the 20 times that beta alone spans, so the temperature is not a pure scale parameter and the
one-constant law claimed in an earlier plan is withdrawn.

Post-hoc, and marked as post-hoc because the rule above was fixed first: the failure is carried by
one space. Four of the five have own-label cosines centred near zero (medians 0.0331, 0.0342, 0.0194, 0.0506), and raw BGE-M3 does not
(0.6507) - the known anisotropy of raw sentence embeddings. Among the four centred
spaces the product spans 4.6 times against 20 for beta, and beta* falls monotonically as sigma
rises. That is a reduced-but-not-constant reading on a subset chosen after seeing the numbers; it is
recorded as a hypothesis for the layer cells, where there are tens of replication units rather than five.

| space | best fixed beta | its MRR | best per-pair c | its MRR | one global c | tuned beta | one constant - tuned | non-inferior |
|---|---|---|---|---|---|---|---|---|
| words, raw | 20 | 0.5139 | 0.5 | 0.5112 | 0.5097 | 0.5139 | -0.0044 [-0.0065, -0.0022] | no |
| characters, raw | 10 | 0.4436 | 0.25 | 0.4422 | 0.4393 | 0.4436 | -0.0042 [-0.0066, -0.0018] | no |
| semantic, within-label whitening | 5 | 0.4496 | 0.25 | 0.4484 | 0.4475 | 0.4481 | -0.0006 [-0.0029, +0.0017] | yes |
| word SVD-1024, within-label whitening | 1 | 0.5457 | 0.25 | 0.5498 | 0.5429 | 0.5450 | -0.0031 [-0.0064, +0.0001] | no |
| semantic, raw | 20 | 0.3569 | 0.75 | 0.3584 | 0.3362 | 0.3569 | -0.0218 [-0.0275, -0.0165] | no |

One global `c` is non-inferior in 1 of five spaces (semantic, within-label whitening). It loses by
0.0218 in raw semantic and by 0.003 to 0.005 in the other three, so removing per-space tuning
costs a little everywhere and a lot in the one uncentred space. The dimensionless temperature is
nonetheless the more stable parameter: the per-space optimal `c` takes only the values 0.25, 0.5, 0.75
(a spread of 3) against 1 to 20 for beta. In word SVD-1024 the adaptive rule at its own
optimum reaches 0.5498, above the best fixed temperature's 0.5457 and above the
prototype's 0.5426 - the one space where the fixed grid had found almost nothing.

The label's own spread is what matters, not the query's. Replacing `sigma(q, l)` with the sd of the
query's cosines to the whole candidate pool, which ignores the label, costs -0.0062 (words, raw), -0.0054 (characters, raw), -0.0151 (word SVD-1024, within-label whitening),
is flat in semantic, within-label whitening, and gains +0.0037 in raw semantic, whose pool sd is almost constant across queries
(0.0483 to 0.0660 between the 5th and 95th percentiles). A repertoire has its own scale.

| space | effective sample size of the attention weights [5th, 50th, 95th] | largest single weight | songs in the profile |
|---|---|---|---|
| words, raw | 5.0, 36.7, 46.4 | 0.052 (95th 0.447) | 40 (5th 13, 95th 48) |
| characters, raw | 8.0, 38.1, 46.9 | 0.044 (95th 0.232) | 40 (5th 13, 95th 48) |
| semantic, within-label whitening | 10.6, 37.3, 46.4 | 0.050 (95th 0.207) | 40 (5th 13, 95th 48) |
| word SVD-1024, within-label whitening | 13.0, 39.4, 47.5 | 0.033 (95th 0.107) | 40 (5th 13, 95th 48) |
| semantic, raw | 6.7, 22.7, 35.1 | 0.141 (95th 0.401) | 40 (5th 13, 95th 48) |

**The recognition window is wide, and an earlier plan predicted the opposite.** At the temperature the
attention arm selected, the weights spread over 22.7 to 39.4 songs at the median, against a median
profile of 40 songs; the largest single weight is 0.033 to 0.141 at the median. A draft
plan of 2026-09-22 pre-registered a median effective sample size between 2 and 10; the measurement
refutes it, and it was withdrawn before the run on the arithmetic alone. The consequence is
substantive: attention at the selected temperature is not selecting one near-duplicate song, which is
the confound the repeated-passage arm was built to catch. Raw semantic concentrates most (median
22.7) and gains most (+0.0583); word SVD-1024 concentrates least (39.4) and gains least
(+0.0022). The upper tail is where concentration lives: at the 95th percentile of the largest weight,
raw words puts 0.447 of the profile on one song.

## Which labels are answered too often (`hubness_and_centrality.json`, 2026-09-23)

`src/hubness_and_centrality_v3.py`, with `tests/test_hubness_and_centrality.py`. In a fixed-corpus
retrieval task some candidates are returned for far more queries than their share, a geometry
effect rather than an accuracy one. Nothing here had measured it, and the size argument turns on
it: if a few labels absorb the top of every ranking, MRR is partly a statement about which labels
are central and how many songs they carry. k-occurrence N_k(l) counts the queries for which label
l is in the top k; it is a count over queries and has no component-weighted analogue, which the
payload says. Rules were fixed in the docstring before the run.

| space | N_10 skewness [label bootstrap] | one label's share of the top 10, over its mean | false-hub mass | top-1 entropy over labels |
|---|---|---|---|---|
| words, raw | 1.821 [1.385, 2.204] | 6.47x | 0.9329 | 0.8721 [0.8652, 0.8739] |
| characters, raw | 2.145 [1.603, 2.661] | 7.38x | 0.9394 | 0.8716 [0.8646, 0.8733] |
| semantic, raw | 0.836 [0.512, 1.111] | 3.38x | 0.9509 | 0.9353 [0.9292, 0.9355] |
| semantic, within-label whitening | 0.739 [0.324, 1.087] | 1.48x | 0.9397 | 0.9845 [0.9797, 0.9835] |
| word SVD-1024, within-label whitening | 0.834 [0.485, 1.118] | 2.85x | 0.9247 | 0.9528 [0.9471, 0.9526] |

**R1 holds, and its predicted ordering does not.** Hubness is present in all five spaces, every
interval clear of zero, but it is the LEXICAL spaces that are hubby, not raw BGE-M3: characters
2.15 and words 1.82 against raw semantic 0.84. An earlier plan predicted the
reverse ordering; it is refuted. Whitening reduces hubness, which is consistent with a large part
of what whitening buys being a de-hubbing correction - see the transform table below.

**R2, a prediction of ours, is refuted, and the reason is instructive.** The claim was that
kappa_l = r_l/E||m_l|| multiplies a label's whole score column, so a label with few songs has an
inflated ||m_l||, a smaller kappa_l and therefore fewer hub occurrences: ||m_l|| should carry a
NEGATIVE association. It carries a positive one in all five spaces +1.856, +0.957, +0.302, +0.075, +0.213,
every interval clear of zero. The diagnosis is a mis-specification, not a surprise about the
corpus: ||m_l||^2 = r_l^2 + s^2 W_l, so at fixed component count the profile norm IS the resultant
length. It measures how COHERENT a repertoire is, not how noisily its mean is estimated, and a
coherent label sits near more queries. The noise channel runs through the component count, and the
two cannot be separated in one linear model: they correlate -0.93, -0.81, -0.25, -0.92, -0.74.

**R2b, declared after R2 failed and therefore a re-specification rather than a confirmatory test,**
replaces the norm and the count with the two quantities they confound, which are algebraically
distinct: r_hat_l, the component-level U-statistic (coherence), and W_l = sum_c(1/k_c)/G_l^2, a
function of the group structure alone (estimation noise).

| space | coefficient on r_hat (coherence) | coefficient on W (noise) | their correlation | reading |
|---|---|---|---|---|
| words, raw | +0.6747 [+0.4895, +0.8714] | -0.8012 [-1.1843, -0.4539] | +0.23 | confirmed |
| characters, raw | +0.4241 [+0.2952, +0.5595] | -1.3027 [-1.5803, -1.0671] | +0.10 | confirmed |
| semantic, raw | +0.2775 [+0.1968, +0.3594] | -0.7208 [-0.8507, -0.5997] | -0.13 | confirmed |
| semantic, within-label whitening | +0.0215 [-0.0052, +0.0548] | -0.0706 [-0.0959, -0.0513] | +0.52 | noise only |
| word SVD-1024, within-label whitening | +0.1307 [+0.0458, +0.2254] | -0.2638 [-0.3444, -0.1916] | +0.30 | confirmed |

The noise term carries a negative association in all five spaces with every interval clear of
zero, and coherence a positive one in four; the exception is whitened semantic, where coherence
is flat. So the single scalar does decompose as the theory says - it was the profile norm, not the
theory, that mixed the two channels. This is a re-specification and is reported as one.

| space | scorer | query-weighted MRR | between-label variance of per-label MRR | false-hub mass | N_10 skewness |
|---|---|---|---|---|---|
| words, raw | prototype | 0.4963 | 0.07054 | 0.9329 | 1.821 |
| words, raw | znorm | 0.4859 | 0.04513 | 0.9304 | 1.349 |
| words, raw | csls | 0.5414 | 0.03966 | 0.9289 | 0.995 |
| words, raw | mutual_proximity | 0.5375 | 0.05609 | 0.9283 | 1.209 |
| characters, raw | prototype | 0.4266 | 0.05843 | 0.9394 | 2.145 |
| characters, raw | znorm | 0.3266 | 0.05305 | 0.9471 | 2.808 |
| characters, raw | csls | 0.4121 | 0.04782 | 0.9433 | 2.505 |
| characters, raw | mutual_proximity | 0.4257 | 0.05247 | 0.9377 | 2.092 |
| semantic, raw | prototype | 0.2997 | 0.02998 | 0.9509 | 0.836 |
| semantic, raw | znorm | 0.2105 | 0.04518 | 0.9607 | 1.374 |
| semantic, raw | csls | 0.2872 | 0.03796 | 0.9519 | 0.991 |
| semantic, raw | mutual_proximity | 0.2668 | 0.03978 | 0.9529 | 1.333 |
| semantic, within-label whitening | prototype | 0.4164 | 0.03272 | 0.9397 | 0.739 |
| semantic, within-label whitening | znorm | 0.4144 | 0.03272 | 0.9398 | -0.017 |
| semantic, within-label whitening | csls | 0.3741 | 0.01584 | 0.9446 | 0.794 |
| semantic, within-label whitening | mutual_proximity | 0.4157 | 0.03159 | 0.9399 | 0.412 |
| word SVD-1024, within-label whitening | prototype | 0.5426 | 0.05055 | 0.9247 | 0.834 |
| word SVD-1024, within-label whitening | znorm | 0.5577 | 0.04936 | 0.9234 | 0.267 |
| word SVD-1024, within-label whitening | csls | 0.5134 | 0.02759 | 0.9283 | 0.877 |
| word SVD-1024, within-label whitening | mutual_proximity | 0.5520 | 0.04418 | 0.9242 | -0.139 |

**A large finding, and not one this arm was built for.** CSLS - a standard de-hubbing correction
from cross-lingual retrieval - takes the raw word space from 0.4963 to **0.5414**, and mutual
proximity to 0.5375. That is +0.0451, two and a half times the attention gain, and it
is level with the whitened word SVD space's 0.5426, reached without fitting any transform on the
corpus at all. Both corrections also lower the between-label variance of per-label MRR and the
false-hub mass. So a substantial part of what within-label whitening buys in this corpus is
de-hubbing, which the repository already suspected from the label-free arm and can now show
directly. Neither correction reproduces Z-normalisation, which the same plan predicted they would:
in the raw word space Z-normalisation reaches only 0.4859.

**R3, fairness against accuracy.** A transform lowers query-weighted MRR while lowering both the
between-label variance and the false-hub mass in two of the five spaces (words under
Z-normalisation, characters under mutual proximity), so the estimand warning keeps its evidence,
but the split is small and does not appear in the whitened spaces.

## The profile-norm decomposition is algebra, and what is testable instead (`profile_norm_identity.json`, 2026-09-23)

`src/profile_norm_identity_v3.py`, with `tests/test_profile_norm_identity.py`. Every size claim in
this directory rests on E||m_l||^2 = r_l^2 + s^2 W_l. A draft analysis proposed to validate that
decomposition against the data. **It cannot be validated, because it is an identity.** With
r_hat^2 defined as the component-level U-statistic, the gap between the two sides has the closed
form

```
gap_l = [K_l(nu - 1) + sum_c (1 - 1/k_c)(chat_c - C_bar_l)] / (G_l(G_l - 1)), with nu the component-weighted mean squared row norm; a singleton component contributes exactly zero because 1 - 1/k_c = 0
```

and a singleton component contributes exactly zero, because 1 - 1/k_c = 0. This corpus is almost
all singletons: only 201 of its 6,889 components hold more than one song (2.92%), the
largest holds 10, and **142 of the 226 labels have no multi-song component at all**,
so for a clear majority of labels the gap is exactly zero by construction. Over the labels the
upper bound on |gap_l| has median 0.0000 and a 95th percentile of 0.0031 in the 20-49 band, against the 0.02 margin a test
would have declared. So this file reports no verdict on the decomposition and tests the four
questions that do have empirical content instead.

| space | pooling one s^2 | the published W = 1/G_l | the floor as the mechanism |
|---|---|---|---|
| words, raw | DEFENSIBLE | INADEQUATE | not established |
| characters, raw | DEFENSIBLE | INADEQUATE | not established |
| semantic, raw | DEFENSIBLE | INADEQUATE | not established |
| semantic, within-label whitening | DEFENSIBLE | INADEQUATE | not established |
| word SVD-1024, within-label whitening | DEFENSIBLE | INADEQUATE | not established |

**Pooling is defensible everywhere.** The interquartile ratio of a label's own s^2 to the pooled
value stays inside the declared [0.9, 1.1] in all five spaces, the widest being raw semantic at
[0.946, 1.072]. The published practice of estimating one s^2 per (space, fold) survives.

**The published W = 1/G_l is inadequate, and it does not matter much.** The weight-aware
W = sum_c(1/k_c)/G_l^2 is strictly smaller wherever a component holds several songs, and the third
quartile of the ratio is 1.0173 against a declared 1.01, so the published term over-subtracts.
Replacing it moves MRR by +0.0031 [+0.0006, +0.0056] in characters and +0.0011 [-0.0002, +0.0025]
in whitened word SVD, component-weighted - inside the 0.005 margin, so neither a gain nor a cost
is claimed. The correction is real and its consequence is not.

**The floor is a small-label boost, and it is not established as the mechanism of the published
change.** It is tempting to describe the published `noise_corrected` scorer as a cap rather than a
correction, and the measurement says that is too strong. The floor
`max(||m||^2 - s^2/n, 0.25||m||^2)` binds on whole label COLUMNS - 19 of them in raw words, 17 in
characters, 15 in whitened semantic, 5 in whitened word SVD and none at all in raw semantic - and
those columns carry 83 to 95 per cent of all floored pairs. Where a column is floored the score is
exactly twice the prototype, a constant per-label boost, and most of those labels are small (13 of
the 19 labels in the 5-9 band in raw words). Among the queries whose own label is floored the
scorer gains +0.2651 [+0.2176, +0.3136] in characters and +0.2474 [+0.1884, +0.3116] in whitened
word SVD, component-weighted - very large. But the overall change is a gain in the raw lexical
spaces (+0.0223 characters) and a COST in the whitened ones (-0.0167 whitened word SVD), so the
floor is not by itself the mechanism of the published number, and the pre-registered rule refuses
to say it is. The honest statement: the floor converts a bias correction into a fixed doubling for
a handful of small labels, that doubling is worth a quarter of a point of MRR to those labels'
queries, and whether it helps the corpus as a whole depends on the space.

Reproduction: every published s^2 and every published floor-hit count is reproduced exactly
(130,051 of 1,631,720 pairs in characters fold 1 against the published 130,051; 43,379 in whitened
word SVD fold 0 against 43,379), and every prototype and `noise_corrected` MRR, and all four band
MRRs per space, reproduce with a worst band gap of 0.00000.

## A calibrated profile scorer, and why no correction is uniformly best (`calibrated_profile_scorer.json`, 2026-09-23)

`src/calibrated_profile_scorer_v3.py`, with `tests/test_calibrated_profile_scorer.py`. The
prototype divides by ||m_l||, whose expectation carries the sampling inflation s^2 W_l; the
principled fix divides by an estimate of the label's true resultant length instead,
S_C = q.m_l / sqrt(r_tilde_l^2), with r_hat^2 the component-level U-statistic, empirical-Bayes
shrunk to a pooled prior and passed through a variance-stabilised positive part. Reading rules
were fixed before the run, with R4 (the pre-registered null) declared to OVERRIDE R1, and the
precedence implemented in the code rather than left to whoever writes the section.

| space | \|m\| band gradient, 20-49 minus 5-9, component-weighted | | | | |
|---|---|---|---|---|---|
| | prototype | exemplar_mean (= q.m, no norm) | znorm | noise_corrected | S_C |
| words, raw | +0.4332 | -0.1375 | -0.0623 | +0.1053 | **-0.1122** |
| characters, raw | +0.3394 | -0.1424 | -0.0193 | +0.0590 | **-0.1063** |
| semantic, raw | +0.1413 | -0.0620 | -0.1397 | -0.1505 | **-0.1046** |
| semantic, within-label whitening | +0.0736 | -0.1810 | +0.0640 | -0.0256 | **-0.0757** |
| word SVD-1024, within-label whitening | +0.2320 | -0.1477 | +0.2116 | -0.0248 | **-0.0098** |

**The size bias is large, and every calibration removes it - two of them by overshooting.** The
prototype's gradient is positive in every space and reaches +0.4332 in raw words: a label with 20
to 49 songs is answered far better than one with 5 to 9. S_C flattens it to between -0.11 and
-0.01, and the un-normalised dot (`exemplar_mean`) to between -0.06 and -0.18, both now favouring
SMALL labels. The flattest scorer in the lexical spaces is the simplest one in the literature: a
cohort Z-score, at -0.0193 in characters and -0.0623 in words.

| space | prototype | exemplar_mean | znorm | noise_corrected | S_C | label-macro penalty, prototype -> S_C |
|---|---|---|---|---|---|---|
| words, raw | 0.5020 | 0.3482 | 0.4840 | 0.5361 | 0.5097 | +0.0647 -> -0.0107 |
| characters, raw | 0.4310 | 0.2212 | 0.3237 | 0.4533 | 0.3975 | +0.0501 -> -0.0110 |
| semantic, raw | 0.2979 | 0.1050 | 0.2063 | 0.2611 | 0.2048 | +0.0166 -> -0.0206 |
| semantic, within-label whitening | 0.4136 | 0.3183 | 0.4112 | 0.3864 | 0.3803 | +0.0102 -> -0.0109 |
| word SVD-1024, within-label whitening | 0.5452 | 0.4240 | 0.5530 | 0.5285 | 0.5309 | +0.0305 -> +0.0034 |

All five MRRs are component-weighted, so they may be compared with the paired intervals.

**R1 is not met in any space, and R4 did not fire.** S_C is superior to the prototype only in raw
words; elsewhere it is not even non-inferior at the 0.005 margin. It does what it was built to do -
the label-macro penalty goes from +0.0647 to -0.0107 in raw words and from +0.0501 to -0.0110 in
characters, so the fairness gap between a random song and a random credited name essentially
closes - but it costs ranking accuracy, and against the published `noise_corrected` it is level in
whitened word SVD (+0.0024 [-0.0002, +0.0051]) and behind in the raw spaces.

The pre-registered null R4 - that small repertoires are under-determined rather than mis-scored -
did NOT fire: the share of own-label pairs with r_hat^2 <= 0 is 0.000 in the 5-9 band of every
space, and the mean empirical-Bayes shrinkage weight there is 0.695 in whitened word SVD. The
estimator's recovery simulation (in the test) shows r_hat^2 <= 0 in 47.9 per cent of labels at
n = 5 when r^2 = 0.03 in 1,024 dimensions, and unbiasedness at every n; the corpus's small labels
are better determined than that, because they hold at least five COMPONENTS and their r^2 is
larger. So the small band is read as mis-scored, and R1's verdict stands as the headline.

**What this section concludes.** The size bias is real, large, and removable, but no correction is
uniformly best: the principled estimator flattens the gradient furthest and loses MRR, the
published floor-capped scorer wins MRR in the raw lexical spaces and loses it in the whitened ones,
and a cohort Z-score lands closest to zero gradient while costing accuracy in three spaces. The
choice among them is a fairness choice about which estimand the study is answering, not a
statistical one, and the paper says so rather than naming a winner.

## The estimand 2x2, and a likelihood-ratio reading (`estimand_and_calibration.json`, 2026-09-23)

`src/estimand_and_calibration_v3.py`, with `tests/test_estimand_and_calibration.py`. Two gaps.

**Gap 1: the width factor is not a reusable number.** An earlier note here said the two-stage
intervals are 1.6 to 3.0 times as wide as the group-bootstrap ones and offered that as a
correction other leave-group-out studies could apply. Those two cells differ in BOTH the estimand
and the resampling, so the ratio conflated them. Filling the 2x2 over
14 contrasts: the total factor runs from 1.847 to
4.315 with median 2.936; the estimand factor alone runs
0.929 to 1.437, and the resampling factor
1.916 to 3.348. The share of the log total
attributable to the ESTIMAND has median 0.132 and can be negative
(-0.067), so roughly seven eighths of the widening is the
resampling and not the estimand. Neither factor is constant across contrasts. The number is
withdrawn as a reusable correction: another study must fill its own 2x2, and this one shows how.

**Gap 2: every metric here is a rank statistic, and the thesis is that scorers are estimators.**
A calibration that improved MRR while degrading the likelihood ratio would have been invisible. So
each system is also read as a detector: same-label against different-label trials, scored
leave-group-out exactly as retrieval is, with AUC, the cost of log-likelihood-ratio C_llr, and
min-C_llr after an optimal monotone (PAV) calibration, which separates discrimination from
calibration loss. The declared rule: a calibration counts as an improvement only where it lowers
min-C_llr as well as raising MRR, with both component-weighted intervals clear of the 0.005 band.

| space | calibration | dMRR, component-weighted | d(min-C_llr) | outcome |
|---|---|---|---|---|
| words, raw | znorm | -0.0180 | +0.0182 | no gain: MRR down and min_cllr up |
| words, raw | noise_corrected | +0.0340 | -0.0025 | a ranking gain with min_cllr unchanged within the declared band |
| characters, raw | znorm | -0.1073 | +0.0100 | no gain: MRR down and min_cllr up |
| characters, raw | noise_corrected | +0.0223 | +0.0041 | a ranking gain with min_cllr unchanged within the declared band |
| semantic, raw | znorm | -0.0916 | +0.0136 | no gain: MRR down and min_cllr up |
| semantic, raw | noise_corrected | -0.0367 | +0.0066 | no gain: MRR down and min_cllr up |
| semantic, within-label whitening | znorm | -0.0024 | +0.0008 | both unchanged within the declared band |
| semantic, within-label whitening | noise_corrected | -0.0272 | +0.0076 | no gain: MRR down and min_cllr up |
| word SVD-1024, within-label whitening | znorm | +0.0078 | -0.0069 | improvement: MRR up and min_cllr down |
| word SVD-1024, within-label whitening | noise_corrected | -0.0167 | -0.0011 | a ranking loss with min_cllr unchanged within the declared band |

**No calibration is an established improvement, and none is a ranking gain bought with a
calibration loss.** Z-normalisation raises min-C_llr - it is worse as a detector - in the raw
spaces where it also loses MRR, and improves both only in whitened word SVD. The published
`noise_corrected` scorer raises MRR in the two raw lexical spaces with min-C_llr unchanged inside
the band, and costs MRR in the whitened ones. The three estimands disagree about the verdict for
8 of the ten system-space pairs, which is the sharpest argument yet for stating the
estimand beside every number: the same calibration is an improvement under one weighting and not
under another.

## A local LLM re-ranking the protocol's retriever (`llm_rerank.json`, 2026-09-23)

`src/llm_rerank_v3.py`, with `tests/test_llm_rerank.py`. Zero-shot authorship attribution with an
instruction-tuned LLM is the current default in the literature, and its stated limitation is that it
does not scale to many candidate authors; this corpus has 226 credited labels. So the question is
asked in its scalable form: the protocol's own retriever - the raw jieba word TF-IDF prototype,
published MRR 0.4963, zero fitted parameters - proposes its top 10 labels, and a local
model chooses among them from example lyrics. The model is `Qwen/Qwen2.5-3B-Instruct` at revision
`aa8e72537993`, run offline in float16 on a NVIDIA GeForce RTX 5070 Laptop GPU with greedy decoding; every weight shard's
sha256 is in the payload. Candidates are shown as letters in an order shuffled per query, and no
artist name appears in any prompt, so the model cannot answer from what it knows about a rapper.
Each candidate is represented by 2 of its songs drawn at random from outside the query's leakage
group, truncated to 350 characters; the first prompt is 4,913 tokens. The subset is
1,000 queries drawn at random with seed 20260825; the true label is in the top 10 for
66.8% of them, which is the ceiling on what any re-ranking can reach. Rules were fixed in the
docstring before the run.

| | retriever | LLM re-ranked |
|---|---|---|
| MRR, query-weighted, subset | 0.4955 | 0.3251 |
| MRR, component-weighted, subset | 0.5008 | 0.3291 |
| recall@1 | 0.4090 | 0.0800 |
| top-1 correct among the 668 queries whose true label is offered | 0.6123 | 0.1198 |

Paired contrast, component-weighted: re-ranked minus retriever -0.1717 [-0.1891, -0.1541].
Abstentions (no candidate letter in the answer): main 3, reversed 2, blind 3.

**Controls, read before the result.**
C1, the same prompts with the candidates in reversed order, agree with the original choice for
20.3% of queries (floor 0.7). C2, the query replaced by a placeholder, is
correct for 6.9% against a chance level of 10% (ceiling 0.13). C3, the
memorisation probe - the query alone, the model asked to name the performer - matches the credited
label string for 1.8% of the subset.

**Reading.** R1 void: C1: agreement with the reversed order is 0.203, below 0.7: the model reads position

**The mechanism, in one table.** Which slot the model picks, per condition, against where the
true label actually sat (the shuffle puts it in every slot about equally, so a position reader
cannot do better than one in ten):

| slot | A | B | C | D | E | F | G | H | I | J | abstain |
|---|---|---|---|---|---|---|---|---|---|---|---|
| chosen, main | 396 | 49 | 21 | 26 | 4 | 156 | 5 | 2 | 2 | 336 | 3 |
| chosen, reversed | 413 | 40 | 17 | 32 | 5 | 150 | 5 | 0 | 2 | 334 | 2 |
| chosen, blind | 398 | 10 | 31 | 55 | 39 | 247 | 3 | 1 | 1 | 212 | 3 |
| true label's slot, main | 60 | 68 | 64 | 71 | 55 | 69 | 72 | 72 | 64 | 73 | - |

The model puts 888 of 1,000 choices on three slots (A, J, F: the first, the last and the middle of the list), and the blind
condition - no query at all - produces nearly the same histogram. That is a model reading the
shape of the prompt, not the lyrics, and it is why re-ranking with it costs the retriever a third
of its MRR. It is also the outcome the literature's own scaling caveat predicts for a model of
this size: the zero-shot results that motivate LLM attribution come from GPT-4-class models,
and a 3B model that must run locally so that no lyric leaves the machine is not one.

| band, songs per label | queries | retriever MRR | re-ranked MRR | retriever top-1 correct | LLM top-1 correct |
|---|---|---|---|---|---|
| 5-9 | 21 | 0.2568 | 0.1371 | 0.2381 | 0.0000 |
| 10-19 | 68 | 0.2579 | 0.1894 | 0.2059 | 0.0588 |
| 20-49 | 873 | 0.5238 | 0.3429 | 0.4318 | 0.0836 |
| 50-up | 38 | 0.4040 | 0.2623 | 0.3421 | 0.0789 |

Band MRRs are query-weighted over the subset's queries in that band and are description. The
prompt template, the candidate block and the probe template are recorded verbatim in the payload;
the prompts themselves and the model's answers stay in the private cache.

## The repeated-passage gate, with a size-matched control (`twin_control.json`, 2026-09-23)

`src/twin_control_v3.py`, with `tests/test_twin_control.py` (23 checks). The repeated-passage arm
above merges the leakage groups of every same-label pair of songs that share a 30-character run and
reads the prototype's drop (-0.018 words, -0.020 characters) as the price of duplicate text. That arm
confounds two things: merging removes twins AND shrinks the affected repertoires by one component
per merge, and this directory's own size analysis says shrinking a repertoire lowers MRR by itself.
This arm separates them with a control that shrinks the same labels by the same amount at random,
and asks the attention question on the queries that have no twin at all.

**The control.** In the same 91 labels arm (a) touches, each of its
138 clusters is replicated by drawing the same number of that label's OTHER groups, greedily matched on
component size, from the groups arm (a) did not merge - so the control cannot remove a cross-group
twin, only repertoire. Twenty seeded draws. One label has too few other groups for a full replica, so
every draw is short by one cluster and the control loses 1 fewer component than arm (a)
(195 against 196); that biases the residual toward "twin-specific", so the
reading below is conservative in that direction. Component-size match 0.93 to 0.94 per draw; the
control's largest merged group is 27 to 31 against arm (a)'s 42. Rules were fixed before the run;
the estimand of every number is stated beside it.

**Clause 1, the primary estimand: the attention gain on queries with no twin.** The complement set
holds the 6,524 queries whose own label contains no song sharing a passage with them; the
other 696 have at least one. Attention at the pre-specified temperature (the one the
attention arm selected: characters 10, words 20, whitened semantic 5) against the prototype,
component-weighted with a paired group-bootstrap interval:

| space | all 7,220 queries | no twin (complement) | has a twin | reading on the complement |
|---|---|---|---|---|
| words, raw | +0.0170 [+0.0131, +0.0208] | +0.0165 [+0.0126, +0.0203] | +0.0241 [+0.0087, +0.0411] | survives |
| characters, raw | +0.0167 [+0.0131, +0.0202] | +0.0151 [+0.0113, +0.0190] | +0.0385 [+0.0211, +0.0591] | survives |
| semantic, within-label whitening | +0.0338 [+0.0291, +0.0384] | +0.0315 [+0.0270, +0.0363] | +0.0660 [+0.0444, +0.0888] | survives |

**The attention gain survives the duplicate confound in both lexical spaces.** On the 6,524 queries that have no
twin, attention still beats the prototype by +0.0165 in words and +0.0151 in characters, and the
beta curve on that set still has its interior maximum (characters at beta 10), (semantic at beta 5), (words at beta 20).
The interior optimum is repertoire structure, not recurring text. Twins do add something on the
queries that have them - +0.0241 in words and +0.0385 in characters against +0.0165 and +0.0151
without - so a residual duplicate contribution exists on about a tenth of the queries; it is not what
the effect is made of.

By songs-per-label band on the complement set, component-weighted: characters 10-19 +0.0261 (428 queries), 20-49 +0.0147 (5,951); the 5-9 band (143 queries) is undecided at -0.0032 [-0.0179, +0.0080], and the
50-up band is withheld (2 queries).

**Clause 1b, the quintile split, and why it is read with care.** Splitting both sets by the query's
own top attention weight, the gain sits in the top-weight quintile and is bounded below the margin
where attention is spread, which the docstring pre-registered as "consistent with a residual
duplicate contribution" in words and characters (undecided in whitened semantic). That verdict is
carried as written, with a caveat the pre-registration did not state: where attention is spread
the attended profile IS the prototype (the beta -> 0 limit), so a near-zero gain there is partly a
property of the scorer rather than evidence about twins. The clean evidence on twins is the
complement set above, where no twin can be in play at all.

**Clause 2, the decomposition of the prototype's drop.** Residual = MRR(arm a) minus MRR(size-matched
control), query-weighted with a paired group-bootstrap interval per draw over the union of the
two groupings (a resampling unit must be a unit of both arms):

| space | arm (a) minus control, mean over 20 draws [min, max] | draws with the whole interval below zero | arm (a)'s published drop | verdict |
|---|---|---|---|---|
| words, raw | -0.0146 [-0.0153, -0.0138] | 20 of 20 | -0.0183 | twin-specific beyond the size control |
| characters, raw | -0.0171 [-0.0178, -0.0158] | 20 of 20 | -0.0200 | twin-specific beyond the size control |
| semantic, raw | -0.0066 [-0.0078, -0.0047] | 19 of 20 | -0.0079 | twin-specific beyond the size control |
| semantic, within-label whitening | -0.0128 [-0.0139, -0.0109] | 20 of 20 | -0.0134 | twin-specific beyond the size control |

**The drop is twin-specific, and repertoire shrinkage is a small part of it.** Removing the same
number of components at random costs the prototype only 0.001 to 0.004 of the recorded drop; the
remaining -0.015 to -0.017 in the lexical spaces is what removing the twins themselves costs. The
repeated-passage arm measured what it meant to, and its reading - that the headline ordering is not
driven by repeated passages - gains a control rather than losing a claim. (The published drops are
query-weighted `mrr` levels from `within_label_repeats.json`, so the residual is read on that estimand.)

**Clause 2 for the attention gain.** The same decomposition applied to the attention gain, as a
difference of differences: words +0.0005 with 20 of 20 draws wholly inside the 0.005 margin; characters -0.0003 with 20 of 20 draws wholly inside the 0.005 margin; semantic -0.0032 with 1 of 20 draws wholly inside the 0.005 margin.
The attention gain is the same under arm (a) and under the size-matched control in both lexical
spaces; whitened semantic is undecided by the quorum rule.

Reproduction: the published prototype, the published arm (a) MRRs, the published beta curves and the
published top-weight quantiles all reproduce (the attention gain on all queries recomputes to
+0.0167 against the published +0.0167 in characters, gap 0), the vectorised attention scorer equals a brute-force loop, and the
detector finds all 319 audit-rule pairs. The word SVD-1024 space is not scored here, as it was not in
the repeated-passage arm; its published attention gain is +0.0022, inside the estimand gap this
directory records. 19 minutes of CPU at below-normal priority; per-(arm, space) cells are
cached under a private directory and never published.

## Let the known songs compete (`competing_exemplars.json`, 2026-12-30)

`src/competing_exemplars.py`, `src/competing_exemplars_v3.py`. Two rap songs can be close because one artist wrote both, or
because both use what everybody in the genre uses. Here every song is rebuilt from all other songs at once (ridge
regression, ridge 1), so that the known songs compete for the credit; the credits of an artist's songs are added up and
divided by the length of the sum. No name is read before that last step and nothing is trained. The code and the rules by
which the result is read were pushed before the run (commit `f4d2ac6`).

Where these notes and the programs speak of a reader, or of a critical reading, of the manuscript, they mean checks made with the language
model that the article names (Claude, Anthropic), not peer review and not a judgement by the author.

The text is stricter than in the sections above: the lyrics as sung (`src/lyrics_as_sung_v3.py`), that is letters and digits
only, one script, no headings, no lines saying who performs, no names of staff and labels at the edges. 7,211 songs of the 226
artists have at least 50 letters left. Fold 0 (1,396 songs) chose the text and the features; folds 1-4 (5,815 songs) are the test.
The numbers are therefore not comparable with those above.

| 5,815 test songs, MRR | cosine with the average | competition | gain, songs | gain, artists |
|---|---|---|---|---|
| words | 0.4541 | 0.5655 | +0.1114 [0.1029, 0.1204] | +0.1634 [0.1411, 0.1856] |
| runs of 1-3 characters | 0.3284 | 0.5506 | +0.2222 [0.2124, 0.2323] | +0.2557 [0.2341, 0.2776] |
| meaning (BGE-M3) | 0.2550 | 0.3188 | +0.0638 [0.0556, 0.0722] | +0.0731 [0.0599, 0.0861] |
| the three joined | 0.4146 | 0.5941 | +0.1795 [0.1701, 0.1894] | +0.2169 [0.1968, 0.2392] |

For artists with 5-9 songs the words go from 0.0993 to 0.5014, for artists with 20 or more from 0.4787 to 0.5690. With one
threshold for all pairs of a song and an artist, the equal error rate of the joined score falls from 0.1926 to 0.1111. All five
rules hold: a gain in every space (R1), a larger one for small catalogues (R2), a gain for the joined score (R3), no help from
the song's own leakage group (R4: at most 0.0015), a lower equal error rate in every space (R5).

### Other corrections, the ridge and the crowd (`competing_exemplars_controls.json`)

The same songs, no training. Every rival has the setting that was best on fold 0; MRR over the 5,815 test songs, in brackets the mean over artists.

| rule | words | characters | meaning | joined |
|---|---|---|---|---|
| cosine | 0.4541 (0.3938) | 0.3284 (0.2822) | 0.2550 (0.2447) | 0.4146 (0.3634) |
| competition | 0.5655 (0.5572) | 0.5506 (0.5380) | 0.3188 (0.3178) | 0.5941 (0.5802) |
| average song subtracted | 0.4724 (0.4524) | 0.3206 (0.3020) | 0.2555 (0.2546) | 0.4280 (0.4084) |
| strongest patterns dropped | 0.5682 (0.5523) | 0.5112 (0.4973) | 0.2522 (0.2501) | 0.5592 (0.5418) |
| strongest patterns only | 0.5012 (0.4593) | 0.4334 (0.4032) | 0.2550 (0.2447) | 0.4757 (0.4403) |
| strongest patterns only, whitened | 0.4947 (0.4904) | 0.4680 (0.4741) | 0.2914 (0.2935) | 0.5590 (0.5583) |
| power | 0.5739 (0.5479) | 0.5383 (0.5103) | 0.3409 (0.3305) | 0.5863 (0.5565) |
| each feature on its own | 0.4808 (0.4246) | 0.3412 (0.2938) | 0.2554 (0.2470) | 0.4421 (0.3902) |
| partial correlation | 0.5576 (0.5498) | 0.5458 (0.5339) | 0.3122 (0.2958) | 0.5876 (0.5720) |
| CSLS | 0.5201 (0.4917) | 0.3504 (0.3226) | 0.2457 (0.2521) | 0.4567 (0.4299) |
| mutual proximity | 0.4823 (0.4430) | 0.3518 (0.3212) | 0.2277 (0.2344) | 0.4007 (0.3741) |
| Z-norm | 0.4169 (0.4408) | 0.2561 (0.2825) | 0.1809 (0.2013) | 0.3528 (0.3780) |
| noise-corrected average | 0.5150 (0.4882) | 0.4155 (0.3807) | 0.2264 (0.2493) | 0.4689 (0.4449) |
| competition, then Z-norm | 0.5646 (0.5565) | 0.5609 (0.5545) | 0.3160 (0.3151) | 0.6002 (0.5931) |
| competition, then noise-corrected average | 0.5656 (0.5573) | 0.5569 (0.5449) | 0.3193 (0.3192) | 0.6001 (0.5869) |
| Cosine Delta | 0.4280 (0.4246) |  |  |  |
| Cosine Delta, then competition | 0.3916 (0.4011) |  |  |  |
| correspondence analysis | 0.4296 (0.4229) |  |  |  |
| correspondence analysis, then competition | 0.4066 (0.4095) |  |  |  |
| JGAAP Mahalanobis | 0.3144 (0.2672) |  |  |  |
| BM25, an artist as one text | 0.4977 (0.4517) |  |  |  |
| BM25, song by song | 0.3398 (0.3323) |  |  |  |
| language model | 0.4169 (0.3834) |  |  |  |

Reading (C1: better or worse only if both intervals, over songs and over artists, leave zero). Joined, the competition is better than every other single correction; the closest are the partial correlation (+0.0064 [0.0038, 0.0090]) and the power (+0.0078 [0.0027, 0.0129]). For words two rules are not separated from it: dropping the three strongest patterns, and raising the strengths to the power 0.1. For meaning the power 0.25 is better (+0.0222). So what counts is that a few very strong shared patterns lose their weight; the ridge does it with one constant in every space. After the competition, Z-norm and the noise correction still add a little: joined +0.0062 [0.0010, 0.0115] and +0.0060 [0.0044, 0.0076] over songs.

CSLS, mutual proximity and Z-norm read a song's score next to what other songs score against the same artist. Since 1 January 2027 these scores, too, are worked out without the song in question; before, only the right artist was read next to scores that the song had helped to make, which told against the three rules (by up to 0.03 over songs). CSLS may also take more neighbours than before, up to all songs. Only these rows were calculated again. One reading changed: joined, the competition followed by Z-norm is now better than the competition alone, no longer 'not separated'.

The crowd (C2). Artists split in two halves, songs of one half attributed among its artists, only songs of the other half compete: 110% of the gain remains for words and 98% for meaning, so the crowd need not contain the candidates. 500 songs drawn at random give 0.5453 for words (all songs: 0.5655).

Partial correlation and the correction of each feature on its own contain the constant of the method. With the best constant on fold 0 for each of the three (C3), the competition is better than both in words, characters, meaning and joined (MRR, joined: competition 0.5925, partial correlation 0.5804, each feature on its own 0.4767; words: competition 0.5788, partial correlation 0.5748, each feature on its own 0.4976).

The ridge was fixed at 1 beforehand. MRR on the test songs for other values:

| ridge | 0.03 | 0.1 | 0.3 | 1 | 3 | 10 | 30 | 100 |
|---|---|---|---|---|---|---|---|---|
| words | 0.4926 | 0.5211 | 0.5423 | 0.5655 | 0.5788 | 0.5714 | 0.5442 | 0.5097 |
| characters | 0.5157 | 0.5328 | 0.5449 | 0.5506 | 0.5404 | 0.5067 | 0.4570 | 0.4002 |
| meaning | 0.3043 | 0.3161 | 0.3175 | 0.3188 | 0.3191 | 0.3142 | 0.3052 | 0.2857 |

### What the songs share and what is left (`competing_exemplars_anatomy.json`)

Words. An average pattern shared by songs has strength 1; the strongest has 323. It holds the everyday words of the language and supplies practically all of the average similarity between songs by different artists. The next ones set English against Chinese (59), street talk and southwestern dialect against love and longing (29), and love songs against rap about rap (16). The other songs can rebuild 43% of a song on average. After the competition 293 words supply half of the lead of a song's own artist; words used in at least 50 songs supply 84% of it, names of persons and places 7%. The file lists common vocabulary only (words used in at least 50 songs).

### Why: the size of a catalogue (`competing_exemplars_size.json`)

Three numbers from pairs of development songs: c, what two songs by different artists share; a, what two songs by one artist share on top; the rest is private to a song. They predict the cosine of a song with its own artist, (c+a)/sqrt(c+a+e/k), and with another artist, c/sqrt(c+a+e/k), for k known songs.

| space | c, cosine | a, cosine | c, competition | a, competition | right artist with 5-9 songs beats a random other one: cosine | competition |
|---|---|---|---|---|---|---|
| words | 0.0428 | 0.0167 | 0.00015 | 0.0042 | 47.8% | 91.6% |
| characters | 0.0353 | 0.0154 | 0.00014 | 0.0029 | 37.9% | 91.8% |
| meaning | 0.6376 | 0.0225 | 0.00265 | 0.0174 | 58.7% | 78.1% |

How the evidence is added up (MRR, all test songs / artists with 5-9 songs):

| rule | words | characters | meaning |
|---|---|---|---|
| similarities, sum | 0.1962 / 0.0223 | 0.1127 / 0.0076 | 0.0469 / 0.0046 |
| similarities, mean | 0.2549 / 0.4001 | 0.1384 / 0.3105 | 0.0937 / 0.1519 |
| similarities, fair share | 0.4541 / 0.0993 | 0.3284 / 0.0928 | 0.2550 / 0.1383 |
| credits, sum | 0.5446 / 0.1816 | 0.5240 / 0.1653 | 0.2924 / 0.0667 |
| credits, mean | 0.4575 / 0.6833 | 0.4523 / 0.6474 | 0.2336 / 0.4047 |
| credits, fair share | 0.5655 / 0.5014 | 0.5506 / 0.4368 | 0.3188 / 0.2520 |

The same songs with fewer known songs of their artist (joined, MRR):

| known songs | 1 | 2 | 3 | 5 | 10 | 20 | all |
|---|---|---|---|---|---|---|---|
| cosine | 0.0060 | 0.0080 | 0.0113 | 0.0208 | 0.0573 | 0.1924 | 0.4480 |
| noise-corrected average | 0.0110 | 0.0232 | 0.0331 | 0.0598 | 0.1742 | 0.4056 | 0.4817 |
| competition | 0.0889 | 0.1269 | 0.1594 | 0.2178 | 0.3353 | 0.4740 | 0.6052 |

Reading. Z1 holds in words, characters and meaning: after the competition the fair share finds more songs of artists with fewer than 20 songs than the plain sum, which ranks like a one-vs-rest ridge classifier. **Z2 does not hold.** After the competition, similarities turned into log-odds and simply added up stay behind the fair share by more than 0.01 for words (-0.0284 [-0.0334, -0.0232]) and characters (-0.0349 [-0.0408, -0.0295]); for meaning they are level over songs, not over artists. Z3 holds for words, characters and the three joined, and **fails for meaning**: with five known songs the noise-corrected average has the higher MRR there.

Helped or favoured? A rule that merely likes small catalogues also finds their artists more often. So look at the wrong artists: which share of the other wrong artists is one of them ahead of? 50% means that size brings no favour. First by the number of songs an artist has, then for one wrong artist cut to five songs while the right one keeps all:

| rule | space | 5-9 songs | 10-19 | 20-29 | 30-39 | 40 or more | cut to 5 songs |
|---|---|---|---|---|---|---|---|
| cosine | words | 12.7% | 25.6% | 43.0% | 58.8% | 65.9% | 8.5% [8.0, 9.0] |
| cosine | characters | 14.5% | 26.2% | 44.4% | 58.4% | 64.8% | 9.4% [8.6, 10.2] |
| cosine | meaning | 24.4% | 38.5% | 49.3% | 55.9% | 57.1% | 21.0% [20.0, 22.1] |
| cosine | joined | 13.9% | 27.4% | 45.2% | 58.6% | 64.0% | 9.4% [8.9, 10.0] |
| noise-corrected average | words | 18.0% | 36.8% | 52.7% | 55.5% | 57.8% | 11.0% [10.4, 11.7] |
| noise-corrected average | characters | 17.2% | 31.7% | 51.2% | 57.6% | 59.5% | 11.0% [10.0, 12.0] |
| noise-corrected average | meaning | 42.9% | 46.5% | 49.7% | 52.3% | 51.8% | 52.1% [50.2, 54.1] |
| noise-corrected average | joined | 21.6% | 36.1% | 51.6% | 56.2% | 57.4% | 17.3% [16.4, 18.3] |
| competition | words | 47.1% | 48.1% | 49.6% | 50.5% | 51.2% | 46.8% [46.2, 47.4] |
| competition | characters | 45.0% | 46.6% | 49.4% | 50.9% | 52.1% | 44.3% [43.6, 45.0] |
| competition | meaning | 46.4% | 48.1% | 49.5% | 50.8% | 51.3% | 46.7% [45.9, 47.5] |
| competition | joined | 45.1% | 46.9% | 49.5% | 51.0% | 51.9% | 44.8% [44.1, 45.5] |

Reading. Z4 asks whether a wrong artist cut to five songs is ahead of 45% to 55% of the others, the whole interval inside. After the competition it holds for words, meaning; elsewhere the share lies just below. For the cosine it holds nowhere, for the noise-corrected average for meaning. The average place is not everything, so Z5 looks at the top of the list: the MRR of the cut artist among the wrong ones, which is 0.0266 in a random order. It lies above that (small catalogues put on top without reason) for the competition: nowhere; for the noise-corrected average: meaning. MRR among the wrong artists at five known songs: cosine words 0.0051, characters 0.0051, meaning 0.0073, joined 0.0052; noise-corrected average words 0.0059, characters 0.0062, meaning 0.0727, joined 0.0065; competition words 0.0231, characters 0.0178, meaning 0.0211, joined 0.0184. With the catalogues as they are, artists with 5-9 songs come first among the wrong ones 0.78 (words), 0.62 (characters), 0.74 (meaning), 0.51 (joined) times as often as their share after the competition, and 0.14 (words), 0.69 (characters), 2.76 (meaning), 0.13 (joined) times with the noise-corrected average.

An even crowd (added after the main run). The known songs of one artist compete with each other as well. By the account above, a further known song lowers the score of its artist beyond 82 (words), 90 (characters), 31 (meaning) known songs. In an even crowd a song by an artist with m songs counts min(1, median / m), here with a median of 35, so that no artist weighs more than the one in the middle:

| space | as it is, songs | artists | even, songs | artists | difference, songs | artists |
|---|---|---|---|---|---|---|
| words | 0.5655 | 0.5572 | 0.5748 | 0.5599 | +0.0092 [0.0066, 0.0121] | +0.0027 [-0.0003, 0.0061] |
| characters | 0.5506 | 0.5380 | 0.5550 | 0.5352 | +0.0044 [0.0018, 0.0073] | -0.0027 [-0.0059, 0.0008] |
| meaning | 0.3188 | 0.3178 | 0.3210 | 0.3182 | +0.0022 [0.0007, 0.0038] | +0.0004 [-0.0013, 0.0020] |
| joined | 0.5941 | 0.5802 | 0.5979 | 0.5786 | +0.0038 [0.0014, 0.0064] | -0.0017 [-0.0046, 0.0013] |

Z6 (the even crowd costs the lyrics nothing: both intervals above -0.01) holds for words, characters, meaning, joined. The main result keeps the crowd as it was.

In the first run of the part with four folds known (votes against the fair share), the songs to be attributed had still competed. They no longer do; the file keeps the first numbers under `first_run`.

### Why artists with many songs gain too (`competing_exemplars_witnesses.json`)

Every known song of an artist is a witness, and an average of witnesses errs less only as far as they err independently. Measured with the development songs asked: what one song of the right artist tells, in units of the scatter of songs by wrong artists; how far two songs of the same wrong artist agree (correlation r); how many independent songs 5 or 40 known ones are worth, k / (1 + (k - 1) r). The lead of the right artist over wrong artists with about as many songs is predicted from these numbers and observed on the test songs of artists with at least 20 songs.

| space | rule | one song tells | agreement | 5 songs are worth | 40 songs are worth | lead, predicted | lead, observed |
|---|---|---|---|---|---|---|---|
| words | cosine | 0.998 | 0.1991 | 2.8 | 4.6 | 2.12 | 1.96 |
| words | competition | 1.097 | 0.0073 | 4.9 | 31.1 | 5.93 | 4.74 |
| characters | cosine | 0.635 | 0.3546 | 2.1 | 2.7 | 1.04 | 0.95 |
| characters | competition | 1.450 | 0.0167 | 4.7 | 24.2 | 6.95 | 5.02 |
| meaning | cosine | 0.386 | 0.1357 | 3.2 | 6.4 | 0.96 | 0.94 |
| meaning | competition | 0.499 | 0.0194 | 4.6 | 22.8 | 2.32 | 2.06 |

Reading. W1 (predicted leads within a third of the observed ones, more than half of the rise due to the lower agreement) holds for words and meaning and **fails for characters**, where the predicted lead after the competition is 38% too high. **W2 fails:** the rank correlation of the predicted lead and the MRR over the corrections is -0.26 (words), 0.88 (characters), 0.68 (meaning). For words the exceptions are Cosine Delta and correspondence analysis: their mean lead is large, their median lead is not, and the closest wrong artist stands out further. The file lists both for every correction.

| correction | words: lead predicted | mean | median | closest wrong artist | MRR | characters: lead predicted | mean | median | closest wrong artist | MRR | meaning: lead predicted | mean | median | closest wrong artist | MRR |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cosine | 2.11 | 1.92 | 1.48 | 2.48 | 0.4787 | 1.04 | 0.92 | 0.43 | 1.65 | 0.3466 | 0.96 | 0.90 | 0.89 | 2.54 | 0.2587 |
| average song subtracted | 2.68 | 2.38 | 1.80 | 2.41 | 0.4806 | 1.35 | 1.19 | 0.74 | 1.50 | 0.3272 | 1.49 | 1.36 | 1.23 | 2.59 | 0.2552 |
| each feature on its own | 3.05 | 2.64 | 1.96 | 2.73 | 0.5041 | 1.26 | 1.09 | 0.53 | 1.52 | 0.3598 | 1.16 | 1.07 | 1.04 | 2.58 | 0.2583 |
| strongest patterns dropped | 4.42 | 3.83 | 2.94 | 3.05 | 0.5750 | 4.57 | 3.65 | 2.42 | 2.87 | 0.5167 | 1.47 | 1.35 | 1.21 | 2.58 | 0.2520 |
| strongest patterns only | 2.37 | 2.05 | 1.54 | 2.57 | 0.5201 | 1.27 | 1.08 | 0.59 | 1.46 | 0.4478 | 0.96 | 0.90 | 0.89 | 2.54 | 0.2587 |
| strongest patterns only, whitened | 4.16 | 3.50 | 2.62 | 3.29 | 0.4982 | 4.87 | 3.60 | 2.32 | 3.35 | 0.4660 | 2.03 | 1.81 | 1.55 | 2.95 | 0.2890 |
| power | 5.43 | 4.46 | 3.32 | 3.35 | 0.5832 | 5.37 | 4.17 | 2.70 | 2.80 | 0.5485 | 2.37 | 2.07 | 1.78 | 3.03 | 0.3446 |
| partial correlation | 5.64 | 4.52 | 3.23 | 3.50 | 0.5609 | 6.54 | 4.88 | 3.06 | 3.43 | 0.5509 | 2.28 | 1.97 | 1.60 | 3.04 | 0.3169 |
| competition | 5.71 | 4.58 | 3.22 | 3.37 | 0.5690 | 6.75 | 5.00 | 2.94 | 3.12 | 0.5562 | 2.26 | 1.98 | 1.72 | 3.02 | 0.3179 |
| Cosine Delta | 5.70 | 4.24 | 2.57 | 3.76 | 0.4290 |  |  |  |  |  |  |  |  |  |  |
| Cosine Delta, then competition | 6.60 | 4.61 | 2.38 | 4.13 | 0.3883 |  |  |  |  |  |  |  |  |  |  |
| correspondence analysis | 4.92 | 3.71 | 2.28 | 3.31 | 0.4306 |  |  |  |  |  |  |  |  |  |  |
| correspondence analysis, then competition | 6.57 | 4.56 | 2.38 | 4.04 | 0.4046 |  |  |  |  |  |  |  |  |  |  |

### Is the artist in the list at all (`competing_exemplars_absent.json`)

Every test song is asked twice: with its artist known, and with all other songs of its artist hidden from everything, so that every name given is wrong. Area: the chance that there is more evidence for the best candidate of a song whose artist is known. Rightly named: songs of known artists that get the right name when the threshold lets 1%, 5% or 10% of the songs of unknown artists through.

| rule | space | area | 1% | 5% | 10% |
|---|---|---|---|---|---|
| cosine | words | 0.5969 | 3.2% | 12.1% | 17.9% |
| cosine | characters | 0.5577 | 2.6% | 7.8% | 12.2% |
| cosine | meaning | 0.5233 | 1.3% | 3.8% | 5.7% |
| cosine | joined | 0.5879 | 2.0% | 8.5% | 12.4% |
| noise-corrected average | words | 0.6118 | 3.0% | 12.5% | 19.1% |
| noise-corrected average | characters | 0.5907 | 2.5% | 9.2% | 15.0% |
| noise-corrected average | meaning | 0.5185 | 0.8% | 2.3% | 3.8% |
| noise-corrected average | joined | 0.5949 | 2.9% | 11.5% | 18.1% |
| competition | words | 0.6404 | 2.4% | 14.1% | 21.8% |
| competition | characters | 0.6169 | 2.8% | 12.8% | 20.6% |
| competition | meaning | 0.5519 | 1.7% | 6.0% | 8.9% |
| competition | joined | 0.6607 | 3.1% | 12.3% | 20.5% |

Reading. O1 and O2 hold in words, characters, meaning and joined: the competition is better than the cosine at noticing that an artist is not in the list, and it names more songs rightly at 10% false alarms, both intervals above zero (joined: area +0.0728 [0.0669, 0.0786]). The question stays hard for every rule: among 225 wrong names the best one often looks convincing.

### An average, examples or a hierarchy (`competing_exemplars_models.json`)

Four folds known, the fifth attributed (MRR). Before: plain cosines; after: the songs have competed.

| picture of an artist | words, before | after | characters, before | after | meaning, before | after | joined, before | after |
|---|---|---|---|---|---|---|---|---|
| average | 0.4276 | 0.5392 | 0.3023 | 0.5211 | 0.2456 | 0.2933 | 0.3889 | 0.5673 |
| nearest song | 0.2845 | 0.2778 | 0.1943 | 0.2699 | 0.1204 | 0.2101 | 0.3034 | 0.3533 |
| nearest k songs | 0.3578 | 0.4674 | 0.2113 | 0.4466 | 0.1247 | 0.2828 | 0.3181 | 0.4900 |
| weighted songs | 0.4480 | 0.5364 | 0.3347 | 0.5163 | 0.2846 | 0.3175 | 0.4314 | 0.5672 |
| several centres | 0.3784 | 0.4843 | 0.2759 | 0.4691 | 0.2403 | 0.2652 | 0.3802 | 0.5354 |
| hierarchy | 0.4838 | 0.5324 | 0.3845 | 0.5075 | 0.2436 | 0.2968 | 0.4308 | 0.5570 |
| artists compete | 0.5247 | 0.5383 | 0.4669 | 0.5196 | 0.2699 | 0.2892 | 0.5179 | 0.5658 |

Reading (A1: both intervals away from zero). Before the competition, weighted songs, the hierarchy and a competition among the artists' averages improve on the average for words and characters. After it, no richer picture does, for words, for characters and for the three joined; for meaning an average that leans toward the closest songs still helps. This is the second run: in the first (commit c0e366c) the songs of the fifth fold, which speak for nobody, had still taken part in the competition.

### Other encoders (`competing_exemplars_encoders.json`)

| encoder | cosine | average song subtracted | competition | gain, songs | with words and characters, after the competition |
|---|---|---|---|---|---|
| bge-m3 | 0.2550 | 0.2555 | 0.3188 | +0.0638 [0.0556, 0.0722] | 0.5941 |
| gte-large-zh | 0.2025 | 0.2035 | 0.2600 | +0.0575 [0.0495, 0.0658] | 0.5867 |
| mstyledistance | 0.0554 | 0.0594 | 0.1052 | +0.0498 [0.0440, 0.0558] | 0.5837 |
| qwen3-embedding-0.6b | 0.2144 | 0.2160 | 0.2705 | +0.0561 [0.0476, 0.0642] | 0.5800 |
| harrier-oss-v1-0.6b | 0.2593 | 0.2584 | 0.3466 | +0.0873 [0.0779, 0.0968] | 0.5944 |
| multilingual-authorship | 0.1485 | 0.1534 | 0.2892 | +0.1408 [0.1328, 0.1489] | 0.6094 |
| bge-m3, whole songs | 0.2718 | 0.2693 | 0.3153 | +0.0435 [0.0351, 0.0523] | 0.5917 |

Words and characters alone reach 0.5891 after the competition. What an encoder adds to them, over songs and over artists: bge-m3 +0.0050 [0.0008, 0.0095] and +0.0022 [-0.0041, 0.0082]; gte-large-zh -0.0024 [-0.0068, 0.0020] and -0.0034 [-0.0089, 0.0025]; mstyledistance -0.0054 [-0.0094, -0.0013] and -0.0068 [-0.0121, -0.0018]; qwen3-embedding-0.6b -0.0091 [-0.0137, -0.0046] and -0.0077 [-0.0141, -0.0013]; harrier-oss-v1-0.6b +0.0053 [0.0009, 0.0096] and +0.0059 [0.0002, 0.0118]; multilingual-authorship +0.0203 [0.0145, 0.0260] and +0.0171 [0.0101, 0.0243]; bge-m3, whole songs +0.0026 [-0.0019, 0.0070] and +0.0003 [-0.0057, 0.0060].

multilingual-authorship is Blablablab/multilingual-style-representation (Kim, Zhang and Jurgens, EMNLP 2025), trained on texts of millions of authors to recognise authors. It was added on 31 December 2026, after the results of the other five had been read, under the same rules E1 and E2; the figures of the other five did not change. The article uses BGE-M3, which had been fixed before. Its results on the public collections are in `competing_exemplars_authorship_encoder.json`.

### Is it the writing (`competing_exemplars_robustness.json`)

| text | songs | words, cosine | competition | characters, cosine | competition | meaning, cosine | competition | joined, cosine | competition |
|---|---|---|---|---|---|---|---|---|---|
| as sung | 5,815 | 0.4541 | 0.5655 | 0.3284 | 0.5506 | 0.2550 | 0.3188 | 0.4146 | 0.5941 |
| as typed | 5,815 | 0.5091 | 0.6381 | 0.4088 | 0.6368 | 0.2986 | 0.4024 | 0.4859 | 0.6706 |
| no headings, no credit words | 5,815 | 0.4522 | 0.5617 | 0.3267 | 0.5475 |  |  |  |  |
| no names | 5,815 | 0.4357 | 0.5409 | 0.3179 | 0.5286 |  |  |  |  |
| stripped | 5,815 | 0.4343 | 0.5386 | 0.3165 | 0.5272 | 0.2440 | 0.2904 | 0.3953 | 0.5710 |
| stripped, no guests | 5,312 | 0.4296 | 0.5326 | 0.3091 | 0.5208 | 0.2387 | 0.2809 | 0.3931 | 0.5633 |
| stripped, no shared passage | 5,815 | 0.4128 | 0.5220 | 0.2917 | 0.5092 | 0.2356 | 0.2752 | 0.3723 | 0.5564 |

All three rules hold: a gain in every version and space (B1); without any credited name, name behind a heading or credit word the joined score keeps 96% of its value (B2); a gain for words when every artist loses the half of the songs that is closest in meaning to the query (B3). The text as typed gives higher scores throughout: typing habits travel with an artist, which is why the lyrics as sung are the main text. Songs that are left out do not compete; in the first run they still did, and the file keeps those numbers under `left_out_songs_still_compete`.

Every artist loses the songs closest in meaning to the query, or as many at random (words, MRR):

| removed | cosine | competition | gain, songs | gain, artists |
|---|---|---|---|---|
| nothing removed | 0.4541 | 0.5655 | +0.1114 [0.1029, 0.1204] | +0.1634 [0.1411, 0.1856] |
| 25% removed, closest in meaning | 0.3708 | 0.4858 | +0.1149 [0.1065, 0.1238] | +0.1673 [0.1442, 0.1913] |
| 50% removed, closest in meaning | 0.2957 | 0.3944 | +0.0987 [0.0905, 0.1066] | +0.1389 [0.1190, 0.1593] |
| 75% removed, closest in meaning | 0.2135 | 0.2703 | +0.0569 [0.0504, 0.0638] | +0.0874 [0.0705, 0.1052] |
| 25% removed, at random | 0.4257 | 0.5315 | +0.1058 [0.0973, 0.1146] | +0.1556 [0.1330, 0.1768] |
| 50% removed, at random | 0.3767 | 0.4786 | +0.1019 [0.0936, 0.1104] | +0.1458 [0.1254, 0.1668] |
| 75% removed, at random | 0.3003 | 0.3776 | +0.0773 [0.0697, 0.0851] | +0.1113 [0.0939, 0.1296] |

Without the half that is closest in meaning, the gain is +0.0987, about what it is when a half is removed at random (+0.1019); without the closest three quarters it is +0.0569 against +0.0773. The first run had shown no gain without the closest three quarters (competition 0.2077, cosine 0.2135): the songs that had been taken away still took credit from the other songs of their artists. That conclusion is withdrawn.

### Systems trained on the artists' names (`competing_exemplars_trained.json`)

Every system knows the songs of four folds and attributes the fifth; for the competition, too, only these four folds compete. Every trained system gets two settings, the best on fold 0 for the mean over songs and the best for the mean over artists. Columns: MRR over the 5,815 test songs with the first, mean over artists with the second.

| system | words, songs | artists | characters, songs | artists | meaning, songs | artists | joined, songs | artists |
|---|---|---|---|---|---|---|---|---|
| cosine | 0.4276 | 0.3688 | 0.3023 | 0.2597 | 0.2456 | 0.2324 | 0.3889 | 0.3388 |
| competition | 0.5392 | 0.5262 | 0.5211 | 0.5047 | 0.2933 | 0.2916 | 0.5673 | 0.5509 |
| linear SVM | 0.5463 | 0.4960 | 0.5196 | 0.4687 | 0.2950 | 0.2721 | 0.5667 | 0.5171 |
| linear SVM, balanced | 0.5542 | 0.5000 | 0.5276 | 0.4730 | 0.2623 | 0.2363 | 0.5710 | 0.5196 |
| logistic regression | 0.5185 | 0.4479 | 0.4342 | 0.3664 | 0.2959 | 0.2867 | 0.5068 | 0.4428 |
| ridge classifier | 0.5222 | 0.4659 | 0.5036 | 0.4525 | 0.2743 | 0.2375 | 0.5400 | 0.4825 |
| ridge classifier, balanced | 0.5397 | 0.5173 | 0.5212 | 0.4946 | 0.2607 | 0.2655 | 0.5678 | 0.5413 |
| ridge classifier, over its length | 0.5497 | 0.5256 | 0.5304 | 0.5097 | 0.3007 | 0.2849 | 0.5690 | 0.5486 |
| within-artist whitening | 0.5095 | 0.4497 | 0.4263 | 0.3621 | 0.3019 | 0.2731 | 0.5002 | 0.4380 |
| feature sampling | 0.4435 | 0.3955 | 0.3142 | 0.2723 |  |  |  |  |
| fine-tuned encoder, cosine |  |  |  |  | 0.2575 | 0.2469 |  |  |
| fine-tuned encoder, competition |  |  |  |  | 0.3966 | 0.3868 |  |  |
| competition, fine-tuned encoder for meaning |  |  |  |  |  |  | 0.5953 | 0.5756 |

The competition minus the trained classifier that is strongest on fold 0. Last columns: MRR for artists with fewer than 20 songs, and the share of the other wrong artists that a wrong artist with fewer than 20 songs is ahead of (one half: no favour).

| space | chosen for | strongest trained classifier | its score | competition | difference | fewer than 20 songs: classifier | competition | wrong artists: classifier | competition |
|---|---|---|---|---|---|---|---|---|---|
| words | songs | linear SVM, balanced | 0.5542 | 0.5392 | -0.0150 [-0.0202, -0.0095] | 0.3058 | 0.4890 | 51.5% | 47.5% |
| words | artists | ridge classifier, over its length | 0.5256 | 0.5262 | +0.0006 [-0.0054, 0.0071] | 0.4557 | 0.4890 | 45.7% | 47.5% |
| characters | songs | linear SVM, balanced | 0.5276 | 0.5211 | -0.0066 [-0.0126, -0.0008] | 0.2944 | 0.4554 | 50.2% | 45.6% |
| characters | artists | ridge classifier, over its length | 0.5097 | 0.5047 | -0.0049 [-0.0099, -0.0002] | 0.4648 | 0.4554 | 46.7% | 45.6% |
| meaning | songs | linear SVM | 0.2950 | 0.2933 | -0.0017 [-0.0073, 0.0039] | 0.1941 | 0.2913 | 53.4% | 47.5% |
| meaning | artists | ridge classifier, over its length | 0.2849 | 0.2916 | +0.0067 [0.0020, 0.0113] | 0.2696 | 0.2913 | 47.8% | 47.5% |
| joined | songs | linear SVM | 0.5667 | 0.5673 | +0.0006 [-0.0043, 0.0056] | 0.3490 | 0.4954 | 53.5% | 46.0% |
| joined | artists | ridge classifier, over its length | 0.5486 | 0.5509 | +0.0023 [-0.0025, 0.0071] | 0.4857 | 0.4954 | 45.9% | 46.0% |

Reading. T1, over songs: as good as training (the interval stays above -0.01) in meaning, joined; better: nowhere. T2, over artists: as good in words, characters, meaning, joined; better: meaning. T3: a small trained reader on top of 19 summaries of the similarities changes the joined MRR by +0.0058 [0.0013, 0.0104] over songs and -0.0057 [-0.0127, 0.0015] over artists, so by the rule names are not shown to add anything on top. It weighs the size of a catalogue; for artists with fewer than 20 songs it falls from 0.5342 to 0.4869.

**In the wider search of the next section the joined score is no longer as good as training over songs.** Rules J1 and J3 there take the place of T1 and T2.

**The three rows of the fine-tuned encoder are not on equal terms with the rest.** Its vectors were made in September from the text as typed with the artist's name masked, which holds more clues than the lyrics as sung that every other system reads here. This was noticed when the results were read. `src/competing_exemplars_tuned_encoder_v3.py` gives the published and the fine-tuned encoder the same text.

### Training once more, with a search that leaves it every freedom (`competing_exemplars_trained_together.json`)

Two objections were made on 31 December 2026, after the comparison above had been read: one classifier for all descriptions is the usual way; and the three support vector machines whose scores are added had to be all plain or all balanced, with C in steps of ten. Here C runs from 0.01 to 1000 and the ridge from 0.03 to 30 in steps of about three, every description may have its own kind, and the settings of three joined classifiers are chosen together on fold 0. One classifier for all descriptions reads the three vectors side by side, the cosine for meaning with a weight u. Rules J1 to J3 were public before the run (docstring of `src/competing_exemplars_trained_together_v3.py`); they take the place of T1 and T2. Four folds known, the fifth attributed.

| description | system | chosen for | songs (MRR) | R@1 | artists (mean MRR) | fewer than 20 songs | the competition minus this, songs | artists |
|---|---|---|---|---|---|---|---|---|
| words | competition |  | 0.5392 | 0.4361 | 0.5262 | 0.4890 |  | |
| words | linear SVM | songs | 0.5550 | 0.4495 | 0.5015 | 0.3202 | -0.0158 [-0.0209, -0.0105] | +0.0246 [0.0101, 0.0399] |
| words | ridge classifier, over its length | songs | 0.5497 | 0.4411 | 0.5256 | 0.4557 | -0.0105 [-0.0148, -0.0064] | +0.0006 [-0.0054, 0.0065] |
| words | linear SVM | artists | 0.5508 | 0.4444 | 0.5000 | 0.3263 | -0.0116 [-0.0169, -0.0061] | +0.0261 [0.0119, 0.0412] |
| words | ridge classifier, over its length | artists | 0.5497 | 0.4411 | 0.5256 | 0.4557 | -0.0105 [-0.0148, -0.0064] | +0.0006 [-0.0054, 0.0065] |
| characters | competition |  | 0.5211 | 0.4131 | 0.5047 | 0.4554 |  | |
| characters | linear SVM | songs | 0.5276 | 0.4175 | 0.4730 | 0.2944 | -0.0066 [-0.0126, -0.0008] | +0.0317 [0.0174, 0.0467] |
| characters | ridge classifier, over its length | songs | 0.5304 | 0.4193 | 0.5080 | 0.4501 | -0.0093 [-0.0134, -0.0054] | -0.0033 [-0.0086, 0.0015] |
| characters | linear SVM | artists | 0.5196 | 0.4112 | 0.4687 | 0.3040 | +0.0015 [-0.0040, 0.0070] | +0.0360 [0.0223, 0.0504] |
| characters | ridge classifier, over its length | artists | 0.5277 | 0.4215 | 0.5097 | 0.4648 | -0.0066 [-0.0104, -0.0030] | -0.0049 [-0.0097, -0.0003] |
| meaning | competition |  | 0.2933 | 0.1954 | 0.2916 | 0.2913 |  | |
| meaning | linear SVM | songs | 0.2950 | 0.1955 | 0.2721 | 0.1941 | -0.0017 [-0.0073, 0.0039] | +0.0195 [0.0088, 0.0302] |
| meaning | ridge classifier, over its length | songs | 0.3007 | 0.2019 | 0.2897 | 0.2595 | -0.0073 [-0.0114, -0.0031] | +0.0019 [-0.0040, 0.0077] |
| meaning | linear SVM | artists | 0.2950 | 0.1955 | 0.2721 | 0.1941 | -0.0017 [-0.0073, 0.0039] | +0.0195 [0.0088, 0.0302] |
| meaning | ridge classifier, over its length | artists | 0.2921 | 0.1981 | 0.2849 | 0.2696 | +0.0012 [-0.0028, 0.0050] | +0.0067 [0.0019, 0.0114] |
| all descriptions | competition, joined |  | 0.5673 | 0.4592 | 0.5509 | 0.4954 |  | |
| all descriptions | competition, one matrix |  | 0.5569 | 0.4500 | 0.5410 | 0.4914 | +0.0104 [0.0070, 0.0141] | +0.0098 [0.0061, 0.0134] |
| all descriptions | linear SVM, joined | songs | 0.5730 | 0.4671 | 0.5271 | 0.3756 | -0.0056 [-0.0106, -0.0008] | +0.0237 [0.0122, 0.0356] |
| all descriptions | linear SVM, one for all descriptions | songs | 0.5767 | 0.4691 | 0.5194 | 0.3273 | -0.0093 [-0.0149, -0.0036] | +0.0315 [0.0168, 0.0477] |
| all descriptions | ridge classifier, over its length, joined | songs | 0.5736 | 0.4648 | 0.5525 | 0.4951 | -0.0063 [-0.0098, -0.0027] | -0.0017 [-0.0061, 0.0029] |
| all descriptions | ridge classifier, over its length, one for all descriptions | songs | 0.5777 | 0.4681 | 0.5533 | 0.4860 | -0.0103 [-0.0154, -0.0052] | -0.0024 [-0.0087, 0.0036] |
| all descriptions | linear SVM, joined | artists | 0.5733 | 0.4666 | 0.5267 | 0.3747 | -0.0060 [-0.0113, -0.0006] | +0.0241 [0.0123, 0.0359] |
| all descriptions | linear SVM, one for all descriptions | artists | 0.5767 | 0.4691 | 0.5194 | 0.3273 | -0.0093 [-0.0149, -0.0036] | +0.0315 [0.0168, 0.0477] |
| all descriptions | ridge classifier, over its length, joined | artists | 0.5736 | 0.4648 | 0.5525 | 0.4951 | -0.0063 [-0.0098, -0.0027] | -0.0017 [-0.0061, 0.0029] |
| all descriptions | ridge classifier, over its length, one for all descriptions | artists | 0.5777 | 0.4681 | 0.5533 | 0.4860 | -0.0103 [-0.0154, -0.0052] | -0.0024 [-0.0087, 0.0036] |

Settings, chosen on fold 0:

| classifier | on | chosen for | settings | MRR on the development texts |
|---|---|---|---|---|
| linear SVM | words | songs | C 3, balanced | 0.5572 |
| linear SVM | words | artists | C 10, balanced | 0.5307 |
| linear SVM | characters | songs | C 10, balanced | 0.5243 |
| linear SVM | characters | artists | C 10, plain | 0.4995 |
| linear SVM | meaning | songs | C 1, plain | 0.3170 |
| linear SVM | meaning | artists | C 1, plain | 0.2946 |
| linear SVM | one for all descriptions | songs | u 0.1, C 3, balanced | 0.5817 |
| linear SVM | one for all descriptions | artists | u 0.1, C 3, balanced | 0.5525 |
| linear SVM | joined | songs | words: C 10, balanced; characters: C 3, plain; meaning: C 30, plain | 0.5762 |
| linear SVM | joined | artists | words: C 10, balanced; characters: C 10, balanced; meaning: C 100, plain | 0.5550 |
| ridge classifier, over its length | words | songs | ridge 3, none | 0.5436 |
| ridge classifier, over its length | words | artists | ridge 3, none | 0.5378 |
| ridge classifier, over its length | characters | songs | ridge 1, against the rest | 0.5228 |
| ridge classifier, over its length | characters | artists | ridge 0.3, none | 0.5218 |
| ridge classifier, over its length | meaning | songs | ridge 3, none | 0.3087 |
| ridge classifier, over its length | meaning | artists | ridge 0.3, none | 0.3025 |
| ridge classifier, over its length | one for all descriptions | songs | u 0.3, ridge 1, against the rest | 0.5760 |
| ridge classifier, over its length | one for all descriptions | artists | u 0.3, ridge 1, against the rest | 0.5679 |
| ridge classifier, over its length | joined | songs | words: ridge 1, per artist; characters: ridge 0.3, none; meaning: ridge 3, against the rest | 0.5745 |
| ridge classifier, over its length | joined | artists | words: ridge 1, per artist; characters: ridge 0.3, none; meaning: ridge 3, against the rest | 0.5732 |

At an end of the range that was tried: none.

Reading. J3, words, mean over songs: the best trained system on fold 0 is linear SVM; the competition is as good (the interval stays above -0.01): no; better: no. J3, words, mean over artists: the best trained system on fold 0 is ridge classifier, over its length; the competition is as good (the interval stays above -0.01): yes; better: no. J3, characters, mean over songs: the best trained system on fold 0 is linear SVM; the competition is as good (the interval stays above -0.01): no; better: no. J3, characters, mean over artists: the best trained system on fold 0 is ridge classifier, over its length; the competition is as good (the interval stays above -0.01): yes; better: no. J3, meaning, mean over songs: the best trained system on fold 0 is linear SVM; the competition is as good (the interval stays above -0.01): yes; better: no. J3, meaning, mean over artists: the best trained system on fold 0 is ridge classifier, over its length; the competition is as good (the interval stays above -0.01): yes; better: yes. J1, all descriptions, mean over songs: the best trained system on fold 0 is linear SVM, one for all descriptions; the competition is as good (the interval stays above -0.01): no; better: no. J1, all descriptions, mean over artists: the best trained system on fold 0 is ridge classifier, over its length, joined; the competition is as good (the interval stays above -0.01): yes; better: no. J2, one classifier for all against three joined: linear SVM, mean over songs: not separated; ridge classifier, over its length, mean over songs: not separated; linear SVM, mean over artists: worse; ridge classifier, over its length, mean over artists: not separated.

The fits were calculated on a graphics card (`src/trained_on_a_card.py`). Largest difference to the figures of the earlier program where both calculated the same: competition 0.0000, support vector machines 0.0004, ridge classifiers 0.0001.

And without any tuning? Added on 31 December 2026 after the comparison had been read, without a rule: the divided ridge classifier with the constant of the method, ridge 1, and all songs weighted alike. Four folds known, the fifth attributed.

| description | the competition: songs | artists | fewer than 20 songs | divided ridge classifier, ridge 1: songs | artists | fewer than 20 songs | the competition minus this, songs | artists |
|---|---|---|---|---|---|---|---|---|
| words | 0.5392 | 0.5262 | 0.4890 | 0.5428 | 0.5228 | 0.4711 | -0.0036 [-0.0074, -0.0001] | +0.0034 [-0.0016, 0.0079] |
| characters | 0.5211 | 0.5047 | 0.4554 | 0.5290 | 0.5069 | 0.4506 | -0.0079 [-0.0116, -0.0043] | -0.0022 [-0.0069, 0.0021] |
| meaning | 0.2933 | 0.2916 | 0.2913 | 0.2961 | 0.2876 | 0.2684 | -0.0028 [-0.0064, 0.0007] | +0.0041 [-0.0006, 0.0087] |
| joined | 0.5673 | 0.5509 | 0.4954 | 0.5702 | 0.5478 | 0.4864 | -0.0029 [-0.0067, 0.0006] | +0.0031 [-0.0018, 0.0074] |

For the joined score the two are not separated, neither over songs nor over artists; the method is a little behind over songs for words and characters.

### A fine-tuned encoder on equal terms (`competing_exemplars_tuned_encoder.json`)

BGE-M3 as published and as fine-tuned on this collection in September (one adapter per fold), both reading the same text; four folds known, the fifth attributed, 5,788 songs of folds 1-4 (MRR).

| text | rule | published | fine-tuned | difference, songs | artists |
|---|---|---|---|---|---|
| as sung | cosine | 0.2462 | 0.2312 | -0.0150 [-0.0229, -0.0066] | -0.0086 [-0.0207, 0.0037] |
| as sung | competition | 0.2934 | 0.3609 | +0.0675 [0.0589, 0.0757] | +0.0648 [0.0533, 0.0764] |
| as typed, name masked | cosine | 0.2643 | 0.2578 | -0.0065 [-0.0150, 0.0023] | +0.0003 [-0.0127, 0.0138] |
| as typed, name masked | competition | 0.3338 | 0.3968 | +0.0630 [0.0545, 0.0718] | +0.0590 [0.0471, 0.0719] |
| joined with words and characters, as sung | cosine | 0.3890 | 0.3909 | +0.0019 [-0.0024, 0.0062] | +0.0003 [-0.0036, 0.0042] |
| joined with words and characters, as sung | competition | 0.5681 | 0.5789 | +0.0109 [0.0070, 0.0146] | +0.0102 [0.0060, 0.0144] |

Reading. N1, fine-tuning helps (both intervals): as sung, cosine: no; as sung, competition: yes; as typed, name masked, cosine: no; as typed, name masked, competition: yes. N2, the competition helps the fine-tuned encoder: as sung: yes; as typed, name masked: yes. N3, it adds to the joined score: yes; to words and characters alone: yes.

### Public collections, first run (`competing_exemplars_public_first_run.json`)

The recipe of the lyrics with nothing changed. The results split. In the news the competition is better throughout. In the two collections of poems, where a few poets have hundreds of texts, authors with few texts gain much and authors with many lose, so that words lose over texts while they gain over authors. In the forum the two rules are close. After this run had been read two things were changed, and the run stays on record. (1) Who competes: in the forum, in the comparison with trained classifiers and in the experiment with set catalogue sizes, the texts to be attributed had competed as well; now only known texts do. (2) An even crowd, in which no author counts for more than the author with the median number of texts, as an additional rule; it was worked out on development texts. The second run (`src/competing_exemplars_public.py`) kept the rules P1 to P4 and added P5; two collections that nobody had looked at test the even crowd (`src/competing_exemplars_fresh.py`, rules F1 to F5, published before any score). A third run on 1 January 2027 changed the limit of the even crowd and nothing else (section on the limit without the text in question).

MRR over texts, in brackets the mean over authors; first run, cosine and competition:

| collection | authors | texts | words: cosine | competition | characters: cosine | competition | meaning: cosine | competition | joined: cosine | competition |
|---|---|---|---|---|---|---|---|---|---|---|
| poems | 299 | 13,156 | 0.4333 (0.1731) | 0.3046 (0.2067) | 0.5000 (0.1686) | 0.5077 (0.2953) | 0.2325 (0.1554) | 0.2617 (0.1860) | 0.4972 (0.1900) | 0.5025 (0.3027) |
| ci | 295 | 9,572 | 0.3893 (0.1750) | 0.2981 (0.2163) | 0.4253 (0.1645) | 0.4603 (0.3091) | 0.2265 (0.1598) | 0.2491 (0.1955) | 0.4371 (0.1880) | 0.4779 (0.3330) |
| news | 50 | 3,993 | 0.8515 (0.8505) | 0.9086 (0.9083) | 0.8291 (0.8277) | 0.8927 (0.8923) | 0.7892 (0.7883) | 0.8355 (0.8349) | 0.8406 (0.8394) | 0.9018 (0.9016) |
| forum, same topic | 400 | 3,200 | 0.5790 (0.5790) | 0.5367 (0.5367) | 0.5318 (0.5318) | 0.5178 (0.5178) | 0.4519 (0.4519) | 0.4634 (0.4634) | 0.5830 (0.5830) | 0.5882 (0.5882) |
| forum, other topic | 400 | 3,200 | 0.1712 (0.1712) | 0.1733 (0.1733) | 0.1592 (0.1592) | 0.1632 (0.1632) | 0.1116 (0.1116) | 0.1190 (0.1190) | 0.1622 (0.1622) | 0.1838 (0.1838) |

### Four public collections, second run (`competing_exemplars_public.json`)

The recipe of the lyrics: features, encoder, ridge 1, joined score. Only known texts compete, and the even crowd stands beside the crowd as it is (in news and forum everybody has equally many texts, and the two are the same). Texts of the first fold only set the rivals' settings. MRR over texts, in brackets the mean over authors.

| collection | authors | texts | space | cosine | average text subtracted | noise-corrected average | competition | competition, even crowd | even crowd minus cosine, texts | authors |
|---|---|---|---|---|---|---|---|---|---|---|
| poems | 299 | 13,156 | words | 0.4333 (0.1731) | 0.3505 (0.2194) | 0.4341 (0.1740) | 0.3046 (0.2067) | 0.4438 (0.2232) | +0.0105 [0.0063, 0.0147] | +0.0501 [0.0422, 0.0587] |
| poems | 299 | 13,156 | characters | 0.5000 (0.1686) | 0.5166 (0.2999) | 0.5283 (0.2405) | 0.5077 (0.2953) | 0.5908 (0.2816) | +0.0909 [0.0861, 0.0959] | +0.1130 [0.1005, 0.1253] |
| poems | 299 | 13,156 | meaning | 0.2325 (0.1554) | 0.2165 (0.1644) | 0.0752 (0.1443) | 0.2617 (0.1860) | 0.2891 (0.1895) | +0.0566 [0.0515, 0.0618] | +0.0341 [0.0251, 0.0437] |
| poems | 299 | 13,156 | joined | 0.4972 (0.1900) | 0.4846 (0.2963) | 0.5145 (0.2366) | 0.5025 (0.3027) | 0.5767 (0.2923) | +0.0795 [0.0750, 0.0842] | +0.1023 [0.0923, 0.1128] |
| ci | 295 | 9,572 | words | 0.3893 (0.1750) | 0.3437 (0.2370) | 0.3922 (0.1796) | 0.2981 (0.2163) | 0.3967 (0.2372) | +0.0074 [0.0029, 0.0118] | +0.0622 [0.0522, 0.0728] |
| ci | 295 | 9,572 | characters | 0.4253 (0.1645) | 0.4715 (0.3029) | 0.4875 (0.2497) | 0.4603 (0.3091) | 0.5301 (0.3026) | +0.1048 [0.0991, 0.1106] | +0.1381 [0.1215, 0.1534] |
| ci | 295 | 9,572 | meaning | 0.2265 (0.1598) | 0.2118 (0.1745) | 0.0844 (0.1543) | 0.2491 (0.1955) | 0.2642 (0.1965) | +0.0377 [0.0323, 0.0429] | +0.0367 [0.0248, 0.0490] |
| ci | 295 | 9,572 | joined | 0.4371 (0.1880) | 0.4455 (0.3029) | 0.4680 (0.2429) | 0.4779 (0.3330) | 0.5258 (0.3163) | +0.0887 [0.0832, 0.0940] | +0.1283 [0.1132, 0.1449] |
| news | 50 | 3,993 | words | 0.8515 (0.8505) | 0.8569 (0.8566) | 0.8516 (0.8508) | 0.9086 (0.9083) | 0.9086 (0.9083) | +0.0571 [0.0503, 0.0642] | +0.0578 [0.0452, 0.0716] |
| news | 50 | 3,993 | characters | 0.8291 (0.8277) | 0.8365 (0.8356) | 0.8299 (0.8285) | 0.8927 (0.8923) | 0.8927 (0.8923) | +0.0636 [0.0556, 0.0712] | +0.0646 [0.0495, 0.0806] |
| news | 50 | 3,993 | meaning | 0.7892 (0.7883) | 0.7897 (0.7889) | 0.7898 (0.7890) | 0.8355 (0.8349) | 0.8355 (0.8349) | +0.0462 [0.0392, 0.0537] | +0.0466 [0.0334, 0.0608] |
| news | 50 | 3,993 | joined | 0.8406 (0.8394) | 0.8451 (0.8444) | 0.8401 (0.8389) | 0.9018 (0.9016) | 0.9018 (0.9016) | +0.0612 [0.0542, 0.0683] | +0.0622 [0.0483, 0.0771] |
| forum, same topic | 400 | 3,200 | words | 0.5790 (0.5790) | 0.5434 (0.5434) | 0.5790 (0.5790) | 0.5880 (0.5880) | 0.5880 (0.5880) | +0.0091 [0.0018, 0.0167] | +0.0091 [-0.0017, 0.0206] |
| forum, same topic | 400 | 3,200 | characters | 0.5318 (0.5318) | 0.5127 (0.5127) | 0.5333 (0.5333) | 0.5588 (0.5588) | 0.5588 (0.5588) | +0.0270 [0.0183, 0.0356] | +0.0270 [0.0139, 0.0409] |
| forum, same topic | 400 | 3,200 | meaning | 0.4519 (0.4519) | 0.4317 (0.4317) | 0.4523 (0.4523) | 0.4711 (0.4711) | 0.4711 (0.4711) | +0.0192 [0.0096, 0.0286] | +0.0192 [0.0040, 0.0357] |
| forum, same topic | 400 | 3,200 | joined | 0.5830 (0.5830) | 0.5453 (0.5453) | 0.5828 (0.5828) | 0.6073 (0.6073) | 0.6073 (0.6073) | +0.0243 [0.0160, 0.0327] | +0.0243 [0.0116, 0.0367] |
| forum, other topic | 400 | 3,200 | words | 0.1712 (0.1712) | 0.1751 (0.1751) | 0.1732 (0.1732) | 0.2049 (0.2049) | 0.2049 (0.2049) | +0.0338 [0.0278, 0.0395] | +0.0338 [0.0257, 0.0431] |
| forum, other topic | 400 | 3,200 | characters | 0.1592 (0.1592) | 0.1690 (0.1690) | 0.1578 (0.1578) | 0.1826 (0.1826) | 0.1826 (0.1826) | +0.0233 [0.0167, 0.0296] | +0.0233 [0.0135, 0.0333] |
| forum, other topic | 400 | 3,200 | meaning | 0.1116 (0.1116) | 0.1121 (0.1121) | 0.1113 (0.1113) | 0.1232 (0.1232) | 0.1232 (0.1232) | +0.0116 [0.0066, 0.0168] | +0.0116 [0.0047, 0.0184] |
| forum, other topic | 400 | 3,200 | joined | 0.1622 (0.1622) | 0.1672 (0.1672) | 0.1615 (0.1615) | 0.1972 (0.1972) | 0.1972 (0.1972) | +0.0349 [0.0291, 0.0405] | +0.0349 [0.0272, 0.0430] |

Reading (P1: both intervals above zero). The competition as used for the lyrics is better than the cosine: poems: characters, meaning; ci: characters, meaning, joined; news: words, characters, meaning, joined; forum, same topic: characters, meaning, joined; forum, other topic: words, characters, meaning, joined.

By the number of texts of the author (MRR):

| collection | space | rule | 5-9 | 10-19 | 20-49 | 50-99 | 100 or more |
|---|---|---|---|---|---|---|---|
| poems | words | cosine | 0.0719 | 0.1013 | 0.1573 | 0.2297 | 0.5648 |
| poems | words | competition | 0.1594 | 0.1810 | 0.2032 | 0.2304 | 0.3536 |
| poems | words | competition, even crowd | 0.1310 | 0.1515 | 0.2205 | 0.2917 | 0.5510 |
| poems | characters | cosine | 0.0436 | 0.0784 | 0.1083 | 0.2216 | 0.6767 |
| poems | characters | competition | 0.1868 | 0.2256 | 0.3002 | 0.3669 | 0.6099 |
| poems | characters | competition, even crowd | 0.1304 | 0.1694 | 0.2789 | 0.4204 | 0.7349 |
| poems | meaning | cosine | 0.0620 | 0.1537 | 0.2045 | 0.2118 | 0.2573 |
| poems | meaning | competition | 0.1157 | 0.1706 | 0.2087 | 0.2246 | 0.2933 |
| poems | meaning | competition, even crowd | 0.1098 | 0.1709 | 0.2107 | 0.2341 | 0.3322 |
| poems | joined | cosine | 0.0592 | 0.0972 | 0.1600 | 0.2767 | 0.6515 |
| poems | joined | competition | 0.1960 | 0.2384 | 0.3121 | 0.3744 | 0.5972 |
| poems | joined | competition, even crowd | 0.1472 | 0.1931 | 0.3000 | 0.4121 | 0.7092 |
| ci | words | cosine | 0.0546 | 0.1080 | 0.1761 | 0.3001 | 0.5753 |
| ci | words | competition | 0.1547 | 0.1985 | 0.2503 | 0.2662 | 0.3577 |
| ci | words | competition, even crowd | 0.1343 | 0.1748 | 0.2677 | 0.3530 | 0.5176 |
| ci | characters | cosine | 0.0338 | 0.0823 | 0.1433 | 0.3016 | 0.6647 |
| ci | characters | competition | 0.1869 | 0.2572 | 0.3688 | 0.4493 | 0.5522 |
| ci | characters | competition, even crowd | 0.1371 | 0.2076 | 0.3713 | 0.5091 | 0.6776 |
| ci | meaning | cosine | 0.0780 | 0.1710 | 0.2174 | 0.2261 | 0.2534 |
| ci | meaning | competition | 0.1299 | 0.2067 | 0.2208 | 0.2346 | 0.2839 |
| ci | meaning | competition, even crowd | 0.1288 | 0.1920 | 0.2241 | 0.2523 | 0.3075 |
| ci | joined | cosine | 0.0473 | 0.1053 | 0.1960 | 0.3466 | 0.6455 |
| ci | joined | competition | 0.2092 | 0.2956 | 0.3886 | 0.4640 | 0.5672 |
| ci | joined | competition, even crowd | 0.1591 | 0.2424 | 0.3773 | 0.5004 | 0.6640 |

P5, the two collections of poems. The even crowd repairs the competition (above the crowd as it is over texts, whole interval, and less than 0.01 lost over authors, whole interval): poems: words, meaning; ci: words, meaning. It is worth having (above the cosine, both intervals): poems: words, characters, meaning, joined; ci: words, characters, meaning, joined. Even crowd minus crowd as it is, over texts and over authors: poems: words +0.1392 [0.1344, 0.1441] and +0.0165 [0.0064, 0.0264], characters +0.0832 [0.0788, 0.0875] and -0.0137 [-0.0238, -0.0038], meaning +0.0274 [0.0244, 0.0307] and +0.0034 [-0.0002, 0.0071], joined +0.0743 [0.0701, 0.0787] and -0.0104 [-0.0198, -0.0015]; ci: words +0.0986 [0.0940, 0.1032] and +0.0208 [0.0121, 0.0300], characters +0.0698 [0.0653, 0.0743] and -0.0064 [-0.0163, 0.0034], meaning +0.0152 [0.0123, 0.0179] and +0.0010 [-0.0030, 0.0048], joined +0.0479 [0.0438, 0.0518] and -0.0167 [-0.0268, -0.0072]. Where it fails the first part, for characters and the joined score, it gains 0.05 to 0.08 over texts and takes a little from authors with few of them.

Classifiers trained on the authors' names, the same texts known to all (settings chosen for the mean over texts | over authors; the competition minus the classifier, with the even crowd where catalogues are uneven):

| collection | classifier | space | texts | difference | authors | difference |
|---|---|---|---|---|---|---|
| poems | ridge classifier | words | 0.4250 | -0.0099 [-0.0147, -0.0047] | 0.1442 | +0.0556 [0.0457, 0.0660] |
| poems | ridge classifier | characters | 0.5184 | +0.0481 [0.0435, 0.0527] | 0.1819 | +0.0788 [0.0687, 0.0893] |
| poems | ridge classifier | meaning | 0.3335 | -0.0575 [-0.0656, -0.0498] | 0.0816 | +0.0903 [0.0753, 0.1055] |
| poems | ridge classifier | words + characters | 0.5012 | +0.0402 [0.0356, 0.0448] | 0.1766 | +0.0789 [0.0683, 0.0900] |
| poems | support vector machine | words | 0.4468 | -0.0317 [-0.0360, -0.0273] | 0.1687 | +0.0311 [0.0230, 0.0397] |
| poems | support vector machine | characters | 0.5638 | +0.0027 [-0.0009, 0.0063] | 0.2223 | +0.0384 [0.0302, 0.0473] |
| poems | support vector machine | words + characters | 0.5421 | -0.0008 [-0.0048, 0.0033] | 0.2179 | +0.0376 [0.0290, 0.0474] |
| ci | ridge classifier | words | 0.3746 | -0.0030 [-0.0076, 0.0019] | 0.1519 | +0.0652 [0.0541, 0.0770] |
| ci | ridge classifier | characters | 0.4604 | +0.0383 [0.0338, 0.0426] | 0.2009 | +0.0795 [0.0686, 0.0914] |
| ci | ridge classifier | meaning | 0.2828 | -0.0289 [-0.0353, -0.0222] | 0.0971 | +0.0862 [0.0670, 0.1058] |
| ci | ridge classifier | words + characters | 0.4500 | +0.0315 [0.0269, 0.0360] | 0.1942 | +0.0774 [0.0657, 0.0899] |
| ci | support vector machine | words | 0.3933 | -0.0217 [-0.0259, -0.0174] | 0.1809 | +0.0362 [0.0268, 0.0457] |
| ci | support vector machine | characters | 0.5018 | -0.0031 [-0.0069, 0.0006] | 0.2388 | +0.0416 [0.0324, 0.0514] |
| ci | support vector machine | words + characters | 0.4840 | -0.0025 [-0.0061, 0.0013] | 0.2361 | +0.0355 [0.0261, 0.0455] |
| news | ridge classifier | words | 0.9009 | -0.0016 [-0.0054, 0.0020] | 0.9007 | -0.0017 [-0.0058, 0.0022] |
| news | ridge classifier | characters | 0.8898 | -0.0035 [-0.0069, -0.0002] | 0.8896 | -0.0036 [-0.0072, 0.0002] |
| news | ridge classifier | meaning | 0.8288 | -0.0007 [-0.0059, 0.0045] | 0.8284 | -0.0009 [-0.0084, 0.0069] |
| news | ridge classifier | words + characters | 0.9037 | -0.0037 [-0.0068, -0.0005] | 0.9035 | -0.0038 [-0.0081, 0.0011] |
| news | support vector machine | words | 0.9099 | -0.0107 [-0.0144, -0.0072] | 0.9097 | -0.0108 [-0.0145, -0.0074] |
| news | support vector machine | characters | 0.9013 | -0.0151 [-0.0199, -0.0103] | 0.9014 | -0.0154 [-0.0224, -0.0086] |
| news | support vector machine | words + characters | 0.9129 | -0.0128 [-0.0168, -0.0091] | 0.9128 | -0.0130 [-0.0188, -0.0078] |
| forum, same topic | ridge classifier | words | 0.5743 | +0.0137 [0.0096, 0.0179] | 0.5743 | +0.0137 [0.0083, 0.0197] |
| forum, same topic | ridge classifier | characters | 0.5373 | +0.0215 [0.0161, 0.0269] | 0.5373 | +0.0215 [0.0143, 0.0288] |
| forum, same topic | ridge classifier | meaning | 0.4469 | +0.0242 [0.0193, 0.0289] | 0.4469 | +0.0242 [0.0185, 0.0303] |
| forum, same topic | ridge classifier | words + characters | 0.5822 | +0.0220 [0.0173, 0.0267] | 0.5822 | +0.0220 [0.0162, 0.0281] |
| forum, same topic | support vector machine | words | 0.6188 | -0.0308 [-0.0362, -0.0256] | 0.6188 | -0.0308 [-0.0373, -0.0243] |
| forum, same topic | support vector machine | characters | 0.5858 | -0.0270 [-0.0331, -0.0208] | 0.5858 | -0.0270 [-0.0356, -0.0190] |
| forum, same topic | support vector machine | words + characters | 0.6315 | -0.0274 [-0.0327, -0.0219] | 0.6315 | -0.0274 [-0.0351, -0.0192] |
| forum, other topic | ridge classifier | words | 0.1998 | +0.0051 [0.0023, 0.0080] | 0.1998 | +0.0051 [0.0022, 0.0081] |
| forum, other topic | ridge classifier | characters | 0.1796 | +0.0030 [0.0004, 0.0057] | 0.1796 | +0.0030 [0.0000, 0.0061] |
| forum, other topic | ridge classifier | meaning | 0.1188 | +0.0045 [0.0009, 0.0080] | 0.1188 | +0.0045 [0.0005, 0.0085] |
| forum, other topic | ridge classifier | words + characters | 0.2061 | +0.0008 [-0.0016, 0.0030] | 0.2061 | +0.0008 [-0.0015, 0.0030] |
| forum, other topic | support vector machine | words | 0.2335 | -0.0286 [-0.0329, -0.0242] | 0.2335 | -0.0286 [-0.0346, -0.0230] |
| forum, other topic | support vector machine | characters | 0.2052 | -0.0226 [-0.0276, -0.0179] | 0.2052 | -0.0226 [-0.0290, -0.0167] |
| forum, other topic | support vector machine | words + characters | 0.2352 | -0.0283 [-0.0330, -0.0237] | 0.2352 | -0.0283 [-0.0348, -0.0222] |

The size of a catalogue set by us (news): the same reports, their author known from 5 to 50 others while ten journalists are known from each number; last column of numbers: everybody known from 23. MRR, mean over the 50 journalists.

| rule | space | 5 | 10 | 20 | 30 | 50 | everybody | advantage of 50 over 5 |
|---|---|---|---|---|---|---|---|---|
| cosine | words | 0.4162 | 0.6452 | 0.8021 | 0.8631 | 0.8966 | 0.8180 | +0.4804 [0.4259, 0.5284] |
| cosine | characters | 0.3169 | 0.5869 | 0.7742 | 0.8421 | 0.8762 | 0.7920 | +0.5593 [0.5114, 0.6063] |
| cosine | meaning | 0.5342 | 0.6868 | 0.7701 | 0.7958 | 0.8208 | 0.7628 | +0.2867 [0.2469, 0.3235] |
| cosine | joined | 0.4223 | 0.6586 | 0.8048 | 0.8589 | 0.8865 | 0.8136 | +0.4642 [0.4109, 0.5145] |
| noise-corrected average | words | 0.4163 | 0.6453 | 0.8023 | 0.8633 | 0.8963 | 0.8180 | +0.4800 [0.4257, 0.5291] |
| noise-corrected average | characters | 0.4726 | 0.7824 | 0.8008 | 0.8118 | 0.8112 | 0.7922 | +0.3387 [0.2953, 0.3839] |
| noise-corrected average | meaning | 0.6460 | 0.7472 | 0.7575 | 0.7597 | 0.7654 | 0.7633 | +0.1194 [0.0961, 0.1438] |
| noise-corrected average | joined | 0.5077 | 0.7402 | 0.8177 | 0.8502 | 0.8677 | 0.8132 | +0.3600 [0.3178, 0.4026] |
| competition | words | 0.6526 | 0.7653 | 0.8422 | 0.8734 | 0.8983 | 0.8475 | +0.2457 [0.2083, 0.2814] |
| competition | characters | 0.6285 | 0.7437 | 0.8260 | 0.8534 | 0.8844 | 0.8242 | +0.2559 [0.2181, 0.2942] |
| competition | meaning | 0.6003 | 0.7062 | 0.7742 | 0.7974 | 0.8196 | 0.7780 | +0.2193 [0.1851, 0.2525] |
| competition | joined | 0.6499 | 0.7634 | 0.8374 | 0.8667 | 0.8944 | 0.8389 | +0.2445 [0.2066, 0.2815] |
| competition, even crowd | words | 0.6269 | 0.7435 | 0.8244 | 0.8751 | 0.9124 | 0.8475 | +0.2855 [0.2455, 0.3266] |
| competition, even crowd | characters | 0.6097 | 0.7270 | 0.8116 | 0.8571 | 0.8973 | 0.8242 | +0.2876 [0.2461, 0.3286] |
| competition, even crowd | meaning | 0.5990 | 0.7007 | 0.7684 | 0.8055 | 0.8319 | 0.7780 | +0.2330 [0.1957, 0.2662] |
| competition, even crowd | joined | 0.6340 | 0.7462 | 0.8232 | 0.8693 | 0.9041 | 0.8389 | +0.2701 [0.2296, 0.3101] |

Reading. P2: size matters less after the competition than for the cosine for words, characters, meaning, joined, and less than for the noise-corrected average for words, characters, joined. P3: with equal catalogues there is still a gain for words, characters, meaning, joined.

The published division of the news (50 reports to learn from, 50 to attribute; share of right first places):

| texts | words/cosine | words/competition | words/support vector machine, C = 1 | characters/cosine | characters/competition | characters/support vector machine, C = 1 | meaning/cosine | meaning/competition | joined/cosine | joined/competition |
|---|---|---|---|---|---|---|---|---|---|---|
| news as published | 67.28% | 71.20% | 72.20% | 65.40% | 70.16% | 72.04% | 57.92% | 60.44% | 66.80% | 69.92% |
| news divided | 66.08% | 70.16% | 71.28% | 63.36% | 68.16% | 69.92% | 57.68% | 60.24% | 65.68% | 69.04% |

More candidates (forum; MRR, cosine | competition, mean of twenty draws of the authors to choose from):

| task | space | 50 authors | 100 authors | 200 authors | 400 authors |
|---|---|---|---|---|---|
| forum, same topic | words | 0.7972, 0.8125 | 0.7211, 0.7389 | 0.6441, 0.6569 | 0.5790, 0.5880 |
| forum, same topic | characters | 0.7312, 0.7819 | 0.6684, 0.7082 | 0.5936, 0.6279 | 0.5318, 0.5588 |
| forum, same topic | meaning | 0.7076, 0.7296 | 0.6152, 0.6305 | 0.5269, 0.5472 | 0.4519, 0.4711 |
| forum, same topic | joined | 0.7918, 0.8332 | 0.7205, 0.7599 | 0.6459, 0.6788 | 0.5830, 0.6073 |
| forum, other topic | words | 0.3670, 0.4391 | 0.3047, 0.3626 | 0.2267, 0.2732 | 0.1712, 0.2049 |
| forum, other topic | characters | 0.3418, 0.4051 | 0.2803, 0.3293 | 0.2112, 0.2460 | 0.1592, 0.1826 |
| forum, other topic | meaning | 0.2838, 0.2946 | 0.2166, 0.2337 | 0.1544, 0.1694 | 0.1116, 0.1232 |
| forum, other topic | joined | 0.3545, 0.4341 | 0.2895, 0.3576 | 0.2153, 0.2661 | 0.1622, 0.1972 |

### Two fresh collections (`competing_exemplars_fresh.json`)

Poems by 160 poets of the Song dynasty and posts by 120 other members of the forum corpus. Nobody had looked at a score on them when `src/competing_exemplars_fresh.py` and its rules F1 to F5 were published (commit d474999). They test the even crowd, which had been worked out on other collections.

Poems, MRR over texts, in brackets the mean over authors:

| collection | authors | texts | space | cosine | average text subtracted | noise-corrected average | competition | competition, even crowd | even crowd minus cosine, texts | authors |
|---|---|---|---|---|---|---|---|---|---|---|
| songshi | 160 | 11,732 | words | 0.5000 (0.1895) | 0.4043 (0.2523) | 0.5000 (0.1895) | 0.3884 (0.2518) | 0.5265 (0.2601) | +0.0265 [0.0221, 0.0306] | +0.0706 [0.0584, 0.0841] |
| songshi | 160 | 11,732 | characters | 0.5562 (0.1720) | 0.5652 (0.3479) | 0.5796 (0.2104) | 0.5998 (0.3573) | 0.6567 (0.3243) | +0.1005 [0.0949, 0.1056] | +0.1522 [0.1305, 0.1750] |
| songshi | 160 | 11,732 | meaning | 0.2514 (0.1828) | 0.2307 (0.1993) | 0.0868 (0.1711) | 0.2859 (0.2198) | 0.3061 (0.2198) | +0.0547 [0.0493, 0.0599] | +0.0371 [0.0248, 0.0502] |
| songshi | 160 | 11,732 | joined | 0.5603 (0.2092) | 0.5365 (0.3426) | 0.5682 (0.2476) | 0.5918 (0.3627) | 0.6480 (0.3384) | +0.0877 [0.0830, 0.0922] | +0.1292 [0.1118, 0.1480] |

By the number of poems of the author (MRR):

| collection | space | rule | 5-9 | 10-19 | 20-49 | 50-99 | 100 or more |
|---|---|---|---|---|---|---|---|
| songshi | words | cosine | 0.0534 | 0.0819 | 0.1041 | 0.2072 | 0.5963 |
| songshi | words | competition | 0.1653 | 0.2101 | 0.2178 | 0.2811 | 0.4273 |
| songshi | words | competition, even crowd | 0.1269 | 0.1529 | 0.1679 | 0.3186 | 0.6037 |
| songshi | characters | cosine | 0.0109 | 0.0447 | 0.0514 | 0.1817 | 0.6778 |
| songshi | characters | competition | 0.1678 | 0.3004 | 0.3096 | 0.4370 | 0.6637 |
| songshi | characters | competition, even crowd | 0.1132 | 0.2070 | 0.2075 | 0.4217 | 0.7494 |
| songshi | meaning | cosine | 0.0692 | 0.1612 | 0.1651 | 0.2786 | 0.2588 |
| songshi | meaning | competition | 0.1288 | 0.2140 | 0.1708 | 0.2644 | 0.3018 |
| songshi | meaning | competition, even crowd | 0.1261 | 0.2055 | 0.1578 | 0.2718 | 0.3275 |
| songshi | joined | cosine | 0.0410 | 0.0827 | 0.0829 | 0.2495 | 0.6678 |
| songshi | joined | competition | 0.1917 | 0.2925 | 0.3109 | 0.4429 | 0.6521 |
| songshi | joined | competition, even crowd | 0.1446 | 0.2220 | 0.2284 | 0.4337 | 0.7339 |

Members: the same posts attributed six times, their author known from 5 to 160 others (MRR; the last columns: advantage of 160 over 5, and 160 minus 40):

| rule | space | 5 | 10 | 20 | 40 | 80 | 160 | all | 160 minus 5 | 160 minus 40 |
|---|---|---|---|---|---|---|---|---|---|---|
| cosine | words | 0.1507 | 0.3382 | 0.6266 | 0.8296 | 0.9277 | 0.9456 | 0.6364 | +0.7949 [0.7515, 0.8335] | +0.1160 [0.0891, 0.1459] |
| cosine | characters | 0.1100 | 0.3134 | 0.6230 | 0.8115 | 0.8965 | 0.9205 | 0.6125 | +0.8104 [0.7700, 0.8472] | +0.1090 [0.0829, 0.1362] |
| cosine | meaning | 0.3247 | 0.5357 | 0.6588 | 0.7009 | 0.7358 | 0.7583 | 0.6190 | +0.4337 [0.3912, 0.4810] | +0.0574 [0.0303, 0.0839] |
| cosine | joined | 0.1787 | 0.4225 | 0.6924 | 0.8220 | 0.8993 | 0.9249 | 0.6566 | +0.7463 [0.7012, 0.7894] | +0.1029 [0.0738, 0.1326] |
| average text subtracted | words | 0.4349 | 0.6062 | 0.7560 | 0.8417 | 0.9058 | 0.9236 | 0.7447 | +0.4887 [0.4431, 0.5349] | +0.0819 [0.0585, 0.1061] |
| average text subtracted | characters | 0.4374 | 0.5839 | 0.7155 | 0.8045 | 0.8622 | 0.8924 | 0.7160 | +0.4550 [0.4065, 0.5016] | +0.0880 [0.0663, 0.1122] |
| average text subtracted | meaning | 0.4099 | 0.5489 | 0.6412 | 0.6850 | 0.7177 | 0.7511 | 0.6256 | +0.3412 [0.2943, 0.3871] | +0.0661 [0.0382, 0.0955] |
| average text subtracted | joined | 0.4588 | 0.6256 | 0.7480 | 0.8231 | 0.8840 | 0.9083 | 0.7413 | +0.4496 [0.4001, 0.4960] | +0.0852 [0.0593, 0.1126] |
| noise-corrected average | words | 0.7259 | 0.7922 | 0.8210 | 0.8241 | 0.8467 | 0.8369 | 0.8078 | +0.1110 [0.0714, 0.1484] | +0.0128 [-0.0082, 0.0349] |
| noise-corrected average | characters | 0.7358 | 0.7413 | 0.7402 | 0.7588 | 0.7662 | 0.7690 | 0.7519 | +0.0332 [-0.0007, 0.0689] | +0.0102 [-0.0113, 0.0309] |
| noise-corrected average | meaning | 0.5233 | 0.6821 | 0.6731 | 0.6606 | 0.6580 | 0.6590 | 0.6427 | +0.1357 [0.0965, 0.1773] | -0.0016 [-0.0247, 0.0214] |
| noise-corrected average | joined | 0.7262 | 0.8068 | 0.8141 | 0.8209 | 0.8404 | 0.8254 | 0.8056 | +0.0992 [0.0670, 0.1330] | +0.0046 [-0.0149, 0.0247] |
| competition | words | 0.5775 | 0.7189 | 0.8269 | 0.8876 | 0.9427 | 0.9556 | 0.8182 | +0.3781 [0.3352, 0.4238] | +0.0680 [0.0474, 0.0900] |
| competition | characters | 0.5377 | 0.6802 | 0.7731 | 0.8671 | 0.9223 | 0.9371 | 0.7863 | +0.3994 [0.3556, 0.4451] | +0.0700 [0.0512, 0.0915] |
| competition | meaning | 0.4558 | 0.5825 | 0.6955 | 0.7609 | 0.8148 | 0.8251 | 0.6891 | +0.3693 [0.3252, 0.4131] | +0.0642 [0.0371, 0.0930] |
| competition | joined | 0.5923 | 0.7297 | 0.8334 | 0.8976 | 0.9442 | 0.9600 | 0.8262 | +0.3677 [0.3194, 0.4127] | +0.0624 [0.0450, 0.0814] |
| competition, even crowd | words | 0.5141 | 0.6715 | 0.7849 | 0.8710 | 0.9526 | 0.9734 | 0.7946 | +0.4593 [0.4147, 0.5047] | +0.1024 [0.0789, 0.1287] |
| competition, even crowd | characters | 0.4986 | 0.6474 | 0.7526 | 0.8571 | 0.9288 | 0.9578 | 0.7737 | +0.4592 [0.4107, 0.5094] | +0.1007 [0.0779, 0.1257] |
| competition, even crowd | meaning | 0.4497 | 0.5667 | 0.6701 | 0.7485 | 0.8144 | 0.8471 | 0.6828 | +0.3973 [0.3526, 0.4402] | +0.0986 [0.0701, 0.1271] |
| competition, even crowd | joined | 0.5376 | 0.6871 | 0.7939 | 0.8792 | 0.9452 | 0.9701 | 0.8022 | +0.4324 [0.3878, 0.4810] | +0.0909 [0.0688, 0.1154] |

Who comes first when the wrong member does, joined: share of these cases by the number of known posts of the member named (a random order would give each number about one sixth):

| rule | 5 | 10 | 20 | 40 | 80 | 160 |
|---|---|---|---|---|---|---|
| cosine | 0.002 | 0.011 | 0.054 | 0.170 | 0.296 | 0.469 |
| average text subtracted | 0.031 | 0.063 | 0.122 | 0.197 | 0.246 | 0.342 |
| noise-corrected average | 0.257 | 0.258 | 0.160 | 0.125 | 0.103 | 0.098 |
| competition | 0.093 | 0.120 | 0.162 | 0.202 | 0.198 | 0.224 |
| competition, even crowd | 0.053 | 0.070 | 0.106 | 0.157 | 0.231 | 0.382 |

Mean score of the right member by the number of known posts:

| rule | space | 5 | 10 | 20 | 40 | 80 | 160 |
|---|---|---|---|---|---|---|---|
| competition | words | 0.0398 | 0.0497 | 0.0597 | 0.0668 | 0.0681 | 0.0636 |
| competition, even crowd | words | 0.0434 | 0.0539 | 0.0640 | 0.0767 | 0.0949 | 0.1094 |
| competition | characters | 0.0601 | 0.0729 | 0.0871 | 0.0979 | 0.0997 | 0.0934 |
| competition, even crowd | characters | 0.0655 | 0.0791 | 0.0929 | 0.1089 | 0.1289 | 0.1435 |
| competition | meaning | 0.1192 | 0.1456 | 0.1723 | 0.1872 | 0.1903 | 0.1799 |
| competition, even crowd | meaning | 0.1280 | 0.1533 | 0.1766 | 0.1945 | 0.2142 | 0.2273 |

For the members the limit was not needed. Taken over the six numbers, the crowd as it is finds more than the even one: joined, even minus as it is -0.0240 [-0.0278, -0.0204] over posts, [-0.0286, -0.0196] over members. We had expected the crowd as it is to do worse with 160 known posts than with 40, because an author's own texts compete: the turning point of the account lies at words 37, characters 27, meaning 11 posts. The mean score of the right member does fall between 80 and 160, but the member is still found more often. The noise-corrected average is level with the even crowd over the six numbers (joined, even minus noise-corrected -0.0034 [-0.0129, 0.0069] over posts, [-0.0213, 0.0154] over members), behind the crowd as it is (+0.0206 [0.0109, 0.0311] over posts, [0.0019, 0.0406] over members), and best for members known from five or ten posts; it names these too often and loses with 80 and 160. In the poems, authors with fewer than twenty pay for the limit: joined, 0.2554 with the crowd as it is, 0.1936 with the even one, 0.2393 with the average text subtracted, 0.0674 with the cosine.

Reading. F1, the even crowd is above the cosine, both intervals: poems, words, characters, meaning, joined; members, words, characters, meaning, joined. F2, in the poems it repairs what the crowd as it is does to authors with many texts: words, meaning. F3, the number of known posts matters less than for the cosine: words, characters, meaning, joined. F4, 160 known posts are no worse than 40: even crowd, words, characters, meaning, joined; crowd as it is, words, characters, meaning, joined; cosine, words, characters, meaning, joined.

Trained classifiers on the poems, the same texts known to all (F5):

| collection | classifier | space | texts | difference | authors | difference |
|---|---|---|---|---|---|---|
| songshi | ridge classifier | words | 0.5170 | -0.0222 [-0.0280, -0.0169] | 0.1671 | +0.0632 [0.0478, 0.0803] |
| songshi | ridge classifier | characters | 0.6087 | +0.0220 [0.0166, 0.0269] | 0.2113 | +0.0792 [0.0623, 0.0977] |
| songshi | ridge classifier | meaning | 0.3859 | -0.0890 [-0.0981, -0.0802] | 0.1024 | +0.1012 [0.0763, 0.1256] |
| songshi | ridge classifier | words + characters | 0.5983 | +0.0186 [0.0135, 0.0235] | 0.2074 | +0.0780 [0.0612, 0.0970] |
| songshi | support vector machine | words | 0.5340 | -0.0392 [-0.0444, -0.0343] | 0.1931 | +0.0372 [0.0238, 0.0520] |
| songshi | support vector machine | characters | 0.6375 | -0.0067 [-0.0114, -0.0026] | 0.2459 | +0.0447 [0.0308, 0.0606] |
| songshi | support vector machine | words + characters | 0.6284 | -0.0115 [-0.0159, -0.0072] | 0.2430 | +0.0424 [0.0282, 0.0572] |

### Why the median? (`competing_exemplars_limits.json`)

No test: written after the even crowd had been fixed and published, and nothing was changed because of it. MRR over texts, in brackets the mean over authors; for the members in brackets the MRR of authors known from 160 posts. Poems and ci: four folds known, the fifth attributed. What the texts are worth: a text by an author with m texts counts 1 / (1 + (m - 1) r), the weight that the account suggests.

| space | crowd | Tang poems | ci | Song poems | forum members |
|---|---|---|---|---|---|
| words | no limit | 0.2812 (0.1847) | 0.2726 (0.1999) | 0.3642 (0.2210) | 0.8182 (0.9556) |
| words | first quartile | 0.4185 (0.1990) | 0.3782 (0.2174) | 0.4969 (0.2238) | 0.7643 (0.9677) |
| words | median | 0.4151 (0.1999) | 0.3716 (0.2171) | 0.4948 (0.2303) | 0.7946 (0.9734) |
| words | mean | 0.3863 (0.1960) | 0.3450 (0.2126) | 0.4650 (0.2291) | 0.8065 (0.9736) |
| words | third quartile | 0.3865 (0.1961) | 0.3363 (0.2110) | 0.4668 (0.2294) | 0.8131 (0.9712) |
| words | every author the same | 0.4289 (0.1967) | 0.3826 (0.2092) | 0.5107 (0.2253) | 0.7430 (0.9756) |
| words | cut to the median at random | 0.4160 (0.1960) | 0.3729 (0.2135) | 0.4935 (0.2214) | 0.7754 (0.9673) |
| words | own texts stand aside | 0.3188 (0.1893) | 0.2915 (0.2027) | 0.4084 (0.2261) | 0.7899 (0.9621) |
| words | what the texts are worth | 0.3564 (0.1951) | 0.3072 (0.2078) | 0.4202 (0.2290) | 0.7915 (0.9688) |
| characters | no limit | 0.4861 (0.2761) | 0.4285 (0.2880) | 0.5741 (0.3235) | 0.7863 (0.9371) |
| characters | first quartile | 0.5636 (0.2543) | 0.5002 (0.2748) | 0.6217 (0.2754) | 0.7533 (0.9512) |
| characters | median | 0.5665 (0.2607) | 0.4987 (0.2804) | 0.6308 (0.2905) | 0.7737 (0.9578) |
| characters | mean | 0.5521 (0.2716) | 0.4805 (0.2835) | 0.6251 (0.3071) | 0.7812 (0.9580) |
| characters | third quartile | 0.5520 (0.2714) | 0.4751 (0.2848) | 0.6254 (0.3058) | 0.7843 (0.9532) |
| characters | every author the same | 0.5705 (0.2509) | 0.5047 (0.2692) | 0.6346 (0.2774) | 0.7341 (0.9597) |
| characters | cut to the median at random | 0.5620 (0.2534) | 0.4967 (0.2707) | 0.6230 (0.2765) | 0.7624 (0.9515) |
| characters | own texts stand aside | 0.5104 (0.2757) | 0.4407 (0.2860) | 0.6021 (0.3192) | 0.7573 (0.9470) |
| characters | what the texts are worth | 0.5414 (0.2786) | 0.4608 (0.2883) | 0.6175 (0.3197) | 0.7656 (0.9514) |
| meaning | no limit | 0.2482 (0.1698) | 0.2340 (0.1794) | 0.2723 (0.2021) | 0.6891 (0.8251) |
| meaning | first quartile | 0.2769 (0.1714) | 0.2567 (0.1842) | 0.2969 (0.2052) | 0.6730 (0.8394) |
| meaning | median | 0.2760 (0.1719) | 0.2540 (0.1832) | 0.2969 (0.2037) | 0.6828 (0.8471) |
| meaning | mean | 0.2698 (0.1720) | 0.2486 (0.1827) | 0.2912 (0.2035) | 0.6863 (0.8441) |
| meaning | third quartile | 0.2699 (0.1721) | 0.2476 (0.1825) | 0.2917 (0.2041) | 0.6877 (0.8411) |
| meaning | every author the same | 0.2772 (0.1679) | 0.2548 (0.1813) | 0.3018 (0.1969) | 0.6650 (0.8546) |
| meaning | cut to the median at random | 0.2726 (0.1704) | 0.2517 (0.1816) | 0.2915 (0.2020) | 0.6772 (0.8427) |
| meaning | own texts stand aside | 0.2717 (0.1700) | 0.2452 (0.1792) | 0.2995 (0.2016) | 0.6695 (0.8529) |
| meaning | what the texts are worth | 0.2756 (0.1731) | 0.2521 (0.1837) | 0.2934 (0.2059) | 0.6739 (0.8324) |
| joined | no limit | 0.4776 (0.2774) | 0.4424 (0.3069) | 0.5616 (0.3285) | 0.8262 (0.9600) |
| joined | first quartile | 0.5484 (0.2615) | 0.4973 (0.2867) | 0.6128 (0.2904) | 0.7770 (0.9636) |
| joined | median | 0.5505 (0.2673) | 0.4982 (0.2921) | 0.6204 (0.3035) | 0.8022 (0.9701) |
| joined | mean | 0.5389 (0.2743) | 0.4856 (0.2994) | 0.6154 (0.3162) | 0.8138 (0.9704) |
| joined | third quartile | 0.5390 (0.2743) | 0.4816 (0.3007) | 0.6159 (0.3155) | 0.8210 (0.9703) |
| joined | every author the same | 0.5551 (0.2563) | 0.5031 (0.2829) | 0.6262 (0.2911) | 0.7645 (0.9718) |
| joined | cut to the median at random | 0.5473 (0.2594) | 0.4954 (0.2850) | 0.6149 (0.2937) | 0.7911 (0.9649) |
| joined | own texts stand aside | 0.5007 (0.2760) | 0.4528 (0.3033) | 0.5905 (0.3271) | 0.7963 (0.9665) |
| joined | what the texts are worth | 0.5277 (0.2807) | 0.4703 (0.3070) | 0.6032 (0.3264) | 0.7953 (0.9669) |

What it shows, for the joined score of the three collections of poems (Tang / ci / Song; change against no limit). Every limit is a gain over poems and a loss over poets. At the median it is +0.073 / +0.056 / +0.059 over poems and -0.010 / -0.015 / -0.025 over poets. A looser one gains less and costs less (the mean: +0.061 / +0.043 / +0.054 and -0.003 / -0.008 / -0.012); a tighter one, the first quartile, gains no more and costs more (+0.071 / +0.055 / +0.051 and -0.016 / -0.020 / -0.038); every author the same gains a little more and costs more (+0.078 / +0.061 / +0.065 and -0.021 / -0.024 / -0.037). The median is thus a middle way and the best in neither mean. Leaving texts out at random is a little worse than giving them less weight. Under two rules all wrong authors should scatter alike by the account: an author's own texts stand aside (+0.023 / +0.010 / +0.029 over poems, -0.001 / -0.004 / -0.001 over poets), and every text counts for what it is worth (+0.050 / +0.028 / +0.042 and +0.003 / +0.000 / -0.002). They give back a part of what the median gives and take less from poets with few poems (five to nine poems: no limit 0.174 / 0.189 / 0.144, own texts aside 0.166 / 0.178 / 0.141, worth 0.163 / 0.176 / 0.137, median 0.136 / 0.139 / 0.111). The competition of an author's own texts is thus one reason why prolific poets lose with the crowd as it is, but not the only thing that the limit at the median changes. For the forum members every rule costs something, and the limits cost the more the tighter they are.

### The credits without their scaling (`competing_exemplars_without_scaling.json`)

The method scales the credits so that a text earns 1 from itself. That this changes little stood only in the header of a program, for the development songs; a reader of the manuscript pointed this out on 31 December 2026. Rule U1 was public before the run (docstring of `src/competing_exemplars_without_scaling_v3.py`). MRR on the test songs over songs / over artists.

| space | credits scaled (the method) | not scaled | not scaled minus scaled, songs | artists | development songs, scaled / not |
|---|---|---|---|---|---|
| words | 0.5655 / 0.5572 | 0.5658 / 0.5576 | +0.0003 [-0.0014, 0.0021] | +0.0004 [-0.0022, 0.0029] | 0.5536 / 0.5518 |
| characters | 0.5506 / 0.5380 | 0.5527 / 0.5397 | +0.0021 [0.0004, 0.0038] | +0.0017 [-0.0004, 0.0039] | 0.5418 / 0.5440 |
| meaning | 0.3188 / 0.3178 | 0.3147 / 0.3120 | -0.0041 [-0.0068, -0.0012] | -0.0058 [-0.0091, -0.0025] | 0.3170 / 0.3105 |
| joined | 0.5941 / 0.5802 | 0.5950 / 0.5817 | +0.0009 [-0.0009, 0.0028] | +0.0015 [-0.0008, 0.0038] | 0.5931 / 0.5925 |

Reading. U1, the scaling changes little (all intervals within 0.01 of zero): words, characters, meaning, joined. Largest difference to the main run: 0.0.

### The limit without the text in question (`competing_exemplars_strict_limit.json`)

In an even crowd a text by an author with m known texts counts min(1, median / m). Where all other texts of a collection are known, the programs used to count the text in question for its author: for the right author m was one too large, which tells a little about the answer. A reader of the manuscript found this on 31 December 2026; rule E1 was public before the run (docstring of `src/competing_exemplars_strict_limit.py`). Here every author's texts are counted without the duplicate group of the text in question. MRR over texts / mean over authors; "published" are the numbers as they stood until 1 January 2027.

| collection | space | published weights | strict weights | published minus strict, texts | authors | right author changes place |
|---|---|---|---|---|---|---|
| lyrics | words | 0.5748 / 0.5599 | 0.5734 / 0.5589 | +0.0014 [0.0009, 0.0019] | +0.0011 [0.0004, 0.0018] | 276 of 5,815 |
| lyrics | characters | 0.5550 / 0.5352 | 0.5533 / 0.5339 | +0.0017 [0.0011, 0.0023] | +0.0013 [0.0008, 0.0019] | 284 of 5,815 |
| lyrics | meaning | 0.3210 / 0.3182 | 0.3203 / 0.3177 | +0.0007 [0.0003, 0.0011] | +0.0005 [0.0002, 0.0008] | 148 of 5,815 |
| lyrics | joined | 0.5979 / 0.5786 | 0.5968 / 0.5778 | +0.0011 [0.0007, 0.0016] | +0.0008 [0.0004, 0.0012] | 194 of 5,815 |
| Tang poems | words | 0.4438 / 0.2232 | 0.4432 / 0.2224 | +0.0005 [0.0003, 0.0008] | +0.0008 [0.0003, 0.0014] | 506 of 13,156 |
| Tang poems | characters | 0.5908 / 0.2816 | 0.5900 / 0.2805 | +0.0008 [0.0005, 0.0012] | +0.0011 [0.0007, 0.0016] | 429 of 13,156 |
| Tang poems | meaning | 0.2891 / 0.1895 | 0.2890 / 0.1894 | +0.0001 [0.0, 0.0001] | +0.0001 [0.0, 0.0001] | 173 of 13,156 |
| Tang poems | joined | 0.5767 / 0.2923 | 0.5761 / 0.2913 | +0.0006 [0.0004, 0.0009] | +0.0010 [0.0005, 0.0016] | 365 of 13,156 |
| ci | words | 0.3967 / 0.2372 | 0.3960 / 0.2364 | +0.0007 [0.0004, 0.001] | +0.0008 [0.0004, 0.0012] | 328 of 9,572 |
| ci | characters | 0.5301 / 0.3026 | 0.5292 / 0.3013 | +0.0009 [0.0006, 0.0012] | +0.0013 [0.0008, 0.0019] | 331 of 9,572 |
| ci | meaning | 0.2642 / 0.1965 | 0.2642 / 0.1964 | +0.0001 [0.0, 0.0001] | +0.0001 [0.0, 0.0001] | 113 of 9,572 |
| ci | joined | 0.5258 / 0.3163 | 0.5253 / 0.3157 | +0.0005 [0.0003, 0.0008] | +0.0006 [0.0003, 0.001] | 267 of 9,572 |
| Song poems | words | 0.5265 / 0.2601 | 0.5257 / 0.2591 | +0.0008 [0.0003, 0.0014] | +0.0011 [0.0004, 0.0018] | 282 of 11,732 |
| Song poems | characters | 0.6567 / 0.3243 | 0.6554 / 0.3227 | +0.0013 [0.0007, 0.0021] | +0.0016 [0.0008, 0.0026] | 249 of 11,732 |
| Song poems | meaning | 0.3061 / 0.2198 | 0.3055 / 0.2192 | +0.0006 [0.0001, 0.0013] | +0.0007 [0.0002, 0.0014] | 135 of 11,732 |
| Song poems | joined | 0.6480 / 0.3384 | 0.6472 / 0.3375 | +0.0008 [0.0003, 0.0018] | +0.0009 [0.0003, 0.0017] | 201 of 11,732 |

Reading. E1, the published numbers stand (both differences below 0.001): lyrics: meaning; Tang poems: words, meaning; ci: words, meaning, joined; Song poems: meaning, joined. Largest difference of the published weights to the earlier results: 0.0.

E1 does not hold everywhere, so the limit was changed for all: since 1 January 2027 it is worked out without the text in question, the numbers of texts and their median alike, and the text in question and its near-copies take part with the weight one, whoever wrote them (`scores_with_an_even_crowd` in `src/competing_exemplars.py`). Credited to somebody else, a text now keeps its scores; `tests/test_competing_exemplars_blind.py` checks this for every rule that is not trained. Every program in which all other texts are known was run again: the public collections, the fresh ones, the even crowd on the lyrics, which crowd, who is named, the average subtracted first, and the encoder that was trained to recognise authors. Where only some texts are known (four folds, forum, members) the limit never counted others, and in the news every author has the same number of texts, so that nothing is limited. The simple rules in an even crowd had the same fault, and a power of the strengths gains far more from it than the competition does: see the note in their section.

### Why do authors with very many texts lose in a plain crowd? (`competing_exemplars_level_field.json`)

Rules D1 to D4 were public before the run (docstring of `src/competing_exemplars_level_field.py`), which also says what had been known. Two rules level the field by the account: an author's own texts stand aside while the author is scored, and every text counts for what it is worth. MRR over poems / mean over poets / poets with a hundred poems or more, and how often wrong poets with five to nine poems and with a hundred or more come first, as a multiple of a random order.

| collection | space | crowd | over poems | over poets | poets with 100 or more | wrong, 5-9, first | wrong, 100 or more, first |
|---|---|---|---|---|---|---|---|
| Tang poems | words | plain crowd | 0.2812 | 0.1847 | 0.3291 | 1.52 | 0.56 |
| Tang poems | words | own texts stand aside | 0.3188 | 0.1893 | 0.3846 | 1.44 | 0.79 |
| Tang poems | words | what the texts are worth | 0.3564 | 0.1951 | 0.4384 | 1.28 | 1.28 |
| Tang poems | words | even crowd | 0.4151 | 0.1999 | 0.5216 | 0.63 | 3.02 |
| Tang poems | characters | plain crowd | 0.4861 | 0.2761 | 0.5880 | 1.10 | 1.41 |
| Tang poems | characters | own texts stand aside | 0.5104 | 0.2757 | 0.6259 | 0.96 | 1.90 |
| Tang poems | characters | what the texts are worth | 0.5414 | 0.2786 | 0.6718 | 0.69 | 2.94 |
| Tang poems | characters | even crowd | 0.5665 | 0.2607 | 0.7138 | 0.21 | 4.66 |
| Tang poems | meaning | plain crowd | 0.2482 | 0.1698 | 0.2840 | 0.78 | 1.41 |
| Tang poems | meaning | own texts stand aside | 0.2717 | 0.1700 | 0.3198 | 0.71 | 1.67 |
| Tang poems | meaning | what the texts are worth | 0.2756 | 0.1731 | 0.3220 | 0.57 | 1.96 |
| Tang poems | meaning | even crowd | 0.2760 | 0.1719 | 0.3233 | 0.57 | 2.04 |
| Tang poems | joined | plain crowd | 0.4776 | 0.2774 | 0.5747 | 1.08 | 1.40 |
| Tang poems | joined | own texts stand aside | 0.5007 | 0.2760 | 0.6111 | 0.95 | 1.84 |
| Tang poems | joined | what the texts are worth | 0.5277 | 0.2807 | 0.6491 | 0.70 | 2.67 |
| Tang poems | joined | even crowd | 0.5505 | 0.2673 | 0.6862 | 0.27 | 4.17 |
| ci | words | plain crowd | 0.2726 | 0.1999 | 0.3291 | 1.43 | 0.64 |
| ci | words | own texts stand aside | 0.2915 | 0.2027 | 0.3655 | 1.37 | 0.87 |
| ci | words | what the texts are worth | 0.3072 | 0.2078 | 0.3913 | 1.27 | 1.11 |
| ci | words | even crowd | 0.3716 | 0.2171 | 0.4944 | 0.61 | 3.08 |
| ci | characters | plain crowd | 0.4285 | 0.2880 | 0.5212 | 1.15 | 1.27 |
| ci | characters | own texts stand aside | 0.4407 | 0.2860 | 0.5481 | 1.05 | 1.72 |
| ci | characters | what the texts are worth | 0.4608 | 0.2883 | 0.5825 | 0.91 | 2.33 |
| ci | characters | even crowd | 0.4987 | 0.2804 | 0.6506 | 0.33 | 4.66 |
| ci | meaning | plain crowd | 0.2340 | 0.1794 | 0.2704 | 0.84 | 1.37 |
| ci | meaning | own texts stand aside | 0.2452 | 0.1792 | 0.2934 | 0.78 | 1.66 |
| ci | meaning | what the texts are worth | 0.2521 | 0.1837 | 0.2967 | 0.66 | 1.94 |
| ci | meaning | even crowd | 0.2540 | 0.1832 | 0.3008 | 0.63 | 2.02 |
| ci | joined | plain crowd | 0.4424 | 0.3069 | 0.5323 | 1.04 | 1.51 |
| ci | joined | own texts stand aside | 0.4528 | 0.3033 | 0.5566 | 0.94 | 1.92 |
| ci | joined | what the texts are worth | 0.4703 | 0.3070 | 0.5866 | 0.80 | 2.49 |
| ci | joined | even crowd | 0.4982 | 0.2921 | 0.6413 | 0.33 | 4.38 |
| Song poems | words | plain crowd | 0.3642 | 0.2210 | 0.4039 | 1.47 | 0.61 |
| Song poems | words | own texts stand aside | 0.4084 | 0.2261 | 0.4607 | 1.37 | 0.83 |
| Song poems | words | what the texts are worth | 0.4202 | 0.2290 | 0.4753 | 1.31 | 0.96 |
| Song poems | words | even crowd | 0.4948 | 0.2303 | 0.5724 | 0.50 | 2.69 |
| Song poems | characters | plain crowd | 0.5741 | 0.3235 | 0.6409 | 1.00 | 1.25 |
| Song poems | characters | own texts stand aside | 0.6021 | 0.3192 | 0.6802 | 0.84 | 1.72 |
| Song poems | characters | what the texts are worth | 0.6175 | 0.3197 | 0.7007 | 0.64 | 2.23 |
| Song poems | characters | even crowd | 0.6308 | 0.2905 | 0.7286 | 0.14 | 3.65 |
| Song poems | meaning | plain crowd | 0.2723 | 0.2021 | 0.2915 | 0.78 | 1.27 |
| Song poems | meaning | own texts stand aside | 0.2995 | 0.2016 | 0.3272 | 0.69 | 1.52 |
| Song poems | meaning | what the texts are worth | 0.2934 | 0.2059 | 0.3166 | 0.57 | 1.66 |
| Song poems | meaning | even crowd | 0.2969 | 0.2037 | 0.3213 | 0.52 | 1.79 |
| Song poems | joined | plain crowd | 0.5616 | 0.3285 | 0.6233 | 1.01 | 1.27 |
| Song poems | joined | own texts stand aside | 0.5905 | 0.3271 | 0.6628 | 0.86 | 1.68 |
| Song poems | joined | what the texts are worth | 0.6032 | 0.3264 | 0.6796 | 0.70 | 2.02 |
| Song poems | joined | even crowd | 0.6204 | 0.3035 | 0.7097 | 0.20 | 3.33 |

Reading. D1, poets with a hundred poems or more are found more often when their own texts stand aside (whole interval): Tang poems: words, characters, meaning, joined; ci: words, characters, meaning, joined; Song poems: words, characters, meaning, joined.

D2, the wrong poets with a hundred poems or more come first in the order plain < level rule < even, those with five to nine the other way round: Tang poems, own texts aside: words, characters, meaning, joined; Tang poems, what the texts are worth: words, characters, joined; ci, own texts aside: words, characters, meaning, joined; ci, what the texts are worth: words, characters, meaning, joined; Song poems, own texts aside: words, characters, meaning, joined; Song poems, what the texts are worth: words, characters, meaning, joined.

D3, how much more often wrong poets with a hundred poems or more come first than those with five to nine, each measured by a random order (level: between 1/2 and 2), words / characters / meaning / joined:

| collection | own texts aside | what the texts are worth | plain crowd | even crowd |
|---|---|---|---|---|
| Tang poems | 0.55 / 1.97 / 2.35* / 1.94 | 0.99 / 4.27* / 3.44* / 3.80* | 0.37* / 1.29 / 1.81 / 1.30 | 4.76* / 21.79* / 3.58* / 15.29* |
| ci | 0.64 / 1.64 / 2.13* / 2.04* | 0.87 / 2.56* / 2.94* / 3.11* | 0.45* / 1.10 / 1.63 / 1.44 | 5.03* / 14.17* / 3.23* / 13.43* |
| Song poems | 0.61 / 2.06* / 2.20* / 1.94 | 0.73 / 3.46* / 2.90* / 2.87* | 0.42* / 1.25 / 1.63 / 1.26 | 5.33* / 25.14* / 3.44* / 17.10* |

(* not level.)

D4, a crowd in which every text counts for what it is worth repairs the competition by the rule for the even crowd (P5): Tang poems: words, characters, meaning, joined; ci: words, characters, meaning, joined; Song poems: words, characters, meaning, joined. Largest difference to the comparison of limits: 0.0.

What it shows. The account is right about the direction (D1 in 12 of 12 comparisons, D2 in 12 and 11 of 12), but not about the level. D3 holds in 7 of 12 comparisons for own texts aside and in 3 for what the texts are worth; the plain crowd itself is level in 9, the even crowd in 0. It is as expected for words alone: there the plain crowd holds the wrong poets with a hundred poems or more down, and both rules bring them to the level of those with few. With characters, the embedding and the joined score they come first more often than poets with few poems even in the plain crowd, so something in large catalogues draws attention that the account does not describe. And counting a text for what it is worth repairs the competition in 12 of 12 comparisons, where the limit at the median does so for words and the embedding only; it gains less over poems. The rule was not chosen before these collections had been seen, and for the members of the forum it costs more than the median (see the section before), so the limit at the median stays the published one.

### Everyday remedies, and whether settings travel (`competing_exemplars_simple_rules.json`)

Added on 31 December 2026 after a critical reading of the manuscript; rules S1 to S4 were written and pushed before the run (docstring of `src/competing_exemplars_simple_rules.py`). First the lyrics, folds 1-4. In the TF-IDF of this project a word that stands in every song keeps the weight 1 for its rarity. Two remedies silence such words: the weight ln(n / n_t), and leaving out what stands in more than a given share of the songs (the best share on fold 0).

| space | weights | cosine: songs | artists | artists with fewer than 20 songs | competition: songs | artists | artists with fewer than 20 songs |
|---|---|---|---|---|---|---|---|
| words | of the main run | 0.4541 | 0.3938 | 0.2036 | 0.5655 | 0.5572 | 0.5296 |
| words | ln(n / n_t) | 0.4727 | 0.4198 | 0.2479 | 0.5545 | 0.5464 | 0.5206 |
| words | common ones left out (more than 20% / 50% of the songs) | 0.4711 | 0.4215 | 0.2607 | 0.5552 | 0.5473 | 0.5213 |
| characters | of the main run | 0.3284 | 0.2822 | 0.1440 | 0.5506 | 0.5380 | 0.4939 |
| characters | ln(n / n_t) | 0.3472 | 0.3041 | 0.1751 | 0.5405 | 0.5287 | 0.4836 |
| characters | common ones left out (more than 2% / 50% of the songs) | 0.4517 | 0.4175 | 0.3042 | 0.5450 | 0.5325 | 0.4915 |

Reading. S1: the competition with the weights of the main run is better than words: no floor, common dropped; characters: no floor, common dropped. The remedies lift the competition itself: words: neither; characters: neither.

Now the public collections, crowd as it is. MRR over texts with the setting that was found on the lyrics, in brackets with the setting that is best on the first fold of the collection:

| collection | rule | words | characters | meaning | joined |
|---|---|---|---|---|---|
| news | strongest patterns dropped | 0.8604 (0.8604) | 0.8483 (0.8483) | 0.7901 (0.7901) | 0.8566 (0.8566) |
| news | strengths to a power | 0.9010 (0.9026) | 0.8891 (0.8938) | 0.8402 (0.8373) | 0.8968 (0.8983) |
| news | competition | 0.9086 (0.9094) | 0.8927 (0.8968) | 0.8355 (0.8376) | 0.9018 (0.9063) |
| forum, same topic | strongest patterns dropped | 0.5903 (0.5945) | 0.5548 (0.5548) | 0.4243 (0.4720) | 0.5854 (0.6067) |
| forum, same topic | strengths to a power | 0.5641 (0.5900) | 0.4233 (0.5682) | 0.4793 (0.4793) | 0.5956 (0.6039) |
| forum, same topic | competition | 0.5880 (0.5910) | 0.5588 (0.5613) | 0.4711 (0.4711) | 0.6073 (0.6020) |
| forum, other topic | strongest patterns dropped | 0.1914 (0.2031) | 0.1790 (0.1790) | 0.1111 (0.1151) | 0.1812 (0.1920) |
| forum, other topic | strengths to a power | 0.1918 (0.1979) | 0.1345 (0.1829) | 0.1272 (0.1232) | 0.1907 (0.1935) |
| forum, other topic | competition | 0.2049 (0.1994) | 0.1826 (0.1826) | 0.1232 (0.1216) | 0.1972 (0.1972) |
| poems | strongest patterns dropped | 0.3288 (0.4333) | 0.5140 (0.5140) | 0.2164 (0.2325) | 0.4925 (0.5591) |
| poems | strengths to a power | 0.3820 (0.4428) | 0.5603 (0.5686) | 0.3280 (0.3280) | 0.5586 (0.5710) |
| poems | competition | 0.3046 (0.4231) | 0.5077 (0.5762) | 0.2617 (0.2654) | 0.5025 (0.5615) |
| ci | strongest patterns dropped | 0.3183 (0.3893) | 0.4683 (0.4693) | 0.2131 (0.2266) | 0.4552 (0.4914) |
| ci | strengths to a power | 0.3524 (0.3958) | 0.4983 (0.5079) | 0.3061 (0.3083) | 0.5143 (0.5155) |
| ci | competition | 0.2981 (0.3907) | 0.4603 (0.5150) | 0.2491 (0.2566) | 0.4779 (0.5112) |

Reading. S2, the setting of the lyrics loses less than 0.01, the whole interval over texts: strongest patterns dropped: news (words, characters, meaning, joined), forum, same topic (words, characters), forum, other topic (characters, meaning), poems (characters), ci (characters); strengths to a power: news (words, characters, meaning, joined), forum, same topic (meaning), forum, other topic (words, meaning, joined), poems (meaning), ci (meaning, joined); competition: news (words, characters, meaning, joined), forum, same topic (words, characters, meaning, joined), forum, other topic (words, characters, meaning, joined), poems (meaning), ci (nowhere).

S3, the competition against the two rules with the settings of the lyrics (crowd as it is):

| collection | against | words | characters | meaning | joined |
|---|---|---|---|---|---|
| news | strongest patterns dropped | better | better | better | better |
| news | strengths to a power | better | level | worse | better |
| forum, same topic | strongest patterns dropped | level | not separated | better | better |
| forum, same topic | strengths to a power | better | better | worse | better |
| forum, other topic | strongest patterns dropped | better | not separated | better | better |
| forum, other topic | strengths to a power | better | better | worse | better |
| poems | strongest patterns dropped | worse | worse | better | not separated |
| poems | strengths to a power | worse | not separated | worse | not separated |
| ci | strongest patterns dropped | worse | worse | better | not separated |
| ci | strengths to a power | worse | not separated | not separated | not separated |

The two collections of poems with an even crowd for every rule, settings of the lyrics. **These figures must not be read:** the crowd counts the text in question for its author, and this helps a power of the strengths far more than the competition (found on 1 January 2027; the results above, for the crowd as it is, do not depend on who wrote the text in question). They are being replaced by results with four folds known. MRR over texts / mean over authors, and in brackets how the competition stands to the rule (S3):

| collection | rule | words | characters | meaning | joined |
|---|---|---|---|---|---|
| poems | strongest patterns dropped | 0.3776 / 0.2204 (not separated) | 0.5553 / 0.3048 (not separated) | 0.2179 / 0.1643 (better) | 0.5279 / 0.3138 (not separated) |
| poems | strengths to a power | 0.4102 / 0.2356 (not separated) | 0.5831 / 0.3284 (not separated) | 0.3391 / 0.1891 (not separated) | 0.5789 / 0.3255 (not separated) |
| poems | competition | 0.4438 / 0.2232 | 0.5908 / 0.2816 | 0.2891 / 0.1895 | 0.5767 / 0.2923 |
| ci | strongest patterns dropped | 0.3435 / 0.2319 (not separated) | 0.4944 / 0.3229 (not separated) | 0.2136 / 0.1746 (better) | 0.4752 / 0.3265 (not separated) |
| ci | strengths to a power | 0.3662 / 0.2472 (not separated) | 0.5122 / 0.3344 (not separated) | 0.3104 / 0.1953 (not separated) | 0.5267 / 0.3438 (not separated) |
| ci | competition | 0.3967 / 0.2372 | 0.5301 / 0.3026 | 0.2642 / 0.1965 | 0.5258 / 0.3163 |

With the three joined and an even crowd, the competition minus the power: poems -0.0022 [-0.0049, 0.0009] over texts and -0.0332 [-0.0414, -0.0253] over authors; ci -0.0009 [-0.0042, 0.0020] over texts and -0.0275 [-0.0347, -0.0213] over authors.

poems, by the number of texts of the author, joined: MRR, in brackets how often a wrong author of the group comes first as a multiple of a random order.

| rule | crowd | 5-9 (88 authors, 462 texts) | 10-19 (80 authors, 868 texts) | 20-49 (51 authors, 1,255 texts) | 50-99 (32 authors, 1,757 texts) | 100 or more (48 authors, 8,814 texts) |
|---|---|---|---|---|---|---|
| cosine | as it is | 0.0592 (0.01) | 0.0972 (0.05) | 0.1600 (0.12) | 0.2767 (0.40) | 0.6515 (5.79) |
| average text subtracted | as it is | 0.1734 (0.45) | 0.2399 (0.61) | 0.3215 (0.83) | 0.3821 (1.08) | 0.5687 (2.79) |
| strongest patterns dropped | as it is | 0.1954 (0.65) | 0.2513 (0.73) | 0.3308 (0.86) | 0.3910 (1.03) | 0.5750 (2.23) |
| power | as it is | 0.1683 (0.52) | 0.2127 (0.51) | 0.2977 (0.62) | 0.3846 (0.83) | 0.6850 (3.23) |
| competition | as it is | 0.1960 (1.03) | 0.2384 (0.86) | 0.3121 (0.84) | 0.3744 (0.86) | 0.5972 (1.44) |
| strongest patterns dropped | even | 0.1985 (0.47) | 0.2417 (0.51) | 0.3307 (0.70) | 0.3979 (1.06) | 0.6274 (3.11) |
| power | even | 0.1814 (0.44) | 0.2607 (0.51) | 0.3405 (0.81) | 0.4201 (1.18) | 0.6967 (2.95) |
| competition | even | 0.1472 (0.24) | 0.1931 (0.25) | 0.3000 (0.49) | 0.4121 (1.10) | 0.7092 (4.17) |

ci, by the number of texts of the author, joined: MRR, in brackets how often a wrong author of the group comes first as a multiple of a random order.

| rule | crowd | 5-9 (103 authors, 520 texts) | 10-19 (58 authors, 600 texts) | 20-49 (61 authors, 1,550 texts) | 50-99 (39 authors, 2,219 texts) | 100 or more (34 authors, 4,683 texts) |
|---|---|---|---|---|---|---|
| cosine | as it is | 0.0473 (0.02) | 0.1053 (0.03) | 0.1960 (0.14) | 0.3466 (0.68) | 0.6455 (7.62) |
| average text subtracted | as it is | 0.1880 (0.54) | 0.2702 (0.58) | 0.3644 (0.83) | 0.4110 (1.24) | 0.5397 (3.17) |
| strongest patterns dropped | as it is | 0.2083 (0.77) | 0.3049 (0.82) | 0.3860 (0.88) | 0.4402 (1.19) | 0.5319 (2.02) |
| power | as it is | 0.1671 (0.55) | 0.2630 (0.52) | 0.3756 (0.69) | 0.4790 (1.19) | 0.6478 (3.54) |
| competition | as it is | 0.2092 (1.00) | 0.2956 (0.92) | 0.3886 (0.81) | 0.4640 (0.95) | 0.5672 (1.53) |
| strongest patterns dropped | even | 0.2072 (0.61) | 0.2914 (0.60) | 0.3850 (0.81) | 0.4483 (1.29) | 0.5711 (2.91) |
| power | even | 0.1887 (0.56) | 0.3062 (0.59) | 0.4120 (0.89) | 0.5034 (1.49) | 0.6415 (2.71) |
| competition | even | 0.1591 (0.33) | 0.2424 (0.31) | 0.3773 (0.65) | 0.5004 (1.56) | 0.6640 (4.26) |

S4, the ridge of an even crowd set to the average strength of its patterns instead of 1: poems: ridge words 0.2277, characters 0.2277, meaning 0.2277, MRR over texts words +0.0092 [0.0066, 0.0118], characters -0.0003 [-0.0024, 0.0020], meaning +0.0028 [0.0003, 0.0053], joined +0.0059 [0.0037, 0.0082], over authors words -0.0103 [-0.0150, -0.0058], characters -0.0176 [-0.0214, -0.0137], meaning -0.0048 [-0.0088, -0.0009], joined -0.0139 [-0.0180, -0.0098]; ci: ridge words 0.2838, characters 0.2838, meaning 0.2838, MRR over texts words +0.0042 [0.0015, 0.0069], characters -0.0001 [-0.0025, 0.0024], meaning +0.0002 [-0.0022, 0.0027], joined +0.0059 [0.0035, 0.0085], over authors words -0.0140 [-0.0192, -0.0092], characters -0.0148 [-0.0188, -0.0107], meaning -0.0049 [-0.0085, -0.0014], joined -0.0114 [-0.0161, -0.0069]. No difference (both intervals within 0.01): poems: meaning; ci: meaning.

### The cosine at its best (`competing_exemplars_strong_cosine.json`)

A critical reading of the manuscript by a language model, on 31 December 2026 and after all other results on the lyrics had been read, pointed out that leaving out common runs of characters alone brings a good part of the gain that the method has for characters, and that nobody had calculated what this does to the joined score. Here the vectors of all three descriptions are prepared in the way that suits the cosine best: words and runs of characters as in the main run, without weight if they stand in every song, or left out if they stand in more than 50% to 1% of the songs; the embedding as it is or with the average song subtracted. All 128 combinations were tried on fold 0. Rules and program were published before the run.

Best on fold 0 for the joined cosine: words, common dropped, 0.1; characters, common dropped, 0.01; embedding, weights of the main run (share of the songs).

| joined score | MRR | R@1 | R@5 | over artists | artists with fewer than 20 songs |
|---|---|---|---|---|---|
| cosine, vectors of the main run | 0.4146 | 0.3176 | 0.5128 | 0.3634 | 0.1977 |
| cosine at its best | 0.5044 | 0.4000 | 0.6174 | 0.4631 | 0.3292 |
| competition among the vectors that suit the cosine best | 0.5565 | 0.4488 | 0.6817 | 0.5470 | 0.5180 |
| competition, vectors of the main run (the method) | 0.5941 | 0.4862 | 0.7180 | 0.5802 | 0.5342 |

Reading. About half of the joined gain can be had by leaving common features out by hand (+0.0899 [0.0824, 0.0978] over songs, +0.0997 [0.0874, 0.1121] over artists). The method is better than the cosine at its best (B1: +0.0896 [0.0823, 0.0972] over songs, +0.1171 [0.1020, 0.1320] over artists), and the competition also lifts the very vectors that suit the cosine best (B2: +0.0520 [0.0458, 0.0583] over songs, +0.0839 [0.0687, 0.1001] over artists). It does better still on the vectors in which nothing has been left out (-0.0376 for the vectors with the common features gone): it takes the weight of what everybody shares away by itself and keeps what is left of it.

Alone, chosen on fold 0: words no floor 0.4727; characters common dropped, 0.02 0.4517; meaning weights of the main run 0.2550.

### The same rules on the Song poems (`competing_exemplars_simple_rules_fresh.json`)

Run later on 31 December 2026, with the same program (`--only songshi`) and the same rules, because the first run had left this collection out. The part on the lyrics is the same as above. **The rows with an even crowd must not be read**, for the reason given above. MRR over texts / mean over authors:

| rule | crowd | setting from | words | characters | meaning | joined |
|---|---|---|---|---|---|---|
| strongest patterns dropped | as it is | the lyrics | 0.4055 / 0.2465 | 0.5866 / 0.3575 | 0.2313 / 0.1999 | 0.5637 / 0.3561 |
| strongest patterns dropped | as it is | its own first fold | 0.5000 / 0.1895 | 0.5866 / 0.3575 | 0.2514 / 0.1828 | 0.6386 / 0.3351 |
| strongest patterns dropped | even | the lyrics | 0.4469 / 0.2540 | 0.6172 / 0.3512 | 0.2324 / 0.2012 | 0.5915 / 0.3578 |
| strongest patterns dropped | even | its own first fold | 0.5000 / 0.1895 | 0.6180 / 0.2223 | 0.2514 / 0.1828 | 0.6494 / 0.2423 |
| strengths to a power | as it is | the lyrics | 0.4744 / 0.2599 | 0.6449 / 0.3323 | 0.3580 / 0.2256 | 0.6488 / 0.3435 |
| strengths to a power | as it is | its own first fold | 0.5183 / 0.2406 | 0.6449 / 0.3323 | 0.3580 / 0.2256 | 0.6528 / 0.3291 |
| strengths to a power | even | the lyrics | 0.5099 / 0.2784 | 0.6710 / 0.3797 | 0.3669 / 0.2136 | 0.6701 / 0.3741 |
| strengths to a power | even | its own first fold | 0.5313 / 0.2603 | 0.6725 / 0.3766 | 0.3669 / 0.2136 | 0.6713 / 0.3590 |
| competition | as it is | the lyrics | 0.3884 / 0.2518 | 0.5998 / 0.3573 | 0.2859 / 0.2198 | 0.5918 / 0.3627 |
| competition | as it is | its own first fold | 0.5019 / 0.2456 | 0.6451 / 0.3473 | 0.2860 / 0.2216 | 0.6302 / 0.3421 |
| competition | even | the lyrics | 0.5265 / 0.2601 | 0.6567 / 0.3243 | 0.3061 / 0.2198 | 0.6480 / 0.3384 |
| competition | even | its own first fold | 0.5474 / 0.2416 | 0.6651 / 0.3129 | 0.3210 / 0.2082 | 0.6633 / 0.3270 |

Reading. S2, the setting of the lyrics loses less than 0.01, the whole interval over texts: strongest patterns dropped: characters; strengths to a power: characters, meaning, joined; competition: meaning. S3, the competition against the two rules with the settings of the lyrics: strongest patterns dropped, crowd as it is: words not separated, characters not separated, meaning better, joined not separated; strongest patterns dropped, crowd even: words not separated, characters not separated, meaning better, joined not separated; strengths to a power, crowd as it is: words worse, characters not separated, meaning not separated, joined not separated; strengths to a power, crowd even: words not separated, characters worse, meaning not separated, joined worse. S4, the ridge of an even crowd makes no difference: nowhere.

### Which crowd, and an average in which every author counts once (`competing_exemplars_which_crowd.json`)

Asked by a reader of the manuscript on 31 December 2026; rules W1 and W2 were published before the run (docstring of `src/competing_exemplars_which_crowd.py`). A fifth of the texts is attributed with both crowds, and the better one is taken for the rest. The average of the authors' averages is made anew for every fifth of the texts, without the texts of that fifth. When the rules were written, the outcome of some choices could already be read from the published results of the even crowd: ci (all); poems (words, mean over texts, characters, mean over texts, meaning, mean over texts).

| collection | space | mean over | first fifth: plain | even | taken | the rest: plain | even | taken minus the other, 95% interval | choice |
|---|---|---|---|---|---|---|---|---|---|
| members | words | texts | 0.8214 | 0.8026 | plain | 0.8182 | 0.7946 | [0.0196, 0.0275] | right |
| members | words | authors | 0.8214 | 0.8026 | plain | 0.8182 | 0.7946 | [0.0195, 0.0279] | right |
| members | characters | texts | 0.7889 | 0.7765 | plain | 0.7863 | 0.7737 | [0.0085, 0.0166] | right |
| members | characters | authors | 0.7889 | 0.7765 | plain | 0.7863 | 0.7737 | [0.0080, 0.0165] | right |
| members | meaning | texts | 0.6736 | 0.6704 | plain | 0.6891 | 0.6828 | [0.0028, 0.0098] | right |
| members | meaning | authors | 0.6736 | 0.6704 | plain | 0.6891 | 0.6828 | [0.0019, 0.0109] | right |
| members | joined | texts | 0.8330 | 0.8095 | plain | 0.8262 | 0.8022 | [0.0204, 0.0278] | right |
| members | joined | authors | 0.8330 | 0.8095 | plain | 0.8262 | 0.8022 | [0.0196, 0.0286] | right |
| poems | words | texts | 0.3110 | 0.4390 | even | 0.3046 | 0.4438 | [0.1344, 0.1441] | right |
| poems | words | authors | 0.2059 | 0.2320 | even | 0.2067 | 0.2232 | [0.0070, 0.0258] | right |
| poems | characters | texts | 0.5055 | 0.5890 | even | 0.5077 | 0.5908 | [0.0788, 0.0875] | right |
| poems | characters | authors | 0.3080 | 0.3031 | plain | 0.2953 | 0.2816 | [0.0041, 0.0236] | right |
| poems | meaning | texts | 0.2594 | 0.2822 | even | 0.2617 | 0.2891 | [0.0244, 0.0307] | right |
| poems | meaning | authors | 0.1849 | 0.1867 | even | 0.1860 | 0.1895 | [-0.0004, 0.0071] | no matter |
| poems | joined | texts | 0.4966 | 0.5697 | even | 0.5025 | 0.5767 | [0.0701, 0.0787] | right |
| poems | joined | authors | 0.2985 | 0.3017 | even | 0.3027 | 0.2923 | [-0.0196, -0.0014] | wrong |
| ci | words | texts | 0.3046 | 0.4117 | even | 0.2981 | 0.3967 | [0.0940, 0.1032] | right |
| ci | words | authors | 0.2208 | 0.2506 | even | 0.2163 | 0.2372 | [0.0122, 0.0302] | right |
| ci | characters | texts | 0.4651 | 0.5406 | even | 0.4603 | 0.5301 | [0.0653, 0.0743] | right |
| ci | characters | authors | 0.3178 | 0.3233 | even | 0.3091 | 0.3026 | [-0.0160, 0.0037] | no matter |
| ci | meaning | texts | 0.2550 | 0.2732 | even | 0.2491 | 0.2642 | [0.0123, 0.0179] | right |
| ci | meaning | authors | 0.1932 | 0.2028 | even | 0.1955 | 0.1965 | [-0.0029, 0.0049] | no matter |
| ci | joined | texts | 0.4808 | 0.5399 | even | 0.4779 | 0.5258 | [0.0438, 0.0518] | right |
| ci | joined | authors | 0.3335 | 0.3372 | even | 0.3330 | 0.3163 | [-0.0268, -0.0076] | wrong |
| songshi | words | texts | 0.3790 | 0.5116 | even | 0.3884 | 0.5265 | [0.1332, 0.1435] | right |
| songshi | words | authors | 0.2331 | 0.2507 | even | 0.2518 | 0.2601 | [-0.0065, 0.0235] | no matter |
| songshi | characters | texts | 0.5842 | 0.6498 | even | 0.5998 | 0.6567 | [0.0522, 0.0614] | right |
| songshi | characters | authors | 0.3324 | 0.3153 | plain | 0.3573 | 0.3243 | [0.0199, 0.0477] | right |
| songshi | meaning | texts | 0.2745 | 0.3015 | even | 0.2859 | 0.3061 | [0.0171, 0.0233] | right |
| songshi | meaning | authors | 0.2145 | 0.2220 | even | 0.2198 | 0.2198 | [-0.0068, 0.0063] | no matter |
| songshi | joined | texts | 0.5818 | 0.6407 | even | 0.5918 | 0.6480 | [0.0519, 0.0605] | right |
| songshi | joined | authors | 0.3547 | 0.3363 | plain | 0.3627 | 0.3384 | [0.0122, 0.0367] | right |

Reading. W1, no choice for the joined score is wrong: no.

MRR over texts / mean over authors on the texts outside the first fifth:

| collection | rule | words | characters | meaning | joined |
|---|---|---|---|---|---|
| members | cosine | 0.6364 / 0.6364 | 0.6125 / 0.6125 | 0.6190 / 0.6190 | 0.6566 / 0.6566 |
| members | average text subtracted | 0.7447 / 0.7447 | 0.7160 / 0.7160 | 0.6256 / 0.6256 | 0.7413 / 0.7413 |
| members | average of the authors' averages subtracted | 0.7378 / 0.7378 | 0.7117 / 0.7117 | 0.6245 / 0.6245 | 0.7361 / 0.7361 |
| members | competition | 0.8182 / 0.8182 | 0.7863 / 0.7863 | 0.6891 / 0.6891 | 0.8262 / 0.8262 |
| members | competition, even crowd | 0.7946 / 0.7946 | 0.7737 / 0.7737 | 0.6828 / 0.6828 | 0.8022 / 0.8022 |
| poems | cosine | 0.4333 / 0.1731 | 0.5000 / 0.1686 | 0.2325 / 0.1554 | 0.4972 / 0.1900 |
| poems | average text subtracted | 0.3505 / 0.2194 | 0.5166 / 0.2999 | 0.2165 / 0.1644 | 0.4846 / 0.2963 |
| poems | average of the authors' averages subtracted | 0.3900 / 0.2184 | 0.5367 / 0.2851 | 0.2188 / 0.1638 | 0.5085 / 0.2861 |
| poems | competition | 0.3046 / 0.2067 | 0.5077 / 0.2953 | 0.2617 / 0.1860 | 0.5025 / 0.3027 |
| poems | competition, even crowd | 0.4438 / 0.2232 | 0.5908 / 0.2816 | 0.2891 / 0.1895 | 0.5767 / 0.2923 |
| ci | cosine | 0.3893 / 0.1750 | 0.4253 / 0.1645 | 0.2265 / 0.1598 | 0.4371 / 0.1880 |
| ci | average text subtracted | 0.3437 / 0.2370 | 0.4715 / 0.3029 | 0.2118 / 0.1745 | 0.4455 / 0.3029 |
| ci | average of the authors' averages subtracted | 0.3631 / 0.2369 | 0.4826 / 0.2945 | 0.2137 / 0.1750 | 0.4597 / 0.2980 |
| ci | competition | 0.2981 / 0.2163 | 0.4603 / 0.3091 | 0.2491 / 0.1955 | 0.4779 / 0.3330 |
| ci | competition, even crowd | 0.3967 / 0.2372 | 0.5301 / 0.3026 | 0.2642 / 0.1965 | 0.5258 / 0.3163 |
| songshi | cosine | 0.5000 / 0.1895 | 0.5562 / 0.1720 | 0.2514 / 0.1828 | 0.5603 / 0.2092 |
| songshi | average text subtracted | 0.4043 / 0.2523 | 0.5652 / 0.3479 | 0.2307 / 0.1993 | 0.5365 / 0.3426 |
| songshi | average of the authors' averages subtracted | 0.4693 / 0.2523 | 0.6017 / 0.3315 | 0.2329 / 0.2005 | 0.5729 / 0.3313 |
| songshi | competition | 0.3884 / 0.2518 | 0.5998 / 0.3573 | 0.2859 / 0.2198 | 0.5918 / 0.3627 |
| songshi | competition, even crowd | 0.5265 / 0.2601 | 0.6567 / 0.3243 | 0.3061 / 0.2198 | 0.6480 / 0.3384 |

Reading. W2, joined score with an even crowd minus the fair average subtracted: members +0.0661 [0.0582, 0.0746] over texts and +0.0661 [0.0515, 0.0811] over authors (more); poems +0.0682 [0.0643, 0.0722] over texts and +0.0063 [-0.0016, 0.0140] over authors (not more); ci +0.0661 [0.0615, 0.0704] over texts and +0.0184 [0.0101, 0.0265] over authors (more); songshi +0.0751 [0.0707, 0.0798] over texts and +0.0071 [-0.0018, 0.0168] over authors (not more).

### Who is named for texts by others? (`competing_exemplars_misattribution.json`)

The index of Alipoormolabashi, Patel and Balasubramanian (ACL 2025, doi 10.18653/v1/2025.acl-short.80): how often is every author among the first k for texts by others, and how much of it goes beyond a random order? 0 is even, 1 the worst case. The right author is taken out of the rankings first. Added on 31 December 2026, after all other results had been read; rules M1 and M2 were published before the run (docstring of `src/competing_exemplars_misattribution.py`).

Index at k = 10, words / characters / meaning / joined:

| collection | random order | cosine | average text subtracted | noise-corrected average | competition | competition, even crowd |
|---|---|---|---|---|---|---|
| lyrics | 0.025 | 0.520 / 0.574 / 0.266 / 0.479 | 0.391 / 0.592 / 0.260 / 0.412 | 0.352 / 0.430 / 0.230 / 0.353 | 0.109 / 0.171 / 0.071 / 0.140 | 0.124 / 0.196 / 0.076 / 0.159 |
| news | 0.016 | 0.381 / 0.409 / 0.291 / 0.363 | 0.132 / 0.141 / 0.139 / 0.139 | 0.386 / 0.408 / 0.291 / 0.366 | 0.122 / 0.127 / 0.131 / 0.137 | 0.122 / 0.127 / 0.131 / 0.137 |
| forum, same topic | 0.045 | 0.373 / 0.441 / 0.358 / 0.384 | 0.377 / 0.369 / 0.370 / 0.383 | 0.373 / 0.440 / 0.363 / 0.387 | 0.184 / 0.169 / 0.183 / 0.221 | 0.184 / 0.169 / 0.183 / 0.221 |
| forum, other topic | 0.045 | 0.348 / 0.395 / 0.266 / 0.320 | 0.254 / 0.260 / 0.252 / 0.258 | 0.374 / 0.392 / 0.273 / 0.348 | 0.148 / 0.136 / 0.134 / 0.157 | 0.148 / 0.136 / 0.134 / 0.157 |
| members | 0.047 | 0.569 / 0.552 / 0.303 / 0.494 | 0.249 / 0.233 / 0.198 / 0.238 | 0.335 / 0.342 / 0.224 / 0.300 | 0.127 / 0.122 / 0.101 / 0.128 | 0.206 / 0.167 / 0.107 / 0.188 |
| ci | 0.022 | 0.691 / 0.821 / 0.429 / 0.754 | 0.147 / 0.305 / 0.270 / 0.275 | 0.686 / 0.675 / 0.385 / 0.659 | 0.068 / 0.108 / 0.083 / 0.121 | 0.268 / 0.422 / 0.153 / 0.377 |
| songshi | 0.015 | 0.711 / 0.843 / 0.429 / 0.771 | 0.090 / 0.221 / 0.189 / 0.195 | 0.711 / 0.799 / 0.337 / 0.717 | 0.058 / 0.140 / 0.091 / 0.146 | 0.345 / 0.500 / 0.183 / 0.441 |
| poems | 0.019 | 0.685 / 0.833 / 0.415 / 0.767 | 0.138 / 0.341 / 0.251 / 0.282 | 0.684 / 0.715 / 0.363 / 0.672 | 0.063 / 0.139 / 0.085 / 0.133 | 0.315 / 0.516 / 0.170 / 0.440 |

Reading. M1, against the cosine (interval over leakage groups): the competition spreads the risk more evenly in 64 of 64 comparisons.

Rank correlation of an author's risk with the number of known texts, words / characters / meaning / joined:

| collection | cosine | competition | even crowd |
|---|---|---|---|
| lyrics | +0.77 / +0.76 / +0.59 / +0.78 | +0.33 / +0.46 / +0.48 / +0.56 | +0.57 / +0.61 / +0.57 / +0.68 |
| members | +0.86 / +0.85 / +0.69 / +0.84 | +0.11 / +0.02 / -0.09 / +0.32 | +0.72 / +0.62 / +0.33 / +0.71 |
| ci | +0.89 / +0.83 / +0.92 / +0.88 | -0.12 / +0.80 / +0.85 / +0.76 | +0.78 / +0.87 / +0.87 / +0.89 |
| songshi | +0.91 / +0.89 / +0.95 / +0.96 | +0.57 / +0.89 / +0.88 / +0.90 | +0.81 / +0.91 / +0.92 / +0.92 |
| poems | +0.83 / +0.78 / +0.94 / +0.88 | -0.04 / +0.64 / +0.89 / +0.73 | +0.74 / +0.79 / +0.90 / +0.84 |

Reading. M2, the number of known texts drives the risk (interval over authors above zero): lyrics: words/cosine, characters/cosine, meaning/cosine, joined/cosine, words/competition, characters/competition, meaning/competition, joined/competition, words/competition, even crowd, characters/competition, even crowd, meaning/competition, even crowd, joined/competition, even crowd; members: words/cosine, characters/cosine, meaning/cosine, joined/cosine, words/competition, joined/competition, words/competition, even crowd, characters/competition, even crowd, meaning/competition, even crowd, joined/competition, even crowd; ci: words/cosine, characters/cosine, meaning/cosine, joined/cosine, characters/competition, meaning/competition, joined/competition, words/competition, even crowd, characters/competition, even crowd, meaning/competition, even crowd, joined/competition, even crowd; songshi: words/cosine, characters/cosine, meaning/cosine, joined/cosine, words/competition, characters/competition, meaning/competition, joined/competition, words/competition, even crowd, characters/competition, even crowd, meaning/competition, even crowd, joined/competition, even crowd; poems: words/cosine, characters/cosine, meaning/cosine, joined/cosine, characters/competition, meaning/competition, joined/competition, words/competition, even crowd, characters/competition, even crowd, meaning/competition, even crowd, joined/competition, even crowd.

### An encoder that was trained to recognise authors (`competing_exemplars_authorship_encoder.json`)

Blablablab/multilingual-style-representation (Kim, Zhang and Jurgens, EMNLP 2025) on the public collections; rules K1 to K3 were published before any score (docstring of `src/competing_exemplars_authorship_encoder.py`). The English collections are read in the one form of all other descriptions and as typed. MRR over texts / mean over authors.

| collection | what | cosine | competition | even crowd |
|---|---|---|---|---|
| news | authorship | 0.7219 / 0.7211 | 0.8032 / 0.8026 | 0.8032 / 0.8026 |
| news | authorship as typed | 0.7605 / 0.7599 | 0.8341 / 0.8337 | 0.8341 / 0.8337 |
| news | words + characters | 0.8449 / 0.8436 | 0.9073 / 0.9068 | 0.9073 / 0.9068 |
| news | joined | 0.8406 / 0.8394 | 0.9018 / 0.9016 | 0.9018 / 0.9016 |
| news | joined, authorship | 0.8483 / 0.8472 | 0.9056 / 0.9051 | 0.9056 / 0.9051 |
| news | joined, authorship as typed | 0.8521 / 0.8510 | 0.9096 / 0.9093 | 0.9096 / 0.9093 |
| forum, same topic | authorship | 0.5743 / 0.5743 | 0.6706 / 0.6706 | 0.6706 / 0.6706 |
| forum, same topic | authorship as typed | 0.7800 / 0.7800 | 0.8199 / 0.8199 | 0.8199 / 0.8199 |
| forum, same topic | words + characters | 0.5841 / 0.5841 | 0.6041 / 0.6041 | 0.6041 / 0.6041 |
| forum, same topic | joined | 0.5830 / 0.5830 | 0.6073 / 0.6073 | 0.6073 / 0.6073 |
| forum, same topic | joined, authorship | 0.6268 / 0.6268 | 0.6848 / 0.6848 | 0.6848 / 0.6848 |
| forum, same topic | joined, authorship as typed | 0.7013 / 0.7013 | 0.7569 / 0.7569 | 0.7569 / 0.7569 |
| forum, other topic | authorship | 0.1529 / 0.1529 | 0.1997 / 0.1997 | 0.1997 / 0.1997 |
| forum, other topic | authorship as typed | 0.3258 / 0.3258 | 0.3531 / 0.3531 | 0.3531 / 0.3531 |
| forum, other topic | words + characters | 0.1727 / 0.1727 | 0.2068 / 0.2068 | 0.2068 / 0.2068 |
| forum, other topic | joined | 0.1622 / 0.1622 | 0.1972 / 0.1972 | 0.1972 / 0.1972 |
| forum, other topic | joined, authorship | 0.1811 / 0.1811 | 0.2390 / 0.2390 | 0.2390 / 0.2390 |
| forum, other topic | joined, authorship as typed | 0.2455 / 0.2455 | 0.3152 / 0.3152 | 0.3152 / 0.3152 |
| members | authorship | 0.6917 / 0.6917 | 0.8354 / 0.8354 | 0.8308 / 0.8308 |
| members | authorship as typed | 0.8743 / 0.8743 | 0.9293 / 0.9293 | 0.9268 / 0.9268 |
| members | words + characters | 0.6359 / 0.6359 | 0.8239 / 0.8239 | 0.8004 / 0.8004 |
| members | joined | 0.6566 / 0.6566 | 0.8262 / 0.8262 | 0.8022 / 0.8022 |
| members | joined, authorship | 0.6867 / 0.6867 | 0.8787 / 0.8787 | 0.8586 / 0.8586 |
| members | joined, authorship as typed | 0.7622 / 0.7622 | 0.9229 / 0.9229 | 0.9064 / 0.9064 |
| poems | authorship | 0.0608 / 0.0805 | 0.1715 / 0.1429 | 0.1544 / 0.1305 |
| poems | words + characters | 0.4897 / 0.1784 | 0.4596 / 0.2751 | 0.5685 / 0.2785 |
| poems | joined | 0.4972 / 0.1900 | 0.5025 / 0.3027 | 0.5767 / 0.2923 |
| poems | joined, authorship | 0.4822 / 0.1866 | 0.4985 / 0.3046 | 0.5719 / 0.2935 |
| ci | authorship | 0.0652 / 0.0841 | 0.1551 / 0.1325 | 0.1389 / 0.1227 |
| ci | words + characters | 0.4302 / 0.1756 | 0.4356 / 0.2977 | 0.5107 / 0.2943 |
| ci | joined | 0.4371 / 0.1880 | 0.4779 / 0.3330 | 0.5258 / 0.3163 |
| ci | joined, authorship | 0.4269 / 0.1843 | 0.4708 / 0.3244 | 0.5185 / 0.3089 |
| songshi | authorship | 0.0812 / 0.1138 | 0.1967 / 0.1767 | 0.1695 / 0.1621 |
| songshi | words + characters | 0.5558 / 0.1888 | 0.5578 / 0.3385 | 0.6460 / 0.3188 |
| songshi | joined | 0.5603 / 0.2092 | 0.5918 / 0.3627 | 0.6480 / 0.3384 |
| songshi | joined, authorship | 0.5331 / 0.2007 | 0.5857 / 0.3640 | 0.6403 / 0.3352 |

Reading. K1, the competition is ahead of the cosine with this encoder alone, both intervals above zero: in 22 of 22 comparisons (collection, form of the text, crowd).

K2, what an encoder adds to words and characters after the competition with an even crowd. BGE-M3 adds in: poems, ci. This encoder: forum, same topic, forum, other topic, members, poems, ci; as typed: forum, same topic, forum, other topic, members.

K3, this encoder in the place of BGE-M3 in the joined score. Better: forum, same topic, forum, other topic, members; worse: ci; not separated: news, poems, songshi. As typed, better: news, forum, same topic, forum, other topic, members; worse: nowhere.

The forum posts and the members are from Stack Exchange, on which the encoder was trained among other sources, so it may have seen texts by some of these people; its Chinese training texts come from Wikipedia. As typed it also reads capitals and punctuation, which no other description here is shown.

Largest difference to the figures of the other programs where they calculated the same: 0.0000.

### Trained classifiers on the public collections, with a careful search (`competing_exemplars_public_trained.json`)

The two programs above had tried C = 0.1, 1 and 10 only, on words and characters only, and 10 was mostly the best; the best value may lie beyond. This was noticed on 31 December 2026, after their results had been read. Here the trained classifiers get the search of `src/competing_exemplars_trained_together_v3.py`: alone, joined and one for all descriptions. The rule was public before the run (docstring of `src/competing_exemplars_public_trained.py`). All systems know the same texts. MRR over texts with the settings chosen for it, and mean over authors with the settings chosen for that.

| collection | description | system | texts | the even crowd minus this | authors | the even crowd minus this |
|---|---|---|---|---|---|---|
| poems | words | competition | 0.2812 |  | 0.1847 |  |
| poems | words | competition, even crowd | 0.4151 |  | 0.1999 |  |
| poems | words | linear SVM | 0.4458 | -0.0308 [-0.0350, -0.0267] | 0.1684 | +0.0314 [0.0229, 0.0400] |
| poems | words | ridge classifier, over its length | 0.4088 | +0.0062 [0.0028, 0.0099] | 0.1970 | +0.0028 [-0.0009, 0.0066] |
| poems | characters | competition | 0.4861 |  | 0.2761 |  |
| poems | characters | competition, even crowd | 0.5665 |  | 0.2607 |  |
| poems | characters | linear SVM | 0.5636 | +0.0029 [-0.0007, 0.0065] | 0.2219 | +0.0388 [0.0306, 0.0477] |
| poems | characters | ridge classifier, over its length | 0.5548 | +0.0118 [0.0092, 0.0144] | 0.2862 | -0.0254 [-0.0326, -0.0181] |
| poems | meaning | competition | 0.2482 |  | 0.1698 |  |
| poems | meaning | competition, even crowd | 0.2760 |  | 0.1719 |  |
| poems | meaning | linear SVM | 0.3659 | -0.0899 [-0.0956, -0.0845] | 0.1462 | +0.0257 [0.0157, 0.0361] |
| poems | meaning | ridge classifier, over its length | 0.3305 | -0.0545 [-0.0584, -0.0507] | 0.1667 | +0.0052 [-0.0005, 0.0108] |
| poems | all descriptions | competition, joined | 0.4776 |  | 0.2774 |  |
| poems | all descriptions | competition, even crowd, joined | 0.5505 |  | 0.2673 |  |
| poems | all descriptions | linear SVM, joined | 0.5660 | -0.0156 [-0.0194, -0.0114] | 0.2424 | +0.0250 [0.0176, 0.0327] |
| poems | all descriptions | linear SVM, one for all descriptions | 0.5513 | -0.0009 [-0.0051, 0.0033] | 0.2182 | +0.0491 [0.0398, 0.0594] |
| poems | all descriptions | ridge classifier, over its length, joined | 0.5503 | +0.0001 [-0.0024, 0.0028] | 0.2795 | -0.0122 [-0.0178, -0.0070] |
| poems | all descriptions | ridge classifier, over its length, one for all descriptions | 0.5364 | +0.0140 [0.0108, 0.0172] | 0.2740 | -0.0067 [-0.0132, -0.0001] |
| ci | words | competition | 0.2726 |  | 0.1999 |  |
| ci | words | competition, even crowd | 0.3716 |  | 0.2171 |  |
| ci | words | linear SVM | 0.3933 | -0.0217 [-0.0259, -0.0174] | 0.1809 | +0.0362 [0.0263, 0.0466] |
| ci | words | ridge classifier, over its length | 0.3742 | -0.0026 [-0.0058, 0.0011] | 0.2154 | +0.0017 [-0.0029, 0.0059] |
| ci | characters | competition | 0.4285 |  | 0.2880 |  |
| ci | characters | competition, even crowd | 0.4987 |  | 0.2804 |  |
| ci | characters | linear SVM | 0.5025 | -0.0038 [-0.0076, -0.0000] | 0.2385 | +0.0418 [0.0326, 0.0509] |
| ci | characters | ridge classifier, over its length | 0.4854 | +0.0133 [0.0108, 0.0159] | 0.2923 | -0.0119 [-0.0187, -0.0059] |
| ci | meaning | competition | 0.2340 |  | 0.1794 |  |
| ci | meaning | competition, even crowd | 0.2540 |  | 0.1832 |  |
| ci | meaning | linear SVM | 0.3067 | -0.0527 [-0.0579, -0.0478] | 0.1517 | +0.0315 [0.0200, 0.0429] |
| ci | meaning | ridge classifier, over its length | 0.2943 | -0.0403 [-0.0441, -0.0368] | 0.1759 | +0.0074 [0.0015, 0.0135] |
| ci | all descriptions | competition, joined | 0.4424 |  | 0.3069 |  |
| ci | all descriptions | competition, even crowd, joined | 0.4982 |  | 0.2921 |  |
| ci | all descriptions | linear SVM, joined | 0.5031 | -0.0049 [-0.0091, -0.0009] | 0.2665 | +0.0256 [0.0169, 0.0349] |
| ci | all descriptions | linear SVM, one for all descriptions | 0.4898 | +0.0084 [0.0043, 0.0126] | 0.2366 | +0.0556 [0.0446, 0.0678] |
| ci | all descriptions | ridge classifier, over its length, joined | 0.4932 | +0.0050 [0.0025, 0.0075] | 0.2968 | -0.0047 [-0.0095, 0.0000] |
| ci | all descriptions | ridge classifier, over its length, one for all descriptions | 0.4743 | +0.0239 [0.0209, 0.0271] | 0.2916 | +0.0006 [-0.0056, 0.0068] |
| songshi | words | competition | 0.3642 |  | 0.2210 |  |
| songshi | words | competition, even crowd | 0.4948 |  | 0.2303 |  |
| songshi | words | linear SVM | 0.5345 | -0.0397 [-0.0449, -0.0349] | 0.1935 | +0.0368 [0.0226, 0.0518] |
| songshi | words | ridge classifier, over its length | 0.4944 | +0.0004 [-0.0033, 0.0039] | 0.2379 | -0.0076 [-0.0176, 0.0016] |
| songshi | characters | competition | 0.5741 |  | 0.3235 |  |
| songshi | characters | competition, even crowd | 0.6308 |  | 0.2905 |  |
| songshi | characters | linear SVM | 0.6391 | -0.0083 [-0.0130, -0.0040] | 0.2493 | +0.0413 [0.0277, 0.0560] |
| songshi | characters | ridge classifier, over its length | 0.6332 | -0.0024 [-0.0058, 0.0009] | 0.3260 | -0.0355 [-0.0481, -0.0237] |
| songshi | meaning | competition | 0.2723 |  | 0.2021 |  |
| songshi | meaning | competition, even crowd | 0.2969 |  | 0.2037 |  |
| songshi | meaning | linear SVM | 0.4007 | -0.1037 [-0.1105, -0.0970] | 0.1633 | +0.0404 [0.0234, 0.0570] |
| songshi | meaning | ridge classifier, over its length | 0.3690 | -0.0721 [-0.0778, -0.0663] | 0.1936 | +0.0100 [-0.0003, 0.0207] |
| songshi | all descriptions | competition, joined | 0.5616 |  | 0.3285 |  |
| songshi | all descriptions | competition, even crowd, joined | 0.6204 |  | 0.3035 |  |
| songshi | all descriptions | linear SVM, joined | 0.6398 | -0.0194 [-0.0243, -0.0146] | 0.2629 | +0.0407 [0.0264, 0.0556] |
| songshi | all descriptions | linear SVM, one for all descriptions | 0.6323 | -0.0119 [-0.0168, -0.0069] | 0.2533 | +0.0503 [0.0351, 0.0663] |
| songshi | all descriptions | ridge classifier, over its length, joined | 0.6383 | -0.0179 [-0.0215, -0.0144] | 0.3334 | -0.0299 [-0.0399, -0.0204] |
| songshi | all descriptions | ridge classifier, over its length, one for all descriptions | 0.6189 | +0.0016 [-0.0022, 0.0050] | 0.3199 | -0.0163 [-0.0278, -0.0064] |
| news | words | competition | 0.9000 |  | 0.8997 |  |
| news | words | competition, even crowd | 0.8992 |  | 0.8989 |  |
| news | words | linear SVM | 0.9103 | -0.0110 [-0.0152, -0.0071] | 0.9101 | -0.0112 [-0.0148, -0.0074] |
| news | words | ridge classifier, over its length | 0.9008 | -0.0016 [-0.0049, 0.0017] | 0.9006 | -0.0017 [-0.0058, 0.0026] |
| news | characters | competition | 0.8865 |  | 0.8862 |  |
| news | characters | competition, even crowd | 0.8863 |  | 0.8860 |  |
| news | characters | linear SVM | 0.8995 | -0.0132 [-0.0183, -0.0082] | 0.8996 | -0.0136 [-0.0211, -0.0059] |
| news | characters | ridge classifier, over its length | 0.8904 | -0.0042 [-0.0086, 0.0001] | 0.8909 | -0.0049 [-0.0128, 0.0040] |
| news | meaning | competition | 0.8280 |  | 0.8273 |  |
| news | meaning | competition, even crowd | 0.8282 |  | 0.8274 |  |
| news | meaning | linear SVM | 0.8454 | -0.0172 [-0.0239, -0.0106] | 0.8450 | -0.0176 [-0.0272, -0.0077] |
| news | meaning | ridge classifier, over its length | 0.8324 | -0.0042 [-0.0111, 0.0021] | 0.8345 | -0.0070 [-0.0195, 0.0051] |
| news | all descriptions | competition, joined | 0.8925 |  | 0.8924 |  |
| news | all descriptions | competition, even crowd, joined | 0.8924 |  | 0.8922 |  |
| news | all descriptions | linear SVM, joined | 0.9119 | -0.0195 [-0.0242, -0.0149] | 0.9117 | -0.0195 [-0.0260, -0.0128] |
| news | all descriptions | linear SVM, one for all descriptions | 0.9140 | -0.0216 [-0.0268, -0.0167] | 0.9140 | -0.0218 [-0.0294, -0.0144] |
| news | all descriptions | ridge classifier, over its length, joined | 0.9017 | -0.0093 [-0.0138, -0.0047] | 0.9017 | -0.0095 [-0.0151, -0.0041] |
| news | all descriptions | ridge classifier, over its length, one for all descriptions | 0.9012 | -0.0088 [-0.0135, -0.0042] | 0.8987 | -0.0065 [-0.0134, 0.0006] |
| forum, same topic | words | competition | 0.5880 |  | 0.5880 |  |
| forum, same topic | words | competition, even crowd | 0.5880 |  | 0.5880 |  |
| forum, same topic | words | linear SVM | 0.6194 | -0.0313 [-0.0367, -0.0262] | 0.6194 | -0.0313 [-0.0385, -0.0248] |
| forum, same topic | words | ridge classifier, over its length | 0.5863 | +0.0018 [-0.0021, 0.0060] | 0.5863 | +0.0018 [-0.0038, 0.0070] |
| forum, same topic | characters | competition | 0.5588 |  | 0.5588 |  |
| forum, same topic | characters | competition, even crowd | 0.5588 |  | 0.5588 |  |
| forum, same topic | characters | linear SVM | 0.5858 | -0.0270 [-0.0331, -0.0208] | 0.5858 | -0.0270 [-0.0352, -0.0187] |
| forum, same topic | characters | ridge classifier, over its length | 0.5556 | +0.0032 [-0.0019, 0.0086] | 0.5556 | +0.0032 [-0.0029, 0.0098] |
| forum, same topic | meaning | competition | 0.4711 |  | 0.4711 |  |
| forum, same topic | meaning | competition, even crowd | 0.4711 |  | 0.4711 |  |
| forum, same topic | meaning | linear SVM | 0.4843 | -0.0132 [-0.0213, -0.0057] | 0.4843 | -0.0132 [-0.0234, -0.0028] |
| forum, same topic | meaning | ridge classifier, over its length | 0.4691 | +0.0020 [-0.0021, 0.0059] | 0.4691 | +0.0020 [-0.0025, 0.0068] |
| forum, same topic | all descriptions | competition, joined | 0.6073 |  | 0.6073 |  |
| forum, same topic | all descriptions | competition, even crowd, joined | 0.6073 |  | 0.6073 |  |
| forum, same topic | all descriptions | linear SVM, joined | 0.6371 | -0.0298 [-0.0358, -0.0237] | 0.6371 | -0.0298 [-0.0383, -0.0217] |
| forum, same topic | all descriptions | linear SVM, one for all descriptions | 0.6476 | -0.0402 [-0.0462, -0.0340] | 0.6476 | -0.0402 [-0.0491, -0.0322] |
| forum, same topic | all descriptions | ridge classifier, over its length, joined | 0.5948 | +0.0126 [0.0081, 0.0171] | 0.5948 | +0.0126 [0.0073, 0.0177] |
| forum, same topic | all descriptions | ridge classifier, over its length, one for all descriptions | 0.5962 | +0.0111 [0.0074, 0.0149] | 0.5962 | +0.0111 [0.0067, 0.0156] |
| forum, other topic | words | competition | 0.2049 |  | 0.2049 |  |
| forum, other topic | words | competition, even crowd | 0.2049 |  | 0.2049 |  |
| forum, other topic | words | linear SVM | 0.2341 | -0.0292 [-0.0335, -0.0247] | 0.2341 | -0.0292 [-0.0350, -0.0232] |
| forum, other topic | words | ridge classifier, over its length | 0.2040 | +0.0009 [-0.0014, 0.0035] | 0.2040 | +0.0009 [-0.0017, 0.0037] |
| forum, other topic | characters | competition | 0.1826 |  | 0.1826 |  |
| forum, other topic | characters | competition, even crowd | 0.1826 |  | 0.1826 |  |
| forum, other topic | characters | linear SVM | 0.2052 | -0.0226 [-0.0276, -0.0179] | 0.2052 | -0.0226 [-0.0290, -0.0164] |
| forum, other topic | characters | ridge classifier, over its length | 0.1835 | -0.0010 [-0.0031, 0.0012] | 0.1835 | -0.0010 [-0.0032, 0.0014] |
| forum, other topic | meaning | competition | 0.1232 |  | 0.1232 |  |
| forum, other topic | meaning | competition, even crowd | 0.1232 |  | 0.1232 |  |
| forum, other topic | meaning | linear SVM | 0.1225 | +0.0008 [-0.0030, 0.0045] | 0.1225 | +0.0008 [-0.0035, 0.0050] |
| forum, other topic | meaning | ridge classifier, over its length | 0.1191 | +0.0041 [0.0013, 0.0070] | 0.1191 | +0.0041 [0.0008, 0.0076] |
| forum, other topic | all descriptions | competition, joined | 0.1972 |  | 0.1972 |  |
| forum, other topic | all descriptions | competition, even crowd, joined | 0.1972 |  | 0.1972 |  |
| forum, other topic | all descriptions | linear SVM, joined | 0.2221 | -0.0250 [-0.0295, -0.0205] | 0.2221 | -0.0250 [-0.0308, -0.0188] |
| forum, other topic | all descriptions | linear SVM, one for all descriptions | 0.2363 | -0.0392 [-0.0443, -0.0340] | 0.2363 | -0.0392 [-0.0466, -0.0322] |
| forum, other topic | all descriptions | ridge classifier, over its length, joined | 0.1966 | +0.0005 [-0.0013, 0.0024] | 0.1966 | +0.0005 [-0.0016, 0.0028] |
| forum, other topic | all descriptions | ridge classifier, over its length, one for all descriptions | 0.2082 | -0.0110 [-0.0150, -0.0072] | 0.2082 | -0.0110 [-0.0154, -0.0067] |

Reading, the joined competition minus the trained system that is best on the development texts (better: interval above zero; as good: above -0.01; worse: below zero; open: otherwise):

| collection | crowd | over | best trained system | the competition is |
|---|---|---|---|---|
| poems | as it is | texts | linear SVM, joined | worse |
| poems | even | texts | linear SVM, joined | worse |
| poems | as it is | authors | ridge classifier, over its length, joined | as good |
| poems | even | authors | ridge classifier, over its length, joined | worse |
| ci | as it is | texts | linear SVM, joined | worse |
| ci | even | texts | linear SVM, joined | as good |
| ci | as it is | authors | ridge classifier, over its length, joined | better |
| ci | even | authors | ridge classifier, over its length, joined | as good |
| songshi | as it is | texts | linear SVM, joined | worse |
| songshi | even | texts | linear SVM, joined | worse |
| songshi | as it is | authors | ridge classifier, over its length, joined | open |
| songshi | even | authors | ridge classifier, over its length, joined | worse |
| news | as it is | texts | linear SVM, one for all descriptions | worse |
| news | even | texts | linear SVM, one for all descriptions | worse |
| news | as it is | authors | linear SVM, one for all descriptions | worse |
| news | even | authors | linear SVM, one for all descriptions | worse |
| forum, same topic | as it is | texts | linear SVM, one for all descriptions | worse |
| forum, same topic | even | texts | linear SVM, one for all descriptions | worse |
| forum, same topic | as it is | authors | linear SVM, one for all descriptions | worse |
| forum, same topic | even | authors | linear SVM, one for all descriptions | worse |
| forum, other topic | as it is | texts | linear SVM, one for all descriptions | worse |
| forum, other topic | even | texts | linear SVM, one for all descriptions | worse |
| forum, other topic | as it is | authors | linear SVM, one for all descriptions | worse |
| forum, other topic | even | authors | linear SVM, one for all descriptions | worse |

Settings at an end of the range that was tried: poems: linear SVM, joined, songs (words and meaning); linear SVM, joined, artists (words and meaning); ridge classifier, over its length, words, songs (C or ridge); ridge classifier, over its length, joined, songs (words and meaning); ci: linear SVM, joined, songs (words and meaning); linear SVM, joined, artists (words and meaning); ridge classifier, over its length, words, songs (C or ridge); ridge classifier, over its length, joined, songs (words and meaning); ridge classifier, over its length, joined, artists (meaning); songshi: linear SVM, words, artists (C or ridge); linear SVM, joined, songs (words); linear SVM, joined, artists (meaning); ridge classifier, over its length, words, songs (C or ridge); ridge classifier, over its length, joined, songs (words and meaning); news: linear SVM, one for all descriptions, songs (u and C or ridge); linear SVM, one for all descriptions, artists (u and C or ridge); linear SVM, joined, songs (characters); linear SVM, joined, artists (characters); ridge classifier, over its length, joined, songs (meaning); ridge classifier, over its length, joined, artists (meaning); forum, same topic: linear SVM, words, songs (C or ridge); linear SVM, words, artists (C or ridge); ridge classifier, over its length, joined, songs (characters); ridge classifier, over its length, joined, artists (characters); forum, other topic: linear SVM, one for all descriptions, songs (u and C or ridge); linear SVM, one for all descriptions, artists (u and C or ridge); linear SVM, joined, songs (words and characters); linear SVM, joined, artists (words and characters); ridge classifier, over its length, one for all descriptions, songs (u); ridge classifier, over its length, one for all descriptions, artists (u).

Largest difference to the figures of the two earlier programs where they calculated the same: poems: competition 0.0000, support vector machines 0.0002; ci: competition 0.0000, support vector machines 0.0008; songshi: competition 0.0000, support vector machines 0.0005; news: competition 0.0000, support vector machines 0.0000; forum, same topic: competition 0.0000, support vector machines 0.0000; forum, other topic: competition 0.0000, support vector machines 0.0000.

### Must the average text be subtracted before the known texts compete? (`competing_exemplars_average_first.json`)

Whitening usually subtracts the average first; the method leaves it to the ridge. Asked by a reader of the manuscript on 31 December 2026, after all other results had been read; rules V1 and V2 were published before the run (docstring of `src/competing_exemplars_average_first.py`). MRR over texts / mean over authors:

| collection | crowd | way | words | characters | meaning | joined |
|---|---|---|---|---|---|---|
| lyrics | as it is | competing exemplars: the average is left to the ridge | 0.5655 / 0.5572 | 0.5506 / 0.5380 | 0.3188 / 0.3178 | 0.5941 / 0.5802 |
| lyrics | as it is | average subtracted first, then the same | 0.5597 / 0.5579 | 0.5399 / 0.5401 | 0.3180 / 0.3192 | 0.5864 / 0.5847 |
| lyrics | as it is | average subtracted first, every text brought back to length one | 0.5584 / 0.5567 | 0.5397 / 0.5392 | 0.3170 / 0.3187 | 0.5871 / 0.5855 |
| lyrics | as it is | average subtracted, no competition | 0.4724 / 0.4524 | 0.3206 / 0.3020 | 0.2555 / 0.2546 | 0.4280 / 0.4084 |
| lyrics | even | competing exemplars: the average is left to the ridge | 0.5748 / 0.5599 | 0.5550 / 0.5352 | 0.3210 / 0.3182 | 0.5979 / 0.5786 |
| lyrics | even | average subtracted first, then the same | 0.5714 / 0.5616 | 0.5505 / 0.5416 | 0.3205 / 0.3200 | 0.5965 / 0.5866 |
| lyrics | even | average subtracted first, every text brought back to length one | 0.5708 / 0.5609 | 0.5516 / 0.5429 | 0.3192 / 0.3185 | 0.5972 / 0.5867 |
| news | as it is | competing exemplars: the average is left to the ridge | 0.9086 / 0.9083 | 0.8927 / 0.8923 | 0.8355 / 0.8349 | 0.9018 / 0.9016 |
| news | as it is | average subtracted first, then the same | 0.9087 / 0.9084 | 0.8936 / 0.8933 | 0.8355 / 0.8350 | 0.9022 / 0.9020 |
| news | as it is | average subtracted first, every text brought back to length one | 0.9090 / 0.9087 | 0.8967 / 0.8964 | 0.8350 / 0.8346 | 0.9036 / 0.9034 |
| news | as it is | average subtracted, no competition | 0.8569 / 0.8566 | 0.8365 / 0.8356 | 0.7897 / 0.7889 | 0.8451 / 0.8444 |
| forum, same topic | as it is | competing exemplars: the average is left to the ridge | 0.5880 / 0.5880 | 0.5588 / 0.5588 | 0.4711 / 0.4711 | 0.6073 / 0.6073 |
| forum, same topic | as it is | average subtracted first, then the same | 0.5884 / 0.5884 | 0.5585 / 0.5585 | 0.4700 / 0.4700 | 0.6069 / 0.6069 |
| forum, same topic | as it is | average subtracted first, every text brought back to length one | 0.5871 / 0.5871 | 0.5489 / 0.5489 | 0.4660 / 0.4660 | 0.6031 / 0.6031 |
| forum, same topic | as it is | average subtracted, no competition | 0.5238 / 0.5238 | 0.4953 / 0.4953 | 0.4231 / 0.4231 | 0.5265 / 0.5265 |
| forum, other topic | as it is | competing exemplars: the average is left to the ridge | 0.2049 / 0.2049 | 0.1826 / 0.1826 | 0.1232 / 0.1232 | 0.1972 / 0.1972 |
| forum, other topic | as it is | average subtracted first, then the same | 0.2064 / 0.2064 | 0.1826 / 0.1826 | 0.1235 / 0.1235 | 0.1974 / 0.1974 |
| forum, other topic | as it is | average subtracted first, every text brought back to length one | 0.2061 / 0.2061 | 0.1796 / 0.1796 | 0.1245 / 0.1245 | 0.1974 / 0.1974 |
| forum, other topic | as it is | average subtracted, no competition | 0.1759 / 0.1759 | 0.1684 / 0.1684 | 0.1118 / 0.1118 | 0.1674 / 0.1674 |
| members | as it is | competing exemplars: the average is left to the ridge | 0.8182 / 0.8182 | 0.7863 / 0.7863 | 0.6891 / 0.6891 | 0.8262 / 0.8262 |
| members | as it is | average subtracted first, then the same | 0.8213 / 0.8213 | 0.7889 / 0.7889 | 0.6883 / 0.6883 | 0.8301 / 0.8301 |
| members | as it is | average subtracted first, every text brought back to length one | 0.8205 / 0.8205 | 0.7797 / 0.7797 | 0.6881 / 0.6881 | 0.8299 / 0.8299 |
| members | as it is | average subtracted, no competition | 0.7431 / 0.7431 | 0.7154 / 0.7154 | 0.6251 / 0.6251 | 0.7403 / 0.7403 |
| members | even | competing exemplars: the average is left to the ridge | 0.7946 / 0.7946 | 0.7737 / 0.7737 | 0.6828 / 0.6828 | 0.8022 / 0.8022 |
| members | even | average subtracted first, then the same | 0.8009 / 0.8009 | 0.7791 / 0.7791 | 0.6836 / 0.6836 | 0.8082 / 0.8082 |
| members | even | average subtracted first, every text brought back to length one | 0.8009 / 0.8009 | 0.7747 / 0.7747 | 0.6831 / 0.6831 | 0.8085 / 0.8085 |
| ci | as it is | competing exemplars: the average is left to the ridge | 0.2981 / 0.2163 | 0.4603 / 0.3091 | 0.2491 / 0.1955 | 0.4779 / 0.3330 |
| ci | as it is | average subtracted first, then the same | 0.2716 / 0.2123 | 0.4241 / 0.3070 | 0.2363 / 0.1927 | 0.4410 / 0.3297 |
| ci | as it is | average subtracted first, every text brought back to length one | 0.2713 / 0.2122 | 0.4233 / 0.3067 | 0.2328 / 0.1885 | 0.4400 / 0.3294 |
| ci | as it is | average subtracted, no competition | 0.3437 / 0.2370 | 0.4715 / 0.3029 | 0.2118 / 0.1745 | 0.4455 / 0.3029 |
| ci | even | competing exemplars: the average is left to the ridge | 0.3967 / 0.2372 | 0.5301 / 0.3026 | 0.2642 / 0.1965 | 0.5258 / 0.3163 |
| ci | even | average subtracted first, then the same | 0.3892 / 0.2437 | 0.5297 / 0.3243 | 0.2542 / 0.1962 | 0.5215 / 0.3371 |
| ci | even | average subtracted first, every text brought back to length one | 0.3894 / 0.2439 | 0.5301 / 0.3243 | 0.2554 / 0.1940 | 0.5222 / 0.3376 |
| songshi | as it is | competing exemplars: the average is left to the ridge | 0.3884 / 0.2518 | 0.5998 / 0.3573 | 0.2859 / 0.2198 | 0.5918 / 0.3627 |
| songshi | as it is | average subtracted first, then the same | 0.3268 / 0.2439 | 0.5191 / 0.3495 | 0.2678 / 0.2209 | 0.5141 / 0.3559 |
| songshi | as it is | average subtracted first, every text brought back to length one | 0.3265 / 0.2438 | 0.5183 / 0.3492 | 0.2648 / 0.2167 | 0.5136 / 0.3568 |
| songshi | as it is | average subtracted, no competition | 0.4043 / 0.2523 | 0.5652 / 0.3479 | 0.2307 / 0.1993 | 0.5365 / 0.3426 |
| songshi | even | competing exemplars: the average is left to the ridge | 0.5265 / 0.2601 | 0.6567 / 0.3243 | 0.3061 / 0.2198 | 0.6480 / 0.3384 |
| songshi | even | average subtracted first, then the same | 0.5121 / 0.2746 | 0.6572 / 0.3633 | 0.2918 / 0.2195 | 0.6411 / 0.3685 |
| songshi | even | average subtracted first, every text brought back to length one | 0.5122 / 0.2745 | 0.6573 / 0.3631 | 0.3005 / 0.2215 | 0.6430 / 0.3670 |
| poems | as it is | competing exemplars: the average is left to the ridge | 0.3046 / 0.2067 | 0.5077 / 0.2953 | 0.2617 / 0.1860 | 0.5025 / 0.3027 |
| poems | as it is | average subtracted first, then the same | 0.2649 / 0.2025 | 0.4452 / 0.2952 | 0.2469 / 0.1844 | 0.4478 / 0.2987 |
| poems | as it is | average subtracted first, every text brought back to length one | 0.2644 / 0.2023 | 0.4442 / 0.2950 | 0.2435 / 0.1802 | 0.4466 / 0.2975 |
| poems | as it is | average subtracted, no competition | 0.3505 / 0.2194 | 0.5166 / 0.2999 | 0.2165 / 0.1644 | 0.4846 / 0.2963 |
| poems | even | competing exemplars: the average is left to the ridge | 0.4438 / 0.2232 | 0.5908 / 0.2816 | 0.2891 / 0.1895 | 0.5767 / 0.2923 |
| poems | even | average subtracted first, then the same | 0.4311 / 0.2316 | 0.5910 / 0.3098 | 0.2793 / 0.1910 | 0.5706 / 0.3147 |
| poems | even | average subtracted first, every text brought back to length one | 0.4312 / 0.2316 | 0.5912 / 0.3099 | 0.2815 / 0.1871 | 0.5720 / 0.3139 |

Reading, against the competition (helps or hurts: both intervals on one side of zero; changes nothing: both within 0.01 of zero; otherwise not separated):

- V1, average subtracted first: lyrics: words changes nothing, characters not separated, meaning changes nothing, joined not separated, words, even crowd changes nothing, characters, even crowd not separated, meaning, even crowd changes nothing, joined, even crowd not separated; news: words changes nothing, characters helps, meaning changes nothing, joined changes nothing; forum, same topic: words changes nothing, characters changes nothing, meaning changes nothing, joined changes nothing; forum, other topic: words helps, characters changes nothing, meaning changes nothing, joined changes nothing; members: words helps, characters helps, meaning changes nothing, joined helps, words, even crowd helps, characters, even crowd helps, meaning, even crowd changes nothing, joined, even crowd helps; ci: words hurts, characters not separated, meaning hurts, joined not separated, words, even crowd changes nothing, characters, even crowd not separated, meaning, even crowd not separated, joined, even crowd not separated; songshi: words hurts, characters hurts, meaning not separated, joined not separated, words, even crowd not separated, characters, even crowd not separated, meaning, even crowd not separated, joined, even crowd not separated; poems: words hurts, characters not separated, meaning not separated, joined hurts, words, even crowd not separated, characters, even crowd not separated, meaning, even crowd not separated, joined, even crowd not separated.
- V2, the same with length one again: lyrics: words changes nothing, characters not separated, meaning changes nothing, joined not separated, words, even crowd changes nothing, characters, even crowd not separated, meaning, even crowd changes nothing, joined, even crowd not separated; news: words changes nothing, characters helps, meaning changes nothing, joined helps; forum, same topic: words changes nothing, characters hurts, meaning hurts, joined hurts; forum, other topic: words changes nothing, characters hurts, meaning changes nothing, joined changes nothing; members: words helps, characters hurts, meaning changes nothing, joined helps, words, even crowd helps, characters, even crowd changes nothing, meaning, even crowd changes nothing, joined, even crowd helps; ci: words hurts, characters not separated, meaning hurts, joined not separated, words, even crowd changes nothing, characters, even crowd not separated, meaning, even crowd not separated, joined, even crowd not separated; songshi: words hurts, characters hurts, meaning not separated, joined not separated, words, even crowd not separated, characters, even crowd not separated, meaning, even crowd changes nothing, joined, even crowd not separated; poems: words hurts, characters not separated, meaning hurts, joined hurts, words, even crowd not separated, characters, even crowd not separated, meaning, even crowd changes nothing, joined, even crowd not separated.

By the number of poems a poet has, joined score:

| collection | crowd | way | 5-9 | 10-19 | 20-49 | 50-99 | 100 or more |
|---|---|---|---|---|---|---|---|
| poems | as it is | competing exemplars: the average is left to the ridge | 0.1960 | 0.2384 | 0.3121 | 0.3744 | 0.5972 |
| poems | as it is | average subtracted first, then the same | 0.2045 | 0.2495 | 0.3143 | 0.3568 | 0.5172 |
| poems | even | competing exemplars: the average is left to the ridge | 0.1472 | 0.1931 | 0.3000 | 0.4121 | 0.7092 |
| poems | even | average subtracted first, then the same | 0.1913 | 0.2203 | 0.3169 | 0.4171 | 0.6917 |
| ci | as it is | competing exemplars: the average is left to the ridge | 0.2092 | 0.2956 | 0.3886 | 0.4640 | 0.5672 |
| ci | as it is | average subtracted first, then the same | 0.2227 | 0.3093 | 0.3857 | 0.4352 | 0.5032 |
| ci | even | competing exemplars: the average is left to the ridge | 0.1591 | 0.2424 | 0.3773 | 0.5004 | 0.6640 |
| ci | even | average subtracted first, then the same | 0.2051 | 0.2670 | 0.3927 | 0.4993 | 0.6424 |
| songshi | as it is | competing exemplars: the average is left to the ridge | 0.1917 | 0.2924 | 0.3109 | 0.4429 | 0.6521 |
| songshi | as it is | average subtracted first, then the same | 0.2086 | 0.3111 | 0.3201 | 0.4347 | 0.5523 |
| songshi | even | competing exemplars: the average is left to the ridge | 0.1446 | 0.2220 | 0.2284 | 0.4337 | 0.7339 |
| songshi | even | average subtracted first, then the same | 0.1884 | 0.2737 | 0.2782 | 0.4572 | 0.7155 |

What this says. Where authors are known from about as many texts as each other, the step changes next to nothing. In the collections of poems, with the crowd as it is, it costs the poets with many poems a good deal and brings the others little. With an even crowd it costs little over poems, and poets with few poems get back most of what the limit takes from them: over poets the joined score is then higher than with the crowd as it is, in all three collections. We saw this only after these collections had been read.

The competition has the same MRR as in the other programs (largest difference 0.0000 in 96 figures).

### Whitening within authors, the other cure for prolific authors (`competing_exemplars_within_authors.json`)

In the competition the known texts of one author also hold each other down. Our answer is a limit on the weight of prolific authors. The other one, known from speaker recognition and proposed for classes of images by Jung, Kim and Lee (arXiv 2612.46136, 29 December 2026), is to divide out only what varies among the texts of one author. We found their paper on 31 December 2026, after all other results had been read; rules G1 and G2 were published before the run (docstring of `src/competing_exemplars_within_authors.py`). All systems know the same texts. The settings of whitening within authors are chosen on the development texts, for either mean. MRR over texts / mean over authors:

| collection | system | words | characters | meaning | joined |
|---|---|---|---|---|---|
| lyrics | competition | 0.5392 / 0.5262 | 0.5211 / 0.5047 | 0.2933 / 0.2916 | 0.5673 / 0.5509 |
| lyrics | competition, even crowd | 0.5438 / 0.5258 | 0.5232 / 0.5006 | 0.2954 / 0.2921 | 0.5711 / 0.5494 |
| lyrics | whitening within authors | 0.5529 / 0.5325 | 0.5368 / 0.5121 | 0.3094 / 0.3059 | 0.5733 / 0.5508 |
| news | competition | 0.9000 / 0.8997 | 0.8865 / 0.8862 | 0.8280 / 0.8273 | 0.8925 / 0.8924 |
| news | competition, even crowd | 0.8992 / 0.8989 | 0.8863 / 0.8860 | 0.8282 / 0.8274 | 0.8924 / 0.8922 |
| news | whitening within authors | 0.9073 / 0.9071 | 0.8957 / 0.8958 | 0.8479 / 0.8476 | 0.9050 / 0.9049 |
| forum, same topic | competition | 0.5880 / 0.5880 | 0.5588 / 0.5588 | 0.4711 / 0.4711 | 0.6073 / 0.6073 |
| forum, same topic | competition, even crowd | 0.5880 / 0.5880 | 0.5588 / 0.5588 | 0.4711 / 0.4711 | 0.6073 / 0.6073 |
| forum, same topic | whitening within authors | 0.5906 / 0.5906 | 0.5670 / 0.5670 | 0.5037 / 0.5037 | 0.6298 / 0.6298 |
| forum, other topic | competition | 0.2049 / 0.2049 | 0.1826 / 0.1826 | 0.1232 / 0.1232 | 0.1972 / 0.1972 |
| forum, other topic | competition, even crowd | 0.2049 / 0.2049 | 0.1826 / 0.1826 | 0.1232 / 0.1232 | 0.1972 / 0.1972 |
| forum, other topic | whitening within authors | 0.1898 / 0.1898 | 0.1757 / 0.1757 | 0.1241 / 0.1241 | 0.1843 / 0.1843 |
| ci | competition | 0.2726 / 0.1999 | 0.4285 / 0.2880 | 0.2340 / 0.1794 | 0.4424 / 0.3069 |
| ci | competition, even crowd | 0.3716 / 0.2171 | 0.4987 / 0.2804 | 0.2540 / 0.1832 | 0.4982 / 0.2921 |
| ci | whitening within authors | 0.3816 / 0.2253 | 0.4820 / 0.3032 | 0.3149 / 0.1907 | 0.5041 / 0.3107 |
| songshi | competition | 0.3642 / 0.2210 | 0.5741 / 0.3235 | 0.2723 / 0.2021 | 0.5616 / 0.3285 |
| songshi | competition, even crowd | 0.4948 / 0.2303 | 0.6308 / 0.2905 | 0.2969 / 0.2037 | 0.6204 / 0.3035 |
| songshi | whitening within authors | 0.5096 / 0.2366 | 0.6398 / 0.3378 | 0.3961 / 0.2119 | 0.6404 / 0.3359 |
| poems | competition | 0.2812 / 0.1847 | 0.4861 / 0.2761 | 0.2482 / 0.1698 | 0.4776 / 0.2774 |
| poems | competition, even crowd | 0.4151 / 0.1999 | 0.5665 / 0.2607 | 0.2760 / 0.1719 | 0.5505 / 0.2673 |
| poems | whitening within authors | 0.4265 / 0.2066 | 0.5536 / 0.2962 | 0.3658 / 0.1761 | 0.5602 / 0.2923 |

The competition minus whitening within authors, joined score (interval of 95%):

| collection | crowd | over texts | over authors |
|---|---|---|---|
| lyrics | as it is | -0.0059 [-0.0103, -0.0017] | +0.0001 [-0.0053, 0.0051] |
| lyrics | even | -0.0022 [-0.0059, 0.0013] | -0.0014 [-0.0060, 0.0032] |
| news | as it is | -0.0125 [-0.0165, -0.0082] | -0.0125 [-0.0190, -0.0065] |
| news | even | -0.0126 [-0.0166, -0.0085] | -0.0127 [-0.0189, -0.0067] |
| forum, same topic | as it is | -0.0225 [-0.0285, -0.0163] | -0.0225 [-0.0310, -0.0134] |
| forum, same topic | even | -0.0225 [-0.0285, -0.0163] | -0.0225 [-0.0315, -0.0137] |
| forum, other topic | as it is | +0.0129 [0.0095, 0.0162] | +0.0129 [0.0089, 0.0170] |
| forum, other topic | even | +0.0129 [0.0095, 0.0162] | +0.0129 [0.0089, 0.0170] |
| ci | as it is | -0.0617 [-0.0665, -0.0568] | -0.0039 [-0.0106, 0.0030] |
| ci | even | -0.0059 [-0.0091, -0.0026] | -0.0186 [-0.0257, -0.0120] |
| songshi | as it is | -0.0787 [-0.0842, -0.0734] | -0.0074 [-0.0145, 0.0006] |
| songshi | even | -0.0200 [-0.0240, -0.0159] | -0.0324 [-0.0433, -0.0224] |
| poems | as it is | -0.0826 [-0.0871, -0.0781] | -0.0149 [-0.0200, -0.0096] |
| poems | even | -0.0097 [-0.0126, -0.0067] | -0.0250 [-0.0324, -0.0178] |

Reading. G1, the joined competition against whitening within authors (better: interval above zero; as good: above -0.01; worse: below zero; open: otherwise): lyrics: competition, mean over texts worse, competition, even crowd, mean over texts as good, competition, mean over authors as good, competition, even crowd, mean over authors as good; news: competition, mean over texts worse, competition, even crowd, mean over texts worse, competition, mean over authors worse, competition, even crowd, mean over authors worse; forum, same topic: competition, mean over texts worse, competition, even crowd, mean over texts worse, competition, mean over authors worse, competition, even crowd, mean over authors worse; forum, other topic: competition, mean over texts better, competition, even crowd, mean over texts better, competition, mean over authors better, competition, even crowd, mean over authors better; ci: competition, mean over texts worse, competition, even crowd, mean over texts as good, competition, mean over authors open, competition, even crowd, mean over authors worse; songshi: competition, mean over texts worse, competition, even crowd, mean over texts worse, competition, mean over authors open, competition, even crowd, mean over authors worse; poems: competition, mean over texts worse, competition, even crowd, mean over texts worse, competition, mean over authors worse, competition, even crowd, mean over authors worse.

G2, how often a wrong author with a hundred texts or more comes first, as a multiple of their share (whitening within authors / competition / even crowd):

| collection | words | characters | meaning | joined |
|---|---|---|---|---|
| ci | 6.07 / 0.64 / 3.08 | 3.37 / 1.27 / 4.66 | 4.88 / 1.37 / 2.02 | 5.67 / 1.51 / 4.38 |
| songshi | 3.42 / 0.61 / 2.69 | 2.98 / 1.25 / 3.65 | 3.71 / 1.27 / 1.79 | 3.79 / 1.27 / 3.33 |
| poems | 4.27 / 0.56 / 3.02 | 3.45 / 1.41 / 4.66 | 5.09 / 1.41 / 2.04 | 4.76 / 1.40 / 4.17 |

Whitening within authors leans more towards them than the competition does: ci: words, characters, meaning, joined; songshi: words, characters, meaning, joined; poems: words, characters, meaning, joined.

Settings (ridge, who counts how much, average subtracted first), for the mean over texts and over authors: lyrics, words: (3.0, 'every text', True) and (3.0, 'every text', True); lyrics, characters: (0.3, 'every author', True) and (0.3, 'every author', True); lyrics, meaning: (1.0, 'every text', True) and (0.3, 'every text', True); news, words: (0.03, 'every author', True) and (0.03, 'every author', True); news, characters: (0.1, 'every text', True) and (0.1, 'every author', True); news, meaning: (0.03, 'every text', True) and (0.03, 'every text', True); forum, same topic, words: (0.3, 'every text', False) and (0.3, 'every text', False); forum, same topic, characters: (3.0, 'every text', False) and (3.0, 'every text', False); forum, same topic, meaning: (0.3, 'every text', False) and (0.3, 'every text', False); forum, other topic, words: (0.1, 'every text', True) and (0.1, 'every text', True); forum, other topic, characters: (0.3, 'every text', True) and (0.3, 'every text', True); forum, other topic, meaning: (0.3, 'every text', True) and (0.3, 'every text', True); ci, words: (3.0, 'every text', False) and (30.0, 'every author', True); ci, characters: (3.0, 'every author', True) and (3.0, 'every text', True); ci, meaning: (1.0, 'every text', False) and (10.0, 'every author', True); songshi, words: (3.0, 'every text', False) and (1.0, 'every author', True); songshi, characters: (0.3, 'every author', True) and (3.0, 'every text', True); songshi, meaning: (0.1, 'every text', False) and (30.0, 'every text', True); poems, words: (3.0, 'every author', False) and (3.0, 'every author', True); poems, characters: (1.0, 'every author', True) and (3.0, 'every text', True); poems, meaning: (0.1, 'every text', False) and (0.3, 'every text', True).

Largest difference to the figures of the other programs where they calculated the same: 0.0000 in 146 figures.

### A second program (`competing_exemplars_second_program.json`)

The main result computed again by a program written from the description in the article, without scikit-learn and without the code of the other scripts (it takes from them the songs, their artists, duplicate groups and folds, and the BGE-M3 vectors). All 32 figures (MRR over songs, over artists and for artists with fewer than 20 songs, and right first places; words, characters, meaning and joined; cosine and competition) agree to four decimals.

### Choices on the development songs, and the first look (`competing_exemplars_choices.json`)

MRR on the 1,396 songs of fold 0, which test nothing. Every row: which text, runs of how many words or characters, in how many songs a feature must occur.

| space | text and features | features | cosine | competition |
|---|---|---|---|---|
| words | as typed, 1-2, in 3 songs, at most 150,000 features | 150,000 | 0.5011 | 0.6247 |
| words | as typed, 1-1, in 3 songs | 49,335 | 0.5185 | 0.6267 |
| words | as typed, 1-1, in 2 songs | 67,459 | 0.5153 | 0.6331 |
| words | as typed, 1-2, in 2 songs | 423,596 | 0.4802 | 0.6295 |
| words | as typed, 1-3, in 2 songs | 852,966 | 0.4596 | 0.6029 |
| words | as sung, 1-2, in 3 songs, at most 150,000 features | 150,000 | 0.4410 | 0.5554 |
| words | as sung, 1-1, in 3 songs | 48,404 | 0.4546 | 0.5449 |
| words | as sung, 1-1, in 2 songs (chosen) | 65,925 | 0.4501 | 0.5536 |
| words | as sung, 1-2, in 2 songs | 409,996 | 0.4223 | 0.5616 |
| words | as sung, 1-3, in 2 songs | 824,867 | 0.4030 | 0.5333 |
| characters | as typed, 2-5, in 3 songs, at most 150,000 features | 150,000 | 0.4304 | 0.5602 |
| characters | as typed, 1-2, in 2 songs | 232,207 | 0.4171 | 0.6159 |
| characters | as typed, 1-3, in 2 songs | 857,448 | 0.4116 | 0.6328 |
| characters | as typed, 1-4, in 2 songs | 1,636,252 | 0.4131 | 0.6184 |
| characters | as typed, 2-3, in 2 songs | 851,216 | 0.3993 | 0.6080 |
| characters | as typed, 2-5, in 2 songs | 2,422,601 | 0.3995 | 0.5791 |
| characters | as sung, 2-5, in 3 songs, at most 150,000 features | 150,000 | 0.3547 | 0.4634 |
| characters | as sung, 1-2, in 2 songs | 268,452 | 0.3452 | 0.5355 |
| characters | as sung, 1-3, in 2 songs (chosen) | 870,604 | 0.3398 | 0.5418 |
| characters | as sung, 1-4, in 2 songs | 1,544,836 | 0.3364 | 0.5272 |
| characters | as sung, 2-3, in 2 songs | 865,158 | 0.3121 | 0.5140 |
| characters | as sung, 2-5, in 2 songs | 2,219,773 | 0.3099 | 0.4730 |
| meaning | as sung (chosen) | 1,024 | 0.2519 | 0.3170 |
| meaning | as typed | 1,024 | 0.2994 | 0.4061 |

The lyrics as sung were chosen because the page adds what is not writing, although every number is lower. Among the features of the lyrics as sung, the chosen words are 0.0045 below the best row for the cosine and the chosen runs of characters 0.0149 below it.

The first look at the test songs, 2026-12-29, with the text and the features of September (names of staff and performers still inside), which the main run supersedes:

| rule | words | characters | meaning | joined |
|---|---|---|---|---|
| cosine | 0.4949 | 0.4255 | 0.2997 | 0.4920 |
| competition | 0.6266 | 0.5692 | 0.4035 | 0.6456 |

The docstring of the script lists the ideas that were tried on fold 0 and dropped.

## Privacy

Aggregate numbers only. Per-query tables, vectors and text stay under the private root.
