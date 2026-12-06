# Confidence dial — phase 1 readout on fresh.look (#338)

The real confidence-dial τ sweep on the two clean baselines, **base** and **h448**, over
the 9708 `fresh/look.jsonl` rows committed with the fresh slices (#337).
This is #338 phase 1: flags only. No fresh.look word carries a panel verdict yet, so
catches are **not yet measured** and are deferred to phase 2, which joins #340's verdicts
and #343's planted run to the committed manifests and adds catches per label source.

Phase 2 re-grades the committed `.json.gz` manifests on the CPU, with no second GPU decode.

## What was measured

- **Population**: the panel's frame — 4779 items of 9708 look rows, 2798 gating.
  Skipped: frames_short 6, no_ayah 1304, not_confirmed 846, straddles 2711, unphraseable 61, word_parity 1.
  `not_confirmed` is a row whose ayah is the tlog filename alone (the model never
  confirmed it hears those words), `straddles` and `no_ayah` are the panel's own reasons,
  and `unphraseable` is a reference the phonetizer refuses.
  `frames_short` is an item whose reference has no CTC alignment in the frames its audio
  decodes to; it has no margins, so it is refused for both models and counted, not
  decoded into a silent zero. `word_parity` is an item whose realized reference word
  count is not Muraja's for that placement. Both refusals are capped at 2% of the frame,
  and neither reaches it.
- **Reference and placement**: each item's reference is the panel's own provider
  (`truth_panel._look_inputs.reference_of`, after the #376 fix that reads the ident
  tree's word span as 1-based and inclusive), and its margins are numbered on Muraja's
  own `word_map` span for that printed-word window, read from `data/quran.db`.
- **Decode**: base is `obadx/muaalem-model-v3_2` at hub revision
  `01a1ef9fbe40d144ef845101e89ff924aed3fef5`; h448 is the clean fine-tune checkpoint
  `eadc3f7504653cf4f88f4fb77482e1eb0f307e786ca5844d54ad72bc5483aa7a`. Both were decoded
  on cuda-dev in bf16 with batch 1 over one shard pass from `1bed8ed3`, with
  every clip checked against the audio digest its look row recorded.
- **Same frame, same audio**: both manifests hold the same 4779 items with identical digests, so the two sweeps differ only in the
  weights.
- **Grading**: the Muraja harness at `028bc513eeb233caa7240a5c37c423da59f3d9d7`, under
  both scorings (`strict`, `shipped_default`) and all four fold sets (`none`,
  `rare_marks`, `madd_collapse`, `all`), for τ = −∞ (the harness itself) and 0 to 12.
- **Files**: `tools/tadabur/confidence_dial/{base,h448}/` hold `manifest.json.gz`
  (1.9 MB and 2.0 MB), `report.json`, `report.md` and `provenance.json`. Only
  `fresh/look.jsonl` (SHA-256 `f2a1d977054b378897fb35b54988c20adf8c683ee5f655f5acef79671db3c42e`)
  was read; the sealed `fresh.confirm.*` manifests were never opened, and the provenance
  is a clean eval of the pinned teacher and the h448 checkpoint (ADR-0014).

The dial only ever removes flags: a flag is kept when `m > τ`, so τ = −∞ is the harness
and every other row is a subset of it.

The headline is **flags per page (an upper bound on false flags)**: a fresh.look flag is
not known to be false until the panel's verdicts land. `kept share` is a row's flags
over its own τ = −∞ baseline. The frame is the headline population; the gating subset
follows as a secondary row with its own pages.

No shipping τ is chosen here. The sweep is the bar a trained arm has to beat and the
input to the owner's threshold decision.

## Fold test

The fold test leads at τ = −∞ (the harness alone), because the fold sets are a grading
change separate from the dial. `rare_marks` folds ٲ→ء, ۪→َ, ـ→ا and ؙ→ُ;
`madd_collapse` folds the heard madd marks (ا ۦ ۥ, dagger alif exempt), which v1.0.28
already grades the same way, so its expected change is about zero. That is measured,
not assumed. Δ is the fold's flags minus `none` over the frame at the same scoring:

base — strict rare_marks -2, strict madd_collapse -2, strict all -4, shipped_default rare_marks -2, shipped_default madd_collapse -1, shipped_default all -3.

h448 — strict rare_marks -1, strict madd_collapse +13, strict all +12, shipped_default rare_marks -1, shipped_default madd_collapse +9, shipped_default all +8.

### base

| scoring | population | fold | flags | pages | flags/page |
|---|---|---|---|---|---|
| strict | frame | none | 4183 | 573 | 7.300 |
| strict | frame | rare_marks | 4181 | 573 | 7.297 |
| strict | frame | madd_collapse | 4181 | 573 | 7.297 |
| strict | frame | all | 4179 | 573 | 7.293 |
| strict | gating | none | 2410 | 421 | 5.724 |
| strict | gating | rare_marks | 2410 | 421 | 5.724 |
| strict | gating | madd_collapse | 2408 | 421 | 5.720 |
| strict | gating | all | 2408 | 421 | 5.720 |
| shipped_default | frame | none | 3446 | 573 | 6.014 |
| shipped_default | frame | rare_marks | 3444 | 573 | 6.010 |
| shipped_default | frame | madd_collapse | 3445 | 573 | 6.012 |
| shipped_default | frame | all | 3443 | 573 | 6.009 |
| shipped_default | gating | none | 1975 | 421 | 4.691 |
| shipped_default | gating | rare_marks | 1975 | 421 | 4.691 |
| shipped_default | gating | madd_collapse | 1974 | 421 | 4.689 |
| shipped_default | gating | all | 1974 | 421 | 4.689 |

### h448

| scoring | population | fold | flags | pages | flags/page |
|---|---|---|---|---|---|
| strict | frame | none | 7261 | 573 | 12.672 |
| strict | frame | rare_marks | 7260 | 573 | 12.670 |
| strict | frame | madd_collapse | 7274 | 573 | 12.695 |
| strict | frame | all | 7273 | 573 | 12.693 |
| strict | gating | none | 4417 | 421 | 10.492 |
| strict | gating | rare_marks | 4417 | 421 | 10.492 |
| strict | gating | madd_collapse | 4426 | 421 | 10.513 |
| strict | gating | all | 4426 | 421 | 10.513 |
| shipped_default | frame | none | 6419 | 573 | 11.202 |
| shipped_default | frame | rare_marks | 6418 | 573 | 11.201 |
| shipped_default | frame | madd_collapse | 6428 | 573 | 11.218 |
| shipped_default | frame | all | 6427 | 573 | 11.216 |
| shipped_default | gating | none | 3909 | 421 | 9.285 |
| shipped_default | gating | rare_marks | 3909 | 421 | 9.285 |
| shipped_default | gating | madd_collapse | 3916 | 421 | 9.302 |
| shipped_default | gating | all | 3916 | 421 | 9.302 |

## strict (headline)

The strict scoring is the headline: every row's flags are the harness flags the dial
keeps at that τ, over the pages the kept items touch.

### base

| τ | population | fold | flags | pages | flags/page | kept share | catches | false flags |
|---|---|---|---|---|---|---|---|---|
| −∞ | frame | none | 4183 | 573 | 7.300 | 1.000 | — | — |
| 0 | frame | none | 3977 | 573 | 6.941 | 0.951 | — | — |
| 0.5 | frame | none | 3910 | 573 | 6.824 | 0.935 | — | — |
| 1 | frame | none | 3823 | 573 | 6.672 | 0.914 | — | — |
| 2 | frame | none | 3643 | 573 | 6.358 | 0.871 | — | — |
| 3 | frame | none | 3480 | 573 | 6.073 | 0.832 | — | — |
| 4 | frame | none | 3319 | 573 | 5.792 | 0.793 | — | — |
| 6 | frame | none | 3011 | 573 | 5.255 | 0.720 | — | — |
| 8 | frame | none | 2745 | 573 | 4.791 | 0.656 | — | — |
| 12 | frame | none | 2227 | 573 | 3.887 | 0.532 | — | — |
| −∞ | gating | none | 2410 | 421 | 5.724 | 1.000 | — | — |
| 0 | gating | none | 2279 | 421 | 5.413 | 0.946 | — | — |
| 0.5 | gating | none | 2235 | 421 | 5.309 | 0.927 | — | — |
| 1 | gating | none | 2178 | 421 | 5.173 | 0.904 | — | — |
| 2 | gating | none | 2068 | 421 | 4.912 | 0.858 | — | — |
| 3 | gating | none | 1970 | 421 | 4.679 | 0.817 | — | — |
| 4 | gating | none | 1879 | 421 | 4.463 | 0.780 | — | — |
| 6 | gating | none | 1690 | 421 | 4.014 | 0.701 | — | — |
| 8 | gating | none | 1537 | 421 | 3.651 | 0.638 | — | — |
| 12 | gating | none | 1238 | 421 | 2.941 | 0.514 | — | — |
| −∞ | frame | rare_marks | 4181 | 573 | 7.297 | 1.000 | — | — |
| 0 | frame | rare_marks | 3975 | 573 | 6.937 | 0.951 | — | — |
| 0.5 | frame | rare_marks | 3908 | 573 | 6.820 | 0.935 | — | — |
| 1 | frame | rare_marks | 3821 | 573 | 6.668 | 0.914 | — | — |
| 2 | frame | rare_marks | 3641 | 573 | 6.354 | 0.871 | — | — |
| 3 | frame | rare_marks | 3478 | 573 | 6.070 | 0.832 | — | — |
| 4 | frame | rare_marks | 3317 | 573 | 5.789 | 0.793 | — | — |
| 6 | frame | rare_marks | 3009 | 573 | 5.251 | 0.720 | — | — |
| 8 | frame | rare_marks | 2743 | 573 | 4.787 | 0.656 | — | — |
| 12 | frame | rare_marks | 2225 | 573 | 3.883 | 0.532 | — | — |
| −∞ | gating | rare_marks | 2410 | 421 | 5.724 | 1.000 | — | — |
| 0 | gating | rare_marks | 2279 | 421 | 5.413 | 0.946 | — | — |
| 0.5 | gating | rare_marks | 2235 | 421 | 5.309 | 0.927 | — | — |
| 1 | gating | rare_marks | 2178 | 421 | 5.173 | 0.904 | — | — |
| 2 | gating | rare_marks | 2068 | 421 | 4.912 | 0.858 | — | — |
| 3 | gating | rare_marks | 1970 | 421 | 4.679 | 0.817 | — | — |
| 4 | gating | rare_marks | 1879 | 421 | 4.463 | 0.780 | — | — |
| 6 | gating | rare_marks | 1690 | 421 | 4.014 | 0.701 | — | — |
| 8 | gating | rare_marks | 1537 | 421 | 3.651 | 0.638 | — | — |
| 12 | gating | rare_marks | 1238 | 421 | 2.941 | 0.514 | — | — |
| −∞ | frame | madd_collapse | 4181 | 573 | 7.297 | 1.000 | — | — |
| 0 | frame | madd_collapse | 3976 | 573 | 6.939 | 0.951 | — | — |
| 0.5 | frame | madd_collapse | 3909 | 573 | 6.822 | 0.935 | — | — |
| 1 | frame | madd_collapse | 3822 | 573 | 6.670 | 0.914 | — | — |
| 2 | frame | madd_collapse | 3642 | 573 | 6.356 | 0.871 | — | — |
| 3 | frame | madd_collapse | 3479 | 573 | 6.072 | 0.832 | — | — |
| 4 | frame | madd_collapse | 3318 | 573 | 5.791 | 0.794 | — | — |
| 6 | frame | madd_collapse | 3009 | 573 | 5.251 | 0.720 | — | — |
| 8 | frame | madd_collapse | 2743 | 573 | 4.787 | 0.656 | — | — |
| 12 | frame | madd_collapse | 2224 | 573 | 3.881 | 0.532 | — | — |
| −∞ | gating | madd_collapse | 2408 | 421 | 5.720 | 1.000 | — | — |
| 0 | gating | madd_collapse | 2277 | 421 | 5.409 | 0.946 | — | — |
| 0.5 | gating | madd_collapse | 2233 | 421 | 5.304 | 0.927 | — | — |
| 1 | gating | madd_collapse | 2176 | 421 | 5.169 | 0.904 | — | — |
| 2 | gating | madd_collapse | 2066 | 421 | 4.907 | 0.858 | — | — |
| 3 | gating | madd_collapse | 1968 | 421 | 4.675 | 0.817 | — | — |
| 4 | gating | madd_collapse | 1877 | 421 | 4.458 | 0.779 | — | — |
| 6 | gating | madd_collapse | 1688 | 421 | 4.010 | 0.701 | — | — |
| 8 | gating | madd_collapse | 1535 | 421 | 3.646 | 0.637 | — | — |
| 12 | gating | madd_collapse | 1236 | 421 | 2.936 | 0.513 | — | — |
| −∞ | frame | all | 4179 | 573 | 7.293 | 1.000 | — | — |
| 0 | frame | all | 3974 | 573 | 6.935 | 0.951 | — | — |
| 0.5 | frame | all | 3907 | 573 | 6.818 | 0.935 | — | — |
| 1 | frame | all | 3820 | 573 | 6.667 | 0.914 | — | — |
| 2 | frame | all | 3640 | 573 | 6.353 | 0.871 | — | — |
| 3 | frame | all | 3477 | 573 | 6.068 | 0.832 | — | — |
| 4 | frame | all | 3316 | 573 | 5.787 | 0.793 | — | — |
| 6 | frame | all | 3007 | 573 | 5.248 | 0.720 | — | — |
| 8 | frame | all | 2741 | 573 | 4.784 | 0.656 | — | — |
| 12 | frame | all | 2222 | 573 | 3.878 | 0.532 | — | — |
| −∞ | gating | all | 2408 | 421 | 5.720 | 1.000 | — | — |
| 0 | gating | all | 2277 | 421 | 5.409 | 0.946 | — | — |
| 0.5 | gating | all | 2233 | 421 | 5.304 | 0.927 | — | — |
| 1 | gating | all | 2176 | 421 | 5.169 | 0.904 | — | — |
| 2 | gating | all | 2066 | 421 | 4.907 | 0.858 | — | — |
| 3 | gating | all | 1968 | 421 | 4.675 | 0.817 | — | — |
| 4 | gating | all | 1877 | 421 | 4.458 | 0.779 | — | — |
| 6 | gating | all | 1688 | 421 | 4.010 | 0.701 | — | — |
| 8 | gating | all | 1535 | 421 | 3.646 | 0.637 | — | — |
| 12 | gating | all | 1236 | 421 | 2.936 | 0.513 | — | — |

### h448

| τ | population | fold | flags | pages | flags/page | kept share | catches | false flags |
|---|---|---|---|---|---|---|---|---|
| −∞ | frame | none | 7261 | 573 | 12.672 | 1.000 | — | — |
| 0 | frame | none | 6979 | 573 | 12.180 | 0.961 | — | — |
| 0.5 | frame | none | 6895 | 573 | 12.033 | 0.950 | — | — |
| 1 | frame | none | 6808 | 573 | 11.881 | 0.938 | — | — |
| 2 | frame | none | 6597 | 573 | 11.513 | 0.909 | — | — |
| 3 | frame | none | 6308 | 573 | 11.009 | 0.869 | — | — |
| 4 | frame | none | 6001 | 573 | 10.473 | 0.826 | — | — |
| 6 | frame | none | 5332 | 573 | 9.305 | 0.734 | — | — |
| 8 | frame | none | 4738 | 573 | 8.269 | 0.653 | — | — |
| 12 | frame | none | 3666 | 573 | 6.398 | 0.505 | — | — |
| −∞ | gating | none | 4417 | 421 | 10.492 | 1.000 | — | — |
| 0 | gating | none | 4229 | 421 | 10.045 | 0.957 | — | — |
| 0.5 | gating | none | 4179 | 421 | 9.926 | 0.946 | — | — |
| 1 | gating | none | 4118 | 421 | 9.781 | 0.932 | — | — |
| 2 | gating | none | 3981 | 421 | 9.456 | 0.901 | — | — |
| 3 | gating | none | 3788 | 421 | 8.998 | 0.858 | — | — |
| 4 | gating | none | 3588 | 421 | 8.523 | 0.812 | — | — |
| 6 | gating | none | 3144 | 421 | 7.468 | 0.712 | — | — |
| 8 | gating | none | 2746 | 421 | 6.523 | 0.622 | — | — |
| 12 | gating | none | 2083 | 421 | 4.948 | 0.472 | — | — |
| −∞ | frame | rare_marks | 7260 | 573 | 12.670 | 1.000 | — | — |
| 0 | frame | rare_marks | 6978 | 573 | 12.178 | 0.961 | — | — |
| 0.5 | frame | rare_marks | 6894 | 573 | 12.031 | 0.950 | — | — |
| 1 | frame | rare_marks | 6807 | 573 | 11.880 | 0.938 | — | — |
| 2 | frame | rare_marks | 6596 | 573 | 11.511 | 0.909 | — | — |
| 3 | frame | rare_marks | 6307 | 573 | 11.007 | 0.869 | — | — |
| 4 | frame | rare_marks | 6000 | 573 | 10.471 | 0.826 | — | — |
| 6 | frame | rare_marks | 5331 | 573 | 9.304 | 0.734 | — | — |
| 8 | frame | rare_marks | 4737 | 573 | 8.267 | 0.652 | — | — |
| 12 | frame | rare_marks | 3665 | 573 | 6.396 | 0.505 | — | — |
| −∞ | gating | rare_marks | 4417 | 421 | 10.492 | 1.000 | — | — |
| 0 | gating | rare_marks | 4229 | 421 | 10.045 | 0.957 | — | — |
| 0.5 | gating | rare_marks | 4179 | 421 | 9.926 | 0.946 | — | — |
| 1 | gating | rare_marks | 4118 | 421 | 9.781 | 0.932 | — | — |
| 2 | gating | rare_marks | 3981 | 421 | 9.456 | 0.901 | — | — |
| 3 | gating | rare_marks | 3788 | 421 | 8.998 | 0.858 | — | — |
| 4 | gating | rare_marks | 3588 | 421 | 8.523 | 0.812 | — | — |
| 6 | gating | rare_marks | 3144 | 421 | 7.468 | 0.712 | — | — |
| 8 | gating | rare_marks | 2746 | 421 | 6.523 | 0.622 | — | — |
| 12 | gating | rare_marks | 2083 | 421 | 4.948 | 0.472 | — | — |
| −∞ | frame | madd_collapse | 7274 | 573 | 12.695 | 1.000 | — | — |
| 0 | frame | madd_collapse | 6991 | 573 | 12.201 | 0.961 | — | — |
| 0.5 | frame | madd_collapse | 6908 | 573 | 12.056 | 0.950 | — | — |
| 1 | frame | madd_collapse | 6821 | 573 | 11.904 | 0.938 | — | — |
| 2 | frame | madd_collapse | 6610 | 573 | 11.536 | 0.909 | — | — |
| 3 | frame | madd_collapse | 6321 | 573 | 11.031 | 0.869 | — | — |
| 4 | frame | madd_collapse | 6014 | 573 | 10.496 | 0.827 | — | — |
| 6 | frame | madd_collapse | 5346 | 573 | 9.330 | 0.735 | — | — |
| 8 | frame | madd_collapse | 4750 | 573 | 8.290 | 0.653 | — | — |
| 12 | frame | madd_collapse | 3673 | 573 | 6.410 | 0.505 | — | — |
| −∞ | gating | madd_collapse | 4426 | 421 | 10.513 | 1.000 | — | — |
| 0 | gating | madd_collapse | 4237 | 421 | 10.064 | 0.957 | — | — |
| 0.5 | gating | madd_collapse | 4187 | 421 | 9.945 | 0.946 | — | — |
| 1 | gating | madd_collapse | 4126 | 421 | 9.800 | 0.932 | — | — |
| 2 | gating | madd_collapse | 3989 | 421 | 9.475 | 0.901 | — | — |
| 3 | gating | madd_collapse | 3796 | 421 | 9.017 | 0.858 | — | — |
| 4 | gating | madd_collapse | 3596 | 421 | 8.542 | 0.812 | — | — |
| 6 | gating | madd_collapse | 3153 | 421 | 7.489 | 0.712 | — | — |
| 8 | gating | madd_collapse | 2754 | 421 | 6.542 | 0.622 | — | — |
| 12 | gating | madd_collapse | 2090 | 421 | 4.964 | 0.472 | — | — |
| −∞ | frame | all | 7273 | 573 | 12.693 | 1.000 | — | — |
| 0 | frame | all | 6990 | 573 | 12.199 | 0.961 | — | — |
| 0.5 | frame | all | 6907 | 573 | 12.054 | 0.950 | — | — |
| 1 | frame | all | 6820 | 573 | 11.902 | 0.938 | — | — |
| 2 | frame | all | 6609 | 573 | 11.534 | 0.909 | — | — |
| 3 | frame | all | 6320 | 573 | 11.030 | 0.869 | — | — |
| 4 | frame | all | 6013 | 573 | 10.494 | 0.827 | — | — |
| 6 | frame | all | 5345 | 573 | 9.328 | 0.735 | — | — |
| 8 | frame | all | 4749 | 573 | 8.288 | 0.653 | — | — |
| 12 | frame | all | 3672 | 573 | 6.408 | 0.505 | — | — |
| −∞ | gating | all | 4426 | 421 | 10.513 | 1.000 | — | — |
| 0 | gating | all | 4237 | 421 | 10.064 | 0.957 | — | — |
| 0.5 | gating | all | 4187 | 421 | 9.945 | 0.946 | — | — |
| 1 | gating | all | 4126 | 421 | 9.800 | 0.932 | — | — |
| 2 | gating | all | 3989 | 421 | 9.475 | 0.901 | — | — |
| 3 | gating | all | 3796 | 421 | 9.017 | 0.858 | — | — |
| 4 | gating | all | 3596 | 421 | 8.542 | 0.812 | — | — |
| 6 | gating | all | 3153 | 421 | 7.489 | 0.712 | — | — |
| 8 | gating | all | 2754 | 421 | 6.542 | 0.622 | — | — |
| 12 | gating | all | 2090 | 421 | 4.964 | 0.472 | — | — |

## shipped_default (secondary)

The shipped default grading, for continuity with what the app grades today.

### base

| τ | population | fold | flags | pages | flags/page | kept share | catches | false flags |
|---|---|---|---|---|---|---|---|---|
| −∞ | frame | none | 3446 | 573 | 6.014 | 1.000 | — | — |
| 0 | frame | none | 3277 | 573 | 5.719 | 0.951 | — | — |
| 0.5 | frame | none | 3222 | 573 | 5.623 | 0.935 | — | — |
| 1 | frame | none | 3158 | 573 | 5.511 | 0.916 | — | — |
| 2 | frame | none | 3011 | 573 | 5.255 | 0.874 | — | — |
| 3 | frame | none | 2883 | 573 | 5.031 | 0.837 | — | — |
| 4 | frame | none | 2750 | 573 | 4.799 | 0.798 | — | — |
| 6 | frame | none | 2513 | 573 | 4.386 | 0.729 | — | — |
| 8 | frame | none | 2308 | 573 | 4.028 | 0.670 | — | — |
| 12 | frame | none | 1911 | 573 | 3.335 | 0.555 | — | — |
| −∞ | gating | none | 1975 | 421 | 4.691 | 1.000 | — | — |
| 0 | gating | none | 1869 | 421 | 4.439 | 0.946 | — | — |
| 0.5 | gating | none | 1835 | 421 | 4.359 | 0.929 | — | — |
| 1 | gating | none | 1794 | 421 | 4.261 | 0.908 | — | — |
| 2 | gating | none | 1708 | 421 | 4.057 | 0.865 | — | — |
| 3 | gating | none | 1629 | 421 | 3.869 | 0.825 | — | — |
| 4 | gating | none | 1550 | 421 | 3.682 | 0.785 | — | — |
| 6 | gating | none | 1406 | 421 | 3.340 | 0.712 | — | — |
| 8 | gating | none | 1283 | 421 | 3.048 | 0.650 | — | — |
| 12 | gating | none | 1056 | 421 | 2.508 | 0.535 | — | — |
| −∞ | frame | rare_marks | 3444 | 573 | 6.010 | 1.000 | — | — |
| 0 | frame | rare_marks | 3275 | 573 | 5.716 | 0.951 | — | — |
| 0.5 | frame | rare_marks | 3220 | 573 | 5.620 | 0.935 | — | — |
| 1 | frame | rare_marks | 3156 | 573 | 5.508 | 0.916 | — | — |
| 2 | frame | rare_marks | 3009 | 573 | 5.251 | 0.874 | — | — |
| 3 | frame | rare_marks | 2881 | 573 | 5.028 | 0.837 | — | — |
| 4 | frame | rare_marks | 2748 | 573 | 4.796 | 0.798 | — | — |
| 6 | frame | rare_marks | 2511 | 573 | 4.382 | 0.729 | — | — |
| 8 | frame | rare_marks | 2306 | 573 | 4.024 | 0.670 | — | — |
| 12 | frame | rare_marks | 1909 | 573 | 3.332 | 0.554 | — | — |
| −∞ | gating | rare_marks | 1975 | 421 | 4.691 | 1.000 | — | — |
| 0 | gating | rare_marks | 1869 | 421 | 4.439 | 0.946 | — | — |
| 0.5 | gating | rare_marks | 1835 | 421 | 4.359 | 0.929 | — | — |
| 1 | gating | rare_marks | 1794 | 421 | 4.261 | 0.908 | — | — |
| 2 | gating | rare_marks | 1708 | 421 | 4.057 | 0.865 | — | — |
| 3 | gating | rare_marks | 1629 | 421 | 3.869 | 0.825 | — | — |
| 4 | gating | rare_marks | 1550 | 421 | 3.682 | 0.785 | — | — |
| 6 | gating | rare_marks | 1406 | 421 | 3.340 | 0.712 | — | — |
| 8 | gating | rare_marks | 1283 | 421 | 3.048 | 0.650 | — | — |
| 12 | gating | rare_marks | 1056 | 421 | 2.508 | 0.535 | — | — |
| −∞ | frame | madd_collapse | 3445 | 573 | 6.012 | 1.000 | — | — |
| 0 | frame | madd_collapse | 3277 | 573 | 5.719 | 0.951 | — | — |
| 0.5 | frame | madd_collapse | 3222 | 573 | 5.623 | 0.935 | — | — |
| 1 | frame | madd_collapse | 3158 | 573 | 5.511 | 0.917 | — | — |
| 2 | frame | madd_collapse | 3011 | 573 | 5.255 | 0.874 | — | — |
| 3 | frame | madd_collapse | 2883 | 573 | 5.031 | 0.837 | — | — |
| 4 | frame | madd_collapse | 2750 | 573 | 4.799 | 0.798 | — | — |
| 6 | frame | madd_collapse | 2512 | 573 | 4.384 | 0.729 | — | — |
| 8 | frame | madd_collapse | 2307 | 573 | 4.026 | 0.670 | — | — |
| 12 | frame | madd_collapse | 1908 | 573 | 3.330 | 0.554 | — | — |
| −∞ | gating | madd_collapse | 1974 | 421 | 4.689 | 1.000 | — | — |
| 0 | gating | madd_collapse | 1868 | 421 | 4.437 | 0.946 | — | — |
| 0.5 | gating | madd_collapse | 1834 | 421 | 4.356 | 0.929 | — | — |
| 1 | gating | madd_collapse | 1793 | 421 | 4.259 | 0.908 | — | — |
| 2 | gating | madd_collapse | 1707 | 421 | 4.055 | 0.865 | — | — |
| 3 | gating | madd_collapse | 1628 | 421 | 3.867 | 0.825 | — | — |
| 4 | gating | madd_collapse | 1549 | 421 | 3.679 | 0.785 | — | — |
| 6 | gating | madd_collapse | 1405 | 421 | 3.337 | 0.712 | — | — |
| 8 | gating | madd_collapse | 1282 | 421 | 3.045 | 0.649 | — | — |
| 12 | gating | madd_collapse | 1054 | 421 | 2.504 | 0.534 | — | — |
| −∞ | frame | all | 3443 | 573 | 6.009 | 1.000 | — | — |
| 0 | frame | all | 3275 | 573 | 5.716 | 0.951 | — | — |
| 0.5 | frame | all | 3220 | 573 | 5.620 | 0.935 | — | — |
| 1 | frame | all | 3156 | 573 | 5.508 | 0.917 | — | — |
| 2 | frame | all | 3009 | 573 | 5.251 | 0.874 | — | — |
| 3 | frame | all | 2881 | 573 | 5.028 | 0.837 | — | — |
| 4 | frame | all | 2748 | 573 | 4.796 | 0.798 | — | — |
| 6 | frame | all | 2510 | 573 | 4.380 | 0.729 | — | — |
| 8 | frame | all | 2305 | 573 | 4.023 | 0.669 | — | — |
| 12 | frame | all | 1906 | 573 | 3.326 | 0.554 | — | — |
| −∞ | gating | all | 1974 | 421 | 4.689 | 1.000 | — | — |
| 0 | gating | all | 1868 | 421 | 4.437 | 0.946 | — | — |
| 0.5 | gating | all | 1834 | 421 | 4.356 | 0.929 | — | — |
| 1 | gating | all | 1793 | 421 | 4.259 | 0.908 | — | — |
| 2 | gating | all | 1707 | 421 | 4.055 | 0.865 | — | — |
| 3 | gating | all | 1628 | 421 | 3.867 | 0.825 | — | — |
| 4 | gating | all | 1549 | 421 | 3.679 | 0.785 | — | — |
| 6 | gating | all | 1405 | 421 | 3.337 | 0.712 | — | — |
| 8 | gating | all | 1282 | 421 | 3.045 | 0.649 | — | — |
| 12 | gating | all | 1054 | 421 | 2.504 | 0.534 | — | — |

### h448

| τ | population | fold | flags | pages | flags/page | kept share | catches | false flags |
|---|---|---|---|---|---|---|---|---|
| −∞ | frame | none | 6419 | 573 | 11.202 | 1.000 | — | — |
| 0 | frame | none | 6170 | 573 | 10.768 | 0.961 | — | — |
| 0.5 | frame | none | 6102 | 573 | 10.649 | 0.951 | — | — |
| 1 | frame | none | 6030 | 573 | 10.524 | 0.939 | — | — |
| 2 | frame | none | 5860 | 573 | 10.227 | 0.913 | — | — |
| 3 | frame | none | 5611 | 573 | 9.792 | 0.874 | — | — |
| 4 | frame | none | 5342 | 573 | 9.323 | 0.832 | — | — |
| 6 | frame | none | 4789 | 573 | 8.358 | 0.746 | — | — |
| 8 | frame | none | 4276 | 573 | 7.462 | 0.666 | — | — |
| 12 | frame | none | 3344 | 573 | 5.836 | 0.521 | — | — |
| −∞ | gating | none | 3909 | 421 | 9.285 | 1.000 | — | — |
| 0 | gating | none | 3746 | 421 | 8.898 | 0.958 | — | — |
| 0.5 | gating | none | 3703 | 421 | 8.796 | 0.947 | — | — |
| 1 | gating | none | 3655 | 421 | 8.682 | 0.935 | — | — |
| 2 | gating | none | 3542 | 421 | 8.413 | 0.906 | — | — |
| 3 | gating | none | 3374 | 421 | 8.014 | 0.863 | — | — |
| 4 | gating | none | 3198 | 421 | 7.596 | 0.818 | — | — |
| 6 | gating | none | 2820 | 421 | 6.698 | 0.721 | — | — |
| 8 | gating | none | 2469 | 421 | 5.865 | 0.632 | — | — |
| 12 | gating | none | 1896 | 421 | 4.504 | 0.485 | — | — |
| −∞ | frame | rare_marks | 6418 | 573 | 11.201 | 1.000 | — | — |
| 0 | frame | rare_marks | 6169 | 573 | 10.766 | 0.961 | — | — |
| 0.5 | frame | rare_marks | 6101 | 573 | 10.647 | 0.951 | — | — |
| 1 | frame | rare_marks | 6029 | 573 | 10.522 | 0.939 | — | — |
| 2 | frame | rare_marks | 5859 | 573 | 10.225 | 0.913 | — | — |
| 3 | frame | rare_marks | 5610 | 573 | 9.791 | 0.874 | — | — |
| 4 | frame | rare_marks | 5341 | 573 | 9.321 | 0.832 | — | — |
| 6 | frame | rare_marks | 4788 | 573 | 8.356 | 0.746 | — | — |
| 8 | frame | rare_marks | 4275 | 573 | 7.461 | 0.666 | — | — |
| 12 | frame | rare_marks | 3343 | 573 | 5.834 | 0.521 | — | — |
| −∞ | gating | rare_marks | 3909 | 421 | 9.285 | 1.000 | — | — |
| 0 | gating | rare_marks | 3746 | 421 | 8.898 | 0.958 | — | — |
| 0.5 | gating | rare_marks | 3703 | 421 | 8.796 | 0.947 | — | — |
| 1 | gating | rare_marks | 3655 | 421 | 8.682 | 0.935 | — | — |
| 2 | gating | rare_marks | 3542 | 421 | 8.413 | 0.906 | — | — |
| 3 | gating | rare_marks | 3374 | 421 | 8.014 | 0.863 | — | — |
| 4 | gating | rare_marks | 3198 | 421 | 7.596 | 0.818 | — | — |
| 6 | gating | rare_marks | 2820 | 421 | 6.698 | 0.721 | — | — |
| 8 | gating | rare_marks | 2469 | 421 | 5.865 | 0.632 | — | — |
| 12 | gating | rare_marks | 1896 | 421 | 4.504 | 0.485 | — | — |
| −∞ | frame | madd_collapse | 6428 | 573 | 11.218 | 1.000 | — | — |
| 0 | frame | madd_collapse | 6180 | 573 | 10.785 | 0.961 | — | — |
| 0.5 | frame | madd_collapse | 6112 | 573 | 10.667 | 0.951 | — | — |
| 1 | frame | madd_collapse | 6040 | 573 | 10.541 | 0.940 | — | — |
| 2 | frame | madd_collapse | 5870 | 573 | 10.244 | 0.913 | — | — |
| 3 | frame | madd_collapse | 5620 | 573 | 9.808 | 0.874 | — | — |
| 4 | frame | madd_collapse | 5351 | 573 | 9.339 | 0.832 | — | — |
| 6 | frame | madd_collapse | 4801 | 573 | 8.379 | 0.747 | — | — |
| 8 | frame | madd_collapse | 4288 | 573 | 7.483 | 0.667 | — | — |
| 12 | frame | madd_collapse | 3352 | 573 | 5.850 | 0.521 | — | — |
| −∞ | gating | madd_collapse | 3916 | 421 | 9.302 | 1.000 | — | — |
| 0 | gating | madd_collapse | 3754 | 421 | 8.917 | 0.959 | — | — |
| 0.5 | gating | madd_collapse | 3711 | 421 | 8.815 | 0.948 | — | — |
| 1 | gating | madd_collapse | 3663 | 421 | 8.701 | 0.935 | — | — |
| 2 | gating | madd_collapse | 3550 | 421 | 8.432 | 0.907 | — | — |
| 3 | gating | madd_collapse | 3381 | 421 | 8.031 | 0.863 | — | — |
| 4 | gating | madd_collapse | 3205 | 421 | 7.613 | 0.818 | — | — |
| 6 | gating | madd_collapse | 2829 | 421 | 6.720 | 0.722 | — | — |
| 8 | gating | madd_collapse | 2479 | 421 | 5.888 | 0.633 | — | — |
| 12 | gating | madd_collapse | 1904 | 421 | 4.523 | 0.486 | — | — |
| −∞ | frame | all | 6427 | 573 | 11.216 | 1.000 | — | — |
| 0 | frame | all | 6179 | 573 | 10.784 | 0.961 | — | — |
| 0.5 | frame | all | 6111 | 573 | 10.665 | 0.951 | — | — |
| 1 | frame | all | 6039 | 573 | 10.539 | 0.940 | — | — |
| 2 | frame | all | 5869 | 573 | 10.243 | 0.913 | — | — |
| 3 | frame | all | 5619 | 573 | 9.806 | 0.874 | — | — |
| 4 | frame | all | 5350 | 573 | 9.337 | 0.832 | — | — |
| 6 | frame | all | 4800 | 573 | 8.377 | 0.747 | — | — |
| 8 | frame | all | 4287 | 573 | 7.482 | 0.667 | — | — |
| 12 | frame | all | 3351 | 573 | 5.848 | 0.521 | — | — |
| −∞ | gating | all | 3916 | 421 | 9.302 | 1.000 | — | — |
| 0 | gating | all | 3754 | 421 | 8.917 | 0.959 | — | — |
| 0.5 | gating | all | 3711 | 421 | 8.815 | 0.948 | — | — |
| 1 | gating | all | 3663 | 421 | 8.701 | 0.935 | — | — |
| 2 | gating | all | 3550 | 421 | 8.432 | 0.907 | — | — |
| 3 | gating | all | 3381 | 421 | 8.031 | 0.863 | — | — |
| 4 | gating | all | 3205 | 421 | 7.613 | 0.818 | — | — |
| 6 | gating | all | 2829 | 421 | 6.720 | 0.722 | — | — |
| 8 | gating | all | 2479 | 421 | 5.888 | 0.633 | — | — |
| 12 | gating | all | 1904 | 421 | 4.523 | 0.486 | — | — |
