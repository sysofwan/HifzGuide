# Confidence dial — phase 1 readout on fresh.look (#338)

The real confidence-dial τ sweep on the two clean baselines, **base** and **h448**, over
the 9708 `fresh/look.jsonl` rows committed with the fresh slices (#337).
This is #338 phase 1: flags only. No fresh.look word carries a panel verdict yet, so
catches are **not yet measured** and are deferred to phase 2, which joins #340's verdicts
and #343's planted run to the committed manifests and adds catches per label source.

Phase 2 re-grades the committed `.json.gz` manifests on the CPU, with no second GPU decode.

## What was measured

- **Population**: the panel's frame — 5299 items of 9708 look rows, 2804 gating.
  Skipped: frames_short 7, no_ayah 1304, straddles 2711, unphraseable 386, word_parity 1.
  `frames_short` is the item whose reference has no CTC alignment in the frames its audio
  decodes to (a 318-label reference against a 380-frame clip on this slice); it has no
  margins, so it is refused for both models and counted, not decoded into a silent zero.
  `word_parity` is an item whose realized reference word count is not Muraja's for that
  placement; both refusals are capped at 2% of the frame, and neither reaches it.
- **Decode**: base is `obadx/muaalem-model-v3_2` at hub revision
  `01a1ef9fbe40d144ef845101e89ff924aed3fef5`; h448 is the clean fine-tune checkpoint
  `eadc3f7504653cf4f88f4fb77482e1eb0f307e786ca5844d54ad72bc5483aa7a`. Both were decoded
  on cuda-dev in bf16 with batch 1 over one shard pass from `422e4ba6`, this branch's
  pre-rebase commit. The rebase onto main left that produce code unchanged (`a43d43d7`),
  and its CPU frame pre-flight re-carves the identical frame, so the manifests match the
  code at HEAD. Every clip was checked against the audio digest its look row recorded.
- **Same frame, same audio**: both manifests hold the same 5299 items with identical
  digests, so the two sweeps differ only in the weights.
- **Grading**: the Muraja harness at `028bc513eeb233caa7240a5c37c423da59f3d9d7`, under
  both scorings (`strict`, `shipped_default`) and all four fold sets (`none`,
  `rare_marks`, `madd_collapse`, `all`), for τ = −∞ (the harness itself) and 0 to 12.
- **Files**: `tools/tadabur/confidence_dial/{base,h448}/` hold `manifest.json.gz`
  (2.0 MB and 2.1 MB), `report.json`, `report.md` and `provenance.json`. Only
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
not assumed: base moves by −2 and −3 flags, and h448's strict frame is the one place
the expectation does not hold (+12 of 6578, 0.18%). Δ is the fold's flags minus `none`
over the frame at the same scoring:

base — strict rare_marks -1, strict madd_collapse -3, strict all -4, shipped_default rare_marks -1, shipped_default madd_collapse -2, shipped_default all -3.

h448 — strict rare_marks -1, strict madd_collapse +12, strict all +11, shipped_default rare_marks -1, shipped_default madd_collapse +5, shipped_default all +4.

### base

| scoring | population | fold | flags | pages | flags/page |
|---|---|---|---|---|---|
| strict | frame | none | 3639 | 576 | 6.318 |
| strict | frame | rare_marks | 3638 | 576 | 6.316 |
| strict | frame | madd_collapse | 3636 | 576 | 6.312 |
| strict | frame | all | 3635 | 576 | 6.311 |
| strict | gating | none | 2133 | 421 | 5.067 |
| strict | gating | rare_marks | 2133 | 421 | 5.067 |
| strict | gating | madd_collapse | 2131 | 421 | 5.062 |
| strict | gating | all | 2131 | 421 | 5.062 |
| shipped_default | frame | none | 2991 | 576 | 5.193 |
| shipped_default | frame | rare_marks | 2990 | 576 | 5.191 |
| shipped_default | frame | madd_collapse | 2989 | 576 | 5.189 |
| shipped_default | frame | all | 2988 | 576 | 5.188 |
| shipped_default | gating | none | 1737 | 421 | 4.126 |
| shipped_default | gating | rare_marks | 1737 | 421 | 4.126 |
| shipped_default | gating | madd_collapse | 1736 | 421 | 4.124 |
| shipped_default | gating | all | 1736 | 421 | 4.124 |

### h448

| scoring | population | fold | flags | pages | flags/page |
|---|---|---|---|---|---|
| strict | frame | none | 6578 | 576 | 11.420 |
| strict | frame | rare_marks | 6577 | 576 | 11.418 |
| strict | frame | madd_collapse | 6590 | 576 | 11.441 |
| strict | frame | all | 6589 | 576 | 11.439 |
| strict | gating | none | 4022 | 421 | 9.553 |
| strict | gating | rare_marks | 4022 | 421 | 9.553 |
| strict | gating | madd_collapse | 4027 | 421 | 9.565 |
| strict | gating | all | 4027 | 421 | 9.565 |
| shipped_default | frame | none | 5860 | 576 | 10.174 |
| shipped_default | frame | rare_marks | 5859 | 576 | 10.172 |
| shipped_default | frame | madd_collapse | 5865 | 576 | 10.182 |
| shipped_default | frame | all | 5864 | 576 | 10.181 |
| shipped_default | gating | none | 3596 | 421 | 8.542 |
| shipped_default | gating | rare_marks | 3596 | 421 | 8.542 |
| shipped_default | gating | madd_collapse | 3597 | 421 | 8.544 |
| shipped_default | gating | all | 3597 | 421 | 8.544 |

## strict (headline)

The strict scoring is the headline: every row's flags are the harness flags the dial
keeps at that τ, over the pages the kept items touch.

### base

| τ | population | fold | flags | pages | flags/page | kept share | catches | false flags |
|---|---|---|---|---|---|---|---|---|
| −∞ | frame | none | 3639 | 576 | 6.318 | 1.000 | — | — |
| 0 | frame | none | 3482 | 576 | 6.045 | 0.957 | — | — |
| 0.5 | frame | none | 3427 | 576 | 5.950 | 0.942 | — | — |
| 1 | frame | none | 3358 | 576 | 5.830 | 0.923 | — | — |
| 2 | frame | none | 3226 | 576 | 5.601 | 0.887 | — | — |
| 3 | frame | none | 3099 | 576 | 5.380 | 0.852 | — | — |
| 4 | frame | none | 2982 | 576 | 5.177 | 0.819 | — | — |
| 6 | frame | none | 2755 | 576 | 4.783 | 0.757 | — | — |
| 8 | frame | none | 2542 | 576 | 4.413 | 0.699 | — | — |
| 12 | frame | none | 2141 | 576 | 3.717 | 0.588 | — | — |
| −∞ | gating | none | 2133 | 421 | 5.067 | 1.000 | — | — |
| 0 | gating | none | 2024 | 421 | 4.808 | 0.949 | — | — |
| 0.5 | gating | none | 1989 | 421 | 4.724 | 0.932 | — | — |
| 1 | gating | none | 1943 | 421 | 4.615 | 0.911 | — | — |
| 2 | gating | none | 1861 | 421 | 4.420 | 0.872 | — | — |
| 3 | gating | none | 1783 | 421 | 4.235 | 0.836 | — | — |
| 4 | gating | none | 1713 | 421 | 4.069 | 0.803 | — | — |
| 6 | gating | none | 1570 | 421 | 3.729 | 0.736 | — | — |
| 8 | gating | none | 1444 | 421 | 3.430 | 0.677 | — | — |
| 12 | gating | none | 1201 | 421 | 2.853 | 0.563 | — | — |
| −∞ | frame | rare_marks | 3638 | 576 | 6.316 | 1.000 | — | — |
| 0 | frame | rare_marks | 3481 | 576 | 6.043 | 0.957 | — | — |
| 0.5 | frame | rare_marks | 3426 | 576 | 5.948 | 0.942 | — | — |
| 1 | frame | rare_marks | 3357 | 576 | 5.828 | 0.923 | — | — |
| 2 | frame | rare_marks | 3225 | 576 | 5.599 | 0.886 | — | — |
| 3 | frame | rare_marks | 3098 | 576 | 5.378 | 0.852 | — | — |
| 4 | frame | rare_marks | 2981 | 576 | 5.175 | 0.819 | — | — |
| 6 | frame | rare_marks | 2754 | 576 | 4.781 | 0.757 | — | — |
| 8 | frame | rare_marks | 2541 | 576 | 4.411 | 0.698 | — | — |
| 12 | frame | rare_marks | 2140 | 576 | 3.715 | 0.588 | — | — |
| −∞ | gating | rare_marks | 2133 | 421 | 5.067 | 1.000 | — | — |
| 0 | gating | rare_marks | 2024 | 421 | 4.808 | 0.949 | — | — |
| 0.5 | gating | rare_marks | 1989 | 421 | 4.724 | 0.932 | — | — |
| 1 | gating | rare_marks | 1943 | 421 | 4.615 | 0.911 | — | — |
| 2 | gating | rare_marks | 1861 | 421 | 4.420 | 0.872 | — | — |
| 3 | gating | rare_marks | 1783 | 421 | 4.235 | 0.836 | — | — |
| 4 | gating | rare_marks | 1713 | 421 | 4.069 | 0.803 | — | — |
| 6 | gating | rare_marks | 1570 | 421 | 3.729 | 0.736 | — | — |
| 8 | gating | rare_marks | 1444 | 421 | 3.430 | 0.677 | — | — |
| 12 | gating | rare_marks | 1201 | 421 | 2.853 | 0.563 | — | — |
| −∞ | frame | madd_collapse | 3636 | 576 | 6.312 | 1.000 | — | — |
| 0 | frame | madd_collapse | 3480 | 576 | 6.042 | 0.957 | — | — |
| 0.5 | frame | madd_collapse | 3425 | 576 | 5.946 | 0.942 | — | — |
| 1 | frame | madd_collapse | 3356 | 576 | 5.826 | 0.923 | — | — |
| 2 | frame | madd_collapse | 3224 | 576 | 5.597 | 0.887 | — | — |
| 3 | frame | madd_collapse | 3097 | 576 | 5.377 | 0.852 | — | — |
| 4 | frame | madd_collapse | 2980 | 576 | 5.174 | 0.820 | — | — |
| 6 | frame | madd_collapse | 2753 | 576 | 4.780 | 0.757 | — | — |
| 8 | frame | madd_collapse | 2540 | 576 | 4.410 | 0.699 | — | — |
| 12 | frame | madd_collapse | 2137 | 576 | 3.710 | 0.588 | — | — |
| −∞ | gating | madd_collapse | 2131 | 421 | 5.062 | 1.000 | — | — |
| 0 | gating | madd_collapse | 2022 | 421 | 4.803 | 0.949 | — | — |
| 0.5 | gating | madd_collapse | 1987 | 421 | 4.720 | 0.932 | — | — |
| 1 | gating | madd_collapse | 1941 | 421 | 4.610 | 0.911 | — | — |
| 2 | gating | madd_collapse | 1859 | 421 | 4.416 | 0.872 | — | — |
| 3 | gating | madd_collapse | 1781 | 421 | 4.230 | 0.836 | — | — |
| 4 | gating | madd_collapse | 1711 | 421 | 4.064 | 0.803 | — | — |
| 6 | gating | madd_collapse | 1568 | 421 | 3.724 | 0.736 | — | — |
| 8 | gating | madd_collapse | 1442 | 421 | 3.425 | 0.677 | — | — |
| 12 | gating | madd_collapse | 1199 | 421 | 2.848 | 0.563 | — | — |
| −∞ | frame | all | 3635 | 576 | 6.311 | 1.000 | — | — |
| 0 | frame | all | 3479 | 576 | 6.040 | 0.957 | — | — |
| 0.5 | frame | all | 3424 | 576 | 5.944 | 0.942 | — | — |
| 1 | frame | all | 3355 | 576 | 5.825 | 0.923 | — | — |
| 2 | frame | all | 3223 | 576 | 5.595 | 0.887 | — | — |
| 3 | frame | all | 3096 | 576 | 5.375 | 0.852 | — | — |
| 4 | frame | all | 2979 | 576 | 5.172 | 0.820 | — | — |
| 6 | frame | all | 2752 | 576 | 4.778 | 0.757 | — | — |
| 8 | frame | all | 2539 | 576 | 4.408 | 0.698 | — | — |
| 12 | frame | all | 2136 | 576 | 3.708 | 0.588 | — | — |
| −∞ | gating | all | 2131 | 421 | 5.062 | 1.000 | — | — |
| 0 | gating | all | 2022 | 421 | 4.803 | 0.949 | — | — |
| 0.5 | gating | all | 1987 | 421 | 4.720 | 0.932 | — | — |
| 1 | gating | all | 1941 | 421 | 4.610 | 0.911 | — | — |
| 2 | gating | all | 1859 | 421 | 4.416 | 0.872 | — | — |
| 3 | gating | all | 1781 | 421 | 4.230 | 0.836 | — | — |
| 4 | gating | all | 1711 | 421 | 4.064 | 0.803 | — | — |
| 6 | gating | all | 1568 | 421 | 3.724 | 0.736 | — | — |
| 8 | gating | all | 1442 | 421 | 3.425 | 0.677 | — | — |
| 12 | gating | all | 1199 | 421 | 2.848 | 0.563 | — | — |

### h448

| τ | population | fold | flags | pages | flags/page | kept share | catches | false flags |
|---|---|---|---|---|---|---|---|---|
| −∞ | frame | none | 6578 | 576 | 11.420 | 1.000 | — | — |
| 0 | frame | none | 6391 | 576 | 11.095 | 0.972 | — | — |
| 0.5 | frame | none | 6330 | 576 | 10.990 | 0.962 | — | — |
| 1 | frame | none | 6269 | 576 | 10.884 | 0.953 | — | — |
| 2 | frame | none | 6113 | 576 | 10.613 | 0.929 | — | — |
| 3 | frame | none | 5888 | 576 | 10.222 | 0.895 | — | — |
| 4 | frame | none | 5642 | 576 | 9.795 | 0.858 | — | — |
| 6 | frame | none | 5106 | 576 | 8.865 | 0.776 | — | — |
| 8 | frame | none | 4592 | 576 | 7.972 | 0.698 | — | — |
| 12 | frame | none | 3665 | 576 | 6.363 | 0.557 | — | — |
| −∞ | gating | none | 4022 | 421 | 9.553 | 1.000 | — | — |
| 0 | gating | none | 3886 | 421 | 9.230 | 0.966 | — | — |
| 0.5 | gating | none | 3848 | 421 | 9.140 | 0.957 | — | — |
| 1 | gating | none | 3802 | 421 | 9.031 | 0.945 | — | — |
| 2 | gating | none | 3701 | 421 | 8.791 | 0.920 | — | — |
| 3 | gating | none | 3543 | 421 | 8.416 | 0.881 | — | — |
| 4 | gating | none | 3385 | 421 | 8.040 | 0.842 | — | — |
| 6 | gating | none | 3025 | 421 | 7.185 | 0.752 | — | — |
| 8 | gating | none | 2671 | 421 | 6.344 | 0.664 | — | — |
| 12 | gating | none | 2095 | 421 | 4.976 | 0.521 | — | — |
| −∞ | frame | rare_marks | 6577 | 576 | 11.418 | 1.000 | — | — |
| 0 | frame | rare_marks | 6390 | 576 | 11.094 | 0.972 | — | — |
| 0.5 | frame | rare_marks | 6329 | 576 | 10.988 | 0.962 | — | — |
| 1 | frame | rare_marks | 6268 | 576 | 10.882 | 0.953 | — | — |
| 2 | frame | rare_marks | 6112 | 576 | 10.611 | 0.929 | — | — |
| 3 | frame | rare_marks | 5887 | 576 | 10.220 | 0.895 | — | — |
| 4 | frame | rare_marks | 5641 | 576 | 9.793 | 0.858 | — | — |
| 6 | frame | rare_marks | 5105 | 576 | 8.863 | 0.776 | — | — |
| 8 | frame | rare_marks | 4591 | 576 | 7.970 | 0.698 | — | — |
| 12 | frame | rare_marks | 3664 | 576 | 6.361 | 0.557 | — | — |
| −∞ | gating | rare_marks | 4022 | 421 | 9.553 | 1.000 | — | — |
| 0 | gating | rare_marks | 3886 | 421 | 9.230 | 0.966 | — | — |
| 0.5 | gating | rare_marks | 3848 | 421 | 9.140 | 0.957 | — | — |
| 1 | gating | rare_marks | 3802 | 421 | 9.031 | 0.945 | — | — |
| 2 | gating | rare_marks | 3701 | 421 | 8.791 | 0.920 | — | — |
| 3 | gating | rare_marks | 3543 | 421 | 8.416 | 0.881 | — | — |
| 4 | gating | rare_marks | 3385 | 421 | 8.040 | 0.842 | — | — |
| 6 | gating | rare_marks | 3025 | 421 | 7.185 | 0.752 | — | — |
| 8 | gating | rare_marks | 2671 | 421 | 6.344 | 0.664 | — | — |
| 12 | gating | rare_marks | 2095 | 421 | 4.976 | 0.521 | — | — |
| −∞ | frame | madd_collapse | 6590 | 576 | 11.441 | 1.000 | — | — |
| 0 | frame | madd_collapse | 6403 | 576 | 11.116 | 0.972 | — | — |
| 0.5 | frame | madd_collapse | 6342 | 576 | 11.010 | 0.962 | — | — |
| 1 | frame | madd_collapse | 6281 | 576 | 10.905 | 0.953 | — | — |
| 2 | frame | madd_collapse | 6124 | 576 | 10.632 | 0.929 | — | — |
| 3 | frame | madd_collapse | 5900 | 576 | 10.243 | 0.895 | — | — |
| 4 | frame | madd_collapse | 5655 | 576 | 9.818 | 0.858 | — | — |
| 6 | frame | madd_collapse | 5121 | 576 | 8.891 | 0.777 | — | — |
| 8 | frame | madd_collapse | 4608 | 576 | 8.000 | 0.699 | — | — |
| 12 | frame | madd_collapse | 3679 | 576 | 6.387 | 0.558 | — | — |
| −∞ | gating | madd_collapse | 4027 | 421 | 9.565 | 1.000 | — | — |
| 0 | gating | madd_collapse | 3892 | 421 | 9.245 | 0.966 | — | — |
| 0.5 | gating | madd_collapse | 3854 | 421 | 9.154 | 0.957 | — | — |
| 1 | gating | madd_collapse | 3808 | 421 | 9.045 | 0.946 | — | — |
| 2 | gating | madd_collapse | 3707 | 421 | 8.805 | 0.921 | — | — |
| 3 | gating | madd_collapse | 3550 | 421 | 8.432 | 0.882 | — | — |
| 4 | gating | madd_collapse | 3393 | 421 | 8.059 | 0.843 | — | — |
| 6 | gating | madd_collapse | 3036 | 421 | 7.211 | 0.754 | — | — |
| 8 | gating | madd_collapse | 2682 | 421 | 6.371 | 0.666 | — | — |
| 12 | gating | madd_collapse | 2108 | 421 | 5.007 | 0.523 | — | — |
| −∞ | frame | all | 6589 | 576 | 11.439 | 1.000 | — | — |
| 0 | frame | all | 6402 | 576 | 11.115 | 0.972 | — | — |
| 0.5 | frame | all | 6341 | 576 | 11.009 | 0.962 | — | — |
| 1 | frame | all | 6280 | 576 | 10.903 | 0.953 | — | — |
| 2 | frame | all | 6123 | 576 | 10.630 | 0.929 | — | — |
| 3 | frame | all | 5899 | 576 | 10.241 | 0.895 | — | — |
| 4 | frame | all | 5654 | 576 | 9.816 | 0.858 | — | — |
| 6 | frame | all | 5120 | 576 | 8.889 | 0.777 | — | — |
| 8 | frame | all | 4607 | 576 | 7.998 | 0.699 | — | — |
| 12 | frame | all | 3678 | 576 | 6.385 | 0.558 | — | — |
| −∞ | gating | all | 4027 | 421 | 9.565 | 1.000 | — | — |
| 0 | gating | all | 3892 | 421 | 9.245 | 0.966 | — | — |
| 0.5 | gating | all | 3854 | 421 | 9.154 | 0.957 | — | — |
| 1 | gating | all | 3808 | 421 | 9.045 | 0.946 | — | — |
| 2 | gating | all | 3707 | 421 | 8.805 | 0.921 | — | — |
| 3 | gating | all | 3550 | 421 | 8.432 | 0.882 | — | — |
| 4 | gating | all | 3393 | 421 | 8.059 | 0.843 | — | — |
| 6 | gating | all | 3036 | 421 | 7.211 | 0.754 | — | — |
| 8 | gating | all | 2682 | 421 | 6.371 | 0.666 | — | — |
| 12 | gating | all | 2108 | 421 | 5.007 | 0.523 | — | — |

## shipped_default (secondary)

The shipped default grading, for continuity with what the app grades today.

### base

| τ | population | fold | flags | pages | flags/page | kept share | catches | false flags |
|---|---|---|---|---|---|---|---|---|
| −∞ | frame | none | 2991 | 576 | 5.193 | 1.000 | — | — |
| 0 | frame | none | 2867 | 576 | 4.977 | 0.959 | — | — |
| 0.5 | frame | none | 2820 | 576 | 4.896 | 0.943 | — | — |
| 1 | frame | none | 2766 | 576 | 4.802 | 0.925 | — | — |
| 2 | frame | none | 2659 | 576 | 4.616 | 0.889 | — | — |
| 3 | frame | none | 2564 | 576 | 4.451 | 0.857 | — | — |
| 4 | frame | none | 2467 | 576 | 4.283 | 0.825 | — | — |
| 6 | frame | none | 2293 | 576 | 3.981 | 0.767 | — | — |
| 8 | frame | none | 2131 | 576 | 3.700 | 0.712 | — | — |
| 12 | frame | none | 1826 | 576 | 3.170 | 0.610 | — | — |
| −∞ | gating | none | 1737 | 421 | 4.126 | 1.000 | — | — |
| 0 | gating | none | 1652 | 421 | 3.924 | 0.951 | — | — |
| 0.5 | gating | none | 1625 | 421 | 3.860 | 0.936 | — | — |
| 1 | gating | none | 1590 | 421 | 3.777 | 0.915 | — | — |
| 2 | gating | none | 1527 | 421 | 3.627 | 0.879 | — | — |
| 3 | gating | none | 1467 | 421 | 3.485 | 0.845 | — | — |
| 4 | gating | none | 1406 | 421 | 3.340 | 0.809 | — | — |
| 6 | gating | none | 1298 | 421 | 3.083 | 0.747 | — | — |
| 8 | gating | none | 1200 | 421 | 2.850 | 0.691 | — | — |
| 12 | gating | none | 1015 | 421 | 2.411 | 0.584 | — | — |
| −∞ | frame | rare_marks | 2990 | 576 | 5.191 | 1.000 | — | — |
| 0 | frame | rare_marks | 2866 | 576 | 4.976 | 0.959 | — | — |
| 0.5 | frame | rare_marks | 2819 | 576 | 4.894 | 0.943 | — | — |
| 1 | frame | rare_marks | 2765 | 576 | 4.800 | 0.925 | — | — |
| 2 | frame | rare_marks | 2658 | 576 | 4.615 | 0.889 | — | — |
| 3 | frame | rare_marks | 2563 | 576 | 4.450 | 0.857 | — | — |
| 4 | frame | rare_marks | 2466 | 576 | 4.281 | 0.825 | — | — |
| 6 | frame | rare_marks | 2292 | 576 | 3.979 | 0.767 | — | — |
| 8 | frame | rare_marks | 2130 | 576 | 3.698 | 0.712 | — | — |
| 12 | frame | rare_marks | 1825 | 576 | 3.168 | 0.610 | — | — |
| −∞ | gating | rare_marks | 1737 | 421 | 4.126 | 1.000 | — | — |
| 0 | gating | rare_marks | 1652 | 421 | 3.924 | 0.951 | — | — |
| 0.5 | gating | rare_marks | 1625 | 421 | 3.860 | 0.936 | — | — |
| 1 | gating | rare_marks | 1590 | 421 | 3.777 | 0.915 | — | — |
| 2 | gating | rare_marks | 1527 | 421 | 3.627 | 0.879 | — | — |
| 3 | gating | rare_marks | 1467 | 421 | 3.485 | 0.845 | — | — |
| 4 | gating | rare_marks | 1406 | 421 | 3.340 | 0.809 | — | — |
| 6 | gating | rare_marks | 1298 | 421 | 3.083 | 0.747 | — | — |
| 8 | gating | rare_marks | 1200 | 421 | 2.850 | 0.691 | — | — |
| 12 | gating | rare_marks | 1015 | 421 | 2.411 | 0.584 | — | — |
| −∞ | frame | madd_collapse | 2989 | 576 | 5.189 | 1.000 | — | — |
| 0 | frame | madd_collapse | 2866 | 576 | 4.976 | 0.959 | — | — |
| 0.5 | frame | madd_collapse | 2819 | 576 | 4.894 | 0.943 | — | — |
| 1 | frame | madd_collapse | 2765 | 576 | 4.800 | 0.925 | — | — |
| 2 | frame | madd_collapse | 2658 | 576 | 4.615 | 0.889 | — | — |
| 3 | frame | madd_collapse | 2563 | 576 | 4.450 | 0.857 | — | — |
| 4 | frame | madd_collapse | 2466 | 576 | 4.281 | 0.825 | — | — |
| 6 | frame | madd_collapse | 2292 | 576 | 3.979 | 0.767 | — | — |
| 8 | frame | madd_collapse | 2130 | 576 | 3.698 | 0.713 | — | — |
| 12 | frame | madd_collapse | 1822 | 576 | 3.163 | 0.610 | — | — |
| −∞ | gating | madd_collapse | 1736 | 421 | 4.124 | 1.000 | — | — |
| 0 | gating | madd_collapse | 1651 | 421 | 3.922 | 0.951 | — | — |
| 0.5 | gating | madd_collapse | 1624 | 421 | 3.857 | 0.935 | — | — |
| 1 | gating | madd_collapse | 1589 | 421 | 3.774 | 0.915 | — | — |
| 2 | gating | madd_collapse | 1526 | 421 | 3.625 | 0.879 | — | — |
| 3 | gating | madd_collapse | 1466 | 421 | 3.482 | 0.844 | — | — |
| 4 | gating | madd_collapse | 1405 | 421 | 3.337 | 0.809 | — | — |
| 6 | gating | madd_collapse | 1297 | 421 | 3.081 | 0.747 | — | — |
| 8 | gating | madd_collapse | 1199 | 421 | 2.848 | 0.691 | — | — |
| 12 | gating | madd_collapse | 1013 | 421 | 2.406 | 0.584 | — | — |
| −∞ | frame | all | 2988 | 576 | 5.188 | 1.000 | — | — |
| 0 | frame | all | 2865 | 576 | 4.974 | 0.959 | — | — |
| 0.5 | frame | all | 2818 | 576 | 4.892 | 0.943 | — | — |
| 1 | frame | all | 2764 | 576 | 4.799 | 0.925 | — | — |
| 2 | frame | all | 2657 | 576 | 4.613 | 0.889 | — | — |
| 3 | frame | all | 2562 | 576 | 4.448 | 0.857 | — | — |
| 4 | frame | all | 2465 | 576 | 4.280 | 0.825 | — | — |
| 6 | frame | all | 2291 | 576 | 3.977 | 0.767 | — | — |
| 8 | frame | all | 2129 | 576 | 3.696 | 0.713 | — | — |
| 12 | frame | all | 1821 | 576 | 3.161 | 0.609 | — | — |
| −∞ | gating | all | 1736 | 421 | 4.124 | 1.000 | — | — |
| 0 | gating | all | 1651 | 421 | 3.922 | 0.951 | — | — |
| 0.5 | gating | all | 1624 | 421 | 3.857 | 0.935 | — | — |
| 1 | gating | all | 1589 | 421 | 3.774 | 0.915 | — | — |
| 2 | gating | all | 1526 | 421 | 3.625 | 0.879 | — | — |
| 3 | gating | all | 1466 | 421 | 3.482 | 0.844 | — | — |
| 4 | gating | all | 1405 | 421 | 3.337 | 0.809 | — | — |
| 6 | gating | all | 1297 | 421 | 3.081 | 0.747 | — | — |
| 8 | gating | all | 1199 | 421 | 2.848 | 0.691 | — | — |
| 12 | gating | all | 1013 | 421 | 2.406 | 0.584 | — | — |

### h448

| τ | population | fold | flags | pages | flags/page | kept share | catches | false flags |
|---|---|---|---|---|---|---|---|---|
| −∞ | frame | none | 5860 | 576 | 10.174 | 1.000 | — | — |
| 0 | frame | none | 5699 | 576 | 9.894 | 0.973 | — | — |
| 0.5 | frame | none | 5646 | 576 | 9.802 | 0.963 | — | — |
| 1 | frame | none | 5595 | 576 | 9.714 | 0.955 | — | — |
| 2 | frame | none | 5466 | 576 | 9.490 | 0.933 | — | — |
| 3 | frame | none | 5277 | 576 | 9.161 | 0.901 | — | — |
| 4 | frame | none | 5060 | 576 | 8.785 | 0.863 | — | — |
| 6 | frame | none | 4611 | 576 | 8.005 | 0.787 | — | — |
| 8 | frame | none | 4163 | 576 | 7.227 | 0.710 | — | — |
| 12 | frame | none | 3356 | 576 | 5.826 | 0.573 | — | — |
| −∞ | gating | none | 3596 | 421 | 8.542 | 1.000 | — | — |
| 0 | gating | none | 3480 | 421 | 8.266 | 0.968 | — | — |
| 0.5 | gating | none | 3445 | 421 | 8.183 | 0.958 | — | — |
| 1 | gating | none | 3408 | 421 | 8.095 | 0.948 | — | — |
| 2 | gating | none | 3326 | 421 | 7.900 | 0.925 | — | — |
| 3 | gating | none | 3191 | 421 | 7.580 | 0.887 | — | — |
| 4 | gating | none | 3049 | 421 | 7.242 | 0.848 | — | — |
| 6 | gating | none | 2740 | 421 | 6.508 | 0.762 | — | — |
| 8 | gating | none | 2422 | 421 | 5.753 | 0.674 | — | — |
| 12 | gating | none | 1919 | 421 | 4.558 | 0.534 | — | — |
| −∞ | frame | rare_marks | 5859 | 576 | 10.172 | 1.000 | — | — |
| 0 | frame | rare_marks | 5698 | 576 | 9.892 | 0.973 | — | — |
| 0.5 | frame | rare_marks | 5645 | 576 | 9.800 | 0.963 | — | — |
| 1 | frame | rare_marks | 5594 | 576 | 9.712 | 0.955 | — | — |
| 2 | frame | rare_marks | 5465 | 576 | 9.488 | 0.933 | — | — |
| 3 | frame | rare_marks | 5276 | 576 | 9.160 | 0.900 | — | — |
| 4 | frame | rare_marks | 5059 | 576 | 8.783 | 0.863 | — | — |
| 6 | frame | rare_marks | 4610 | 576 | 8.003 | 0.787 | — | — |
| 8 | frame | rare_marks | 4162 | 576 | 7.226 | 0.710 | — | — |
| 12 | frame | rare_marks | 3355 | 576 | 5.825 | 0.573 | — | — |
| −∞ | gating | rare_marks | 3596 | 421 | 8.542 | 1.000 | — | — |
| 0 | gating | rare_marks | 3480 | 421 | 8.266 | 0.968 | — | — |
| 0.5 | gating | rare_marks | 3445 | 421 | 8.183 | 0.958 | — | — |
| 1 | gating | rare_marks | 3408 | 421 | 8.095 | 0.948 | — | — |
| 2 | gating | rare_marks | 3326 | 421 | 7.900 | 0.925 | — | — |
| 3 | gating | rare_marks | 3191 | 421 | 7.580 | 0.887 | — | — |
| 4 | gating | rare_marks | 3049 | 421 | 7.242 | 0.848 | — | — |
| 6 | gating | rare_marks | 2740 | 421 | 6.508 | 0.762 | — | — |
| 8 | gating | rare_marks | 2422 | 421 | 5.753 | 0.674 | — | — |
| 12 | gating | rare_marks | 1919 | 421 | 4.558 | 0.534 | — | — |
| −∞ | frame | madd_collapse | 5865 | 576 | 10.182 | 1.000 | — | — |
| 0 | frame | madd_collapse | 5706 | 576 | 9.906 | 0.973 | — | — |
| 0.5 | frame | madd_collapse | 5653 | 576 | 9.814 | 0.964 | — | — |
| 1 | frame | madd_collapse | 5602 | 576 | 9.726 | 0.955 | — | — |
| 2 | frame | madd_collapse | 5472 | 576 | 9.500 | 0.933 | — | — |
| 3 | frame | madd_collapse | 5283 | 576 | 9.172 | 0.901 | — | — |
| 4 | frame | madd_collapse | 5067 | 576 | 8.797 | 0.864 | — | — |
| 6 | frame | madd_collapse | 4622 | 576 | 8.024 | 0.788 | — | — |
| 8 | frame | madd_collapse | 4175 | 576 | 7.248 | 0.712 | — | — |
| 12 | frame | madd_collapse | 3368 | 576 | 5.847 | 0.574 | — | — |
| −∞ | gating | madd_collapse | 3597 | 421 | 8.544 | 1.000 | — | — |
| 0 | gating | madd_collapse | 3484 | 421 | 8.276 | 0.969 | — | — |
| 0.5 | gating | madd_collapse | 3449 | 421 | 8.192 | 0.959 | — | — |
| 1 | gating | madd_collapse | 3412 | 421 | 8.105 | 0.949 | — | — |
| 2 | gating | madd_collapse | 3330 | 421 | 7.910 | 0.926 | — | — |
| 3 | gating | madd_collapse | 3195 | 421 | 7.589 | 0.888 | — | — |
| 4 | gating | madd_collapse | 3054 | 421 | 7.254 | 0.849 | — | — |
| 6 | gating | madd_collapse | 2749 | 421 | 6.530 | 0.764 | — | — |
| 8 | gating | madd_collapse | 2432 | 421 | 5.777 | 0.676 | — | — |
| 12 | gating | madd_collapse | 1931 | 421 | 4.587 | 0.537 | — | — |
| −∞ | frame | all | 5864 | 576 | 10.181 | 1.000 | — | — |
| 0 | frame | all | 5705 | 576 | 9.905 | 0.973 | — | — |
| 0.5 | frame | all | 5652 | 576 | 9.812 | 0.964 | — | — |
| 1 | frame | all | 5601 | 576 | 9.724 | 0.955 | — | — |
| 2 | frame | all | 5471 | 576 | 9.498 | 0.933 | — | — |
| 3 | frame | all | 5282 | 576 | 9.170 | 0.901 | — | — |
| 4 | frame | all | 5066 | 576 | 8.795 | 0.864 | — | — |
| 6 | frame | all | 4621 | 576 | 8.023 | 0.788 | — | — |
| 8 | frame | all | 4174 | 576 | 7.247 | 0.712 | — | — |
| 12 | frame | all | 3367 | 576 | 5.845 | 0.574 | — | — |
| −∞ | gating | all | 3597 | 421 | 8.544 | 1.000 | — | — |
| 0 | gating | all | 3484 | 421 | 8.276 | 0.969 | — | — |
| 0.5 | gating | all | 3449 | 421 | 8.192 | 0.959 | — | — |
| 1 | gating | all | 3412 | 421 | 8.105 | 0.949 | — | — |
| 2 | gating | all | 3330 | 421 | 7.910 | 0.926 | — | — |
| 3 | gating | all | 3195 | 421 | 7.589 | 0.888 | — | — |
| 4 | gating | all | 3054 | 421 | 7.254 | 0.849 | — | — |
| 6 | gating | all | 2749 | 421 | 6.530 | 0.764 | — | — |
| 8 | gating | all | 2432 | 421 | 5.777 | 0.676 | — | — |
| 12 | gating | all | 1931 | 421 | 4.587 | 0.537 | — | — |
