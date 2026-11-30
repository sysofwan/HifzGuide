# Confidence dial τ sweep — h448

Graded through the Muraja harness at `028bc513eeb233caa7240a5c37c423da59f3d9d7`. A flag is a harness flag the dial keeps (`m > τ`), so the dial only removes flags; τ = −∞ (the first row) is exactly the harness.
The dial's headline number is **flags per page (an upper bound on false flags)**: a fresh.look flag is not known to be false until the panel's verdicts land.
Catches: not yet measured (phase 2: needs the #340 verdicts and the #343 planted run).
Catches and false flags are reported per label source, never pooled. A source's `est.` false flags/page is its HT-weighted false-flag total over its exposure pages.

Produced by `/root/repos/HifzGuide/tools/runs/h448_stream/checkpoint.pt` (`checkpoint eadc3f7504653cf4f88f4fb77482e1eb0f307e786ca5844d54ad72bc5483aa7a`).

FYI for the owner: v1.0.28 already grades madd length the same way, so the madd collapse group's expected change is about zero; it is measured, not assumed.

Population: the panel's frame — 5299 items of 9708 fresh.look rows, 2804 gating. Skipped: frames_short 7, no_ayah 1304, straddles 2711, unphraseable 386, word_parity 1.
The headline population is the whole frame; the gating subset follows as a secondary row, with its own pages and its own baseline. `kept share` is a row's flags over its flags at τ = −∞.

## Fold test

The fold sets at τ = −∞ (the harness alone): the folds are a grading change separate from the dial, so this is where the fold test leads.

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
