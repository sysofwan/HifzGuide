# Confidence dial τ sweep — h448

Graded through the Muraja harness at `028bc513eeb233caa7240a5c37c423da59f3d9d7`. A flag is a harness flag the dial keeps (`m > τ`), so the dial only removes flags; τ = −∞ (the first row) is exactly the harness.
The dial's headline number is **flags per page (an upper bound on false flags)**: a fresh.look flag is not known to be false until the panel's verdicts land.
Catches: not yet measured (phase 2: needs the #340 verdicts and the #343 planted run).
Catches and false flags are reported per label source, never pooled. A source's `est.` false flags/page is its HT-weighted false-flag total over its exposure pages.

Produced by `/root/repos/HifzGuide/tools/runs/h448_stream/checkpoint.pt` (`checkpoint eadc3f7504653cf4f88f4fb77482e1eb0f307e786ca5844d54ad72bc5483aa7a`).

FYI for the owner: v1.0.28 already grades madd length the same way, so the madd collapse group's expected change is about zero; it is measured, not assumed.

Population: the panel's frame — 4779 items of 9708 fresh.look rows, 2798 gating. Skipped: frames_short 6, no_ayah 1304, not_confirmed 846, straddles 2711, unphraseable 61, word_parity 1.
The headline population is the whole frame; the gating subset follows as a secondary row, with its own pages and its own baseline. `kept share` is a row's flags over its flags at τ = −∞.

## Fold test

The fold sets at τ = −∞ (the harness alone): the folds are a grading change separate from the dial, so this is where the fold test leads.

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
