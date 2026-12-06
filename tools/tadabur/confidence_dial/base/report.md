# Confidence dial τ sweep — base

Graded through the Muraja harness at `028bc513eeb233caa7240a5c37c423da59f3d9d7`. A flag is a harness flag the dial keeps (`m > τ`), so the dial only removes flags; τ = −∞ (the first row) is exactly the harness.
The dial's headline number is **flags per page (an upper bound on false flags)**: a fresh.look flag is not known to be false until the panel's verdicts land.
Catches: not yet measured (phase 2: needs the #340 verdicts and the #343 planted run).
Catches and false flags are reported per label source, never pooled. A source's `est.` false flags/page is its HT-weighted false-flag total over its exposure pages.

Produced by `obadx/muaalem-model-v3_2` (`hub revision 01a1ef9fbe40d144ef845101e89ff924aed3fef5`).

FYI for the owner: v1.0.28 already grades madd length the same way, so the madd collapse group's expected change is about zero; it is measured, not assumed.

Population: the panel's frame — 4779 items of 9708 fresh.look rows, 2798 gating. Skipped: frames_short 6, no_ayah 1304, not_confirmed 846, straddles 2711, unphraseable 61, word_parity 1.
The headline population is the whole frame; the gating subset follows as a secondary row, with its own pages and its own baseline. `kept share` is a row's flags over its flags at τ = −∞.

## Fold test

The fold sets at τ = −∞ (the harness alone): the folds are a grading change separate from the dial, so this is where the fold test leads.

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

## strict (headline)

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

## shipped_default (secondary)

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
