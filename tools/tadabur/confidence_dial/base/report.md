# Confidence dial τ sweep — base

Graded through the Muraja harness at `028bc513eeb233caa7240a5c37c423da59f3d9d7`. A flag is a harness flag the dial keeps (`m > τ`), so the dial only removes flags; τ = −∞ (the first row) is exactly the harness.
The dial's headline number is **flags per page (an upper bound on false flags)**: a fresh.look flag is not known to be false until the panel's verdicts land.
Catches: not yet measured (phase 2: needs the #340 verdicts and the #343 planted run).
Catches and false flags are reported per label source, never pooled. A source's `est.` false flags/page is its HT-weighted false-flag total over its exposure pages.

Produced by `obadx/muaalem-model-v3_2` (`hub revision 01a1ef9fbe40d144ef845101e89ff924aed3fef5`).

FYI for the owner: v1.0.28 already grades madd length the same way, so the madd collapse group's expected change is about zero; it is measured, not assumed.

Population: the panel's frame — 5299 items of 9708 fresh.look rows, 2804 gating. Skipped: frames_short 7, no_ayah 1304, straddles 2711, unphraseable 386, word_parity 1.
The headline population is the whole frame; the gating subset follows as a secondary row, with its own pages and its own baseline. `kept share` is a row's flags over its flags at τ = −∞.

## Fold test

The fold sets at τ = −∞ (the harness alone): the folds are a grading change separate from the dial, so this is where the fold test leads.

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

## strict (headline)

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

## shipped_default (secondary)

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
