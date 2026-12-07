# #342 gate r2 readout — 2026-12-07

## Plain summary

- Same 500-clip `fresh.look` sample, same salt, same parameters (`unsure_margin 1.0`,
  `max_sukun_frames 2`), code = PR c (`b9dbf329`, tree identical to `1407f50e`). Exit **2**,
  the same rail: `["sub_lost_share"]`.
- The pair predicate did what it was built for: the unsure words' substitution sites fell from
  **11/24 lost (45.8 %)** to **6/24 (25.0 %)**. But the rail reads the **all-ops** population
  (h2, every eligible word regardless of margin), where **17/57 ops lost (29.8 %)** — still
  above the 1/5 bar. The `labels` arm would fail the same way.
- Everything measured independently of the sub rule reproduces r1 exactly: sukun 3.51 %, blank
  4.93 %, flip 27.05 %, rule counts, margins, panel margins, identify/window parity, cost.
- The lost ops have one dominant mechanism: **16 of 17 are `blank`** — on the op's anchor frame
  one covering window hears the substituted class while another hears blank. The pair rule
  refuses any frame where a covering window hears a class outside `{heard, reference}`, and
  blank is outside. The remaining op is a genuine third class (`د` where the pair is
  `{ظ, ض}`).
- A pass now needs 6 of those 17 recovered (≤ 11 lost at 57 ops). The data offers exactly one
  lever — whether a blank-hearing window vetoes the frame or abstains — which is a design /
  owner call, not a threshold tune. A wider ±1 snap would not help any of the inspected
  cases: the spike is on the anchor in one window; the blocker is a disagreeing blank window.

Run identity: `b9dbf329ca287386ae4e7d59610c6ac8177aa7d2` on cuda-dev, PID 26965, launched as
`ISSUE_ROOT=/root/scratch/issue-342-labels/2026-12-07-r2 MARGIN=1.0 CAP=2
scripts/issue-342-labels.sh gate launch` behind `flock /root/scratch/gpu.lock`. New run dir;
r1's artifacts are untouched. Exit **2**, stop rail `["sub_lost_share"]`, done
`2026-12-07T17:31:32Z`, wall **1650.162 s**. Report (sha256 `9dc457c1…dea39`), log
(`97fc20bc…9839b`), provenance `gate-provenance.json`.

## Measures, r1 vs r2

| measure | r1 (`cd52504d`) | r2 (`1407f50e` tree) |
|---|---|---|
| labelled / requested | 491 / 500 (98.2 %) | 491 / 500 — same |
| skipped | 9, all `phonetizer_fallback` | 9, all `phonetizer_fallback` |
| short clips (<1 s) | 0 | 0 |
| words | 4 576 | 4 576 |
| (a) sukun lost | 58 / 2 222 = **3.51 %**, CI [2.63 %, 4.35 %] | identical |
| (b) blank lost | 415 / 8 417 = **4.93 %**, CI [4.31 %, 5.56 %] | identical |
| (c) gaps | 1 201 runs: median 3, p75 4, p90 6, p95 10, p99 36, max 153; cap 2 covers 46.4 %, cap 3 71.4 %, cap 4 83.9 %; Σmin(gap,2) = 2 222 | identical |
| (d) sample margins | 1 785 words: min −2.254, p10 0.444, median 10.806, p90 59.288, max 440.96 | identical |
| (d) panel margins | 111 measured, 9 not labelled: teacher_right 71 (median −0.432), teacher_wrong 29 (median 19.221), unclear 11 (median 34.079), unanswered 0 | identical |
| (e) flip rate | 1 238 / 4 576 = **27.05 %** | identical |
| (e) word rules | agree 2 791, ineligible 1 596, omitted 138, confident 29, unsure 22 | identical |
| (f) cost | wall 1 648.751 s; analyse 333.22 s (0.554 s/clip); I/O 1 315.53 s; peak 5.03 GB; records 1 304 800 B; 1 909 window passes | wall 1 650.162 s; analyse 334.493 s (0.556 s/clip); I/O 1 315.669 s; peak 5 025 159 168 B; records 1 304 805 B; 1 909 window passes |
| (g) identify parity | 0 / 3 612 fields | 0 / 3 612 |
| (h1) `sub` sites of unsure words | 11 / 24 = **45.83 %**, CI [25.6 %, 67.2 %] | **6 / 24 = 25.0 %**, CI [9.8 %, 46.7 %] |
| (h2) all eligible sub ops (the rail) | not measured (did not exist) | **17 / 57 = 29.82 %**, CI [18.4 %, 43.4 %] |
| (i) window-logit parity | 0 / 928 frames | 0 / 928 frames |
| flip causes | not measured | 1 238 flipped: length 228, harakat_soft 19, other 991 |
| panel per-item table | not measured | 120 rows: 111 measured, 9 not labelled |
| stop reasons | `["sub_lost_share"]` | `["sub_lost_share"]` |

The identical rows are expected: the r2 change touches only how the sub term and the h2
population read the windows; sukun/blank/flip/margins/parity/cost paths are unchanged. The
sample and its decode are bit-identical (same look digest
`f2a1d977…3c42e`, same salt, same 500 rows, same 602 decoded clips).

## h2: the rail, against the 1/5 bar

- Population: **57 ops** across the sample's 491 labelled clips = the 24 sites of the 22
  `unsure` words plus 33 ops of the 29 `confident` words (a confident word's ops are in h2 but
  not h1).
- Lost: **17 / 57 = 29.82 %**; the rail trips strictly above 20 %, so it trips. Clopper–Pearson
  95 % CI **[18.4 %, 43.4 %]** — the base is thin (1 op = 1.75 pp) and the interval still
  includes 20 %, unlike r1's h1 interval; the trip is the bar's decision on this sample, not a
  statistically tight separation.
- By op kind:

| kind | ops | lost | share |
|---|---|---|---|
| `sub_haraka` | 20 | 8 | 40.0 % |
| `sub_soft` | 37 | 9 | 24.3 % |

- By cause of loss (always sums to the 17):

| cause | count |
|---|---|
| `blank` | **16** |
| `third_class` | 1 |
| `uncovered` | 0 |
| `neighbour` | 0 |

Mechanism, from a replay of the same sample through `_analyse(collect_sub_ops=True)` on the
same box (it reproduced the report's 37 `sub_soft` + 20 `sub_haraka` and 16 + 1 exactly, one
JSON line per lost op): in every inspected `blank` case at least one covering window hears the
**substituted class** on the op's anchor/±1 frame while another window hears **blank** on the
same frame. The frame is refused because `blank ∉ {heard, reference}`; the loss is a window
disagreement, not a displaced spike and not an out-of-word frame. Concrete examples (chars;
`[PAD]` is the blank class; the map is frame → classes heard by the covering windows):

1. `clean / clean-00035-of-00411 / 931`, word 4, `sub_soft` **س → ص**, anchor frame 112,
   cause `blank`:
   `111: [PAD]`, `112: [PAD, ص]`, `113: [PAD, ص]` — one window hears the substituted ص, the
   other only blank.
2. Same clip, word 4 (second soft op), anchor 116:
   `115: [PAD]`, `116: [PAD, ص]`, `117: [PAD]` — same split.
3. `clean / clean-00105-of-00411 / 807`, word 8, `sub_haraka` **ُ → َ**, anchor 204:
   `203: [PAD, َ]`, `204: [PAD, َ]`, `205: [PAD]`.
4. Same clip, word 11, `sub_haraka` **ِ → ُ**, anchor 329:
   `328: [PAD]`, `329: [PAD, ُ]`, `330: [PAD]`.
5. Same clip, word 13, `sub_haraka` **َ → ُ**, anchor 357:
   `356: [ق]`, `357: [PAD, ُ]`, `358: [PAD]` — the blank split again; the neighbouring frame
   also carries a third class (ق), so a blank-as-abstention rule would still have to weigh it.
6. `clean / clean-00154-of-00411 / 660`, word 46, `sub_soft` **ظ → ض**, anchor 1078, cause
   `third_class`: `1077: [PAD]`, `1078: [د]`, `1079: [PAD, ُ]` — one window hears د, a real
   third class; refused under any pair rule that keeps the "no third class" guarantee.

## (h) flip causes (report only, never a rail)

1 238 flipped words of 4 576 (27.05 %). First-flipping-window cause:

| cause | count | share of flips |
|---|---|---|
| `other` | 991 | 80.1 % |
| `length` | 228 | 18.4 % |
| `harakat_soft` | 19 | 1.5 % |

Most window flips are a mark omitted/inserted or a non-haraka substitution, not a
haraka-for-haraka reading; the flip signal therefore rarely maps onto the CE population (a
flipped word is unsure only when its edit ops are eligible, and 1 596 words are `ineligible`).

## Per-item panel table

120 items, 111 measured, 9 not labelled (the `phonetizer_fallback` clips). Rules of the
measured words: `ineligible` 64, `agree` 42, `omitted` 4, `unsure` 1 — i.e. **only 1 of 120
panel words lands in the dial's CE population** (`eligible_differing`), 42 in the `agree`
split, and 64 are `ineligible` (`other` ops) that no `unsure_margin` can reach.

| verdict group | items | agree | ineligible | omitted | unsure | not labelled |
|---|---|---|---|---|---|---|
| teacher_right | 72 | 41 | 27 | 2 | 1 | 1 |
| teacher_wrong | 37 | 1 | 26 | 2 | 0 | 8 |
| unclear | 11 | 0 | 11 | 0 | 0 | 0 |
| unanswered | 0 | — | — | — | — | — |

Margins by split (the two populations are never pooled):

- `eligible_differing` (1 word): teacher_right, margin **5.534**; no teacher_wrong item.
- `agree` (42 words): teacher_right 41 — min −2.533, p10 −1.321, median **−0.777**, p90
  −0.149, max 0.0; teacher_wrong 1 — margin −0.274. Every agree word is below the 1.0 dial by
  construction of its rule; the table shows the panel asks about mostly non-eligible words.
- All measured words (r1 table): teacher_right 71, teacher_wrong 29, unclear 11 — medians
  −0.432 / 19.221 / 34.079.

## What a pass would need

- Arithmetic: the rail is `lost / ops > 0.20` on h2. At **57 ops** that is **≤ 11 lost**
  (11/57 = 19.3 %); today 17 are lost, so **6 more kept ops**. (h1 would need ≤ 4 of 24,
  i.e. 2 more kept; it is report-only.)
- Where they can come from: 16 of 17 are `blank`-caused, and in every inspected case the
  substituted class is present on the anchor frame in one window; the veto is another window
  hearing blank. Admitting a frame when **at least one** covering window hears a pair class
  and the rest hear blank (blank as abstention) would recover most of the 16 — but it breaks
  the current guarantee that the CE never lands where a training window's KL target says
  something else: the blank-hearing window's KL would push blank while the CE pulls the
  reference class. That is a design/owner decision, not derivable from these counts.
- A wider snap (±2/±3) would not recover the shown cases: the spike is on the anchor in one
  window, so displacement is not the blocker. It would only help `blank` losses where the
  class first appears beyond ±1, which these examples did not show.
- The one `third_class` loss (`د` vs `{ظ, ض}`) is irrecoverable without dropping the "no third
  class" guarantee.
- The base is thin: 57 ops, 1 op = 1.75 pp. Any rule change should be re-measured on this
  exact sample before the owner reads the rail.

No label set was written and nothing was trained by this gate.
