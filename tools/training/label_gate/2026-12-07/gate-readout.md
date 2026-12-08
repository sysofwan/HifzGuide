# #342 gate readout — 2026-12-07

Run: code `cd52504d` on cuda-dev, PID 23205, launched as
`MARGIN=1.0 CAP=2 scripts/issue-342-labels.sh gate launch` behind `flock /root/scratch/gpu.lock`.
Exit **2**, stop rail `["sub_lost_share"]`. Wall 1648.751 s. Report `gate-report.json`
(sha256 `52e9b57b…11425`), log `gate.log`, provenance `gate-provenance.json`.
Provisional parameters: `unsure_margin = 1.0`, `max_sukun_frames = 2`, hop 40 960 samples,
D_max 90 s. Analysis only; no rerun.

## Population

- Requested/selected **500** `fresh.look` clips (salt `tlog-fresh-2026-11:labeller-gate`).
- Decoded **602** clips: the 500 sample clips plus 102 panel-only clips from the 120-item
  #340 panel (18 panel items are also sample clips). `sample.clips` = 500; `cost.decoded_clips` = 602.
- Labelled **491 / 500** (98.2 %). Skipped **9** (1.8 %), all `phonetizer_fallback`.
  Short clips (<1 s): **0**.
- Words in the 491 labelled clips: **4 576** (9.32 / clip).

## Measures (a)–(i), plain numbers

| # | measure | numbers |
|---|---|---|
| a | sukun supervision lost to the window-agreement rule | candidates **2 222** frames, kept **2 144**, lost **78** → **3.51 %**, item-clustered 95 % CI **[2.63 %, 4.35 %]**. Rail >20 % not tripped. Below Fable's ~5 % materiality. |
| b | blank-CE frames lost to the rule | candidates **8 417**, kept **8 002**, lost **415** → **4.93 %**, CI **[4.31 %, 5.56 %]**. Rail >20 % not tripped; borderline at the 5 % figure. |
| c | gap-length histogram after each sukun carrier (all-agree pass, uncapped) | **1 201** runs: median **3** frames, p75 **4**, p90 **6**, p95 **10**, p99 **36**, max **153**. Share fully inside cap 2 = 46.4 %, cap 3 = 71.4 %, cap 4 = 83.9 %. Σ min(gap, 2) = **2 222**, exactly the (a) candidate count. |
| d | sample word margins (words with edit ops) | **1 785** words: min **−2.254**, p10 **0.444**, median **10.806**, p90 **59.288**, max **440.96**. Margin = free-decode log-likelihood − reference-word CTC log-likelihood; larger = teacher more confident in its own reading. |
| d | #340 panel margins vs owner verdicts (120 items) | **111** measured, **9** not labelled. `teacher_right` **71** words: min −2.533, p10 −1.267, median **−0.432**, p90 18.647, max 124.311. `teacher_wrong` **29**: min −0.274, p10 **0.945**, median **19.221**, p90 57.118, max 170.184. `unclear` **11**: min 5.379, p10 7.891, median 34.079, p90 76.975, max 146.227. `unanswered` **0**. |
| e | flip rate and rule counts | **1 238** flipped of **4 576** words → **27.05 %** (rail >30 % not tripped; close). Word rules: agree **2 791** (61.0 %), ineligible **1 596** (34.9 %), omitted **138** (3.0 %), confident **29** (0.63 %), unsure **22** (0.48 %). Differing words 1 785; unsure = 1.23 % of them. |
| f | cost | 602 clips, wall **1648.75 s** (27.5 min): analyse **333.22 s** (**0.554 s/clip**), I/O **1315.53 s** (2.185 s/clip, download-dominated and not representative of the full run). Peak VRAM **5.03 GB** (4.68 GiB of 16.3 GB). Record bytes **1 304 800** → **2 167 B/clip**. Window passes **1 909** (3.89 per labelled clip). |
| g | identify parity vs #337's fresh.look tree (informational) | **3 612** fields compared (602 rows × 6), **0** mismatched. |
| h | `sub` ops with no window-agreed spike (`sub_lost_share`) | ops **24**, kept frames **13**, `sub_no_window_spike` **11** → **45.83 %**, Clopper–Pearson 95 % CI **[25.6 %, 67.2 %]**. Rail >20 % **tripped**. |
| i | window-logit parity (labeller window pass vs trainer teacher path) | **8** clips, **928** frames, **0** mismatched. The grid (`cd52504d`) matches the trainer frame-for-frame. |

Sukun/blank site outcomes (from `rule_counts.sites`; only `agree`, non-flipped sites label):
labelled 1 198, `word_not_agree` 1 005, `qalqala_by_teacher` 228, `flipped` 223, `no_blank_frame`
17, `no_window_agreement` 3, geminate 937 (outcome only).

## What depends on the provisional parameters

`--unsure-margin 1.0`:

- **Depends:** `rule_counts.words.unsure` / `.confident`; the `sub` term and its sites
  (`frames.sub` 13, ops 24, 11 lost) — only `unsure` words emit sub CE frames — and therefore
  measure **(h)** and its stop decision.
- **Does not depend:** sukun and blank terms/sites (they require `rule == agree`, which is set
  by edit ops and the flip flag, not the margin); the gap histogram **(c)** (same reason, plus
  an uncapped pass); sample margins, panel margins, flip rate, parity, identify parity, cost, statuses.

`--max-sukun-frames 2`:

- **Depends:** sukun candidate/kept/lost shares and CI **(a)**; blank candidate/kept/lost shares
  and CI **(b)**; `frames.sukun` / `frames.blank`; the site split between `labelled` and
  `no_window_agreement`; the (zero) short-clip sukun fields.
- **Does not depend:** gap histogram **(c)** (it passes `frame_count` as the cap), sub **(h)**,
  margins, panel, flip, parity, cost. The sukun/blank rails therefore move with the cap; the sub rail does not.

Both provisional parameters are irrelevant to **(e)**, **(f)**, **(g)**, **(i)**, all margin
values, and the clip statuses. The 40 960-sample hop is not a dial here; it is the label set's
property and is pinned.

## Why `sub_lost_share` tripped

- 24 sub-op opportunities in 500 clips; 13 found a frame, 11 did not. The share (45.8 %) is not a
  small-sample fluke at the rail's own 20 %: if the true rate were 20 %, P(X ≥ 11 | n = 24) =
  **0.38 %**; the 95 % CI [25.6 %, 67.2 %] excludes 20 %. It is a thin base, though — one more
  kept op would read 41.7 %, one fewer 50.0 %.
- Mechanism: `_sub_frames` accepts a frame only where the window-agreement class (the class
  **every** covering window agrees on) equals the op's heard class, within the anchor frame ±1.
  A substitution is exactly where two overlapping windows can split — one hearing the reference
  label, one the substituted class — and a split frame is `UNAGREED`, so the op is counted lost.
  The 13 kept ops are the cases where every covering window put the substituted spike on an
  anchor/±1 frame; the 11 lost are the cases where none did (split or displaced).
- This matches Fable's pre-registered reading of measure (h) (`principal-r4-report.md`): "shows
  the ±1 snap loses most `sub` ops → the snap width is wrong, not the idea; a ±2 or a
  'same spike by energy' rule is the next dated decision." The gate supplies no per-op-kind
  breakdown (single `sub` bucket) and writes no per-clip records, so no row-level examples can
  be cited from the committed artifacts without a rerun.

## What the parameter-independent data suggests

**N.** The full prefix **149 543** remains the recommendation (a label set cannot be extended;
2.56 s hop is fixed). Cost projection from this run: 0.554 s/clip × 149 543 ≈ **23.0 GPU-hours**
(sample-like mix; skip-before-decode rows are cheaper), plus a full-run I/O pass over 411 shards
once — the gate's 2.185 s/clip I/O is download-dominated and must not be extrapolated. Storage:
2 167 B/record × 149 543 ≈ **324 MB** gz (skipped records are smaller, so a ceiling), versus
45 GB free. Peak VRAM 5.03 GB. No cost obstacle.

**`unsure_margin`.** At 1.0, the sample labels almost nothing with CE: only 22 of 1 785 differing
words are unsure (1.23 %), 29 confident; 1 596 are ineligible (`other` ops) and 138 omitted, which
the dial cannot reach. The panel separates the groups only partly: `teacher_right` median −0.432
(more than half the items sit below 1.0 and receive CE toward the reference), `teacher_wrong`
median 19.221 with p10 0.945 (at least a tenth would still receive CE at 1.0), `unclear` all
confident (min 5.379). A lower threshold masks more wrong-teacher items at the cost of more
right-teacher items; a higher one does the reverse. The report's quantiles are not enough to pick
an optimum, and 1.0 sits where at least ~90 % of the wrong group is masked while the right
group's majority stays in CE. **Suggestion: keep 1.0**; do not move it to make (h) pass — (h) is
a snap-mapping property and is insensitive to the margin except through how many ops exist.

**`max_sukun_frames`.** Median gap is 3 and p75 is 4; cap 2 fully covers only 46.4 % of gaps,
cap 3 71.4 %, cap 4 83.9 % (candidate frames 2 222 / 2 866 / 3 210). The long tail (p99 36,
max 153) is pause-like and must stay blank, which the cap enforces. Given the (a)/(b) loss
shares are low (3.5 % / 4.9 %), the coverage gain of cap 3 is cheap: **suggest 3**, with 2 as the
more conservative fallback.

## Gate verdict

All rails except (h) pass: sukun 3.5 % and blank 4.9 % (both under 20 %), flip 27.1 % (under
30 %), window parity 0/928, identify parity 0/3612. The one refusal is the sub snap: 11 of 24
substitution ops had no unanimously-heard spike at anchor ±1. Per the settled design this is the
pre-declared "snap width/matching" decision, not a threshold tuning; the margin and cap
recommendations above are independent of it.
