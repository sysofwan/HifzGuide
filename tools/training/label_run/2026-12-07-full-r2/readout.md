# #342 full label run readout — 2026-12-07-full-r2

## Plain summary

- The full #342 label run finished with **exit 0** and **mapping loss 0**
  (`uncovered=0`, `neighbour=0`; `blank=1416`, `third_class=190` reported only).
- It labelled the first **149,543** rows of the frozen walk with `unsure_margin=1.0` and
  `max_sukun_frames=2`, producing **261 shards**: **72,192** labelled items and **77,351**
  skipped items (51.7 %).
- The labelled items hold **575,394** words: **335,886** `agree` (58.4 %), **215,831**
  `ineligible` (37.5 %), **15,814** `omitted` (2.7 %), **4,355** `confident` (0.8 %), and
  **3,508** `unsure` (0.6 %). Only `unsure` words carry the `sub` CE target; `sukun` and
  `blank` attach to unflipped `agree` words; `ineligible`, `confident` and `omitted` words
  carry no hard CE.
- The label set's word labels are dominated by KL-only words (`agree`) and masked words
  (`ineligible`); the hard-CE `sub` channel is **2,732 frames** against **260,297** `sukun`
  frames and **1,168,676** `blank` frames.
- The 38 MB label set is archived on the NAS and pinned by the committed `SHA256SUMS`,
  manifest and provenance; the shards themselves are not in git (see Storage below).

## Run identity

- Commit: `cd403ea55af02de9d07aede80f9d94358d0c2073` (`#391`), host `cuda-dev`, root
  `/root/scratch/issue-342-labels/2026-12-07-full-r2`.
- Command (from `run-run.sh`): `training.tlog_label_run run --rows 149543
  --unsure-margin 1.0 --max-sukun-frames 2 --out-dir .../labels
  --groups-dir .../groups-cd403ea5... --cache-dir .../cache --subops-report .../subops.json`
  behind `flock /root/scratch/gpu.lock timeout 172800`.
- Timeline: started **2026-12-07 21:46 PST**; interrupted by the cuda-dev reboot on
  **2026-12-08**; resumed **2026-12-16** from the same commit and groups dir (pid 11353);
  finished **2026-12-17T09:21:08Z** (2026-12-17 01:21:08 PST), exit **0**.
- `run check`: `sub ops: uncovered=0 neighbour=0 (blank=1416 third_class=190)`.

## Label counts

### Items (clip rows)

| item class | count | share of 149,543 |
|---|---:|---:|
| labelled | 72,192 | 48.27 % |
| skipped | 77,351 | 51.73 % |
| — `not_identified` | 76,400 | 51.09 % |
| — `phonetizer_fallback` | 911 | 0.61 % |
| — `too_few_frames` | 40 | 0.03 % |

### Words (575,394 words inside the 72,192 labelled items)

| word rule | count | share | plain meaning |
|---|---:|---:|---|
| `agree` | 335,886 | 58.37 % | KL only; `sukun`/`blank` may attach if unflipped |
| `ineligible` | 215,831 | 37.51 % | masked out of the hard loss |
| `omitted` | 15,814 | 2.75 % | only `omit_haraka` ops; never labelled |
| `confident` | 4,355 | 0.76 % | eligible deviation with margin > 1.0; masked |
| `unsure` | 3,508 | 0.61 % | eligible deviation; gets the `sub` CE term |

"Unsure" is mostly the flip signal: **2,874 of 3,508** unsure words (81.9 %) are flipped;
**634** (18.1 %) are non-flipped with margin ≤ 1.0. Of the 2,874 flipped unsure words, 771
also have margin ≤ 1.0 and 2,103 have margin > 1.0. Confident words all have margin > 1.0
(min 1.007) and are not flipped.

The three emitted term channels are: `sub` **2,732 frames**, `sukun` **260,297 frames**,
`blank` **1,168,676 frames** (1,431,705 term frames total).

## Ineligible composition (for #345)

`ineligible` means at least one `other` op: a consonant substitution outside the soft pairs,
a deletion of a non-short-vowel reference label, or an insertion.

| `other` op direction | count | share of 578,002 `other` ops |
|---|---:|---:|
| reference label deleted (reference char present, heard none) | 304,022 | 52.60 % |
| substitution (reference and heard non-empty, outside haraka/soft pair) | 147,626 | 25.54 % |
| insertion (reference empty, heard char) | 126,354 | 21.86 % |

By op set, of the 215,831 ineligible words:

| op kinds in the word | words | share of ineligible |
|---|---:|---:|
| `other` only | 151,884 | 70.37 % |
| `other` + `omit_haraka` | 52,014 | 24.10 % |
| `other` + `sub_haraka` | 5,596 | 2.59 % |
| `other` + `sub_soft` | 3,200 | 1.48 % |
| `other` + `omit_haraka` + `sub_haraka` | 2,117 | 0.98 % |
| `other` + `omit_haraka` + `sub_soft` | 757 | 0.35 % |
| `other` + `sub_haraka` + `sub_soft` | 205 | 0.09 % |
| `other` + `omit_haraka` + `sub_haraka` + `sub_soft` | 58 | 0.03 % |

Total `other` ops across all words: **578,002**. Of all words, 215,831 / 575,394 (37.5 %)
are ineligible; 151,884 (26.4 % of all words) have `other` as their only op kind.

## Sub ops by kind and cause (`subops.json`)

Population: all `sub_haraka`/`sub_soft` ops on `unsure` and `confident` words — **8,555 ops**,
**1,606 lost** (`no_window_spike`, 18.77 %).

| kind | ops | lost | lost share |
|---|---:|---:|---:|
| `sub_haraka` | 3,684 | 834 | 22.64 % |
| `sub_soft` | 4,871 | 772 | 15.85 % |
| **total** | **8,555** | **1,606** | **18.77 %** |

| cause of loss | count | share of lost |
|---|---:|---:|
| `blank` | 1,416 | 88.17 % |
| `third_class` | 190 | 11.83 % |
| `neighbour` | 0 | 0 % |
| `uncovered` | 0 | 0 % |
| **mapping loss (`uncovered` + `neighbour`)** | **0** | **0 %** |

The stored `sub` term exists only on `unsure` words: **3,777** of those 8,555 ops
(`sub_haraka` 1,594, `sub_soft` 2,183), of which **2,674** ops were labelled (2,732 frames)
and **1,103** lost (`sub_no_window_spike`). The other **4,778** sub ops are on `confident`
words and get no frames; the difference between the 1,606 lost here and the 1,103 recorded
in the manifest's `sites.sub` is the 503 lost ops on confident words.

## Sukun frames vs cap

`max_sukun_frames = 2`. **143,534** sukun sites received a label
(`mid_word` 92,756; `wasl_final` 36,367; `waqf_final` 14,411), so the cap is
**2 × 143,534 = 287,068 frames**; **260,297** sukun frames were written, **90.67 %** of the
cap. Of the 143,534 labelled sites, **116,763** got 2 frames and **26,771** (18.65 %) got 1
frame (each labelled site is exactly one run; 143,534 runs total).

Sukun site outcomes across all site cases:

| outcome | count |
|---|---:|
| `labelled` | 143,534 |
| `geminate` | 124,183 |
| `word_not_agree` (incl. 34 `sakt`) | 136,233 |
| `qalqala_by_teacher` | 30,782 |
| `flipped` | 29,557 |
| `no_blank_frame` | 1,414 |
| `no_window_agreement` | 258 |

## What looks surprising

- **Over half the walk rows are skipped:** 77,351 / 149,543 (51.7 %), nearly all
  `not_identified` (76,400). This is not a like-for-like comparison with the 500-clip gate's
  9 / 500 skips (all `phonetizer_fallback`, no `not_identified`): `gate_sample`
  (`tlog_label_run.py:768-778`) pre-filters `fresh.look` to clean, already identified and
  placeable rows (`split == "clean"`, `assigned_label` present, `label_source` in
  `BOTH`/`IDENTIFIED`, not `straddles`, `id_floor_ok`), so it excludes the `not_identified`
  population before sampling; the full run labels the frozen walk.
- **Ineligible words are 37.5 % of all words**, and 70 % of them have only `other` ops. Most
  `other` ops are dropped or inserted labels, not substitutions (304,022 deletions +
  126,354 insertions vs 147,626 substitutions). Any downstream rule that can only move
  `sub_*` ops cannot reach these words.
- **Unsure is flip-driven:** 81.9 % of unsure words are flipped; only 18.1 % qualify via
  the margin dial alone.
- **The `sub` channel is tiny:** 2,732 frames vs 260,297 sukun and 1,168,676 blank frames
  (0.19 % of all term frames).
- **Sukun frames vs cap:** 116,763 / 143,534 labelled sites (81.35 %) emit 2 frames and
  26,771 (18.65 %) emit 1; together they use 260,297 / 287,068 = **90.67 %** of the
  two-frames-per-labelled-site budget. Cap truncation frequency is not measured by this
  record: the shards do not record uncapped gap lengths, so a site with a two-frame agreed
  gap and a site capped from a longer gap emit the same two-frame run. The split of
  one-frame runs into natural one-frame gaps and window-agreement vetoes is likewise not
  measured here (the gate sample's gap histogram suggests mostly one-frame gaps plus
  window-agreement vetoes, but that is not a full-run measurement; the label set records
  258 `no_window_agreement` and 1,414 `no_blank_frame` sites, not per-site candidate
  counts).
- **Sub losses are overwhelmingly `blank`:** 1,416 of 1,606 lost ops (88.2 %) even after the
  pair predicate; `third_class` is 190, and mapping loss is zero.

## Storage

The label set is **not committed** in git. The committed record under
`tools/training/label_run/2026-12-07-full-r2/` holds `labels.manifest.json`,
`provenance.json`, `subops.json`, `run.log`, `run-provenance.json`, `readout.md` and
`SHA256SUMS` (266 lines: every fetched file, paths relative to the label-set root — the
NAS copy root, where `labels.manifest.json`, `provenance.json`, `ident.jsonl.gz`, `run.log`
and `subops.json` sit beside `labels/`). The 261 shards (24,592,214 bytes compressed) and
`ident.jsonl.gz` (14,365,065 bytes) live on the NAS at
`/Volumes/NetBackup/HifzGuide/labels/issue-342/2026-12-07-full-r2/` under the same relative
paths (`labels/clean/...`, `labels/unclean/...`, `ident.jsonl.gz`). On cuda-dev the
label-set root is `<run-root>/labels/` (manifest, provenance, ident and `labels/` shards
there), with `run.log` and `subops.json` one level above at `<run-root>/`.

Why: the shards are generated model-training artifacts (~39 MB compressed), not human
verdicts or source-of-truth annotations; the repo's convention for such run outputs is a
NAS copy with the digests committed (as with `plant_v2` and `deliberate_takes`). The
committed manifest pins every shard's SHA-256, `provenance.json` ties the set to its
parents and row slice, and `SHA256SUMS` pins every fetched byte including the manifest,
provenance, subops and ident file. The set is restorable and verifiable from the NAS:

```bash
cd /Volumes/NetBackup/HifzGuide/labels/issue-342/2026-12-07-full-r2
shasum -a 256 -c SHA256SUMS
# training takes --label-set .../2026-12-07-full-r2/labels.manifest.json
```

The committed subset can be checked from the record directory with:

```bash
grep -E '  (labels\.manifest\.json|provenance\.json|subops\.json|run\.log)$' SHA256SUMS \
  | shasum -a 256 -c -
```

No audio is in the record or the NAS label directory.
