# tlog fresh slices for the clean lineage (#333 S1): amendment to the hold-out pre-registration

**Status:** frozen 2026-11-29, owner-approved 2026-11-29 (https://github.com/sysofwan/HifzGuide/issues/258#issuecomment-7256475049).
Never edited in place: a later change is a new dated document citing this one by SHA-256.

**Salt:** `tlog-fresh-2026-11:`

**Pre-outcome.** When this was written no fresh-slice row had been carved, decoded, identified,
played or inspected. Nothing in it was chosen by looking at tlog audio or at any model's output on
the rows it governs.

Parents (never changed by this document):
- `docs/tlog-holdout-preregistration.md`, SHA-256 `204fe7f980488aff73402c56f1729f7f17f7c9471ea0664f6365bb8870b62086`
- `docs/tlog-gating-amendment.md`, SHA-256 `23d6bf7abc9882909e9686d19b2bdcd8b19fb19ed49a38829c4db9e58a4ce085`
- `docs/tlog-ident-preregistration.md`, SHA-256 `a383fcfdbd375c9e6c052d8032788a8eda69bd2d9fbd12fcd3b921b1fbb6a3ab`
- `docs/tlog-ident-floor-preregistration.md`, SHA-256 `7bd2e1958ea8330df472030aefb6c97de7d0e9ccc2aa81ac133db682e1d58e3a`
- PRD #333 (plan v7) and ADR 0014 (#334) for the lineage rule.

Every rule of the parents stands except where a section below says otherwise. The old roles
(`look`, `confirm.1` … `confirm.4`) and their manifests are untouched.

## 1. Why

All four sealed confirm tranches are spent (`confirm.1/2` by round 2, `confirm.3/4` by round 3).
The clean lineage (#333) needs a look slice to tune on, a sealed slice for its pre-registered
verdict (S6, #345/#348), and a second sealed slice for the S5 escalation, should that run. All
three are carved from `tlog.training` rows, so the training pool shrinks accordingly and is
re-registered as `tlog.training.v2`.

## 2. Eligible universe

1. **Pool:** `tlog.training` as registered: 426,825 rows, `rows_sha256 6a608bc7…cb58`, overlay
   commit `d9e3834d…`, predicate `tadabur.tlog_pool.training_rows`
   (`tools/tadabur/exposure/tlog.training.rows.json`).
2. **Walk-consumed rows:** the first **149,543** rows of the interleave walk of the frozen schedule
   `tools/tadabur/tlog/training_schedule.json` (SHA-256 `8669ceca…134d`, seed
   `round2-tlog-shards-2026-10`, K = 8). These are the rows earlier rounds read. The definition is
   positional; it names no model. Cross-check (a test, not the rule): the set equals the union of
   `tools/tadabur/tlog/consumed/consonant2.jsonl.gz` (`5e95c3c0…9238`, 73,990 keys, walk rows
   1–73,990) and `consonant3.jsonl.gz` (`abc3e168…d222`, 75,553 keys, walk rows 73,991–149,543).
   Those files are data-loader logs of tlog row ids. They are used only to exclude rows, and their
   `meta.json` checkpoint fields are never copied into any S1 artifact.
3. **Group:** the frozen `group_key` of the parent (fallback in force: the id group;
   `docs/tlog-speaker-clustering.md`).
4. **Eligible group:** a group with at least one pool row and **no** row among the walk-consumed
   rows. A group with any consumed row is ineligible as a whole and stays in training.

The walk visits shards in a seeded order, so the eligible universe is a seeded shard-cluster
sample of the pool. No row is selected by ayah, word, decode or model output.

**The eligible universe, counted before this draft was frozen** (principal r1, outcome-free: from
`tadabur.tlog_pool.load_training_rows()`, the split tree's `group_key` and the two consumed key
files; no u' was computed and no audio was read):

| quantity | value |
|---|---|
| pool rows | 426,825 (clean 275,357 / unclean 151,468), in 424,401 groups |
| walk-consumed rows | 149,543 (clean 99,491 / unclean 50,052), in 148,885 groups |
| eligible groups | **275,516** (274,883 single clips; 512 pairs; largest 10) |
| eligible rows | **276,376** (clean 174,960 / unclean 101,416; clean share 63.3% vs the pool's 64.5%) |
| pool rows ineligible only because their group holds a consumed row | 906 |
| shards: consumed / eligible / both | 261 / 486 / 8 (the 8 open at the cut, as K = 8 predicts) |

99.8% of eligible groups are single clips, so the split is clip-level in practice as well as in
principle (§8).

## 3. Slices

`u' =` the first 8 bytes (big-endian) of `sha256("tlog-fresh-2026-11:" + group_key)`, divided by
2^64, computed for each eligible group. The salt string `tlog-fresh-2026-11:` is fixed here and
is never changed or retried.

| u' | role | expected rows | expected clean rows | expected gating items |
|---|---|---|---|---|
| [0.000, 0.035) | `fresh.look` | ≈ 9,670 (one old-tranche equivalent) | ≈ 6,120 | ≈ 2,760 |
| [0.035, 0.105) | `fresh.confirm.1` | ≈ 19,350 (two old-tranche equivalents) | ≈ 12,250 | ≈ 5,520 |
| [0.105, 0.175) | `fresh.confirm.2` | ≈ 19,350 (two old-tranche equivalents) | ≈ 12,250 | ≈ 5,520 |
| otherwise | stays `train` | | | |

A slice takes every pool row of its groups. Expected sizes are the fractions applied to the
276,376 eligible rows in §2 (groups are almost all single clips, so row and group fractions
coincide). Expected gating items apply old look's clean-row yield (2,853 / 6,327). The carve
reports realised counts per split. There is no minimum or maximum; the realised slices are the
slices.

**Sizing basis.** The size is anchored to tlog data facts only: an old tranche held ≈ 9.6k rows
(`tools/tadabur/exposure/tlog.*.clips.jsonl`: 9,462–9,747), and the previous main verdict pooled
two tranches (confirm.3 + confirm.4: 2,804 + 2,866 = 5,670 gating rows). On old look (9,710 rows,
6,327 clean) the base-teacher gating rule kept 2,853 rows (`docs/tlog-gating-amendment.md` §1;
`tranches/meta.json`), so `fresh.confirm.1` should yield ≈ 5,520 gating items, the same size as
the last main verdict set; pooling `fresh.confirm.2` would double it. **No
number measured with C95, r2_candidate_ema, r3 or any other excluded model enters this sizing.**
Whether that size is enough is checked by #345 (§6), not here.

## 4. Use rules

- `fresh.look` may be inspected, decoded by any allowed model, listened to and audited. τ for the
  confidence dial (S2) is tuned here. The owner truth panel (#339) draws its random stratum here.
- `fresh.confirm.1` is decoded by student models only for the clean verdict (#348). Nobody
  listens to, audits or inspects it before that. Teacher-only identification is not a student read.
- `fresh.confirm.2` is sealed the same way and opened only after `fresh.confirm.1`, for one
  later verdict (S5 escalation or a re-certification). #345 may pre-register pooling it into the
  first verdict, but only before `fresh.confirm.1` is opened.
- Only allowed models (ADR 0014: Muaalem @ `01a1ef9`, w2v-bert-2.0, h448 and their descendants)
  decode any fresh slice. No excluded model and no Quran-Lab model, benchmark or output touches
  them (ADR-0013).
- Each slice's surah and ayah distribution is reported against `tlog.training.v2`'s.

## 5. Identification and gating

- All three slices are identified by the base teacher with the frozen S5 engine
  (`tadabur.tlog_ident`, the parents' thresholds and `D_max`), exactly as S7 (#192/#211) did for
  `confirm.1–4`. `fresh.look` is identified too; nothing is reused from earlier passes.
- Gating items follow `docs/tlog-gating-amendment.md` §1: clean split, filename label, not
  excluded, not straddling, `label_source == both`. The gating flag is frozen in each slice
  manifest before any student decodes the slice, and never recomputed with a student.
- Reported strata, never gating: `identified`, `unclean`, `straddles`.

## 6. Hand-off to the verdict pre-registration (#345)

#345 must, before `fresh.confirm.1` is opened:
- project the standard error of its headline from **base and h448** decodes on `fresh.look`
  (both allowed models), scaled to `fresh.confirm.1`'s realised gating count, with the same
  clustered bootstrap it will use, and set bars that are feasible at that SE;
- decide whether `fresh.confirm.2` is pooled or held (default: held);
- carry the statement in §8 and the parent's qdat consistency bar (parent §8).

## 7. `tlog.training.v2`

- `tlog.training.v2` = `tlog.training` minus every row of the three fresh slices. It is
  registered as a new row-set use with count, `rows_sha256` and this document's SHA-256.
- Schedule: the frozen schedule (`8669ceca…134d`) walked from row 1, skipping v2-excluded rows,
  keeping the order of the rest. The walk-consumed rows are ordinary training data for the clean
  lineage: they are tlog rows, not model outputs, and no allowed model has seen them.
- Every clean training or labelling run (S3, S4, S5) reads only `tlog.training.v2` and asserts
  row-set disjointness from the three fresh slices and from old `look`/`confirm.k` at launch.
- **Prefix property.** The fresh slices are drawn only from groups with no row in walk rows
  1–149,543, so no v2-excluded row lies in that range. A clean run whose walk prefix is at most
  149,543 rows therefore reads exactly the frozen walk prefix with nothing skipped (S3's planned
  100–150k clips fall inside it). The "skip slice rows" rule engages only beyond row 149,543.
- Which prefix of the walk a run uses is that run's own decision (S3/S4 briefs), not this
  document's.

## 8. Disclosures carried by every verdict on these slices

- *Clip-level split, same users possible on both sides.* The speaker-clustering fallback is in
  force, so a salted group key does not make the slices speaker-disjoint from training, from each
  other or from the old tranches.
- The fresh slices may overlap a third-party tlog hold-out. The owner accepted this on 2026-11-28
  (tlog is independent of that party), and that list is never consulted.
- The eligible universe excludes the 149,543 walk-consumed rows (§2), a seeded shard-cluster
  restriction.

## 9. Artifacts (committed)

- `tools/tadabur/tlog/fresh/{look,confirm.1,confirm.2}.jsonl`: per row `split`, `shard_file`,
  `row`, `audio_path`, `audio_sha256`, `group_key`, `u'`, identification fields and the frozen
  gating flag.
- `tools/tadabur/tlog/fresh/meta.json`: the salt, the u' bounds, this document's SHA-256, the
  pool and schedule SHAs, the consumed key files' own SHA-256s (and nothing else from them),
  counts per split and role, the base-teacher revision, and the code commit.
  `tools/tadabur/tlog/consumed/*meta.json` is never read into any S1 artifact: it carries the
  excluded checkpoints' SHAs and run paths, which the ADR 0014 guard refuses.
- Clip uses `tlog.fresh.look`, `tlog.fresh.confirm.1`, `tlog.fresh.confirm.2` and row-set use
  `tlog.training.v2`. The existing `tlog.training` row-set file stays as provenance.
  `check_row_set_disjoint` checks v2 against the fresh roles (paths, checksums and their groups)
  as well as the old roles. A run that loads the old `tlog.training` rows is refused by that same
  check, because those rows include the fresh slices.
- `provenance.json` for the identification run (ADR 0014), which must pass
  `training.lineage.require_clean`.
- No tlog audio is committed.
