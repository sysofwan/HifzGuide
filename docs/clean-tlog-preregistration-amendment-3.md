# Amendment 3 to the clean-tlog pre-registration (#345): which fresh.confirm.1 rows may be left out, 2026-12-26

**Parent:** the owner-signed #345 text, SHA-256 `66517f716f1ef55690c5ed966a19a56e3b56d4ab029591506ee4ff710cfda63e`.
It is committed as `docs/clean-tlog-preregistration.md` (SHA-256
`b76f0b1b10128c2f87c4762a0b50ed76eaa00edba21a7e3b1203a5bc553f6615`).
**Amendment 1:** `docs/clean-tlog-preregistration-amendment-1.md` (SHA-256
`52eea09a6308927cd80da2c5386791067ff3c097b72244005591eaae0faf01b6`).
**Amendment 2:** `docs/clean-tlog-preregistration-amendment-2.md` (SHA-256
`88ec2c1674a689f78525282cd6ce96838dd34eef6381e2f5d4430be9a45d26a2`).
**Freeze record:** `docs/clean-tlog-freeze.json` (SHA-256
`2a414be1318381566411736af90282e629cddde31ddcf19e0596a8891d673962`) and `docs/clean-tlog-freeze.md` (SHA-256
`edd35dd80087b9eaef8ff913a16daee5130c1f39d2bc93b7e6df5f379de8f20f`). Both were frozen on 2026-12-25 (`bd13779f`).
None of these files is edited.
**Status:** this text records one owner ruling of 2026-12-26, "yes, approved", recorded on #410
([comment](https://github.com/sysofwan/HifzGuide/issues/410#issuecomment-8080528692)). The ruling came before any arm
was decoded on an evaluation set and before fresh.confirm.1 was decoded for the verdict. The base teacher's registered
identification pass (`docs/tlog-fresh-slices-amendment.md` §4–5) had already decoded it. No new
decode or grade of fresh.confirm.1, by any model and for any purpose, starts until this amendment is merged and the
owner's answer that amendment 2 B5 requires is on #348.
It changes nothing about training.
The owner approved the ruling and its three conditions, not this wording.
**Drafted by:** architect r32, from principal r16.

| where | change | changes a bar? |
|---|---|---|
| C1 | rows the decode code drops for six named reasons may be left out of fresh.confirm.1, on three conditions | **yes:** the verdict's row set |
| C2 | X2 scores labels_sukun on the sukun-stripped stream | no: an implementation choice, not an owner ruling |

## C1. Rows the decode code drops

**The problem.**
- The parent allows only two kinds of exclusion: rows naming no ayah, and rows naming 55:17, 90:8–10 or 106:1–4.
- The decode code behind the freeze numbers measured on fresh.look (`training.confidence_dial_fresh`, `SKIP_REASONS`) also drops rows
  for six other reasons:
  - `straddles`: the row spans two ayat;
  - `not_confirmed`: its ayah comes from the recording's file name alone, and no model confirmed it;
  - `not_decoded`: it has no teacher decode within the decode limit (D_max);
  - `unphraseable`: the phonetizer refuses its window;
  - `word_parity`: its word count does not match Muraja's for that placement;
  - `frames_short`: the reference has no alignment in the frames its audio decodes to.
- Under the parent, the readout would refuse the run only **after** all four models were decoded.

**Measured on fresh.look** (base's and h448's committed decodes, whose row sets are equal):

| stratum | rows | kept | out, parent's rule | out, other reason |
|---|---:|---:|---:|---:|
| gating | 2,828 | 2,798 | 12 | **18 (0.64%)** |
| reported:straddles | 2,111 | 0 | 4 | 2,107 |
| reported:below_bar | 846 | 0 | 6 | 840 |
| reported:unclean | 3,564 | 1,629 | 1,570 | 365 |
| reported:identified | 359 | 352 | 0 | 7 |
| all | 9,708 | 4,779 | 1,592 | 3,337 |

The 18 gating rows name ordinary ayat (for example 18:107, 1:4 and 20:98).

**Projection for fresh.confirm.1 (a projection, not a count).** These are look's rates per stratum, applied to
confirm.1's counts in `tools/tadabur/tlog/fresh/meta.json` (19,136 rows; gating 5,428):
- **about 35 gating rows** out for the six reasons;
- **about 6,700 rows over all strata**, almost all in reported-only strata (about 4,300 straddles, 1,630 below_bar,
  720 unclean). The figure the owner was given,
  "about 6,500", applied look's single overall rate (3,337 of 9,708) instead. The gating figure is the same, and the
  2% condition reads gating rows only.

**The rule.** Rows out for `straddles`, `not_confirmed`, `not_decoded`, `unphraseable`, `word_parity` or
`frames_short` may be left out of fresh.confirm.1, on all three conditions:
1. **The list is fixed first.** The list of every such row, by key and reason, is committed on `main` before either
   arm is decoded on fresh.confirm.1.
2. **The same rows for every model.** A row on the list is out for base, h448, control and labels_sukun alike.
3. **At most 2% of gating rows.** The run refuses if more than 2% of the 5,428 gating rows are on the list (more
   than 108 rows).
   - Rows whose ayah label names no ayah, or one of the eight ayat of the parent's rule, do not count toward the 2%,
     whatever reason the code gives them.

Any other missing row still refuses the run. That includes a listed reason that is not on the committed list, and a
row that one model cannot grade.

**Why.** The freeze numbers measured on fresh.look (among them 2,798 gating items and S3's 1,528 slots) and X2's
sizing (10,639 words) left these rows out. G2, G6 and X1 use other sets and are not touched. The parent already reports "confirm.1 frame and reported strata" (§8). Without this rule, the readout
would refuse only after the arms were decoded, and any fix would then be made with arm results in hand.

**How the conditions are checked** (implementation, not part of the owner's ruling).
- **Order.** After the merge and the owner's answer:
  1. the base and h448 pass carves fresh.confirm.1 with the same code as fresh.look. `frames_short` is known only
     after this decode;
  2. one commit on `main` adds the list, and base's and h448's decode manifests, which hold each kept row's
     placement (surah, ayah, start word, word count, gating);
  3. only then is an arm decoded, in a later commit.
- **One fixed frame.** The arms reuse the placements of step 2 and carve nothing themselves. An arm that cannot align
  a kept row refuses the run; that row is not dropped.
- **Bound by digest.** The launcher refuses to decode an arm unless the list and both baseline manifests are committed
  on `main`. It writes their SHA-256 into the arm's decode provenance.
- **What the readout checks.** It refuses the run unless:
  - the commit that added the list and the baseline manifests is a strict ancestor on `main` of the commit that added
    each arm's decode, and not the same commit;
  - the list and baseline manifests it reads are byte-identical to that earlier commit's, and match the digests in
    every arm's provenance;
  - all four models' manifests carry the same placements.
- Between the list's commit and the verdict, only the list's own counts are printed: rows out by reason and stratum.
  No model's flag rate, accuracy or gap on fresh.confirm.1 is printed before the one read (parent §7).

## C2. X2 on the sukun-stripped stream (an implementation choice, not an owner ruling)

- X2 scores labels_sukun on `checks_sukun_stripped`, which equals the 43-class decode (parent §5.2, "Units and
  slots"), and reports the `checks` value beside it.
- The signed text names the stripped stream for G3, the drop rates and H4's net term, and says nothing about X2.
  Stripping puts the arm on the same footing as base, h448 and control.
- Effect is about zero. In a simulation on base's fresh.look decode, a sukun was inserted at every bare consonant
  (60,775 tokens, far more than an arm emits). Accuracy stayed at 63.52% (0.00 pt): 161 of 10,639 words changed, with
  a net change of 0.

## C3. Superseded text, and how the readout applies it

| file | superseded sentence | replaced by |
|---|---|---|
| parent §3, "Ungradable rows" | "Any other exclusion refuses the run." | any exclusion other than the parent's rule and C1's list refuses the run |

**Not superseded.**
- The parent's sentence before it ("rows naming no ayah or one of 55:17, 90:8–10, 106:1–4 … are left out of every
  model alike, by key and reason") stands.
- The freeze's `ungradable.rule` (`no_ayah`, `55:17`, `90:8-10`, `106:1-4`) stands.
- Amendments 1 and 2 are unchanged.

**How the readout applies it.**
- The freeze files stay byte-identical.
- The readout takes the parent's rule from `ungradable.rule` and the six reasons from this text.
- It requires every row of the frozen fresh.confirm.1 manifest to be in exactly one of these groups:
  - graded;
  - out by the parent's rule (this group wins when the list also names the row);
  - on the committed list with one of the six reasons.
- It applies conditions 1–3 above.
- A file cannot carry its own digest. The SHA-256 of this file as merged is posted on #410 at the merge. The readout
  pins that value, reports it beside the freeze's `documents` digests, and refuses to run if the committed file
  differs.

## C4. What does not change

No other bar, margin, set, statistic, seed or freeze value changes.
