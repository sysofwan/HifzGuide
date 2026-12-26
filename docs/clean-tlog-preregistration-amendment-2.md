# Amendment 2 to the clean-tlog pre-registration (#345): X2's comparator and G7's sample, 2026-12-26

**Parent:** the owner-signed #345 text, SHA-256 `66517f716f1ef55690c5ed966a19a56e3b56d4ab029591506ee4ff710cfda63e`.
It is committed as `docs/clean-tlog-preregistration.md` (SHA-256
`b76f0b1b10128c2f87c4762a0b50ed76eaa00edba21a7e3b1203a5bc553f6615`).
**Amendment 1:** `docs/clean-tlog-preregistration-amendment-1.md` (SHA-256
`52eea09a6308927cd80da2c5386791067ff3c097b72244005591eaae0faf01b6`).
**Freeze record:** `docs/clean-tlog-freeze.json` (SHA-256
`2a414be1318381566411736af90282e629cddde31ddcf19e0596a8891d673962`) and `docs/clean-tlog-freeze.md` (SHA-256
`edd35dd80087b9eaef8ff913a16daee5130c1f39d2bc93b7e6df5f379de8f20f`). Both were frozen on 2026-12-25 (`bd13779f`).
None of these files is edited.
**Status:** this text records three owner rulings of 2026-12-25, recorded on #348
([X2](https://github.com/sysofwan/HifzGuide/issues/348#issuecomment-8073318672),
[G7](https://github.com/sysofwan/HifzGuide/issues/348#issuecomment-8073399863)). The rulings came after the freeze
was committed and before any arm was decoded on an evaluation set. It changes nothing about training.
The owner approved the rulings, not this wording. The text adds no rule to them: where it says more, it cites the
parent.
**Drafted by:** architect r31, amended by principal r17.

| where | change | changes a bar? |
|---|---|---|
| B1 | X2 compares the candidate with **base**, not h448 | **yes:** X2's ceiling |
| B2 | G7 picks its words in **strict** mode | **yes:** G7's sample |
| B3 | a fourth G7 sample for the dial-off row, seed suffix `-4` | **yes:** ship rule 3 |

## B1. X2 compares with base

- **Ceiling.** candidate − base **≤ +1.0 pt**, point estimate, on fresh.confirm.1 gating.
- **Words.** The same words for both models, as in `docs/x2-sizing.md`:
  - every vowel-bearing reference word whose skeleton is ambiguous (`training.minimal_pairs`);
  - the ambiguity set and the text prior come from the committed artifact `tools/training/x2/text_prior.json.gz`
    (SHA-256 `c27d487326e95c0b145204a043b6e677cbfff3815078f1e98e2162ac055bbc35`), which is bound to the frozen
    `x2_text_prior_references` input by its `rows_sha256`;
  - a word that a model's decode does not reach counts as wrong.
- **Reported only:** candidate − h448, and the text-only prior's accuracy on the same words (as before).
- **Why.** X2 asks whether a candidate gets ambiguous vowels right from text memory rather than from the audio. base,
  the teacher the arms are distilled toward, is already ahead of h448 on this measure. On fresh.look gating
  (`docs/x2-sizing.md`, 10,639 words), base − h448 is **+1.67 pt [+0.56, +3.12]**.
  - Under the old rule (candidate − h448 ≤ +1.0 pt), an arm that only learned the teacher would breach (computed
    after the ruling, B4):
    - **37–39%** of the time if it closed half the gap;
    - **80–92%** of the time if it closed all of it.
  - The old bar therefore punished the effect the training intends. Comparing with base keeps the question ("better
    than the teacher on ambiguous words?") without that penalty.
- X2 is still the same at every τ of a model. h448 + dial rows are scored by the same rule.

## B2. G7 picks its words in strict mode

- **G7's words:**
  - fresh.look gating words that h448 flags and the row does not;
  - both graded in **strict** mode;
  - each under the grading the parent already registers: h448 at τ = −∞ with the sukun flag off (parent §5.4,
    "Comparator and multiplicity"), and the row at its τ with the flag on for a 44-class model and off for a
    43-class model (parent §3, "Grading").
- Unchanged:
  - the seeded sample of 100;
  - the exclusion of words already heard in #340 and #381;
  - the ≤ 20% bar and the "cannot certify" rule.
- **Reported only:** how many of the sampled words are also lost in the app's default (balanced) mode, meaning h448
  flags them in that mode and the row does not.

## B3. A fourth G7 sample for the dial-off row

- Parent §5.4 rule 3's parenthesis "(seed suffix `-2`, then `-3`)" now reads "(seed suffix `-2`, then `-3`, then
  `-4`)". Nothing else in rule 3 changes.
- The fourth sample is reached only when the rows at τ = 8, 4 and 2 were all eligible and all failed G7. It is then
  the τ = −∞ row's sample. If that row fails G7, that model does not ship (rule 3's last sentence, unchanged).
- When fewer τ rows are eligible, the parent's `-2` and `-3` already reach the τ = −∞ row, and nothing changes.
- This amendment does not change rules 4 and 5, or how G7's seeds apply to the dial-only option.

## B4. Disclosures

- **Confirm manifest row keys.** `tadabur.tlog_fresh.load_training_v2_rows` parses the committed fresh manifests,
  including `fresh.confirm.1` and `fresh.confirm.2`, and uses their row keys only to exclude those rows from
  `tlog.training.v2`. This is how the training set has been built since the fresh carve: arm training
  (`tools/training/distill_train.py`) and the #342 labeller (`tools/training/tlog_label_run.py`) call it, and so do
  full-suite tests on the committed files (`tools/tadabur/test_tlog_fresh_artifacts.py`,
  `tools/tadabur/test_tlog_training.py`, `tools/tadabur/test_look_mistake_committed.py`,
  `tools/training/test_arm_heldout.py`).
  - The x2-sizing scout probe (about 18:12Z on 2026-12-25, before the X2 ruling) and the first `x2-sizing` build
    went through it as well.
  - The committed build replays the carve in memory instead and opens no confirm manifest. Both builds give the
    same artifact, byte for byte (`c27d4873…`).
  - A fresh manifest row holds its row key, ayah labels and their source, stratum, identification flags, draw value
    and audio checksum. It holds no transcript, margin or grade. No audio, decode or score of fresh.confirm.1 was
    read.
- **One training-log line.** On 2026-12-25, before the rulings were recorded, architect r29 read
  the last line of labels_sukun's `metrics.jsonl` on the NAS keeper folder, while checking which keys the log holds.
  That line is step 15,060 and has no `kl_*` key. It is a training log, not a decode of evaluation
  audio. r29 reported nothing from the line except its step and the missing key, and no number from it reached the
  owner or either ruling. Nobody has opened the file since.
- **What the owner saw.** When ruling on X2 (recorded 2026-12-25 18:21Z), the owner had a plain-language brief with
  approximate numbers: base about 1.5 to 1.7 pt above h448 on fresh.look. The range came from two probes of base's
  and h448's committed fresh.look decodes: principal r15 (+1.47 pt on 12,172 words) and the x2-sizing scout
  (+1.67 pt on 10,639 words). `docs/x2-sizing.md` had not been committed yet; its first version was committed at
  18:39Z and reproduces the second probe. The breach chances in B1 come from it, were computed after the ruling,
  and were not before the owner. All of these numbers read base and h448 only, and the owner saw no arm number.

## B5. Superseded text, and how the readout applies it

| file | superseded sentence | replaced by |
|---|---|---|
| parent §5.3, X2 row | ceiling "candidate − h448 **≤ +1.0 pt** (point) **[owner 2026-12-23]**" | B1 |
| parent §5.4, "Comparator and multiplicity" | "Every row is compared with h448 at τ = −∞ under today's grading (flag off)." | true for every row except X2, which compares with base (B1) |
| parent §5.2, G7 row | "words h448 flags and the candidate does not", which names no mode | strict mode (B2) |
| parent §5.4, rule 3 | "(seed suffix `-2`, then `-3`)" | `-2`, `-3`, then `-4` (B3) |
| amendment 1, A7 | "Every bar, margin rule, set and statistic of the parent is unchanged, except for:" followed by its three items | still true of amendment 1; B1–B3 are further exceptions, made by this amendment |

**Not superseded.**
- Amendment 1 A5's "G7 (≈ 1 h, after the verdict) is unchanged. It runs only on a row that would ship." says that
  amendment 1 did not change G7, which stays true. G7 still runs after the verdict and only on a row that would
  ship. B2 and B3 are the only changes to G7.
- The freeze record has no field for X2's comparator or G7's mode. `g7.seed` is the first sample's seed, and
  suffixes are added by rule.
- The freeze's power product leaves out X2 and G7, so 0.549 stands.
- `docs/x2-sizing.md` projects the old rule. It is the evidence for B1, not a rule.

**"Opened" and the exclusion reads of B4.** Three places say fresh.confirm.1 was not opened before the freeze:
- parent acceptance criteria: "Freeze (§6) committed before any arm is decoded on an evaluation set and before
  fresh.confirm.1 is opened.";
- amendment 1 A5, condition 3: "and fresh.confirm.1 has not been opened.";
- the freeze record: `preconditions.fresh_confirm_1_not_opened: true`.

Read literally, they are not exact, for two reasons:
- B4's exclusion reads parsed the manifest file. They read no audio, decode or grade.
- The base teacher decoded the slice once to identify each row's ayah and set the gating flag. That pass is
  registered and allowed: "Teacher-only identification is not a student read."
  (`docs/tlog-fresh-slices-amendment.md` §4).

No listening to the slice, no student decode of it, and no verdict decode or grade by any model is on record. None of
the three texts is edited, and this amendment does not rule that they hold as written. The owner is asked on #348 which
meaning applies. The answer is recorded there **before #410 decodes or grades anything on fresh.confirm.1**. The
readout prints the attestation with this disclosure beside it.

**How the readout applies it.**
- The freeze files stay byte-identical, and the readout reads them as they are.
- It applies B1–B3 in code.
- A file cannot carry its own digest. The SHA-256 of this file as merged is posted on #348 at the merge. The readout
  pins that value, reports it beside the freeze's `documents` digests, and refuses to run if the committed file
  differs.

**Before the next step.** #410 decodes or grades nothing on fresh.confirm.1, with any model, until the owner's answer
above is recorded on #348. Until this amendment is merged on `main`:
- #410 decodes no arm, on any evaluation set. The freeze guard does not check for this amendment, so whoever launches
  #410 checks it.
- Nobody opens an arm's `metrics.jsonl`. The one earlier read (B4) cannot be undone. It is disclosed, not excused.

## B6. What does not change

No other bar, margin, set, statistic, seed or freeze value changes. Two reported lines are added: X2's
candidate − h448, and G7's default-mode count.

This amendment rules on nothing else. A question that was open when it was written needs its own dated ruling
before the step it affects.
