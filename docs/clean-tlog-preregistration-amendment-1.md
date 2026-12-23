# Amendment to the clean-tlog pre-registration (#345): listening reuse and stopping rules, 2026-12-23

**Parent:** the owner-signed #345 text, SHA-256 `66517f716f1ef55690c5ed966a19a56e3b56d4ab029591506ee4ff710cfda63e`
(`.orch/topics/clean-tlog/345-signed-2026-12-23.md`). It is committed with every owner value resolved as
`docs/clean-tlog-preregistration.md` (`345-final.md`, SHA-256 `b76f0b1b10128c2f87c4762a0b50ed76eaa00edba21a7e3b1203a5bc553f6615`).
The parent is not edited.
**Status:** approved by the owner on 2026-12-23, including the reported line A8, before either full arm was trained and before any arm was decoded on an evaluation set.
The owner first approved the stop rules of A3 and A4 in version 1, then this version 2, which folds in the principal's
cross-check of the old listening sets and the code review of version 1. It changes nothing about training.
The same day the owner approved three wording edits from the review of version 2: the 443-site scope of A8's h448 check,
A8's per-selector description of the selection bias, and "about five looks" in A3 as an estimate. No bar changed.
**Drafted by:** architect r22 (v1), architect r23 (v2), from principal r10 §5–§6 and review round 1 (R1.1–R1.5).

### What v2 changes from the approved v1

| where | change | source | changes a bar? |
|---|---|---|---|
| A1 | `listening_session` split into three rows with corrected counts (70 kept real mistakes, not "very few"); round-3 catch-loss date 2026-11-02; plant exposure stated as inferred | principal r10 §6; R1.5 | no |
| A2 | the catch-loss sets are out under the owner's rule of 2026-12-23, with the statistical reason kept | principal r10 §6 | no |
| A3 | the 30-mistake minimum, x and n count only confirmed mistakes in G1's cells | principal r10 §5; R1.3 | no (closes a loophole) |
| A3 | the freeze uses the listening stop's SE (the larger of two) for both G1 margin checks | R1.2 | **G1's margin choice only:** it can move G1 from −10 to −15, never the reverse |
| A4 | the 200-site extension is specified exactly (cap 5 to site 197, cap 6 for 198–200) | R1.1 | no; thresholds unchanged |
| A5 | the freeze also waits for the two arm keepers and every other §6 input | R1.4 | no |
| A8 | **new:** a reported-only Ship A line on 473 old listening sites | principal r10 §6 | no; never a gate |

## A1. No earlier listening replaces #381 or #341 (record only, no rule change)

| set | selected by | date | corpus | confirmed real mistakes | usable for a bar? |
|---|---|---|---|---:|---|
| `listening_session`, Ship A sites (553 of the 743 answers) | h448's and the base teacher's decodes, plus 23 sites of the hand-labelled P3.5 fixture. No other model: the worklist was frozen on 2026-10-10 (`295f398b`) and answered by 2026-10-13 (`ed75fe19`), before the first excluded model's run was registered (2026-10-15, `22ced990`) | 2026-10-08/13 | Tadabur, professional | **70**: 46 letter swaps and 24 shaddah, after the owner's standing exclusions (`tadabur.exclusions.current()`). Raw: 49 + 44, of which 13 are pauses (correct recitation) and 10 are not Hafs | **no bar.** Allowed by lineage, but professional audio, and most sites exist because h448 flagged them. Reported line only (A8) |
| `listening_session`, random word sample (160) | random, one word per held-out reciter | 2026-10-09 | Tadabur, professional | 1 (155 correct, 4 unclear) | **no**: one mistake |
| `listening_session`, synthetic edit check (30) | #88's edits and decoys | 2026-10 | Tadabur, edited | synthetic | **no** |
| `tarteel_excess` (100) | h448 flags that base passes | 2026-10-21 | Tarteel v1 app users | 0 (97 correct, 3 unclear) | **no**: no mistakes. It may be reported as context: h448's excess flags were heard as correct recitation |
| `tlog/audit` (150) | ayah-identification strata | 2026-10-28 | tlog | none (clip-level ayah verdicts) | **no**: it answers a different question |
| `consonant2_readout/catch_loss` (150) | **C95 vs the #178 candidate** grades | 2026-10-30 | tlog (old look tranche) | 11 | **no**: selected by excluded models' outputs (A2) |
| `consonant3_readout/catch_loss` (150) | **C95, r3 and a reference** grades | 2026-11-02 | tlog (old look tranche) | 22 | **no**: as above |
| `truth_panel` (#340, 120) | base (teacher-flagged / passed / random) | 2026-12 | fresh.look | ≈ 1 (110 of 120 are mark questions) | already used by S1 and reported lines. Too few word mistakes for G1 |
| `planted_edits` (232), `plant_v2` (40) | base-timed synthetic crops | 2026-12-06/07 | Tadabur `planted_edit.train` | synthetic, failed admission | **no**: not real mistakes. The 7 #379 pairs stay reported only |
| `eval_fixtures` (31) | Tadabur re-read screen | 2026-10 | Tadabur | 0 (clip-level clean / non-Hafs) | **no** |

None of these sets is in either arm's training stream. The plants' source recordings come from `planted_edit.train`,
which very likely lies in h448-seen shards. That is inferred, not checked (parent §8). The edited plant and decoy
audio itself never entered any stream. The Ship A clips are barred from the arms' Tadabur stream by the exposure
registry (`exposure.py` `TRAINING_BARRED_USES`), and none lies in the 345 shards the arms stream.

Pooling any set into G1 would change its estimand: G1 is catch retention among *tlog real mistakes that base flags*,
HT-weighted by #380's base-only draw. Ship A's mistakes cannot serve G1, and cannot count toward #381's stop, for a
further reason: most were drawn *because h448 flagged them*. h448's catch rate on them is therefore 100% by
construction, and any other model can only score lower.

## A2. Why the two catch-loss sets are not used (record only)

The two catch-loss sets are out under the owner's rule of 2026-12-23. Old listening may be used when the words were
picked by the original teacher or h448. It may not be used when they were picked from the outputs of C95 or a later
model. Both worklists were drawn by strata defined by excluded models' grades (`key.jsonl` fields `c95`,
`candidate`, and in round 3 `reference`), with inclusion probabilities computed from those grades. The statistical
reason holds as well. G1 estimates catch retention among tlog real mistakes that *base* flags, weighted by #380's
base-only draw. A sample selected by other models' disagreements has a different estimand, and its weights cannot be
converted.
- The parent §3 also admits no number from an excluded model, and these sets' weights are such numbers.
- The owner's verdicts and our audio are the owner's own, not model outputs; this section makes no licence claim
  against them. The round-2 set was drawn on 2026-10-30 and the round-3 set on 2026-11-02, both before the
  third-party comparison of #245.

## A3. #381 (G1): stop when the power check passes (replaces "listen to ~60 confirmed mistakes")

- **Order.** The owner continues the #381 page in its served order. First come the pilot's remaining snips. Then
  come nested-prefix extensions (`look_mistake_build allocation --total N --previous <frozen allocation.json>`),
  each **committed before any of its snips is served**, in blocks of about 45 snips (≈ 15 minutes).
- **What is counted.** x, n and the minimum below count only **confirmed mistakes in the cells G1's bar is computed
  over (consonant, shaddah, skipped, unrecorded; parent §5.2)**. Words in the tashkeel and `none` cells are still
  heard and reported beside G1 (parent §5.2) but count toward none of the three.
- **Check.** At the end of the pilot and of each block, the freeze tooling computes G1's power check from three
  inputs only: base's grades, h448's grades and the owner's verdicts. No arm is decoded.
  P(m) = Φ(m / SE − 1.96), where **SE** is the larger of:
  - the clustered-bootstrap SE of h448's HT-weighted retention over G1's cells (parent §6);
  - the binomial SE at p̃ = (x + 1) / (n + 2), with x of the n confirmed G1-cell mistakes retained by h448. This
    stops an early "h448 catches everything" from giving SE = 0.
- **Stop.** Listening stops at the first block boundary with P(15 pts) ≥ 0.85 **and** n ≥ 30. The 4 h cap stays.
- **At the freeze.** The parent G1 row's −10 / −15 / owner-amendment rule applies. Both of its checks, at −10 and at
  −15, use this same SE on the same verdicts. They do not use the bootstrap SE alone. Because the bootstrap
  understates the SE when retention is near 100% on few mistakes, this can choose −15 where the bootstrap alone
  would choose −10, never the reverse. If the 4 h cap ends listening before the stop, and the check fails at −15,
  the parent's dated owner amendment applies. G1's test is unchanged: the paired 95% lower bound of
  candidate − h448 from the clustered percentile bootstrap (parent §7).
- **Bias.** This uses no arm output, so it cannot favour either arm. Stopping on a small SE slightly favours
  stopping after a run where h448's retention came out high. That makes candidate − h448 slightly harder to pass,
  which is the safe direction for a ship guard. The p̃ floor and the 30 floor limit it. About five looks are expected, but that is a
  planning estimate, not a cap.

## A4. #341 (G2, S4, X1): the margin follows the number of sites recorded

- **The site list.** The 200-site `mid_word` extension is committed before any extension site is recorded:
  `tools/tadabur/deliberate_takes/sites.jsonl`, 210 rows (task sites-extend, commit `616a1b6f`, SHA-256
  `a60d315c428d1f29f1a83ab10b0a32a802f618f42371d871966a427df5ac69e5`, which the freeze re-pins as merged). It is
  defined as follows:
  - rows 1–110 are the committed list, byte for byte: 100 `mid_word`, then 10 `final_wasl`;
  - rows 111–207 are `mid_word` sites 101–197: the original draw (same salt, same salted rank, cap 5 per surah)
    continued until no surah can take another;
  - rows 208–210 are `mid_word` sites 198–200: the next sites in the same salted rank at a cap of 6 per surah.
  The canonical selector at cap 5 yields only 197 sites, so the last three seats need the raised cap. They matter
  only if more than 197 sites are recorded. `final_wasl` stays at 10.
- **Recording.** Recording proceeds in file order and may stop at any whole site with **n ≥ 100** `mid_word` sites
  (both takes kept).
- **Margin.** G2's margin is mechanical, from the parent's own planning value: 40 discordant sites per 100, and
  P(pass | no change) = Φ(3.0 − 1.96) = 0.85, rounded up to 5 pts. That gives **−20 pts for 100 ≤ n < 160 and
  −15 pts for n ≥ 160**. As a check, 3.0 × √(0.40 / n) = 0.190 at n = 100, 0.1505 at n = 159 and 0.150 at n = 160.
- **S4, X1 and the freeze.** S4 stays ⌊0.05 × n⌋. X1's k is computed on the same n. The freeze records n.
- **Effect.** The owner's chosen −15 needs **60 more sites**, not 100 (≈ 30 minutes, not 50).

## A5. Timing: the sittings run during training

The parent §6 requires the freeze before any arm is *decoded* on an evaluation set, not before training. #381 and
#341 may continue while the timings and both arms train.

**When the freeze is committed.** All three of these must hold:
1. both sittings have stopped (A3, A4);
2. every input the parent §6 records exists, including both arm keepers (final-step EMA weights, parent §2) by
   SHA-256;
3. no arm has yet been decoded on any evaluation audio (fresh.look, fresh.confirm.1, qdat, #340, #341, #381, or the
   A8 Ship A clips), and fresh.confirm.1 has not been opened.

If the sittings finish before the arms do, the freeze waits for the keepers.

A staged read (confirm.1 bars first, listening only if a row survives) is **not** adopted:
- h448 + dial rows pass the confirm.1 bars almost by construction (same model, fewer flags), and the dial-only option
  needs G1 and G2 anyway. Staging would almost never save the listening.
- It would also open confirm.1 before the freeze, against the parent's acceptance criteria.

G7 (≈ 1 h, after the verdict) is unchanged. It runs only on a row that would ship.

## A6. Two clarifications of the parent's wording (no bar changes)

- **G3 sign.** m₃ is the **nonnegative margin** of the §5.2 row: m₃ = (h448 commit rate − base commit rate, on
  fresh.look gating) + 3.6 × SE₃, planning ≈ +0.5 pt. The bar is: the paired 95% lower bound of (candidate − h448) is
  **≥ −m₃**. Owner choice 9's "about −0.5 pt" names the resulting floor −m₃, not m₃.
- **H5 outcomes.** On G8's measure, candidate − h448: **improved** when the paired 95% upper bound is < 0; **worse** when
  the lower bound is > 0; otherwise **inconclusive**. This is owner choice 8's three-outcome rule. H5 stays reported and
  is not a ship gate.

## A7. What does not change

Every bar, margin rule, set and statistic of the parent is unchanged, except for:
- G1's listening target and the SE its margin choice uses (A3);
- G2's margin as a function of n, on the site list A4 defines (A4);
- the reported line A8.

## A8. Ship A known-truth line (reported, never a gate)

- **Sites.** Start from the answered rows of `tools/tadabur/ship_a/worklist.jsonl` (SHA-256
  `097181fd5d56316c057c5f615812e262ab73bcf4a788d6f5e75ef67cd3576bb0`) with the owner's verdicts in
  `tools/tadabur/listening_session/verdicts.jsonl` (SHA-256
  `447ffc05633231f7f9d1ffcd404144445254344146fec5c856f92124d80c060d`). Remove:
  - the sites `tadabur.exclusions.current()` takes out;
  - `unclear` verdicts;
  - the sites on clips `exposure.unseen_violations` names.

  That leaves four lists. Each is fixed by the SHA-256 of its sorted site ids joined by newlines:
  - **heard a letter swap:** 45 sites, 44 clips (`0da76bdcdbb7da5fdb32252145f4b20b39f368c7c294f485c7714f19d22fc23f`);
  - **heard a shaddah not as prescribed:** 22 sites, 18 clips (`691dc4ef3cf9ea596e20e0ff714c61a55b236474aee6cbe976e376de406b3328`);
  - **heard the mushaf letter:** 364 sites (`05bc1986fae6fc54b20d30ef29085e51cd203e35222818854ae3b75498bc486d`), 142 of them ط where h448 committed ق;
  - **heard the shaddah as prescribed:** 42 sites (`da48d572eac3fa090e936b5fd0d822f13c18b4d60f59f4f970c82b1f197f2eb5`).

  The four counts and digests were recomputed by this procedure when this text was committed (2026-12-23).
- **Engine.** `training.site_outcomes` runs on each model's decode of the staged clip. Clips are decoded the way
  Ship A's mining decoded h448 (`tadabur.pool_stream`, b = 0, fp32). The 44-class arm's sukun tokens are removed
  first. This is decode level, not Muraja's grading.
- **Statistic.** For each model (base, h448, control, labels+sukun), count on each list, unweighted:
  - F: the model commits something other than the mushaf;
  - A: the model commits what the owner heard.

  For the two trained arms, also report the paired discordant counts. Show the counts by selector (h448-drawn,
  base-only, P3.5), and show shards 0–19 apart. Those shards are the source of h448's init-calibration and
  validation windows (`exposure/h448.init_validation.shards.json`, membership uncertain). That exposure is shared by
  h448 and both arms, so it cannot favour an arm; it is stated beside every number.
- **Check.** At the 443 of the 473 sites with a committed h448 result (`ship_a/sites.jsonl`, `h448_committed`), h448's
  decode must reproduce it. The other 30 sites (15 base-only, 15 P3.5) have no committed h448 result: they stay in the
  lists, are decoded in the same run, and are shown apart, marked "h448 not checked against a committed result". The
  line is not reported if the check fails, or if a clip cannot be restaged with its committed checksum. Nothing is
  substituted.
- **Reading.** Only two things are interpretable: the control-versus-labels+sukun comparison and the absolute
  counts. Selection biases the baseline columns, differently per selector: h448-drawn sites exist because h448 erred there,
  base-only sites because base did, and P3.5 sites come from hand labels that need neither. No candidate − h448 or
  candidate − base difference is quoted. The audio is professional recitation and says nothing about G1. The line
  cannot rescue or sink a row.
- **Order.** These clips join the freeze guard's list (#348): no arm is decoded on them before the freeze.
