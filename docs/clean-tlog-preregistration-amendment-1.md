# Amendment to the clean-tlog pre-registration (#345): listening reuse and stopping rules, 2026-12-23

**Parent:** the owner-signed #345 text, SHA-256 `66517f716f1ef55690c5ed966a19a56e3b56d4ab029591506ee4ff710cfda63e`
(`.orch/topics/clean-tlog/345-signed-2026-12-23.md`). It is committed with every owner value resolved as
`docs/clean-tlog-preregistration.md` (`345-final.md`, SHA-256 `b76f0b1b10128c2f87c4762a0b50ed76eaa00edba21a7e3b1203a5bc553f6615`).
**Status:** approved by the owner on 2026-12-23 ("Ammendment approved"), before any arm checkpoint was trained or
decoded. The approval answered a request that named the A3 and A4 changes; A6 restates signed choices 8 and 9 and
changes no bar. Drafted by architect r22; A6 comes from the review of the parent. It changes nothing about training.

## A1. No earlier listening replaces #381 or #341 (record only, no rule change)

| set | selected by | date | corpus | confirmed real mistakes | usable for a bar? |
|---|---|---|---|---:|---|
| `listening_session` (Ship A, 743) | h448 / base swaps | 2026-10-08/11 | Tadabur, professional | very few (owner heard the mushaf letter at most sites; word sample 155 correct / 1 mistake) | **no**: wrong domain, and almost no real mistakes |
| `tarteel_excess` (100) | h448 flags that base passes | 2026-10-21 | Tarteel v1 app users | 0 (97 correct, 3 unclear) | **no**: no mistakes. It may be reported as context: h448's excess flags were heard as correct recitation |
| `tlog/audit` (150) | ayah-identification strata | 2026-10-28 | tlog | none (clip-level ayah verdicts) | **no**: it answers a different question |
| `consonant2_readout/catch_loss` (150) | **C95 vs the #178 candidate** flags | 2026-10-30 | tlog (old look tranche) | 11 | **no**: the sample is defined by excluded models' outputs (see A2) |
| `consonant3_readout/catch_loss` (150) | **C95, r3 and a reference** flags | 2026-11-17 | tlog (old look tranche) | 22 | **no**: as above |
| `truth_panel` (#340, 120) | base (teacher-flagged / passed / random) | 2026-12 | fresh.look | ≈ 1 (110 of 120 are mark questions) | already used by S1 and reported lines. Too few word mistakes for G1 |
| `planted_edits` (232), `plant_v2` (40) | base-timed synthetic crops | 2026-12-06/07 | Tadabur `planted_edit.train` | synthetic, failed admission | **no**: not real mistakes. The 7 #379 pairs stay reported only |
| `eval_fixtures` (31) | Tadabur re-read screen | 2026-10 | Tadabur | 0 (clip-level clean / non-Hafs) | **no** |

None of these sets is in either arm's training stream, except that the plants come from h448-seen shards (disclosed
in the parent §8). Pooling any of them into G1 would also change its estimand: G1 is catch retention among *tlog
real mistakes that base flags*, HT-weighted by #380's base-only draw. Another selector, domain or weight cannot be
merged into that frame.

## A2. Why the two catch-loss sets are not used (record only)

The reason is statistical. Their worklists were drawn by strata defined by other models' grades (`key.jsonl` fields
`c95`, `candidate`, `stratum` ∈ {removed, added}), with inclusion probabilities computed from those grades. G1 estimates
catch retention among tlog real mistakes that *base* flags, weighted by #380's base-only draw. A sample selected by
other models' disagreements has a different estimand, and its weights cannot be converted to G1's.
- The parent §3 also admits no number from an excluded model, and these sets' weights are such numbers.
- The owner's verdicts and our audio are the owner's own, not model outputs; this section makes no licence claim
  against them. The round-2 set was drawn on 2026-10-30, before the third-party comparison of #245.

## A3. #381 (G1): stop when the power check passes (replaces "listen to ~60 confirmed mistakes")

- The owner continues the #381 page in its served order: first the pilot's remaining snips, then nested-prefix
  extensions (`look_mistake_build allocation --total N --previous <frozen allocation.json>`), each **committed before
  any of its snips is served**, in blocks of about 45 snips (≈ 15 minutes).
- At the end of the pilot and of each block, the freeze tooling computes G1's power check from base's and h448's
  grades and the owner's verdicts only; no arm is decoded. P = Φ(15 / SE − 1.96), where SE is the larger of:
  - the clustered-bootstrap SE of h448's retention (parent §6);
  - the binomial SE at p̃ = (x + 1) / (n + 2), with x of the n confirmed mistakes retained by h448 (so an early
    "h448 catches everything" cannot give SE = 0).
- **Listening stops** at the first block boundary with P ≥ 0.85 at −15 **and** at least 30 confirmed mistakes. The
  −10 / −15 / owner-amendment rule of the parent G1 row then applies unchanged at the freeze. The 4 h cap stays.
- This uses no arm output, so it cannot favour either arm.

## A4. #341 (G2, S4, X1): the margin follows the number of sites recorded

- The 200-site nested-prefix extension list is committed now (or as already committed). Recording proceeds in its
  order and may stop at any whole site **n ≥ 100** `mid_word` sites (both takes kept).
- G2's margin is mechanical, from the parent's own planning value (40 discordant per 100, P(pass | no change) =
  Φ(3.0 − 1.96) = 0.85), rounded up to 5 pts: **−20 pts for 100 ≤ n < 160; −15 pts for n ≥ 160**. S4 stays
  ⌊0.05 × n⌋. X1's k is computed on the same n. The freeze records n.
- So the owner's chosen −15 needs **60 more sites**, not 100 (≈ 30 minutes, not 50).

## A5. Timing: the sittings run during training

The parent §6 requires the freeze before any arm is *decoded* on an evaluation set, not before training. #381 and
#341 may continue while the timings and both arms train. The freeze is committed when both stop (A3, A4) and before
the first arm decode.
- A staged read (confirm.1 bars first, listening only if a row survives) is **not** adopted. h448 + dial rows pass
  the confirm.1 bars almost by construction (same model, fewer flags), and the dial-only option needs G1 and G2
  anyway. Staging would almost never save the listening, and it would open confirm.1 before the freeze, against
  the parent's acceptance criteria.
- G7 (≈ 1 h, after the verdict) is unchanged. It runs only on a row that would ship.

## A6. Two clarifications of the parent's wording (no bar changes)

- **G3 sign.** m₃ is the **nonnegative margin** of the §5.2 row: m₃ = (h448 commit rate − base commit rate, on
  fresh.look gating) + 3.6 × SE₃, planning ≈ +0.5 pt. The bar is: the paired 95% lower bound of (candidate − h448) is
  **≥ −m₃**. Owner choice 9's "about −0.5 pt" names the resulting floor −m₃, not m₃.
- **H5 outcomes.** On G8's measure, candidate − h448: **improved** when the paired 95% upper bound is < 0; **worse** when
  the lower bound is > 0; otherwise **inconclusive**. This is owner choice 8's three-outcome rule. H5 stays reported and
  is not a ship gate.

## A7. What does not change

Every bar, margin rule, set and statistic of the parent other than G1's listening target (A3) and G2's margin as a
function of n (A4).
