## Parent

#333

## Status

**Signed by the owner on 2026-12-23** (signed draft SHA-256 `66517f716f1ef55690c5ed966a19a56e3b56d4ab029591506ee4ff710cfda63e`; drafted by architect r17–r21 with principal r8 and r9 folded in). Everything below is fixed **before any trained arm
is decoded on any evaluation set**. Values marked **[owner 2026-12-23]** were set by that signature.
On signature, this body is committed verbatim as `docs/clean-tlog-preregistration.md` and frozen. Changes after
that go in a new dated amendment that cites the parent's SHA. Nothing is edited in place.

Repository state cited: `main` @ `81b785bf`. No step before the signature needs a GPU.

**Owner choices (signed 2026-12-23):**
1. G1 / G2 margins against listening and recording time (§5.2): **G1 −15 pts with ~60 confirmed mistakes;
   G2 −15 pts with 200 recorded sites** (alternatives: G1 −10 near the 4 h cap; G2 −20 with the current 100 sites).
   **Chosen: as recommended.**
2. S2 demoted to reported-only (§8): **yes**. **Chosen: yes.**
3. The #380 tashkeel cell kept out of G1's bar and reported beside it (§5.2): **yes**. **Chosen: yes.**
4. The catch clause in the labels_sukun preference (§5.4 rule 2b): **yes, 5 pts**. **Chosen: yes, 5 pts.**
5. G8 (ط heard as ق) and G9 (wrong vowel) as no-worse-than-h448 vetoes sized by the freeze at
   P(pass | no change) = 0.95 (§5.2): **yes, both** (alternatives: 0.85 like the other margins; or reported only).
   On fresh.look h448 does both about 3× as often as base (§5.2 note), so these vetoes are a floor, not the goal.
   **Chosen: yes, both, at 0.95.**
6. Training length stays at the labelled walk, **≈ 15k steps, ≈ 6.7 GPU-h per arm**, with no longer control arm
   and no KL-only tail now (§2, §8): **yes** (alternative: control to the 12 GPU-h cap, ≈ 26,900 steps, +5.3 GPU-h,
   which breaks the paired comparison with labels_sukun and needs a skip-slice reader and an amendment).
   **Chosen: yes.**
7. No targeted ط↔ق labels, heavier wrong-vowel labels or haraka-weighted KL now (§8): **yes**. In most slots where
   only h448 hears a wrong vowel, base does not, so the KL toward base targets h448's excess directly. Labels act
   only where base itself is unsure (ADR 0014 §5). The launch check in §2 stops the launch if the control timing
   shows no movement on tlog harakat. A haraka-weighted KL is the planned follow-up for a residue. **Chosen: yes.**
8. H4 (wrong vowels) and H5 (ط→ق): **reported tests with three outcomes** (improved / worse / inconclusive), or
   **H4 required to ship** for trained arms (§5.1). Offered neutrally:
   - *Reported:* a model that passes everything else but leaves vowel swaps as they are still ships. It is no worse
     on vowels than h448 (G9) and better overall, and the owner can still decline to publish (rule 6).
   - *Required:* such a model is blocked, so the dial-only option or nothing ships. Vowel flags are then exactly
     h448's anyway, and the other gains are withheld. The dial cannot change H4, so the dial-only option would be
     exempt.
   - H5 cannot be required: it is underpowered.
   **Chosen: reported** (H4 and H5 are reported tests with three outcomes; neither is required to ship).
9. G3 margin (§5.2): **m₃ = base's commit gap + 3.6 × SE, about −0.5 pt** (the model may leave slots empty as often
   as the teacher, not more); alternative: **−2.0 pts**, which lets empty slots nearly triple. **Chosen: m₃.**
10. Rule 2(c) (§5.4): **yes**. If both arms are eligible, prefer labels_sukun only when its H4 reads improved, or
    when neither arm's does. **Chosen: yes.**
The other owner-set numbers are marked **[owner 2026-12-23]** in place; each is the value proposed in the signed draft.

## 1. What is decided already (inputs, cited)

| item | value | source |
|---|---|---|
| warm start | h448 `eadc3f75…aa7a` + sukun row, step-0 decode = h448 | #344, ADR 0014 |
| teacher | Muaalem @ `01a1ef9`, folded KL (sukun → blank) | #344 |
| label set | #342 `2026-12-07-full-r2`, manifest SHA-256 `55e1d9fc…967ad`; shards on NAS `labels/issue-342/2026-12-07-full-r2/` | #342 readout |
| arms | `control` (43-class, KL only) and `labels_sukun` (44-class). The `labels` arm is **dropped** (owner 2026-12-07) | `tools/training/arms/*.json` |
| shared mechanics | lr 5e-5, warmup 500, cooldown 3000, EMA 0.999, T = 2, non-blank weight 3, seed 9494, hop 2.56 s, batch tlog 24 + Tadabur 8, AdamW, clip 5, `exposure_use clean_tlog.training` (h448's 345 Tadabur shards) | arm files; architect r12 |
| sukun-head init | `SUKUN_MARGIN` = 8 nats below blank | #398 |
| truth-panel verdicts | #340, 120/120, `tools/tadabur/truth_panel/verdicts.jsonl` SHA-256 `6b682d06…b009` | #377 |
| deliberate-takes sites | #341, 110 sites (100 `mid_word`, 10 report-only `final_wasl`), `tools/tadabur/deliberate_takes/sites.jsonl` SHA-256 `0683bf79…bb4f` | #384 |
| look real-mistake draw | #380, 150 snips, base-only selection, `tools/tadabur/look_mistake/draw.json` SHA-256 `4f756818…e9`, `key.jsonl` SHA-256 `6821e054…ef62` | #380 |
| verdict slice | `fresh.confirm.1` gating, **5,428 items** (`tools/tadabur/tlog/fresh/meta.json`), sealed | fresh-slices amendment §4 |

**Method provenance (ADR-0013, ADR 0014).** No method choice here was selected using an excluded model's
results. Where a choice was borrowed, its origin is given in the table below. Evidence about model quality comes only from base and h448.

| choice | where and when decided | note |
|---|---|---|
| optimiser and schedule (batch 32, AdamW, lr 5e-5, warmup 500, WSD cooldown 3,000, EMA 0.999, T 2, non-blank 3, confirm 2, seed 9494) | `docs/augmentation-experiment.md` recipe, #94, 2026-10-16, an h448 continuation; lr 5e-5 is ADR-0010's warm-start rate | fixed before that experiment ran |
| `aug94-mixture-v2` | `docs/augmentation-experiment.md`, #94, 2026-10-15/16 | design fixed before any result. **No allowed evidence that it helps**; kept on design grounds (phone microphones and codecs); identical in both arms (disclosure 12) |
| tlog : Tadabur = 24 : 8 | `docs/consonant-round2-preregistration.md` recipe, owner 2026-10-28; PRD #333 (owner, 2026-11-28) | made before that round trained, but in the context of a lineage now excluded, so it is justified here on its own terms: tlog is the target domain, and a quarter of each batch from h448's own Tadabur shards anchors against forgetting. The exact ratio is a judgment call |
| steps | the labelled walk's length (§2) | a data boundary, not a quality choice |
| power formula (§6) | standard normal approximation for a one-sided 97.5% bound | not borrowed |

## 2. Training registration (#346)

- **`label_ce_weight` = 0.25 [owner 2026-12-21: option A].** It is the lowest tested weight that passes
  the R-b rail. This settles the split between architect r15 (fixed registered weight) and principal r7 (r13
  magnitude rule): **a fixed, pre-registered 0.25, not a magnitude rule.** The magnitude rule would have given 5
  (w = 1.0 run) or 3 (w = 0.25 run); it is reported only and retired.
- **`steps` = min over both arms of floor(0.9 × 149,543 / tlog rows per step)**, read from the **non-provisional**
  600-step timings. Both arms run the same number. Expected from the provisional timings: rows/step 8.95 / 8.94,
  caps 15,040 / 15,060, so **≈ 15,040 steps, ≈ 6.7 GPU-h per arm** (readout `2026-12-18-600` §2). That is inside
  the PRD's 4–12 GPU-h per arm. If the non-provisional cap projects outside 4–12 GPU-h, the launch stops and returns
  to the owner. The length is not extended past the walk, and there is no longer control arm or KL-only tail
  **[owner 2026-12-23]**. The run's own KL log says whether it was still learning (§8).
- **Verdict weights: the final step's EMA shadow** (decay 0.999). There is no "best" checkpoint and no selection on
  any training or validation metric (architect r12 Q3).
- **Single seed** (9494) per arm. Seed variance is not measured; see §8.
- **Launch preconditions,** re-checked on the non-provisional 600-step timings of both arms (same seed, weight
  0.25, logged steps 500–600, the window fixed on 2026-12-18):
  - validity: mean sukun CE < 1.0 nat;
  - **R-b (stop rail):** mean paired KL gap (labels_sukun − control) ≤ 0.05 and step-600 gap ≤ 0.08;
  - reported only: R-a (clipping, |g| ratio), blank-ratio gap; a non-blank agreement gap > 3 points triggers an
    architect review before launch.
  - **Haraka check (stop rail, control only):** control's tlog haraka agreement (§8, trainer metric) over logged
    steps 500–600 must be above its mean over logged steps 10–100, or its tlog wrong-haraka share below it. If
    neither moved the right way, the launch stops and returns to the owner, with a haraka-weighted KL (§8) as
    the candidate change. This is a sanity rail on noisy batch means: a pass does not show the vowel gap is
    closing, because part of any early rise is adaptation to augmentation.
  - If validity, R-b or the haraka check fails, **nothing launches and nothing is re-rolled**: no new seed, no
    other weight. It goes back to the owner.

## 3. Arms and decode

- Read in the verdict: **base**, **h448**, **control**, **labels_sukun**. No excluded model, no number from one,
  and no material barred by ADR-0013 appears anywhere (ADR-0013, ADR 0014).
- **Hypothesis wording (architect r13):** `labels_sukun` vs `control` tests the 44-class sukun head, sukun CE
  (≤ 2 gap frames per site, 143,534 sites) and blank CE in teacher-agree words, on top of the same KL. Substitution
  labels are present but negligible (2,732 of 1,431,705 CE frames, 0.19%), so **no change in haraka or soft-pair
  flags may be attributed to them.** The shared mechanism for h448's excess wrong vowels and ط→ق on tlog is the KL
  toward base, which makes well under half as many of each on fresh.look (§5.2 note). H4 and H5 test it in each arm. With the `labels` arm dropped, PRD user story 11's "labels" step has no arm
  and is untested.
- 44-class decode: two-step. Argmax over folded posteriors (letters and haraka equal to a 43-class decode); where
  blank wins, emit sukun when sigmoid(z_sukun − z_blank) > **τ_s = 0.5 [owner 2026-12-23]**. τ_s is not tuned. τ_s = 0.1 and
  0.9 are reported only, and neither may replace 0.5 after any arm is read.
- Grading: Muraja through `tools/muraja_harness`, at the Muraja commit **`18d300b4`** (the first with the
  `modelHearsSukun` flag). The freeze re-pins it by SHA (§6). A later commit is allowed only if #361 needs one, and
  then the substitution sizing and every base/h448 freeze input are re-run at it. 44-class models are graded with the flag **on** (sukun is graded,
  an empty slot is not); 43-class models with it **off** (today's grading). Control and h448 with the flag on
  are **reported** lines ("abstention without a sukun class"; see H2).
- Every model is decoded in streaming `checks` mode with shared features, as #338.
- Ungradable rows: rows naming no ayah or one of 55:17, 90:8–10, 106:1–4 (the phonetizer cannot read them,
  `tools/generate_phonemes.py:57`) are left out of
  every model alike, by key and reason. Any other exclusion refuses the run.

## 4. Confidence dial

- Margin m = log P(best free path) − log P(reference path) on folded 43-way posteriors against the sukun-stripped
  reference (#338). A flag is kept only when m > τ.
- **τ ∈ {2, 4, 8} nats [owner 2026-12-23],** plus τ = −∞ (no dial). On the fresh.look gating subset (phase 1) they keep
  90% / 81% / 62% of h448's strict flags and 86% / 78% / 64% of base's (frame: 91 / 83 / 65 and 87 / 79 / 66).
- The owner may replace these three values **once, at the freeze,** using only base and h448 results from #338
  phase 2 on fresh.look. That must happen before any arm is decoded on any evaluation set. If the replacement uses #381 catches,
  the h448 + dial rows' G1 is in-sample for that τ, and this is stated beside those rows.
- Dial rows are graded for all four models. h448 + dial is the "dial-only" ship option (PRD step 1).

## 5. Bars

**Ship candidate:** a trained arm at τ = −∞. **Dial rows:** the same bars, per τ. A row is **eligible** when the
headline and every guard and ceiling pass.

### 5.1 Headline (fresh.confirm.1 gating, read once)

| # | measure | bar |
|---|---|---|
| H1 | strict flags per page, candidate ÷ h448 (paired) | point **≤ 0.80** and paired 95% upper bound **< 1.00** **[owner 2026-12-23]** |
| H2 | attribution with the grading held fixed: labels_sukun ÷ control, both flag on; and the grading change alone, control flag on ÷ control flag off and h448 flag on ÷ h448 flag off | reported with intervals (user story 11) |
| H3 | the same, candidate ÷ base | reported |
| H4 | **secondary: fewer wrong vowels than h448** (G9's measure), candidate − h448 | **improved** when the paired 95% upper bound is < 0 **and** the net haraka error rate (wrong vowels + dropped or sukun-marked slots, per 1,000, §5.2 units) has a point difference ≤ 0; **worse** when the lower bound is > 0; otherwise **inconclusive**. An upper bound < 0 with a net point > 0 is reported as **traded for empty slots**. The share of the base−h448 gap closed is reported with its interval. Not a ship gate, except through rule 2(c) **[owner 2026-12-23]: reported (choice 8); rule 2(c) yes (choice 10)** |
| H5 | **secondary: fewer ط→ق than h448** (G8's measure) | as H4 without the net condition. It can read "improved" only near full convergence to base (§5.2 note). Anything else reads **inconclusive**, which is not a failure |

Flags on confirm.1 are an upper bound on false flags: it is mostly correct recitation and nobody listens to it
before the verdict (amendment §4).

**Where 0.80 sits** (fresh.look gating, strict): base is 0.546 × h448; h448 + dial is 0.812 at τ = 4 and 0.622 at
τ = 8. Of h448's 7,261 strict frame flags, 69.4% carry only `other_consonant` causes (consonant errors outside the
soft and target pairs) and 7.6% are tashkeel-only (principal r8; reproduced by architect r19 from the committed
`tools/tadabur/look_mistake/frame.jsonl.gz`; the freeze re-derives them at the pinned Muraja commit). The
tashkeel-only words hold both dropped vowels (reached by sukun and the flag-on grading) and wrong vowels (reached
by the KL toward base). Together the haraka side can give at most about 8% of H1, and the rest must come from the
KL moving h448's consonant flags toward base's. Wrong vowels inside consonant-flagged words do not change H1's
count. Target-pair flags (ذ↔ظ, س↔ش, ط↔ق) are 39 of h448's 4,417 gating strict flags (0.9%), so H1 cannot see a ط→ق
change: G8 and H5 do.

### 5.2 Guards (each must pass)

| # | measure | set | bar |
|---|---|---|---|
| G1 | real-mistake catch retention within the base-flagged set, HT-weighted over its cause cells, candidate − h448 | #380/#381 look mistakes (verdicts from #381) | paired 95% lower bound **≥ −10 pts** if the freeze's power check passes at −10, otherwise **≥ −15 pts**; if it fails at −15 too, the freeze stops for a dated owner amendment **[owner 2026-12-23]: listen to ~60 confirmed mistakes, expecting −15** |
| G2 | **net dropped-vowel catch, strict:** per site, (site word flagged on the dropped take) − (site word flagged on the correct take), by the engine's ratchet; candidate − h448 | #341 `mid_word` sites, both takes | paired 95% lower bound **≥ −20 pts** with 100 sites; **≥ −15 pts** if 200 sites are recorded before the freeze **[owner 2026-12-23]: record 200, −15** |
| G3 | **haraka commit-rate floor:** share of mushaf fatha/damma/kasra slots where the model commits a haraka, candidate − h448 (Muraja-exempt slots out) | fresh.confirm.1 gating | paired 95% lower bound **≥ −m₃**, m₃ = (h448 − base commit-rate gap on fresh.look gating) + 3.6 × SE₃, printed by the freeze. Planning: m₃ ≈ 0.5 pt, against h448's 1.1% of slots left empty. The model may abstain as often as the teacher, not more **[owner 2026-12-23]: m₃, not −2.0 pts (choice 9)** |
| G4 | shipped-default (balanced) flags per page | fresh.confirm.1 gating | candidate point **≤** h448's |
| G5 | lenient flags per page (user story 6) | fresh.confirm.1 gating | candidate point **≤** h448's |
| G6 | qdat all-cause false flags per 1,000 graded words, shipped default (the fallback's qdat consistency bar, holdout pre-registration item 8) | qdat, as round 2 (1,505 items) | paired 95% upper bound of candidate − h448 **≤ 3.0 × SE** (SE from base − h448 on qdat, printed in flags per 1,000 by the freeze, §6). It vetoes gross regressions; the point difference is reported |
| G8 | **ط heard as ق,** per 1,000 graded words with a mushaf ط: words whose kept strict grade lists a ط→ق mismatch (once per word; ق→ط reported apart), candidate − h448 | fresh.confirm.1 gating | paired 95% upper bound **≤ m₈ = 3.6 × SE₈** (P(pass \| no change) = 0.95; SE₈ from base − h448 on fresh.look gating, §6). Planning: m₈ ≈ 26 per 1,000 against h448's 39. **A gross-regression veto:** it blocks about half the time at 39 → 51 per 1,000 and almost always at 39 → 65. It cannot see smaller changes **[owner 2026-12-23]** |
| G9 | **wrong vowel,** per 1,000 eligible mushaf fatha/damma/kasra slots: slots the kept strict grade lists as a haraka heard as a *different* haraka (the six swaps pooled; slot = item, word, group index), on every graded word, candidate − h448. Sukun on a haraka slot is not counted (S1/S4) | fresh.confirm.1 gating | paired 95% upper bound **≤ m₉ = 3.6 × SE₉** (as G8). Planning: m₉ ≈ 1.4 per 1,000 against h448's 7.8 **[owner 2026-12-23]** |
| G7 | **catch-loss audit:** words h448 flags and the candidate does not; seeded sample of 100 (seed `clean-tlog-catch-loss-2026-12`), owner blind listen | fresh.look gating | share heard as a real mistake **≤ 20%** among decisive verdicts (Wilson 95% reported); **cannot certify** under 80 decisive |

G1's bar is computed over the consonant, shaddah, skipped and unrecorded cells. The tashkeel cell (3 draws,
weight 196) is reported beside it: one confirmed word there would carry about 11% of the weight **[owner 2026-12-23]:
yes**.

G2: raw dropped-take catch, the balanced-mode figures and the share of catches that are a tashkeel error at the
site are reported per model. Lenient is not reported: it flags neither an empty slot nor a sukun on a haraka slot
(`parity_fixtures.json` `missing_haraka`; `sukun_parity_fixtures.json` `sukun_heard_on_haraka_slot`).

G7 runs only on the row that would ship, after every other bar is read (§5.4 rule 3). Its sample excludes words
already heard in #340 and #381.

G8 and G9 are vetoes on h448's two weak spots; H4 and H5 (§5.1) test whether they improve. The direct counts
(fresh.look gating, Muraja `028bc51`, strict, each model over its own graded words; `.orch/tasks/swap-sizing/probe.md`,
to be committed as `docs/substitution-sizing.md`):

| measure | base | h448 | h448-only / base-only |
|---|---:|---:|---:|
| ط→ق words per 1,000 ط-words | 15.5 (7 / 452) | **39.4** (16 / 406) | 14 / 5 words |
| ق→ط | 0 / 2,206 | 0 / 2,086 | — |
| wrong vowel per 1,000 slots (six swaps pooled) | 2.6 (172 / 66,403) | **7.8** (490 / 62,547) | 428 / 110 slots |
| dropped haraka per 1,000 slots (Muraja-graded) | **13.6** (906 / 66,403) | 11.1 (695 / 62,547) | — |

All six vowel swaps are more frequent in h448, and all 16 of its ط-word target-pair flags are ط→ق. These are graded
against the mushaf, and nobody has listened to them. At 90 ط↔ق sites where h448 swapped on professional
recitation and base did not (Tadabur, selected; `docs/carrier-windowing.md`, `docs/ship-a-sizing.md`), the owner heard
the mushaf letter at 89. Nobody has listened on tlog. The Tadabur per-slot rates (`docs/haraka-gap-tables.md`, base ≈
h448, about 0.1%) do **not** transfer to tlog.

**Planning power** (Poisson, design effect 1.5 for vowels; the freeze replaces these with the clustered bootstrap):
SE₉ ≈ 0.39 per 1,000 on confirm.1, so H4 reads improved with 80% probability once the candidate closes about 21%
of the 5.2-per-1,000 base−h448 gap. SE₈ ≈ 7 per 1,000, so H5 does so only at about 85% closure. More data does not
fix H5: pooling fresh.look or confirm.2 lowers SE₈ only to 5–6 (principal r9 §3), and confirm.2 stays held.

**Units and slots.**
- G3, G8, G9, H4 and H5 are computed on words graded by **both** the candidate and h448, paired through one shared
  surah-cluster draw. Each model's own-set rate and its graded-word coverage are reported (§8). (On the look frame,
  base grades 37,370 words, h448 34,981, and both 34,427.)
- For 44-class rows, G3, the drop rates and H4's net term come from a flag-off re-grade of the same decode with
  sukun stripped (which equals the 43-class decode, PRD user story 24), where an empty or sukun-marked slot is
  listed as a drop. With the flag on, Muraja lists no error for an empty slot (`sukun_parity_fixtures.json`,
  `sukun_empty_slot`).
- **Muraja-exempt slots:** the harness emits no error at an exempt slot (`QuranFollowAlong+WordScoring.swift` at
  `028bc51`): a wrong haraka is exempt only on the final consonant of a waqf word (ayah end, a waqf sign, or the
  transcription end), and a dropped one also on و ا ء ي. Denominators drop the same slots:
  - G9 drops the final-consonant slot of ayah-final words, words with a waqf sign, and each item's last graded word;
  - G3 and the drop rates also drop و ا ء ي carriers.
  - The residue that cannot be known offline (intermediate transcription ends, shaddah-group suppression) is the same
    for every model and is counted in the sizing where possible.

**Demotion** (decided now, applied at the freeze before any arm is read): a guard becomes reported-only if its m
exceeds h448's own fresh.look gating rate in the same unit (it could not stop a doubling), or if base and h448
differ on fewer than 10 words (G8) or slots (G9) there (its SE is not reliable). On the counts above, both stay
active. G3 (no more abstaining than the teacher), X2 (no text prior), G9 (no extra wrong vowels) and H4's net
condition (no trading wrong vowels for empty slots) are read together.

### 5.3 Hard ceilings (any breach fails the row)

| # | measure | set | ceiling |
|---|---|---|---|
| X1 | `followed_text`: dropped take decoded with the mushaf's haraka committed at the site | #341 dropped takes | candidate count **≤ h448's + k**, k = the smallest integer ≥ 3 with P(pass \| no true change) ≥ 0.85 by the exact sign test on the base-vs-h448 discordant count (§6) **[owner 2026-12-23]** |
| X2 | ambiguous-skeleton haraka accuracy (`training.minimal_pairs`: skeletons with more than one vowelization; strongest text-only prior from `tlog.training.v2` references) | fresh.confirm.1 gating | candidate − h448 **≤ +1.0 pt** (point) **[owner 2026-12-23]**; the text-only prior's accuracy on the same words is reported |
| S1 | sukun where the mushaf has a haraka, the owner heard a haraka, and base or h448 left the slot empty | #340 panel (at most 94 sites; n counted at the freeze) | **at most ⌊0.10 × n⌋ items** (unweighted count) **[owner 2026-12-23]**; the HT-weighted rate and Wilson interval are reported |
| S3 | seen − unseen sukun rate at mushaf-sukun slots where base heard no mark; "seen" = the ayah has ≥ 1 labelled sukun site in #342 | fresh.confirm.1 gating | **≤ 5 pts** (point) **[owner 2026-12-23]** |
| S4 | false sukun on correct phone recitation: sukun emitted at the site | #341 `mid_word` correct takes (100 or 200) | **at most ⌊0.05 × n⌋ sites** (5 of 100, 10 of 200) **[owner 2026-12-23]** |

S1, S3 and S4 apply only to 44-class rows. If S1's population is under 20 items, or S3's unseen population under
200 slots, counted at the freeze from base and h448 only, that ceiling becomes reported-only. The freeze records
this.

S1 and S4 count a slot as sukun when the harness reports sukun as its heard mark. S4 passes reliably only below a
true rate of about 3%. The same event is a flag in strict and balanced, so H1 polices it at scale. (S2 moved to §8.)

### 5.4 Ship rule

1. A trained arm is **eligible** when its τ = −∞ row passes §5.1–5.3 (G7 aside).
2. If both arms are eligible, **labels_sukun is the shipping model** when (a) its H1 point is at most 1.05 ×
   control's (a ratio, not points) and (b) its G2 net-catch point is no more than 5 pts below control's
   **[owner 2026-12-23]: both**, and (c) H4 reads **improved** for labels_sukun, or for neither arm **[owner 2026-12-23]: yes
   (choice 10)**. Otherwise control is the shipping model, with no Muraja vocabulary change.
3. Dial: for the shipping model, take the largest registered τ whose row is eligible. G7 runs on that row. If G7
   fails, take the next smaller eligible τ of the same model and repeat G7 on a fresh seeded sample (seed suffix
   `-2`, then `-3`). If the τ = −∞ row fails G7, that model does not ship.
4. **The trained model ships only if the H1 point of its row from rule 3 is below that of every eligible
   h448 + dial row** (PRD #333 Solution 1: the dial is the bar every trained model must beat). Otherwise the best
   eligible h448 + dial row is the dial-only option. G7 applies to it as in rule 3, and no model is released.
5. If no trained arm is eligible, or the shipping model fails rule 3 or 4, the dial-only option is judged as in
   rule 4. If nothing is eligible, nothing ships and S5 (teacher LoRA) is considered.
6. Publishing stays the owner's call, with every reported line in view (S7, #349).

**Comparator and multiplicity.** Every row is compared with h448 at τ = −∞ under today's grading (flag off). The
dial only removes flags, so G3, G8, G9, X1, X2, S1, S3 and S4 are the same at every τ of an arm. H1 and G4–G6 can
only improve with τ, and G1 and G2 can only worsen. The displayed-flag versions of G8 and G9 (words still shown as
flagged at τ) are reported for dial rows. The selection is therefore one stopping τ per arm, and the chosen row
is the one nearest the catch margin. G7 on the chosen row is the backstop.

## 6. Freeze (CPU, before any arm is decoded on an evaluation set)

A committed `docs/clean-tlog-freeze.md`, written after the #341 and #381 sittings and before any arm checkpoint
is decoded on fresh.look, fresh.confirm.1, qdat, #340, #341 or #381 audio. It records:

- every input by SHA-256: this document, the slices, verdicts, takes provenance, Muraja commit, harness binary,
  `quran.db`, the two arm keepers;
- **SE projection** (fresh-slices amendment §6): the headline's paired SE from base and h448 on fresh.look gating,
  scaled to confirm.1's 5,428 items, with the same clustered bootstrap;
- **power rule** (the standard normal approximation for a one-sided bound): bounds are the 2.5th / 97.5th
  bootstrap percentiles, and for every bar with a margin P(pass | true difference 0) = Φ(margin / SE − 1.96) ≥ 0.85.
  SE sources:
  - G1: the SE of h448's retention (base's is 1 by construction on a base-selected set);
  - G2: a planning value of 40 discordant sites per 100, because base − h448 shares one mechanism and would
    understate the sukun arm's SE;
  - G3: the base − h448 paired SE;
  - G6: the margin is 3.0 × the base − h448 SE on qdat, printed in flags per 1,000;
  - X1: k by the exact sign test on the base-vs-h448 discordant count among the #341 dropped takes;
  - G8, G9 (and H4/H5's planning power): the base − h448 paired SE on fresh.look gating from the substitution
    sizing (below), at the grading pin (§3), scaled by √(2,828 / 5,428) (gating rows of look and confirm.1,
    `tlog/fresh/meta.json`). The margin is 3.6 × SE, and the demotion rule of §5.2 applies.
  - The freeze prints each bar's probability and their product. Remedies if a bar fails, chosen before any arm
    read: extend the #381 sitting (nested prefix, inside its 4 h cap), record more #341 sites (a committed
    nested-prefix extension of the site list), or a dated owner amendment. **No bar moves after an arm is read;**
- the τ replacement, if the owner takes it (§4);
- S1/S3 population counts (§5.3);
- the flag-cause split behind §5.1's anchor and disclosure 5 (other-consonant-only / tashkeel-only shares; words
  h448 flags and base does not), re-derived from the #378 look grades;
- **substitution sizing** (`docs/substitution-sizing.md` + `.json`; per-word rows in
  `tools/tadabur/substitution_sizing/`; CPU): base and h448 only, from the two committed `confidence_dial`
  manifests, at the grading pin, plus `028bc51` for a regression check against `look_mistake/frame.jsonl.gz`. It names
  every consonant substitution by direction and every haraka slot's error from the kept grade's error list on
  **every** graded word (that list holds tashkeel errors on consonant-flagged words too). It covers strict and
  shipped-default, gating and frame. A shipped-default word counts as flagged only when it is shown as not correct;
  forgiven substitutions are reported apart. It prints G8/G9's SEs, margins and demotion status, and the §8 per-pair
  and per-mark baselines.

Base and h448 decodes of the #341 takes are allowed before the freeze; they are baselines.

## 7. Statistics

- Clustered percentile bootstrap, B = 10,000, seed `clean-tlog-verdict-2026-12`, one shared draw per set (paired).
  - Clusters: tlog = surah; #341 = site (the correct and dropped takes of a site together); #340 and #381 =
    resampled within HT cell, with the cells' weights.
- `fresh.confirm.2` is **held** (amendment §6 default). It is not pooled.
- One read of confirm.1. Every number in §5 and §8 comes from that read.

## 8. Reported only (never a bar, never a τ input)

- **ADR-0011 §5 per-mark table:** commit rate and accuracy of committed marks per mark (fatha, damma, kasra, sukun,
  shaddah) and per pair. Correct recitation (confirm.1, #341 correct takes, #340) and real mistakes (#381, #341
  drops, #340 heard ≠ mushaf) are reported **separately, never pooled**. Mid-word sukun strata are reported apart
  from the 179 waqf-final sites, which Muraja exempts.
- **Flag changes by op class** (sub_haraka, sub_soft, omit_haraka, sukun, other), per arm vs h448 (architect r13).
- **Per-pair lines** (fresh.confirm.1 gating, strict and balanced, all four models, with intervals): each target
  pair (ط↔ق, ذ↔ظ, س↔ش) and soft pair in both directions per mushaf word carrying the letter; each of the six vowel
  swaps (fatha→damma … kasra→damma) per 1,000 slots of the expected mark; and the word-level shown counts. On the
  catch side, the #381 look mistakes whose cause is a target pair or a vowel swap.
- **Dropped harakat per 1,000 eligible slots, per mark** (Muraja-graded drops; G3's exempt slots out), all four
  models, strict and balanced. Base drops more than h448 on fresh.look (13.6 vs 11.1), so the KL toward base may
  trade wrong vowels for drops. The net haraka errors (drops + swaps) are reported too: base 16.2, h448 18.9 per
  1,000 on fresh.look.
- **Haraka agreement on tlog (training-side):** the share of tlog frames whose teacher argmax is a haraka where the
  student's argmax matches it, and where it is a different haraka. Logged by the trainer from the non-provisional
  timings on, per arm. It is a running held-out estimate because rows are read once. It never selects weights.
- **Residue triggers** (never a bar): a residue is when the shipping row has closed less than half of the base−h448
  gap (point estimate) on G8's or G9's measure. Either opens a follow-up issue.
- **Planned follow-up for a vowel residue:** a KL weight on frames whose teacher argmax is a haraka (the frame
  weights already come from the teacher's argmax, `tools/training/distill_loss.py:92-118`), in a new pre-registered
  run. It needs no labels and no ADR change. Cost: a small PR, new 600-step timings for both arms (≈ 0.6 GPU-h), an
  R-b re-check, then up to 13.4 GPU-h. A ط↔ق label fix would need an owner-approved ADR 0014 amendment, because ط↔ق
  is outside the soft pairs the labeller may label.
- **Graded-word coverage** per model, and H1 per 1,000 graded words beside H1 per page (an ungraded word carries no
  flag).
- **Not tested:** whether a really changed vowel is still caught (PRD user story 4). The #380 tashkeel cell has 3
  draws and is outside G1.
- **Still learning?** Each arm's `kl_tlog`, as a mean over the two 1,500-step windows that end where the cooldown starts (steps
  S−6,000…S−4,500 and S−4,500…S−3,000, S = registered steps), with the relative drop. A drop of 5% or more is "still falling".
  The run reads each tlog row once, so this is a running held-out estimate. It never selects weights. If no arm is
  eligible because H1 failed and control was still falling, the next step is a dated amendment for a KL-only
  continuation of control past the walk (≈ 2.2 GPU-h per 5k steps). Nothing is run before that amendment.
- **The 7 #379 plant/decoy pairs:** per arm, whether the flag or margin moves from the decoy to the plant. Never
  pooled (decision 2026-12-07). Disclosed: their source recordings are from `planted_edit.train`, which very likely
  lies in h448-seen shards (inferred, not checked). Plant and decoy audio never entered any stream.
- **S2 (demoted from a ceiling [owner 2026-12-23]):** P(sukun | mushaf sukun, base heard a haraka) on
  fresh.confirm.1, with its ratio to P(sukun | mushaf sukun, base heard no mark). It is not a bar. Where base hears a
  haraka on a sukun letter the reciter may still have said sukun (on the #340 panel the owner heard sukun at all
  10 mushaf-sukun sites), so a high value does not separate a text prior from a correct sukun. A slot counts as
  sukun when the harness reports sukun as its heard mark. S3 and X1 are the text-prior tests.
- `final_wasl` takes (10 sites), the `none` stratum of #380 (miss bound only), confirm.1 frame and reported
  strata, τ_s = 0.1 and 0.9, and control and h448 with the sukun flag on.
- **Training dose-response (600-step provisional timings, logged steps 500–600; readout `2026-12-18-600`):**

  | weight | validity (sukun CE) | mean KL gap | step-600 gap | R-b | non-blank agreement gap |
  |---:|---|---:|---:|:---:|---:|
  | 1.0 | PASS (0.270) | 0.1085 | 0.1174 | FAIL | −4.59 pts |
  | 0.5 | PASS (0.299) | 0.0623 | 0.0528 | FAIL | −2.66 pts |
  | **0.25** | PASS (0.346) | **0.0279** | **0.0204** | PASS | −1.36 pts |

## 9. Disclosures

1. **R-b is a proxy.** The KL gap is measured against the teacher's T = 2 soft targets. Hard blank CE sharpens blank
   frames and raises that KL whether or not a decoded mark changes. The 0.05 bar was a sanity number, not tied to a
   decode outcome. The harm bars that matter are G3 (haraka commit floor) and the per-mark numbers.
2. **The label CE moves the whole model a little.** At w = 1.0 and 0.5 the gap was flat over steps 300–600 and
   showed on unlabelled Tadabur windows too (+20% / +11% KL). It is a steady cost that scales with the weight, not
   a start-up transient. At 0.25 the measured cost is a mean gap of 0.028 and −1.4 pts of non-blank agreement.
3. **Sukun learning barely depends on the weight** (sukun CE 0.27 / 0.30 / 0.35 at 1.0 / 0.5 / 0.25).
4. **Init transient (margin 8, w = 0.25):** sukun CE sits at ≈ 8 nats (the margin) for the first ~150 steps and
   first falls below 1 nat at step 240, inside the 500-step warmup. No logged step was clipped through step 300.
   The KL gap by 100-step window: 0.004, 0.015, 0.042, 0.029, 0.021, 0.028. That is about 1.6% of a 15k-step run.
   Margin 30 (the first 200-step timing) saturated and is void.
5. **Selection of labelled words.** 48.3% of walk rows carry labels: the identifiable, teacher-placeable half.
   37.5% of words are ineligible and train on KL only; they hold most of the teacher's deviations (52.6% of their
   `other` ops are deletions, very likely madd-length conventions, not established). The **labels** do not reach
   these words. The KL toward base can: h448 flags 4,454 look words that base does not, 3,336 of them
   other-consonant-only (principal r8; reproduced by architect r19 from the committed frame; re-derived at the freeze). H1 depends on that, and it is the control arm's
   mechanism as much as labels_sukun's.
6. **Teacher errors the arms cannot reach.** On the #340 panel the teacher's errors are consonant misreadings and
   run-length differences, not harakat: 0 of 29 teacher-wrong words are label-eligible. Neither the dial nor the
   labels reach them.
7. 29% of the unsure words' substitution ops carry no frame, because a training window heard blank or a third class
   there; mapping loss 0 (owner waived the h2 rail).
8. Single seed; one speaker for #341 (the owner); the owner's soft pairs (س/ص/ث) are noisier by ear.
9. Fresh-slices amendment §8: clip-level split, so the same users are possible on both sides; the slices may
   overlap a third-party tlog hold-out, which is never consulted; the eligible universe excludes the 149,543
   walk-consumed rows.
10. The Tadabur side streams h448's own 345 shards under a new use `clean_tlog.training`, so no Tadabur recording
    is new to the model.
11. The `labels` arm is dropped, so PRD user story 11 is only partly answered.
12. **Augmentation differs from h448.** The arms train with `aug94-mixture-v2`, and h448 did not (ADR-0010 recipe). No
    allowed evidence says the augmentation helps. It is the same in both arms, so it cannot bias labels_sukun vs
    control, but it is one more way each arm differs from h448.
13. **Only the KL targets ط→ق.** The labeller marks any word with a consonant substitution outside the soft pairs
    `ineligible` (`tools/training/tlog_labeller.py:14`), so ط↔ق words train on KL only. The KL target (base) makes
    39% as many ط→ق flags as h448 on fresh.look (§5.2 note). Base makes the same error on tlog (15.5 per 1,000
    ط-words), so the KL can only pull toward base's level. On professional recitation the error is concentrated
    in zero-left-context windows (`docs/carrier-windowing.md`, Tadabur pool; not measured on tlog). G8 is a
    gross-regression veto and H5 an underpowered test.
14. **Wrong vowels against dropped vowels.** On fresh.look h448 hears a different haraka 3× as often as base
    (7.8 vs 2.6 per 1,000 slots) but drops fewer (11.1 vs 13.6). The KL toward base may trade one for the other. The
    net favours base (16.2 vs 18.9 per 1,000). For the 44-class arm graded with the flag on, an empty slot is not
    graded, so extra drops cost no flags there, and nothing in H1 sees the trade. For control and h448 + dial they
    do, and H1 nets them. G3 (margin ≈ base's 0.25-pt gap plus sampling room) lets the model abstain as often as
    the teacher, not more. G2 sees a false drop only for flag-off rows, and only at the #341 sites. For the 44-class
    arm the guard is G3, and H4's net condition reports the trade. These counts are against the mushaf; nobody has
    listened to them.
15. **r19 error, corrected.** The architect r19 draft called vowel swaps "rare for both models" from Tadabur rates.
    The direct tlog counts (§5.2 note) show the owner's concern was right on both ط→ق and wrong vowels.

## Acceptance criteria

- [x] Owner signed this body on 2026-12-23, including every owner-set value (marked **[owner 2026-12-23]**).
- [ ] Committed verbatim as `docs/clean-tlog-preregistration.md` before the #346 launch.
- [ ] Freeze (§6) committed before any arm is decoded on an evaluation set and before fresh.confirm.1 is opened.

## Blocked by

- Signature: none open (#342 labels, #380 draw, #341 site list and the 600-step timings are committed).
- Freeze (§6): #381 sitting (to the confirmed count the owner chose), #341 recordings (100 or 200 sites),
  #338 phase 2 (only if the owner takes the τ replacement), the substitution sizing (CPU, Mac, Muraja harness).
- #348 reads: #346 arms trained, #361 (44-class eval consumers), the freeze.
