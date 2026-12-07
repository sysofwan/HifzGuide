# Decision 2026-12-07: the 7 admitted #379 pairs stay as a reported-only probe

**Status: owner decision, 2026-12-07.** It changes no gate, no frozen document and no prior
use ruling. It records the one use the owner kept out of the #379 pilot after principal r2
(`.orch/topics/plant-edits/principal-r2-report.md`) weighed the naturalness failures against
the FAIL and the small within-pair diagnostic.

## What is decided

- **The #379 FAIL stands as registered.** Plants are **not** a catch source and **not**
  training material (the gate-governed uses). No further plant generation, no further owner
  listening, no re-run of the gate.
- **The 7 admitted plant/decoy pairs are kept as a reported-only probe line** in the #338
  phase-2 and #345 readouts: for each arm and each pair, report whether its flag or margin
  moves from the decoy to the plant. It is a **diagnostic**, reported per arm and never
  pooled:
  - never a bar, threshold or pass/fail line;
  - never an input to choosing τ (or any other operating point);
  - never training, tuning or evaluation material, and never a pool of negatives.
- The probe is the **7 pairs**, not "the 14 admitted plants": the within-pair contrast is the
  only thing the plants add. A one-sided plant line would add nothing a bar could rest on.

## What must be disclosed beside the probe line

- 12 of the 14 admitted plants still retain voicing after the cut (median 6.65 pitch periods,
  696 samples ≈ 44 ms; only 2 read 0 at the instrument's 28.5 ms floor). The bases are "very
  short vowel" renders that a listener hears as sukun, not silence.
- The base teacher's decode could not place the carrier on 3 of those 14 plants (and on 8 of
  all 20), direct evidence that a splice at the site changes what the model does there.
- Naturalness is high in both pilots, but they are not a same-material comparison: v1 judged
  100 recordings from 79 reciters (all eval) and v2 judged 20 recordings from 14 reciters (all
  train), with **no recording and no reciter in common**. Raw owner answers: v1 heard **6/232**
  items unnatural (4 plants, 2 decoys; judged crops span 40–80 ms for plants and 14.125–40.5 ms
  for decoys), v2 heard **11/40** (4 plants, 7 decoys; whole-vowel and half-vowel cuts). This
  decision records the counts and does not claim which cut caused the difference.
- **Seven** of the 13 rejected v2 pairs failed only on the decoy: six on an unnatural decoy,
  one on a wrong-mark decoy.

## The pre-registered gate this decision follows

Frozen pre-registration (nothing in it is edited): pass when **plant admission ≥ 14/20,
pair admission ≥ 12/20 and ≤ 2 items are heard as unnatural**. Its measured result is
**plants 14/20, pairs 7/20, unnatural 11 → FAIL** (`readout.json`, `verdicts.jsonl`).

Cited by digest:

- the pre-registration as written in the #379 issue body:
  `sha256 1483dc8fb2e7bb2600f0c55ce4931a41804333a99b6da5a38af12e3ccb6e7814`
  (`gh issue view 379 --repo sysofwan/HifzGuide --json body -q .body | sha256sum`);
- the repository's frozen copy of the gate at the code-freeze commit
  `1c96cbf6e90f5e3b1cd5968850f1f26faa9fae0b`: `tools/tadabur/plant_v2/README.md`,
  git blob `e4e2ecb39f7d803bee4eadbf29e3bf93ae2dba7c`,
  `sha256 b520b6266cd4420a4ff95d2416ba3a9a44f9af49a806070faf0575aafbfca36a`.

The gate's frozen documents are not amended by this decision; a change to them would need a
new dated pre-registration.

## The 7 admitted pairs

Each pair is one plant (`:edit`) and its decoy (`:decoy`), byte-equal left of the join and
differing only in how much vowel the crop removes. `source sha256` is the staged recording
both items come from; the two render checksums are the files the owner heard (in the NAS and
Mac backups under `plant-v2-pilot-2026-12/`).

| pair id | reciter | ayah | haraka | source audio sha256 | plant render sha256 | decoy render sha256 |
|---|---|---|---|---|---|---|
| `vowel_run:tadabur_spk0050_S22_A96_c8d094ce_000014.wav:65` | 50 | 23:96 | kasra | `4267174295db956f8003e4c6592805e8c75585e2d40ccd6859c970d4a79820c1` | `380137c53784d50919e63ce0389fd4c015ae33cacc9b4e01d2cb614afb3aab1d` | `5607035eca94afacb000c5e21059e8828a5ba3f0c8e9cb5213f168b3f68aac1b` |
| `vowel_run:tadabur_spk0142_S38_A60_5f3a96f8_000001.wav:118` | 142 | 39:60 | fatha | `edb2be959a6889c9b2e0336712cc78b9b01e9b558731da135d6cc7fa5c540ba6` | `7f37e8a25c680f176f32e6fe63dfdc1f4b96f7ef788e764c3e29473e4029193d` | `a6a29d199145f27cc3d0348edb608b8c5694b03cc0c2de9016419345ea88716e` |
| `vowel_run:tadabur_spk0389_S1_A272_20765fdb_000008.wav:111` | 389 | 2:272 | kasra | `3567149e0d23a4e09dc89a818bb2630b77bfa5009323459ba447a82b2bbd90c5` | `61442feef375800058138ac49bb4bd7c1b7d46dc0c0968ab8edea7b57a489a68` | `81bb11f7eeedf24cbccb01174bb9eec8cf1d8a692e252a9357836e78fdad8eaf` |
| `vowel_run:tadabur_spk0424_S3_A50_2a303c4c_000002.wav:50` | 424 | 4:50 | fatha | `0092507c8cc3d05cb91fd81ba486d0e2a604675f4f9baf7656bbb667a41bc606` | `fdd9c6f475f963781cad3c949cfbd707846f52b5b73b0aac54d87d15d0574652` | `4c9c8f52a879bea83c61b968208bbf959f8dfe69afbed1ea76e7a35e85d70244` |
| `vowel_run:tadabur_spk0536_S26_A22_1cb12912_000014.wav:4` | 536 | 27:22 | fatha | `bd31a459092bd2e591b6831f2a1d461bd683d47ef77e25b8086718fef957d724` | `5c3c72efece275f1e83b6297f7c36412f9df7c381f4e8946b207833d45e6fb21` | `3898b52a668304d297b1d6d67f9007d962fc970a41fdd7f1593910ea8e40347b` |
| `vowel_run:tadabur_spk0635_S49_A30_6f25bded_000002.wav:45` | 635 | 50:30 | fatha | `18e1f1cf0074b4c918b577b708a935a93d9a237f2ca2590fad63958c42a2c0d0` | `e9e2f402854a4fc5f78123fa85d260719a426b2736c0d46cc1fb2120402ed5d0` | `d2d03606db74f0b99472905c75ad947da86c4ad620ec79ca96ec152c11e3958f` |
| `vowel_run:tadabur_spk0687_S2_A55_0f1c4fd0_000000.wav:223` | 687 | 3:55 | damma | `e65d758540b87ab6008bc7b5dd8d7caa6081c3cb29b5f44b9608df5641468b5b` | `9cef0c40d4077191f712bc0be057d7078806c232a559e315187d5c7165956dc7` | `b45cb3c1668fb7f653c452fd082125909ffbd9819570cdc8c60924525bfb1854` |

Seven reciters, seven recordings. The item ids are the pair id with `:edit` or `:decoy`
appended; `plants.jsonl` and `SHA256SUMS` carry the same bytes, and `readout.json` is the
committed admission that selected these 7.

## Where it is used

- #338 phase-2 readout: one reported probe line, per arm, with the disclosure above.
- #345 readout: the same line, per arm, with the same disclosure.
- Nothing else reads these pairs. They are not in `exposure/planted_edit.train.jsonl`, not in
  any training stream, and not offered to the gate again.
