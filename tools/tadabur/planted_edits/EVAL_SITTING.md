# The #343 eval sitting: verdicts, admission and the train-half path

The owner judged the eval half's 232 items (116 pairs) on 2026-12-06 at
`http://10.0.1.195:8003`, served in worklist order. The session is blind to plant vs decoy
but not to the correct haraka (the owner's caveat, below). The verdicts are committed
byte-for-byte from `/root/scratch/issue-343/verdicts.jsonl` (SHA-256
`81494c4513f5ba298e65e77f1e0ea132a5cb369c203c89e844705f6cd184450b`); their 232 ids equal
`blind_check.jsonl`'s, with no item left pending.

## Admission (architect r8 ruling 5, owner-confirmed 2026-12-05)

A plant is admitted when its carrier was heard as sukun and it does not sound unnatural; a
decoy when its prescribed haraka was heard and it does not sound unnatural; `unclear` admits
neither; a pair only when both items are. `python -m tadabur.planted_edits_admission`
reproduces `admission.json` from the committed manifest, worklist and verdicts.

| | heard | admitted | rate |
|---|---:|---:|---:|
| pairs | 116 | 0 | 0.0% |
| plants | 116 | 3 | 2.6% |
| decoys | 116 | 111 | 95.7% |

Rejections, by the first rule an answered item fails (wrong mark → unclear → unnatural):

| | wrong mark heard | heard unclear | sounds unnatural |
|---|---:|---:|---:|
| plants | 109 | 3 | 1 |
| decoys | 3 | 0 | 2 |

Per haraka:

| haraka | pairs | admitted pairs | plants admitted | decoys admitted |
|---|---:|---:|---:|---:|
| fatha | 66 | 0 | 0 | 64 |
| kasra | 26 | 0 | 0 | 26 |
| damma | 24 | 0 | 3 | 21 |

The plants heard as sukun were four: three damma pairs (their decoys were also heard as
sukun) and one fatha plant heard as sukun but unnatural. With the other plants heard as a
haraka or `unclear`, no pair has both items admitted. No pair was relabelled.

## The planted vowel's position in its word

The owner's changelog note: usually only a word's first or last vowel differs between ayat, so
a middle vowel is the predictable one. Each manifest row carries its reference and word
offsets; the reader takes the crop vowel's rank among its word's harakat.

| position | plants | plant admitted | decoys | decoy admitted | pairs | pair admitted |
|---|---:|---:|---:|---:|---:|---:|
| first | 0 | 0 | 0 | 0 | 0 | 0 |
| middle | 116 | 3 | 116 | 111 | 116 | 0 |
| last | 0 | 0 | 0 | 0 | 0 | 0 |

Every site is a window `C0 V0 C1 V1 C2 V2` inside one word, so V1 always has a vowel (V0)
before it and one (V2) after it: every planted vowel this generator makes is a middle vowel.
The sitting's items are therefore entirely the "predictable" middle vowels, and the first/last
half of the hypothesis is untested here. Reported, not reweighted.

## What the owner heard on the plants

| heard | plants | admitted | heard as the prescribed haraka |
|---|---:|---:|---:|
| sukun | 4 | 3 | 0 |
| fatha | 62 | 0 | 62 |
| kasra | 26 | 0 | 26 |
| damma | 21 | 0 | 21 |
| unclear | 3 | 0 | 0 |
| pending | 0 | 0 | 0 |

All 109 plants heard as a haraka were heard as exactly the haraka their source reference
prescribes — none was heard as another haraka. This is the pattern the owner's caveat predicts,
and it is measured, not corrected.

## The not-Hafs notes

Six verdict notes deny the recitation is Hafs ("not hafs" ×4, "Not hafs" ×2), on four pairs:
two plants (both rejected, one heard `unclear` and one heard its haraka and unnatural) and four
decoys (all admitted). None of the four pairs is admitted.

| | noted | admitted |
|---|---:|---:|
| plants | 2 | 0 |
| decoys | 4 | 4 |
| pairs | 4 | 0 |

The owner-confirmed rule does not exclude these items, so they stay in every count above;
excluding them under the canonical `not_hafs` rule would not change the admitted-pair count
(0).

## The train half (ruling 6): path (B)

The eval plant admission rate is 3/116 = 2.6%, far below the 90% bar for path (A). The train
half therefore takes path **(B)**: the owner hears every one of the 184 train pairs (368
items); the base-teacher screen and its seeded 30-pair audit are not used. Train admission
remains the #346 prerequisite.

## The owner's caveat, verbatim

> Note that may affect eveluation, I can guess some of the tashkeel based on memory so I know
> if a tashkeel sounds wrong.

Expectation can bias the listening toward the haraka the owner remembers: a decoy's shortened
vowel or a plant's dropped one may be heard as the correct haraka because that is what the
ayah should have, which is consistent with 111 decoys heard as their prescribed haraka and
only 4 plants heard as sukun.

## Artifacts and checks

- `verdicts.jsonl` — the sitting, byte-identical to the scratch file (SHA-256 above).
- `SHA256SUMS` — SHA-256 of all 232 judged WAVs (file SHA-256
  `557f1d5f86de26bcbd36c0d899bf59595b1459ce1b7cc081cc71029e228888c2`), matching both
  `blind_check.jsonl` and the eval rows of `plants.jsonl`. The audio (119 MB) is backed up
  and checksum-verified at `/Volumes/NetBackup/HifzGuide/planted-edits-eval-2026-12-05/`;
  it is not committed.
- `admission.json` — the record the reader reproduces; its `verdicts_sha256` names the
  committed verdicts.

