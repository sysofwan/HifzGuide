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

The three plants heard as sukun are all damma pairs whose decoys were also heard as sukun, so
no pair has both items admitted. No pair was relabelled.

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
only 3 plants heard as sukun.

## Artifacts and checks

- `verdicts.jsonl` — the sitting, byte-identical to the scratch file (SHA-256 above).
- `SHA256SUMS` — SHA-256 of all 232 judged WAVs (file SHA-256
  `557f1d5f86de26bcbd36c0d899bf59595b1459ce1b7cc081cc71029e228888c2`), matching both
  `blind_check.jsonl` and the eval rows of `plants.jsonl`. The audio (119 MB) is backed up
  and checksum-verified at `/Volumes/NetBackup/HifzGuide/planted-edits-eval-2026-12-05/`;
  it is not committed.
- `admission.json` — the record the reader reproduces; its `verdicts_sha256` names the
  committed verdicts.

Six verdict notes deny the recitation is Hafs ("not hafs" ×4, "Not hafs" ×2). The
owner-confirmed rule does not exclude them, so they stay in the counts above; none of the
three admitted plants carries such a note, so excluding them under the canonical `not_hafs`
rule would leave the admitted-pair count at 0 regardless.
