# The plant-pilot real run (#379)

Generated 2026-12-07 on `cuda-dev` (LAN 10.0.1.195) from #88's train frame and #343's staged
clips. The owner's sitting was answered the same day (40/40) and the pre-registered gate
failed: plants 14/20, pairs 7/20, unnatural 11 — see "The gate" below.

## Commands

From `/root/repos/HifzGuide/tools` (main at `1c96cbf`, the squash merge of #386), the scratch
root defined once:

```bash
SCRATCH=/root/scratch/issue-379
python -m tadabur.plant_v2 generate \
    --timed tadabur/synthetic_edits/base_frames.json \
    --audio-dir /root/scratch/issue-343/stage/clips \
    --out-dir "$SCRATCH/stage/plants1" \
    --verdicts tadabur/listening_session/verdicts.jsonl --count 20
python -m tadabur.plant_v2 generate \
    --timed tadabur/synthetic_edits/base_frames.json \
    --audio-dir /root/scratch/issue-343/stage/clips \
    --out-dir "$SCRATCH/stage/plants2" \
    --verdicts tadabur/listening_session/verdicts.jsonl --count 20
(cd "$SCRATCH/stage/plants1" && find . -type f -print0 | sort -z | xargs -0 sha256sum) \
    > "$SCRATCH/stage/SHA256SUMS"
```

The staged clips are #343's train half, still on the box: all 150 pair-bearing frame clips are
in `/root/scratch/issue-343/stage/clips` and registered with use `synthetic_edit`. No `--words`
is passed, so the frame's 497 ayat are phonetized with the installed `quran-transcript`
(15 s); a reference that disagreed would have raised.

## Population and the walk

- Candidates: #343's train-frame `plan_plants` pairs, C2 anchored and acoustically voiceless:
  **21 tier-1 candidates**; no tier-2 candidate was reached, so `tier2_used` is `false`.
- Walked 21, staged 21 distinct recordings (one per candidate), accepted **20 pairs from 14
  reciters** under the 1-per-recording / 2-per-reciter caps. Refusals: **1 `not_periodic`**;
  no `no_voicing_run`, `too_few_periods`, `does_not_fit` or `cap`. 40 items rendered.
- Reciter-level exclusions: `[32, 45, 51, 65, 66, 78, 79, 101, 435, 518, 586, 720]` (a
  `not_hafs` verdict anywhere in `listening_session/verdicts.jsonl`, plus
  `PLANT_SITTING_NOT_HAFS`). Unresolved verdict id: `synthetic_edit:6e872005df0ff52f3dff`
  (not in the mining pool; its reciter is covered by the constant).

## Determinism

`plants1` and `plants2` are byte-identical: all **44 files** (40 rendered WAVs, `plants.jsonl`,
`blind_check.jsonl`, `words.json`, `summary.json`) hash the same under `SHA256SUMS` (`diff` of
the two runs' listings is empty). The committed manifests:

| file | sha256 |
|---|---|
| `plants.jsonl` | `75243b3e38b32935d9bcf35c5edda9d07aeba85edd2af8d91b6d9f1812c61d41` |
| `blind_check.jsonl` | `a18c299faa512e2771990072743fde8bea7532d5d0436bfc10fc688cf908ed18` |
| `words.json` | `9b4fb11cae8fe4459655131fb22a117b2b5dfa1630512a93138c0586bdc5c11f` |
| `summary.json` | `b56a26e97b02c026d407c10a85d7bda1089db2c6fa0a7fdad9835d9dec8cc789` |

`SHA256SUMS` (44 lines, paths relative to the run dir) pins the audio and the manifests; the
audio stays in scratch and in the two backups below.

## Provenance

`provenance.json` records the run's identities, in the `training.lineage` scheme: the allowed
base parent at the hub revision that decoded, the phonetizer, the input files and the output
checksums, the frozen exclusions and the generator commit.

- generator: `tools/tadabur/plant_v2.py` at `1c96cbf6e90f5e3b1cd5968850f1f26faa9fae0b`
  (`main`, the #386 merge), same command as above.
- parent: `obadx/muaalem-model-v3_2` at hub revision
  `01a1ef9fbe40d144ef845101e89ff924aed3fef5` (`lineage.base_parent`).
- phonetizer: `quran-transcript` 0.5.2, `tools/hafs_phonetizer.py` revision `1`.
- inputs: `synthetic_edits/base_frames.json` `581fed64...`, `staged_audio/clips.jsonl`
  `8c3c9651...` (4,899 rows; the frame's clips there carry use `synthetic_edit`),
  `listening_session/verdicts.jsonl` `447ffc05...`.
- outputs: the four manifests, `teacher_check.json`, and `SHA256SUMS` for the 40 WAVs.
- exclusions: the 12 reciters and the one unresolved `not_hafs` id from `summary.json`.

`test_the_committed_provenance_pins_the_inputs_outputs_and_lineage` re-reads the record,
checks `lineage.require_clean`, and recomputes every input, output and exclusion set, so the
committed file cannot drift from the artifacts it describes.

## Instruments (reported, never gates)

**Residual voicing** (`summary.json` `residual_voiced`; periods at each render's own period
estimate, floor 456 samples = 28.5 ms, so 0 means "below the finder's floor"):

- plants: median **6.98 periods** (6.9766 before rounding; min 0, max 27.48); 2 of 20 read 0.
- decoys: median **14.13 periods** (min 3.68, max 33.12); none read 0.

So the plant leaves a median of about half the decoy's residual, not the ≤ 1 period target.

**The base teacher's re-decode** (`tools/tadabur/plant_v2_redecode.py`, run on the box:
`python -m tadabur.plant_v2_redecode --run-dir /root/scratch/issue-379/stage/plants1 --out
tools/tadabur/plant_v2/teacher_check.json` — `obadx/muaalem-model-v3_2` at hub revision
`01a1ef9fbe40d144ef845101e89ff924aed3fef5`, CUDA bf16, whole-span). The producer now passes
that revision to `Decoder.load` as `revision=BASE_REVISION`, so a reproduction cannot follow
the hub's default branch and its fingerprint names the model `…@01a1ef9f…`. The committed
`teacher_check.json` predates the pin: its fingerprint is the historical bare model name
(`policy fp32-features-v1, weights bf16, batch 1`), taken over exactly those weights, so a
fresh record matches its counts and decodes but not its fingerprint bytes by design.

- plants: vowel absent **12/20**, carrier **unanchored 8/20** (the join moved the decoded
  neighbourhood, so the haraka is neither confirmed nor excluded; the vowel is not decoded
  directly after the carrier in any anchored item).
- decoys: vowel decoded **19/20**, unanchored 1/20.

The decoy rate is the sanity check that the question is answerable; the plant's 12/20 does not
clear the vowel for the other 8.

## Environment

Python 3.11.15 (conda `hifzguide`), torch 2.11.0+cu128, transformers 5.13.0, numpy 2.4.6,
soundfile 0.14.0, librosa 0.11.0. Generation is CPU-only; the optional re-decode used the
otherwise idle GPU.

## The page

Detached on `:8004` (PID 22366, log `/root/scratch/issue-379/page-8004.log`), HTTP 200 checked
on the host and from the owner's Mac. `--keep-edit-order` with an empty `--worklist`:

- URL: <http://10.0.1.195:8004/>
- 40 items (20 plants, 20 decoys), 0 answered at serve time.
- Verdicts between sittings: `/root/scratch/issue-379/stage/verdicts.jsonl`.

After the sitting, copy that file to `tools/tadabur/plant_v2/verdicts.jsonl` and commit it with
the readout.

## Backups

The audio is 23 MB, 40 WAVs. Both copies verify 44/44 against `SHA256SUMS`; the cuda-dev copy
is scratch, not a backup:

- `/Volumes/NetBackup/HifzGuide/plant-v2-pilot-2026-12/` (NAS)
- `~/HifzGuide-backups/plant-v2-pilot-2026-12/` (Mac)

## The gate (owner-approved 2026-12-06, #343 ruling 5)

Pass when **plant admission ≥ 14/20, pair admission ≥ 12/20 and ≤ 2 items are heard as
unnatural**. **The owner's sitting (2026-12-07, 40/40 answers) failed the gate:**

| criterion | measured | threshold | result |
|---|---|---|---|
| plants admitted (heard sakin and natural) | **14/20** | ≥ 14 | **pass** |
| pairs admitted (both items admitted) | **7/20** | ≥ 12 | **fail** |
| items heard unnatural | **11/40** | ≤ 2 | **fail** |

What the sitting heard: 18 of 20 plants lost their haraka (14 natural, 4 unnatural), 2 still
had it; of the 20 decoys, 12 were admitted (right haraka, natural), 2 were heard with another
mark and 7 were unnatural. So the plant edit itself worked in 18/20, but the pair rule — both
items admitted — left 7, and the naturalness rule failed on its own: 11 items were heard
unnatural, far over 2 (7 decoys, 4 plants). V1 is not a same-material control — its eval
cohort (100 recordings, 79 reciters) and this train cohort (20 recordings, 14 reciters) share
no recording or reciter — and its raw naturalness was 6/232 (4 plants, 2 decoys) against
11/40 here, so the counts do not say which cut caused the difference. Seven of the 13
rejected pairs failed only on the decoy (six on an unnatural decoy, one on a wrong-mark
decoy).

The pre-listen instrument compared with the sitting: the base teacher's re-decode had cleared
the vowel in 12/20 plants and left 8 unanchored. The owner heard all 12 cleared plants as
sakin (11 natural, 1 unnatural) — no cleared plant was contradicted — and 6 of the 8
unanchored ones as sakin too (3 natural, 3 unnatural); the other 2 still had the haraka.

The committed `readout.json` (and `verdicts.jsonl`, sha256
`afaa8c82984b7be356aeb0a044508afa90e9316a261d4ea100f15eb310a6a067`) is the record; the
reproduction is, from `tools/`:

```bash
python -m tadabur.plant_v2 readout \
    --verdicts tadabur/plant_v2/verdicts.jsonl \
    --worklist tadabur/plant_v2/blind_check.jsonl \
    --plants tadabur/plant_v2/plants.jsonl \
    --out tadabur/plant_v2/readout.json
```

The shared admission-only CLI reads the same inputs — the gate's components, not the gate —
and needs the v2 paths and salt explicitly:

```bash
python -m tadabur.planted_edits_admission \
    --verdicts tadabur/plant_v2/verdicts.jsonl \
    --worklist tadabur/plant_v2/blind_check.jsonl \
    --plants tadabur/plant_v2/plants.jsonl \
    --split train --salt issue-379-plant-v2-v1 \
    --out tadabur/plant_v2/admission.json
```

Per ruling 5, a failed gate closes the synthetic dropped-vowel route and commits this result
as the second negative: `planted_v2` does not become a catch source or a training-negative
set. The owner's 2026-12-07 decision keeps the 7 admitted pairs only as a reported-only probe
line in the #338 phase-2 and #345 readouts — never a bar, never a τ input, never training
([`decision-2026-12-07-probe-pairs.md`](decision-2026-12-07-probe-pairs.md)).
