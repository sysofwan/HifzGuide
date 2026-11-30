# The eval half's real run (#343)

Generated 2026-11-30 on `cuda-dev` (LAN 10.0.1.195) in the architect r8 eval-first order: the
eval half is rendered and served before #88's frame is staged, so the owner can sit the blind
listen while the train half's staging and generation run later in the background (pending
under #343, r8 rulings 3-4).

## Commands

From `/root/scratch/issue-343/repo/tools` (the working directory the Python modules resolve
from), with the scratch root defined once:

```bash
SCRATCH=/root/scratch/issue-343
python -m tadabur.planted_edits select --index "$SCRATCH/stage/shard_index.jsonl" \
    --out tadabur/planted_edits/eval_clips.jsonl --count 400 \
    --provenance tadabur/planted_edits/eval_selection.json
python -m tadabur.planted_edits stage --index "$SCRATCH/stage/shard_index.jsonl" \
    --clips tadabur/planted_edits/eval_clips.jsonl --audio-dir "$SCRATCH/stage/clips" \
    --shard-cache "$SCRATCH/stage/hf_cache" --workers 1
python -m tadabur.planted_edits decode --clips tadabur/planted_edits/eval_clips.jsonl \
    --audio-dir "$SCRATCH/stage/clips" --out "$SCRATCH/stage/eval_frames.json" --device cpu
python -m tadabur.planted_edits generate --half eval \
    --eval-timed "$SCRATCH/stage/eval_frames.json" --audio-dir "$SCRATCH/stage/clips" \
    --out-dir "$SCRATCH/stage/plants"
```

`$SCRATCH/stage/shard_index.jsonl` is the 40 `h448`-unseen shards' rows filtered out of
`/root/scratch/issue-89/stage/full_index.jsonl` (384,450 rows, sha256 `a20ad072...`); the
selection records the sha256 of its own copy (`dbc82520...`).

## Inputs and counts

- Index: 40 shards, 40,000 rows.
- Selection: 400 clips, 185 reciters. Dropped: 205 another use's recording, 268 audio
  `h448` trained on, 12 out of duration, 3 unphonetizable, 270 over the per-reciter cap.
- Staged: 400 of 400 clips (`staged_audio/clips.jsonl`, use `planted_edit`, additions only).
- Timing: base teacher `obadx/muaalem-model-v3_2`, whole-clip spans, 400 clips.
- Pairs: 116 (2 refused, `not_periodic`) from 100 distinct recordings and 79 reciters;
  232 items, 232 blind-check sites, 3,882.6 s of audio.
- Exposure: `planted_edit.eval` has 100 rows (the source recordings, deduplicated);
  `planted_edit.train` stays empty until the train half is generated.

## Environment

Python 3.11.15 (conda `hifzguide`), torch 2.11.0+cu128, transformers 5.13.0, numpy 2.4.6,
soundfile 0.14.0, librosa 0.11.0, quran-transcript 0.5.2 (phonetizer revision 1).

## GPU use

The dial job (PID 231622 under `flock /root/scratch/gpu.lock`) held the GPU (8 of 16 GB) for
the whole run, so the timing decode ran on CPU at fp32 (`timed_frames` asks for fp32 off CUDA,
which `Decoder.load` requires); its fingerprint is in `provenance.json`. Staging is
network-bound and read one shard at a time (`--workers 1`): the box killed the 6- and
3-worker attempts with exit 137 (SIGKILL) before any shard was consumed.

## Determinism

- `select` rerun to a second file: byte-identical (`c0c0d7be...`), matching
  `eval_selection.json`'s `selection_sha256`.
- `generate --half eval` run twice into `stage/plants` and `stage/plants2`: `plants.jsonl`,
  `blind_check.jsonl`, `words.json` and `summary.json` byte-identical (`plants.jsonl`
  `f2efabf6...`, `blind_check.jsonl` `0423dd46...`), and all 232 rendered files identical by
  SHA-256.

## The page

Detached on `:8003` (tmux session `issue343-page`), HTTP 200 verified on loopback, the host's
LAN address and from the owner's Mac:

- URL: <http://10.0.1.195:8003/>
- Verdicts, between sittings: `/root/scratch/issue-343/verdicts.jsonl`
- After a sitting: copy that file to `tools/tadabur/planted_edits/verdicts.jsonl` and commit.

It serves the 232 items in the worklist's own order (`--keep-edit-order`), with an empty
`--worklist` so no session rows queue first, and its own `--review`.

## Still open

The owner's admission verdicts (the sitting is not part of this run), and the train half:
its staging and generation stay under this issue and run later in the background (architect
r8 rulings 3-4), with train admission becoming the #346 prerequisite, screened according to
the eval admission rate. Sizes remain an owner question; 116 candidate pairs is the prefix
built for the recommended 100 admitted pairs.
