# The planted edits' real run (#343)

Generated 2026-11-30 on `cuda-dev` (LAN 10.0.1.195) in the architect r8 eval-first order: the
eval half was rendered and its page served first, so the owner can sit the blind listen, and
the train half was staged and generated later the same day in the background (r8 rulings 3-4).

## Commands

From `/root/scratch/issue-343/repo/tools` (the eval run) and
`/root/scratch/issue-343/train/tools` (the train half and the committed manifest), with the
scratch root defined once:

```bash
SCRATCH=/root/scratch/issue-343
# Eval: selection, staging, timing, render (as run before the sitting).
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
# Train: only the frame clips that carry a candidate pair, one shard at a time.
python -m tadabur.planted_edits stage-train --index "$SCRATCH/stage/full_index.jsonl" \
    --train-timed tadabur/synthetic_edits/base_frames.json \
    --audio-dir "$SCRATCH/stage/clips" --shard-cache "$SCRATCH/stage/hf_cache" --workers 1
# The committed manifest is the union of both halves, rendered twice into separate out-dirs.
python -m tadabur.planted_edits generate \
    --train-timed tadabur/synthetic_edits/base_frames.json \
    --eval-timed "$SCRATCH/stage/eval_frames.json" --audio-dir "$SCRATCH/stage/clips" \
    --out-dir "$SCRATCH/train/plants1"
python -m tadabur.planted_edits generate \
    --train-timed tadabur/synthetic_edits/base_frames.json \
    --eval-timed "$SCRATCH/stage/eval_frames.json" --audio-dir "$SCRATCH/stage/clips" \
    --out-dir "$SCRATCH/train/plants2"
```

The union run, not `--half train`, is what produced the committed manifest: `--half train`
renders a train-only manifest and a train-only worklist over the committed paths, which would
drop the eval half's rows and replace the eval sitting's worklist. Rendering both halves gives
the same train items (`test_a_half_renders_alone_with_the_bytes_a_full_run_gives_it` pins it)
and keeps the eval rows byte-identical. The two runs were compared before anything was copied.

`$SCRATCH/stage/full_index.jsonl` is the full 385-shard index (384,450 rows, sha256
`a20ad072...`); the eval half's `shard_index.jsonl` is the 40 `h448`-unseen shards' 40,000 rows
filtered out of it (sha256 `dbc82520...`, the selection's own copy). The shard reader fetches
`FaisaI/tadabur`'s `main` with no revision pin, so those index checksums and the staged clips'
SHA-256 are the provenance a re-download is checked against.

## Inputs and counts

- Eval index: 40 shards, 40,000 rows. Selection: 400 clips, 185 reciters. Dropped: 205
  another use's recording, 268 audio `h448` trained on, 12 out of duration, 3 unphonetizable,
  270 over the per-reciter cap.
- Eval staged: 400 of 400 clips (`staged_audio/clips.jsonl`, use `planted_edit`, additions
  only). Timing: base teacher `obadx/muaalem-model-v3_2`, whole-clip spans, 400 clips, CPU at
  fp32.
- Eval pairs: 116 (2 refused, `not_periodic`) from 100 distinct recordings and 79 reciters;
  232 items, 3,882.6 s of audio.
- Train: #88's frame `synthetic_edits/base_frames.json` (600 timed clips, 576 distinct
  recordings, 90 reciters), planned with no audio: **184 candidate pairs on 150 clips** (53
  reciters, 121 shards). Staged: those 150 clips out of 121 shards, one shard at a time, each
  cut and deleted (`--workers 1`: the box killed multi-shard staging with exit 137); ≈290 GB
  transferred in 75 minutes. No registry row was written — the committed 600 `synthetic_edit`
  rows verified every re-staged clip's checksum and length, and a mismatch would have failed
  the run.
- Train pairs: all 184 rendered (no refusals) from 150 distinct recordings; 368 items,
  7,351.5 s of audio.
- Union manifest: 600 items, 300 pairs (300 plants, 300 decoys), 11,234.2 s, max peak 1.0
  (`generate` refuses above 1.0, so nothing clips).
- Exposure: `planted_edit.eval` 100 rows (unchanged), `planted_edit.train` 150 rows.

## Environment

Python 3.11.15 (conda `hifzguide`), torch 2.11.0+cu128, transformers 5.13.0, numpy 2.4.6,
soundfile 0.14.0, librosa 0.11.0, quran-transcript 0.5.2 (phonetizer revision 1).

## GPU use

The dial job (PID 231622 under `flock /root/scratch/gpu.lock`) held the GPU for the whole run,
so the timing decode ran on CPU at fp32 (`timed_frames` asks for fp32 off CUDA, which
`Decoder.load` requires); its fingerprint is in `provenance.json`. Staging is network-bound and
reads one shard at a time; generation is CPU-only.

## Determinism

- `select` rerun to a second file: byte-identical (`c0c0d7be...`), matching
  `eval_selection.json`'s `selection_sha256`.
- `generate --half eval` run twice into `stage/plants` and `stage/plants2`: `plants.jsonl`,
  `blind_check.jsonl`, `words.json` and `summary.json` byte-identical (`plants.jsonl`
  `f2efabf6...`, `blind_check.jsonl` `0423dd46...`), and all 232 rendered files identical.
- `generate` (both halves) run twice into `train/plants1` and `train/plants2`: all four
  manifests and all 600 rendered files byte-identical. `plants.jsonl` `c6b63396...`,
  `summary.json` `278f047b...`, `blind_check.jsonl` `2ee29f2b...`, `words.json` `c0c54002...`.
- The union's 232 eval rows are byte-for-byte the rows the eval run committed (`eval rows
  identical: True`, compared against the copy the page serves), so the eval sitting's items
  did not move.
- `python -m tadabur.exposure build` reproduced `exposure/planted_edit.eval.jsonl`
  byte-for-byte and wrote the train half's 150 rows.

## The page

Detached on `:8003` (tmux session `issue343-page`), HTTP 200 verified on loopback, the host's
LAN address and from the owner's Mac:

- URL: <http://10.0.1.195:8003/>
- Verdicts, between sittings: `/root/scratch/issue-343/verdicts.jsonl`
- After a sitting: copy that file to `tools/tadabur/planted_edits/verdicts.jsonl` and commit.

It serves the 232 eval items in the worklist's own order (`--keep-edit-order`), with an empty
`--worklist` so no session rows queue first, and its own `--review`. The committed
`blind_check.jsonl` and `words.json` are that worklist and are unchanged by the train run; the
train half's listen is drawn when its own admission runs (#346).

## Still open

The owner's eval admission verdicts (the sitting is not part of this run), and train-half
admission, the #346 prerequisite, decided from the eval admission rate per architect r8 ruling
6. The train half's worklist is not committed yet: #346 draws it over the manifest's train rows.
