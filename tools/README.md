# Tools

Scripts for model conversion, data processing, and Quran database generation.

## Environments

Two separate environments, because the training and export paths target different platforms:

### Linux + CUDA — filtering & fine-tuning (`tools/tadabur/`, `tools/training/`)

Verified on an NVIDIA RTX 5060 Ti (16 GB, **Blackwell / sm_120**). Blackwell requires
CUDA 12.8 PyTorch wheels — a plain PyPI/conda torch will not run on this GPU.

```bash
conda env create -f tools/environment.yml
conda activate hifzguide
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128
pip install -r tools/requirements-train.txt
```

### macOS — CoreML export (`convert_to_coreml.py`, `palettize_chunks.py`, `verify_coreml.py`, `compile_models.sh`)

`compile_models.sh` uses Xcode's `coremlcompiler`, so this path runs on macOS / Apple Silicon.

```bash
pip install -r tools/requirements.txt
```

## Tests

One command, from the repo root (it pins the BLAS/torch thread counts and runs pytest-xdist;
hand-rolled `pytest` flags are 2-10x slower). Its dependencies are test-only:

```bash
pip install -r tools/requirements-test.txt
scripts/test.sh          # inner loop: every test except the `slow` and `archive` tiers
scripts/test.sh --full   # every test except `archive`: before a merge when the change needs it
scripts/test.sh --all    # everything, `archive` included: weekly, and before resuming parked work
```

`TEST_WORKERS` overrides the worker count (default 6), `TEST_PYTHON` the interpreter (default
`.venv-test/bin/python` when present, else `python`). Extra arguments go to pytest, e.g.
`scripts/test.sh -k waqf -x`. Every run writes a junit report under `tools/.test-durations/`
(gitignored) and prints the 30 longest tests; that is the baseline for the next speed complaint.

The two heavy tiers, declared in `tools/pytest.ini`:

- `slow` — regenerates a full-corpus artifact or re-derives a whole frozen result (a parity
  pass) over **active** work. `--full` runs it.
- `archive` — the same for work that is parked or finished; the marker's argument names that
  work, e.g. `@pytest.mark.archive("follow-along audit, parked (#306)")`. Only `--all` runs it,
  weekly on an idle machine and before resuming that work; when the work resumes, move the test
  back to `slow`.

The runner also caps the Muraja harness (`HIFZ_HARNESS_WORKERS`) at each xdist worker's share
of the cores for the inner loop and `--full`; `--all` runs alone and leaves it uncapped. An
explicitly exported `HIFZ_HARNESS_WORKERS` is respected as given. The
coverage tests share one `xdist_group`, so `--all` uses `--dist loadgroup`; the merge tiers use
`worksteal`.

**Node.js (v18+) is a test dependency.** Two pages are behaviourally tested by running the
served script itself: the listening UI's verdict selection
(`tadabur/followalong_audit/test_followalong_ui_page_script.py`) and the deliberate-takes
capture page's transitions — navigation guards, the scheduled order and keep/redo/discard
(`tadabur/test_deliberate_capture_page.py`). Python extracts each script and runs it under
`node` with a DOM stub, because neither page's state machine can be exercised over HTTP. A
missing `node` **fails** those tests rather than skipping them — skipping would let the page's
only behavioural regression go green with the bug restored. The Mac has it through `fnm`
(`node --version`); the cuda-dev box has none, so run the suite (or at least those tests) on the
Mac, or install Node 18+ there.

## Python Scripts

### `tadabur.smoke_decode` (Linux + CUDA)

Walking-skeleton smoke test for the Tadabur filter's PyTorch inference→decode path
(PRD #1, Phase 0). Streams one clip from `FaisaI/tadabur` (no full-corpus download),
resamples it to 16 kHz mono, loads Muaalem (`obadx/muaalem-model-v3_2`, vendored
`Wav2Vec2BertForMultilevelCTC`) in bf16 on the GPU, runs one variable-length forward
pass, and greedy-CTC-decodes the phoneme head to a sanity phoneme string (recording
VRAM footprint, ~1.2 GB backbone).

```bash
cd tools
python -m tadabur.smoke_decode --config-name preview   # small row groups → fast
python -m tadabur.smoke_decode                          # default config (2.4 GB shards)
```

The default config's shards are a single ~2.4 GB / 1000-row Parquet row group, so
streaming even one clip pulls that whole group; `--config-name preview` uses the
dataset's small-row-group preview config for a quick check. The 43-class phoneme
vocabulary (`tadabur.phoneme_vocab`) is asserted to match the live model in
`tadabur/test_phoneme_vocab.py`.

### `tadabur.filter` (Linux + CUDA)

The Phase 3 filtering pipeline (PRD #1, ADR-0001): the passing-subset generator.
Streams `FaisaI/tadabur` once, resamples each clip to 16 kHz mono, runs **batched**
bf16 GPU inference in one variable-length full-ayah pass (no 250-frame windowing),
greedy-CTC-decodes the phoneme head, and scores each decoded string against the
cached `quran-transcript` reference for its `surah:ayah` (`tadabur.reference_phonemes`)
with the ported `.balanced` gate (`tadabur.scorer`). Passers are appended to a JSONL
manifest — `audio_filename`, `surah:ayah`, `match_ratio`, `ayah_duration_s`, `reciter_id`.

```bash
cd tools
python -m tadabur.filter --manifest passing_subset.jsonl --batch-size 64
python -m tadabur.filter --manifest passing_subset.jsonl --config-name preview --limit 200
```

Filtering is light on VRAM (~1.5 GB), so use a large `--batch-size` for throughput
over the 365k+ clips. The run is **resumable and idempotent**: a sibling
`<manifest>.progress.json` checkpoints how many clips have been scored, so a restart
skips them (rejected clips leave no manifest line but are still skipped), and a
per-`audio_filename` seen-set keeps the manifest duplicate-free if the last in-flight
batch is replayed after a crash.

### `tadabur/run_corpus.sh` (Linux — GPU) — the whole re-read corpus run, in order

The five stages behind an ADR-0016 corpus, wired. The order is not cosmetic: **only stage 1 is
resumable and only stage 1 costs per shard**, so it runs across every shard first and the rest
run once over the accumulated sink. Chaining all five per shard would pay the downstream tail
eleven times.

| | stage | cost |
| --- | --- | --- |
| 1 | `tadabur.filter` — mine rejects, stage the clean re-read WAVs | per shard, resumable |
| 2 | `tadabur.bleed_stage` — timed decode + VAD intervals | once |
| 3 | `tadabur.bleed_recut` — clip bleed, re-gate, keep or drop | once |
| 4 | `tadabur.scenario` — stage the bundle and the excision pairs | once |
| 5 | `tadabur.reject_yield` + `tadabur.bleed_detect` — the numbers | once, no GPU |

```bash
cd tools
RUN=tadabur/corpus_run SHARDS=20-30 bash tadabur/run_corpus.sh          # all five
RUN=tadabur/corpus_run bash tadabur/run_corpus.sh scenario report       # or some of them
```

Run it detached (`tmux`) — stage 1 is ~3.6 minutes per shard and the sink is checkpointed, so
the right way to use it is to start it, disconnect, and read the artifacts back. Two wirings it
exists to get right, both silent when wrong: `--delete-shards` throws away the parquet but must
keep the staged clips, and stage 4 must be given `--recuts` or it stages un-re-cut audio.
`docs/tadabur-corpus-run.md` is the 11-shard run's report.

### `tadabur.bleed_stage` (Linux — GPU) — the timed decode the re-cut reads

The reject sink carries a decode *string* and the staged WAV carries audio; neither carries a
**time**. This pass produces what `tadabur.bleed_recut` needs from both: per-frame CTC class ids
(so `waqf_detect.collapse_with_times` can put an onset on every phoneme) and the recitation VAD's
clean speech intervals (so a cut can prefer a pause over a signal).

It decodes the **staged WAV**, not the source shard. The shards are 2.4 GB each and
`--delete-shards` discards them as the filter walks; re-reading parquet for a timed decode would
re-download the entire run. The staged WAV is the same 16 kHz mono waveform the gate scored, and
the run reports how often the restaged decode reproduces the stored one — reading the wrong audio
is then visible rather than silent. Only clean re-reads are staged; prevalence over the whole
reject pile is `tadabur.bleed_detect`, which needs no audio at all.

```bash
cd tools
python -m tadabur.bleed_stage --rejects corpus_run/rejects.jsonl \
    --clips corpus_run/clips --out corpus_run/decodes.jsonl [--limit N]
```

### `tadabur.waqf_segments` (Linux/macOS — no GPU) — clip staging

Waqf-aware reference labelling (PRD #1, ADR-0002) splits each admitted clip at its intra-ayah
**waqf pauses** and labels each segment in the form the reciter *actually* recited (terminal word
in **waqf** form, interior words in **wasl**), removing phantom pre-waqf gemination mismatches from
the fine-tune data. The work is split across two stages because pause detection needs the model
(the shipped forced alignment *absorbs* pauses into word spans — see ADR-0002).

`tadabur.waqf_segments` is the torch-free half: it **stages** each passing clip as a whole 16 kHz
mono WAV on local disk (the full Tadabur source is streamed, never landed) and owns the shared
realized-reference vocabulary (`SegmentRecord`, `hafs_phonetizer`, `hafs_word_reference`). No model,
no GPU.

```bash
cd tools
python -m tadabur.waqf_segments --passing passing_subset.jsonl \
    --audio-dir clips/ --config-name preview
```

A full build that cannot locate a passing clip in the stream **fails loudly** (a partial clip set
is a data-integrity failure); a `--limit` smoke run instead tallies the unreached clips as
`missing_due_to_limit`.

### `tadabur.segment_score` (Linux — GPU) — model waqf pass + scoring

Owns the model pass end to end. It first runs a dedicated VAD (`obadx/recitation-segmenter-v2`
via `tadabur.vad`) over all clips to find the **waqf pauses** — the interior silences between
speech spans, with silences < `--min-silence-ms` merged away and speech < `--min-speech-ms`
dropped (both from the VAD's training labels). Then, freeing the VAD, it decodes each staged clip's
**whole** waveform once to per-frame phoneme ids and hands them, with the VAD pauses, to
`tadabur.waqf_detect` — along with the ayah's per-word phoneme boundaries (`hafs_word_reference`
derives these from the phonetizer's char `mappings`, robust to wasl word-merges) — which maps each
pause to a word boundary via Smith-Waterman, splitting at a word edge (waqf) but not mid-word (a
stop-consonant closure). Each resulting segment is then decoded again and scored against its
realized reference with the `.balanced` gate (same normalization / Smith-Waterman / contrast
attribution as the full-ayah filter, per segment). Output is one scored segment manifest (carrying
per-segment offsets — the P4 label source) plus each segment's sliced audio for the audit UI,
feeding the audit sampler + UI.

```bash
python -m tadabur.segment_score --passing passing_subset.jsonl --clips-dir clips/ \
    --out-manifest segment_manifest.jsonl --audio-out segment_audio/ \
    [--min-silence-ms 300] [--min-speech-ms 700] [--boundary-tol 3] [--vad-dtype bfloat16]
```

A clip that cannot be segmented safely (`repeated_recitation` / `low_alignment`) is kept whole (one
whole-ayah segment) and tallied; the 8 phonetizer-gap ayat are skipped (`phonetizer_unsupported`).
Feeds P4 data-prep (#8): the manifest is the label source, the reciter split is computed over the
post-segmentation units, and the collator slices audio by these offsets.

### `tadabur.scenario` (Linux — GPU) — the re-read corpus Muraja consumes

Stages the **clean re-reads** the reject sink mined (`tadabur.rejects`) into the cross-repo
interface of Muraja ADR-0016: a `scenario.jsonl` plus 16 kHz mono WAVs, one record per clip.
It re-cuts each clip to the recitation span `tadabur.bleed_recut` found (#67/#68), decodes the
result once with timing, locates the re-read seam in phoneme space (`tadabur.seam`), maps the
alignment's reference span to a **word** range, and then cuts the repeat out and re-gates the
result (`tadabur.excision`) to produce the paired control clip decision 4's second oracle needs.

```bash
cd tools
python -m tadabur.scenario --rejects reject_run/rejects.jsonl \
    --clips bleed_run/clips/ --recuts bleed_run/recuts.jsonl \
    --out scenario_run/shard20 [--limit N] [--batch-size 4]

# On the Mac, after the transfer — no model, GPU or reference cache needed:
python -m tadabur.scenario --verify tadabur_corpus/
```

Clips are processed in `clip_id` order, so a `--limit` run is a prefix of the full one and two
runs of the same command produce byte-identical output. Measured on shard 20: 45 clips in 47 s,
64 MB (35 MB staged audio, 30 MB control clips, 68 KB manifest). See
`docs/tadabur-excision-yield.md` for the yield and its limits.

#### The `scenario.jsonl` schema

One JSON object per line, keys sorted, written in `clip_id` order. Paths are **relative to the
manifest**, so the bundle moves as one directory. `schema_version` is `v1+norm<N>`, tied to
`tadabur.normalization.ALGORITHM_VERSION` because every phoneme offset in the record indexes
into a normalized string.

| field | meaning |
| --- | --- |
| `schema_version` | `v1+norm2` — reject a bundle whose version you do not know |
| `clip_id` | stable identity; the reject sink's join key is `<clip_id>.wav` |
| `audio` | `audio/<clip_id>.wav` — the staged clip, 16 kHz mono PCM_16, bleed already cut |
| `surah_ayah`, `reciter_id`, `duration_s` | the clip's ayah, reciter, and staged length |
| `match_ratio`, `max_insertion_run`, `leading_trim`, `trailing_trim`, `added_shadda` | the `.balanced` gate over the **staged** audio (`tadabur.scorer.GateResult`) |
| `predicted_phonemes` | the staged clip's decode — what the seam offsets index into, once normalized |
| `word_start`, `word_end` | **half-open, 0-indexed Uthmani word range the oracle may assert over.** Words only fully covered by the alignment; ADR-0016 decision 1 |
| `ref_covered_start`, `ref_covered_end`, `ref_length` | the same span in reference-phoneme space, as provenance |
| `uncovered_head`, `uncovered_tail` | reference phonemes before/after the covered span — a clip begun late or left unfinished |
| `early_start` | the lead-in is long enough (`leading_trim >= 5`) that starting a session one ayah earlier may help. Rare since #68 re-cuts bleed; read it per clip, do not apply a blanket policy |
| `recut_applied`, `recitation_start_s`, `recitation_end_s` | what was kept of the source clip, shaped like `ClipStatus`'s fields |
| `seams` | one entry per re-read: `query_start`/`query_end` (normalized-decode indices), `ref_position`, `phonemes`, `start_s`/`end_s` (where a cut lands), `pause_anchored_start`/`pause_anchored_end` |
| `excised_audio` | `excised/<clip_id>.wav`, or **null** when the pair did not survive re-gating |
| `excised_duration_s`, `excised_phonemes` | the control clip's length and decode — kept for a refused pair too, so a discard can be explained |
| `excision` | always carries `reason`; carries the full re-gate numbers when a cut was made |

**No timestamp from Tadabur's `word_alignments` or from `ClipStatus.word_times` appears in this
file.** The seconds that do appear are the clip's own duration and the spans cut out of it —
neither is an assertion, and both describe audio the gate re-scored.

A sibling `staging.json` carries the run's tallies (selected, staged, seams, pairs attempted and
kept, refusal reasons, early starts, truncated clips).

### `tadabur.reread_audit` (Linux/macOS — no GPU) — the sampled listening audit

ADR-0016 decision 10 no longer requires every corpus clip to be heard. A **vowel-only** non-Hafs
divergence cannot move the alignment cursor — alignment runs on the normalized string, and
normalization deletes short vowels — so it is inert to cycles-to-resync and falsely-skipped
words alike. What replaces the full pass is a ~50-clip random audit, and that audit is not a
screen: it is the test of the inertness argument's one premise, that vowel-only divergence
dominates. So it records **how** a non-Hafs reading diverges, and a `nonhafs` verdict with no
mode is reported as `unclassified` rather than assumed inert.

```bash
cd tools
python -m tadabur.reread_audit --bundle corpus_run/scenario --out corpus_run/audit \
    [--size 50] [--seed 0]     # stage the worklist and its audio
python -m tadabur.reread_audit --summary   # what the verdicts so far say
```

Sampling is off the staged bundle, so what is heard is what Muraja replays: post-re-cut audio at
the boundaries the corpus asserts. The draw is seeded and sorted, so the same bundle and seed
reproduce it and a re-run tops the sample up rather than redrawing it. Verdicts are appended to
`tadabur/eval_fixtures/reject_reread_verdicts.jsonl`; its schema is in that directory's README.

### `training.windowing` (torch-free library) — the fixed 5 s window grid

The window geometry every whole-clip label builder cuts (`training.windowed_labels`,
`training.segmented_labels`, `training.window_envelope`). `WindowContract` is the deployed
**5 s** window (250 feature → 125 frames on the 40 ms CTC lattice) on the frozen
**center-trusted 1 s overlap** (4 s hop). `clip_recitation_windows` tiles the recitation
span (not the whole staged clip) with clip-relative window starts on the 40 ms lattice and
snaps each window inward to the whole words it contains. `feature_frames_for_samples`
reproduces the `SeamlessM4TFeatureExtractor` frame count exactly (`(num_samples - 80) //
320`, *not* the naive `num_samples // 320`), and `muaalem_lattice_length` is the adapter
conv's 20 ms → 40 ms relation, so a window's CTC target is checked against the lattice the
model actually emits. Covered by golden fixtures in `training/test_windowing.py`.

### `training.distill_*` (Linux — GPU) — size distillation to a single ANE chunk

Distils the 578M teacher's **phoneme head** into a thin student so the deployed model drops
from six 6-bit CoreML chunks (504 MB) to one (ADR-0010). The driver is per-window cost:
Muraja issues **~6 inferences per audio-second** — one full-window pass plus ~5 throttled
previews — and each pays the full static `(1, 250, 160)` cost, which at the 150–200 ms A15
figure saturates the ANE. The 5 s/1 s windowing contract is frozen, so per-window cost is
the only lever.

The objective is **behavioural cloning**: the student is correct insofar as it reproduces the
teacher, because that is what Muraja's scorer and fixtures are tuned against. So **no labels
are needed** (any recitation audio is training data) and **only the phoneme head is built**.

**Result:** h384 at **62.3 MB, one ANE chunk, 11.1 ms/window on an M4 ANE** against the
teacher's 42.3 ms, reproducing **89.37%** of the teacher's decoded characters and **91.5%** of
its product gate decisions.

**The 91.5% "gate agreement" does not carry over, and was the wrong metric.** A distillation
clones the teacher's phoneme decode; `tadabur.scorer` aligns a decode against an ayah
reference and thresholds it, which is ADR-0001 corpus filtering and Muraja follow-along
grading, not a property of the student. ADR-0008 already records that gate "should not be the
headline metric at all".

Measured on a frozen held-out set of 2,000 clips over 286 reciters, the same checkpoint
reproduces **90.35%** of the teacher's confirmed phoneme characters (95% CI [89.74, 90.88],
bootstrapped over reciters; dev 90.15% / test 90.54%), with 7.8% of clips exact. That is the
number this work is accountable for. See ADR-0010.

- **`distill_student`** — the width ladder. Every preset keeps all **24 layers** and shrinks
  `hidden_size`; §6 of `ml-model-transformation.md` shows depth is the axis that destroys this
  backbone. `h512` 151.8M → 109.0 MB → 2 chunks; **`h384` 85.5M → 62.3 MB → 1 chunk**;
  `h448` 116.3M → 83.2 MB → 1 chunk (the widest that still fits); `h256` 38.2M → 27.9 MB.
  `--verify` asserts the `(1, 250, 160) → (1, 125, 43)` contract.
  `build_student(spec, num_classes=44)` builds the clean-tlog head instead (sukun as class
  43); `sukun_head.expand_phoneme_head` widens a 43-class checkpoint's state dict to it, the
  new row being blank's row one fixed margin lower — step-0 decode unchanged, and the margin
  small enough that Adam at the run's 1e-4 can still train the class.

  Size is modelled over **graph constants, not parameters**, and students use **rotary**
  position embeddings rather than the teacher's `relative_key`. A traced `relative_key`
  attention bakes a `(250, 64, 250)` constant into the graph *per layer* — 96M values,
  independent of width — which measured **130.3 MB** for h384 against **61.7 MB** with rotary.

  Quote the **measured** latency, not the FLOP ratio: h384 is 3.3–3.8× faster in practice
  against a 7.1× FLOP prediction, because at these sizes the ANE is overhead-bound.

- **`distill_data`** — windows are cut from the **waveform before** feature extraction, since
  the extractor normalizes per utterance while the device normalizes per 5 s window. Short
  trailing windows are kept and zero-padded because the device pads too. The train/val split
  hashes the **clip** name so overlapping windows cannot leak across it.

- **`distill_stream`** — the corpus without the disk. Each window is read once, so shards are
  fetched, consumed and deleted: peak disk is one ~2.5 GB shard per worker however many
  shards the run covers. 345 trainable shards ≈ **1,294 hours** ≈ 53k steps at batch 32.
  **Two** shard blocks are refused by construction — 0–19, which produced the staged
  validation clips, and the strided block feeding the frozen gate evaluation set. Get the
  spec from `decode_evalset --print-training-shards` rather than typing a range.

- **`distill_loss`** — **frame-weighted KL, and nothing else.** Non-blank frames are
  up-weighted (blank is 67% of frames) and the first **25** timesteps are up-weighted because
  `predictSplit` commits only those to the transcript.

  The clean-tlog student's 44-class head takes the same KL on **folded** posteriors (sukun's
  mass joins blank, so the 43-class teacher cannot tell the pair apart), plus an optional
  frame CE over all 44 classes against the labeller's masked labels — the only term that
  can separate blank from sukun. `sukun_ce_weight` defaults to 0.0.

  A feature-matching term and a CTC anchor were both tried and **both removed**; they survive
  as zero-weighted flags so the ablations reproduce. The CTC term is the more important
  removal: it was added to escape a blank collapse whose real cause turned out to be a
  determinism bug, was never re-examined, and took most of the gradient while destabilising
  training as the data diversified. At 1024 fixed windows, KL-only reached decoded 0.847 while
  KL+CTC collapsed to 0.000. Removing both moved the full run **84.58% → 89.37%**.

- **`distill_mixed`** — round 2's 3:1 input: the control's `StreamingWindowDataset` untouched
  plus the frozen #224 tlog shard schedule, emitted in a repeating 24 tlog + 8 Tadabur
  pattern so every batched step is exactly the mix (asserted per batch, never left to sampling
  odds). tlog clips are cut like Tadabur's (5 s window, 2.5 s hop) after being augmented whole
  under `(split:shard_file, row)`, so a tlog draw cannot collide with a Tadabur row's; the
  stream stops when either side runs out and never emits a short or skewed batch.
  `per_source_stats` reports KL, blank ratios and the collapse margin per source from the same
  weighted KL the step optimised. `tlog_haraka_stats` is a sibling over the same logits: on
  tlog frames whose teacher argmax is fatha, damma or kasra, it logs
  `haraka_agreement_tlog` (student folded argmax is the same haraka),
  `haraka_wrong_tlog` (a different haraka) and `haraka_frames_tlog` (eligible frame count);
  blank, sukun and consonants are neither, and zero eligible frames logs null shares.
  `distill_train --mix tlog=24,tadabur=8` builds it; a mixed
  run refuses `--resume`, because its consumed-keys log cannot be replayed without duplicating
  rows. `--tlog-after <committed keys>` starts the tlog walk past a prefix a later round
  continues from (round 3: `tadabur/tlog/consumed/consonant2.jsonl.gz`, the frozen schedule's
  first 73,990 rows), verified against the run's schedule and pool and recorded with its
  SHA-256 in `run_config.json`.

- **The S4 arms (#346)** — `python -m training.arm_run control|labels_sukun` runs an arm by
  name; its mechanics live in the committed `training/arms/<arm>.json` (preset, batch 32 =
  tlog 24 + Tadabur 8, 2.56 s hop, lr/warmup/cooldown, EMA, `aug94-mixture-v2`, seed, teacher
  pin `01a1ef9`, h448 warm start, `clean_tlog.training`), not in flags. `distill_train.main`
  refuses a non-empty `--arm`: `arm_run` is the only launch path, so the arm file and its
  guards cannot be bypassed. Both arm files hold the final registered values:
  `label_ce_weight` 0.25 and `steps` 15,060, set from the non-provisional 600-step launch
  readout (`2026-12-23-launch`) as min over both arms of floor(0.9 × 149,543 / tlog rows
  per step); #345's pre-registration planned 15,040 from the provisional timings. The weight
  applies to the label arm only (the control records no label CE weight), and a launch
  refuses while either field is null. The owner dropped the
  43-class labels-only arm: the driver refuses `labels` by name. Each arm warm-starts h448
  with the full-weight folded KL and, on the label arm, the labeller's frame CE over the tlog
  windows' `tlog-labels/1` records (`--label-set`,
  `--label-run-id`; no default weight). What each arm trains is one table,
  `tlog_labels.ARM_TERMS`: control none, labels_sukun `sub`+`sukun`+`blank` on a 44-class
  head. A label arm refuses a hop differing from the label set's (a label frame must map onto
  exactly one window frame) and a projected walk past nine tenths of the set's `walk_rows`
  (149,543); the tenth held back absorbs the 200-step extrapolation (architect r12). The
  control caps its walk at the same rows by passing `--label-set` alone, so the contrast
  changes labels and not data. The noise pool is verified against its committed SHAs
  (`training.augmentation.load_training_pool`); a missing one refuses with
  `python -m training.augmentation noise-pool`, the rebuild path.
  A 200-step timing (`--time-steps 200`, the launcher's default) is a smoke check only, not
  launch evidence: it writes `timing.json` (`steps`, `steps_per_s`, the projected wall time,
  the arm, its `mechanics_sha256` and `code_sha`, tlog rows/step, the projected walk, the mean
  per-step KL/CE `loss_magnitudes` including the per-term `label_ce_sub|sukun|blank` means, and
  `loss_window_100_200` — the same means plus per-term frame totals over timing steps 100–200,
  which #345 reads for the `label_ce_weight` proposal) and no checkpoint. For the registered
  pair, run each arm for 600 steps (`--time-steps 600`, or `TIMING_STEPS=600` with the
  launcher); the launch readout for the fresh non-provisional 600-step control/labels_sukun
  pair is `(cd tools && python -m training.arm_timing_readout --launch ROOT)`; it refuses
  provisional timings, mismatched seed/steps/mechanics/commit, or a label weight other than
  0.25, and renders validity, R-b, the control haraka rail, reported-only lines, launch steps
  and the 4–12 GPU-h budget. Before `full`, require a passing readout and set the final shared
  steps (min over both arms of floor(0.9 × 149,543 / tlog rows per step) from the
  non-provisional 600-step timings) in the arm files. The paired readout is the
  pre-launch decision; each full arm launch then takes its own arm's 600-step `timing.json` as
  `--timing`, and refuses one measured for another arm, other mechanics, or under provisional
  values, and a projected walk past the labelled rows. Give the gate
  its own scratch `--out-dir` — the timed prefix also writes the run's provenance,
  `run_config.json` and `metrics.jsonl`, which a real run must not share; a timing run
  refuses an output directory that already holds `metrics.jsonl`, `timing.json` or
  `tlog_consumed.jsonl.gz`, because those files are appended and the reporter reads the whole
  file. The 600-step readout's control haraka stop rail passes when mean haraka agreement over
  logged steps 500–600 is above its 10–100 mean or mean wrong-haraka share is below its
  10–100 mean; missing values read NO DATA, never PASS, and provisional snapshots render no
  haraka section. A 44-class
  checkpoint decodes through `Decoder.load(..., tau_s=...)`, the sukun gate the arm chose.
  The keeper is the **final step** (no "best" checkpoint): at most two rolling
  `checkpoint.step<N>.pt` snapshots stay, and
  `python -m training.keeper_export export RUN_DIR --arm ARM` copies the keeper to
  `<NAS_CHECKPOINTS>/<arm>/`, refusing a `run_config.json` that names another arm, a run with
  no `completion.json` (the final step, checkpoint digest and consumed tlog rows the trainer
  writes after its final save — an interrupted run's last periodic save, or a run that read
  past its arm's `walk_rows`, is refused), or a provenance naming excluded lineage. It copies
  the weights with the evidence that bounds them (`completion.json`, `frame_manifest.json`,
  `metrics.jsonl`, `tlog_consumed.jsonl.gz`), writes `SHA256SUMS` from the source digests,
  re-hashes the copy against them, and only then drops the run's snapshots. An unreachable
  NAS root is a refusal naming it.

- **`distill_train`** — frozen bf16 teacher online, the `whole_clip_phoneme` VRAM preflight,
  and a resume guard that refuses a config differing from the checkpoint's. Defaults are
  lr **1e-4** (3e-4 destabilises once warmup ends) and the KL-only objective. Watch
  `blank_collapse_margin`, `nonblank_agreement` and the pre-clip `|g|`.

- **`distill_overfit`** — the first thing to run when a run plateaus, and the tool that found
  the CTC problem. `--num-windows` sweeps how many distinct windows the model must fit and it
  scores the **decoded** stream: 32 ✓, 256 ✓, 1024 ✗ localised the failure in about an hour,
  after four full runs had been spent on the wrong hypotheses. Also reports per-term gradient
  norms, which is how a term reading 3.3 against the KL's 6.5 was found to dominate the update.

- **`decoding`** — the one decode interface. `Decoder.load(model_ref, device,
  weights_dtype=...)` takes the teacher's hub id, a saved model directory or a distillation
  checkpoint, and decodes either whole spans (`decode_spans`) or a clip through the streaming
  protocol committing block `b` of each 5 s window (`decode_stream`, `emissions`; `b=0` is
  what Muraja ships). It is the only implementation of that protocol; the module docstring
  states the startup rule for `b > 0`. `tashkeel_eval`, `tashkeel_outcomes` and
  `tashkeel_worklist` decode through it, so they take a student checkpoint too. Each records
  the `DecodeFingerprint` of its decode (model, mode — whole spans or the stream protocol,
  which names the block — weights dtype, batch size and `INFERENCE_POLICY`), and
  `tashkeel_acceptance` refuses to compare outcomes whose fingerprints differ or are missing.
  Worklists and outcomes written before this carry none: re-mine and re-score them.

- **`haraka_gap`** — the #85 diagnosis of why the base teacher matches 0.962 of reference
  harakat on whole waqf segments but 0.841 on ADR-0007's 5 s windows. Decodes the mining
  pool's eligible clips four ways (whole segment, ADR-0007 window, stream at b=0 and b=1)
  on one fixed site population, classes window sites as edge or interior words and stream
  sites by protocol region (startup, seam, flush, undecoded tail), and splits the gap into
  terms with reciter-clustered intervals (`haraka_gap_arms`, `haraka_gap_report`). Report:
  `docs/haraka-gap.md`.

- **`carrier_windowing`** — the #146 measurement of whether `h448`'s target-pair swaps move
  with the window protocol or with its weights, on carriers no model outcome selected: every
  target-pair carrier and in-word geminate of the #85 cache's `h448`-unseen clips, read by the
  #84 scorer's rule under whole segments and the stream at b=0 and b=1, for both models, with
  paired windowing and weights gaps (weighted, reciter-clustered intervals). Torch-free, from
  the committed caches. Report: `docs/carrier-windowing.md` (`carrier_windowing_doc`).

- **`commit_block`** — the #148 question of whether a transcriber committing block 1 would
  change the app outcome. It holds the cited code reading of Muraja `99c326f`, records each
  item's b=1 check sequence from the same inferences as its committed b=0 sequence (paired by
  digest), and replays both through Muraja's engine on the word sample and Ship A's held-out
  verified sites. `--decode-only` runs on the GPU box; the replay runs on a Mac with the
  harness. Report: `docs/commit-block.md` (`commit_block_doc`).

- **`device_logs`** — the #151 false flags in Muraja's own device sessions. Replays every
  non-generated log of Muraja's `tools/test_logs` through Muraja's `tools/replay_log.swift`
  (`muraja_harness/log_replay.swift`) under every scoring, at the pin and at the audit's commit
  (`muraja_policy.CURRENT_COMMIT`, Muraja v1.0.28), after proving each replay reproduces the
  `baseline.json` that ships with its own commit; attributes each flag with
  `word_flags`, against the hand-written inventory `device_logs/inventory.json` (model per log,
  exclusions, explained words), and compares with #90's word sample. Adds an `h448` sensitivity
  over every session with its slip region left out, the flags each allowance adds alone
  (each soft pair through the harness's one-pair switch), and a `current` section: strict and the
  shipped default at the audit's commit, with every word whose kept grade moved between the pins.
  No log text is written out. On a Mac with the harness built at both commits. Report:
  `docs/device-log-false-flags.md` (`device_logs_doc`).

- **`followalong_parity`** — gate P1 of the follow-along audit (#306): all 74 of Muraja's device
  logs at the audit's commit reproduce their own `baseline.json`, and the owner's three sessions
  reproduce every device decision at the pin with each 1.0.28 difference explained by a named
  grading change (a mechanical rule per change; an unexplained difference stops the report).
  Report: `docs/followalong-audit-parity.md` (`followalong_parity_doc`).

- **`distill_eval`** — the release gate. Replays the deployed protocol (5 s window, 1 s hop,
  `scanCTC` collapse, `midpoint < 25` confirmation) and compares the **confirmed transcripts**.
  `--breakout` reports distance-from-breakout while a student is still blank-collapsed, when
  argmax agreement is a flat 0.0 either way.

- **`distill_gate`** — scores both decodes through the ported `.balanced` gate and asks how
  often they lead to the same verdict. **Not the distillation metric, and unchanged by that
  work**: that gate is ADR-0001's corpus filter at a threshold Muraja does not use (ADR-0005
  puts advancement at 0.70), so it answers a fine-tune/product question. It takes
  `--checkpoint --audio-root` and decodes both models; there is no cached-teacher path.

- **`decode_evalset`** — builds the frozen set every fidelity claim rests on: one scan of 20
  **strided** reserved shards (strided because a contiguous block is a distribution shift,
  not a sample, if shard order groups reciters), a uniform reservoir draw, and the
  **teacher's decoded phoneme string cached per clip** so later evaluations run the student
  alone and two checkpoints are scored against identical targets. Clips are stored as 32-bit
  float — a PCM_16 round trip changes the teacher's *own* decode on 1 clip in 5 — and split
  dev/test **by reciter**, since one voice's recordings share channel and style.

- **`teacher_init`** — starts a student from a selected sub-network of the teacher instead of
  from noise, and writes it in `distill_train`'s checkpoint format for `--init-from`.
  Selection, not a PCA rotation: LayerNorm does not commute with a rotation, the residual
  stream is added to in every block, and transformers applies the rotary embedding to the
  hidden states **before** `linear_q`/`linear_k` in blocks of the *input* space, which a
  rotation scrambles. Channels, heads and FFN units are ranked by their measured contribution
  to the residual stream; heads are kept whole; each LayerNorm's affine is corrected for
  normalising over 384 dims rather than 1024. Encoder query/key are a flag (`--qk
  random|copy|damp`) because the teacher fitted them under a `relative_key` positional bias
  on unrotated inputs — the adapter's attention has no positional embedding at all and always
  copies.

```bash
cd tools
python -m training.distill_student --verify              # sizing ladder + shape contract
python -m training.distill_data --audio-root <wav-dir>   # clips, hours, window counts
python -m training.distill_stream --shards 200 --probe   # what one streamed shard yields

python -m training.distill_train --preset h384 --audio-root <wav-dir> \
    --out-dir runs/h384 --batch-size 32 --preflight-only      # check VRAM first
python -m training.distill_train --preset h384 --audio-root <wav-dir> \
    --out-dir runs/h384 --batch-size 32 --steps 40000 [--resume]
python -m training.distill_train --preset h384 \
    --stream-shards "$(python -m training.decode_evalset --print-training-shards)" \
    --audio-root <held-out-wav-dir> --out-dir runs/h384_full   # 1,170 h, bounded disk

python -m training.distill_overfit --preset h384 --audio-root <wav-dir> --num-windows 1024
python -m training.distill_eval --checkpoint runs/h384/checkpoint.pt \
    --audio-root <wav-dir> --num-clips 200

# The frozen decode set: build once (~90 min of teacher), then score every checkpoint on it
python -m training.decode_evalset --out-dir tadabur/gate_eval
python -m training.distill_eval --checkpoint runs/h384/checkpoint.pt \
    --eval-set tadabur/gate_eval --save-decodes runs/h384/decodes.json
python -m training.distill_eval --checkpoint runs/h384_next/checkpoint.pt \
    --eval-set tadabur/gate_eval --compare-decodes runs/h384/decodes.json

# Teacher initialisation, and the probe that decides whether it is worth a real run
python -m training.teacher_init --preset h384 --audio-root <wav-dir> \
    --out runs/tinit/checkpoint.pt --qk random --baseline
python -m training.distill_overfit --preset h384 --audio-root <wav-dir> \
    --num-windows 1024 --steps 1200 --learning-rate 1e-4 \
    --init-from runs/tinit/checkpoint.pt
```

### `convert_to_coreml.py`

Converts the Wav2Vec2-BERT TorchScript model (`obadx/muaalem-model-v3_2`) to CoreML format optimized for Apple Neural Engine. Traces the model with a fixed input shape `(1, 250, 160)`, exports to FP32 `.mlpackage`, and optionally creates INT8 and 4-bit compressed variants.

```bash
python convert_to_coreml.py [--output-dir ./coreml_models] [--skip-quantization] [--pruned-model path/]
```

### `generate_phonemes.py`

Phonetizes all 6,236 ayahs into per-ayah phoneme reference strings with `hafs_phonetizer.phonetize`. The 8 ayahs the phonetizer cannot handle use a hard-coded fallback.

```bash
python generate_phonemes.py
# Output: ../data/ayah_phonemes.json
```

### `hafs_phonetizer.py`

The repo's only entry point to quran-transcript's `quran_phonetizer`. It applies the Hafs moshaf and fixes the pausal form of a final `ةً`, which quran-transcript 0.5.2 renders as `تَاا` instead of `ه`. Every phonetized reference goes through it: `quran.db`, the scorer gate's reference cache, waqf-segment references and truth sites. See `docs/pausal-taa-marbuta.md` for the affected ayahs and for why the library is pinned to 0.5.2.

### `palettize_chunks.py`

Applies 6-bit palettization to the six chunked FP32 CoreML model packages using `coremltools`. Skips chunks that already have palettized output.

```bash
python palettize_chunks.py [nbits]  # default: 6
# Input:  coreml_models_chunked/*_FP32.mlpackage
# Output: coreml_models_chunked/*_6BIT.mlpackage
```

### `verify_coreml.py`

Runs identical random inputs through both the PyTorch model and exported CoreML model(s), comparing outputs numerically (max/mean absolute error, cosine similarity, argmax agreement).

```bash
python verify_coreml.py [--model-dir ./coreml_models] [--variant FP32|INT8|4BIT]
```

### `compile_models.sh`

Compiles palettized `.mlpackage` models to `.mlmodelc` bundles using Xcode's `coremlcompiler`. The compiled models can be loaded directly on-device without runtime compilation. Creates a `models.zip` for uploading to a GitHub Release.

```bash
bash compile_models.sh [input_dir] [output_dir]
# Default input:  coreml_models_chunked/
# Default output: compiled_models/
# Output zip:     models.zip
```

### `generate_quran_db.py`

Builds the consolidated `quran.db` SQLite database from multiple Quran data sources. Creates tables for surahs, ayahs, words, word-phoneme mapping, mushaf page layout, and ligature mappings.

```bash
python generate_quran_db.py
# Input:  ../data/*.json, ../data/*.db
# Output: quran.db
```

### `requirements.txt`

Python dependencies: `torch`, `coremltools`, `transformers`, `huggingface_hub`, `numpy`, `soundfile`, `librosa`.

---

For a detailed deep dive on the model conversion and ANE deployment process, see [ML Model Transformation](../ml-model-transformation.md).
