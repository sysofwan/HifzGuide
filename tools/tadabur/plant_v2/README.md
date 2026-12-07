# The whole-vowel plant pilot (#379)

#343's plants cropped the teacher's one 40 ms CTC step at the start of a vowel that sounds
much longer, so the haraka was still heard (0/116 pairs admitted, 109/116 plants heard with
their haraka). This pilot tests the best case for a fixed crop: **the whole voiced run** from
C1's emission end to the voicing offset before C2, 20 pairs, one owner sitting, a fixed gate.
It blocks nothing.

**Status: complete; the pre-registered gate failed.** The 2026-12-07 sitting (40/40
answers) gave plants **14/20** (pass), pairs **7/20** (fail, threshold 12) and **11**
unnatural items (fail, threshold 2); see [`run-note.md`](run-note.md) and the committed
`readout.json`. Per ruling 5 the synthetic dropped-vowel route closes and this is the second
negative. The artifacts below (the 20-pair manifests, the words, the verdicts, the summary,
the checksums, the provenance) are committed from the `cuda-dev` run; audio stays in scratch
and in the two backups.

Code: [`tools/tadabur/plant_v2.py`](../plant_v2.py) (filter, finder, walk, guards, readout,
run), [`plant_sites.py`](../plant_sites.py) (the sites),
[`planted_edits.py`](../planted_edits.py) (v1's render, manifest checks, worklist; v2 passes
its own salt and prefix in), [`planted_edits_admission.py`](../planted_edits_admission.py)
(the gate's one admission reader).

| file | what it is | written by |
|---|---|---|
| `plants.jsonl` | one row per plant or decoy: provenance, the crop, the label, the output's checksum | `generate` |
| `blind_check.jsonl` | the owner's listen, as truth-site skeletons | `generate` |
| `words.json` | the reference and word offsets of each worklist ayah | `generate` |
| `summary.json` | the walk, refusals by reason, the excluded reciters, each render's residual voicing | `generate` |
| `verdicts.jsonl` | the owner's answers to the sitting | copied from scratch after the sitting |
| `run-note.md` | the run's environment, counts, determinism evidence, the page and the gate | hand |

Audio stays in scratch. `SHA256SUMS` is written beside the audio and verified against both
backups below.

## The sites

A site is one of #343's train-half pairs (`plant_sites.plan_plants`: the #335 sukun oracle
plus the adjacent anchored vowel emission and its join clearance) whose C2's emission is
anchored and is **acoustically voiceless**, and whose C1 is neither qalqala (`قطبجد`) nor a
sonorant (`لمنروي`):

- tier 1, `VOICELESS_C2 = تثخسشصفكطق` — today's recited voiceless obstruents, ط and ق included;
- tier 2, `BREATHY_C2 = حه` — often breathy-voiced between vowels, so the offset is weak.

The tajweed `hams` flag is not used: it is a classical category and disagrees with today's
recitation on ط and ق. Every tier-2 site ranks after every tier-1 site and is walked only
when tier 1 cannot fill the cut; `summary.json` reports `tier2_used`.

Reciters with a `not_hafs` verdict anywhere are excluded whole, as are
`PLANT_SITTING_NOT_HAFS = {32, 51, 78, 586}` (#343's eval sittings' six notes). The verdict
ids are mapped to reciters through the staging registry, then the committed mining pool
manifest (`mining_pool/clips.jsonl`, architect r5 answer 4), then by a `spkNNNN` in the file
name; an id that names none is reported in `unresolved_not_hafs_ids` and never guessed. (The
current hash-named id is not in the pool, so it stays unresolved; its reciter is still covered
by the constant.) The full excluded set is recorded in `summary.json`, so the run reproduces
after the verdicts file changes.

## The finder

`find_voicing_run(x, lo, hi)` slides a 456-sample (28.5 ms, `WINDOW = 2 · 16000/70`, the
shortest window `waveform_edits.period` accepts) frame on the 5 ms hop (`HOP = 80`) inside
`[C1 emission end, C2 emission end]`. A frame is voiced when it is periodic **and** its first
and last hop carry at least `ENERGY_FRACTION = 10%` of the window's loudest hop energy:

- periodicity rejects a loud consonant (the fixture's noise is louder than its vowel);
- the two energy checks reject a faint but still periodic vowel tail (about -43 dB in the
  fixture), which would otherwise extend the run far past the voicing offset.

The run is the longest contiguous stretch of voiced frames, from the first frame's start to
the last frame's end. Boundaries therefore carry the frame's 28.5 ms resolution; the fixtures
pin the onset and offset to two hops (10 ms) at 80-160 Hz.

The finder becomes the pair's `[start_sample, end_sample)`; `render_plant_pair` is v1's,
unchanged: the plant removes the whole run, the decoy the same start with `⌊n/2⌋` of its `n`
periods plus the remainder (it keeps `⌈n/2⌉`), both through the 10 ms crossfade, the one
join, the same period estimate, and v1's pair invariants.

## The walk

Candidates are salted-ranked by pair id (`issue-379-plant-v2-v1`), tier 1 then tier 2. The
walk takes the first 20 that survive the finder and render with at most **one pair per
recording** and **two per reciter**, and counts a skipped candidate by reason: `no_voicing_run`,
`not_periodic`, `too_few_periods`, `does_not_fit`, `cap`. Taking a prefix never reorders the
earlier pairs, so staging a little past the cut is safe. `summary.json` records `walked_clips`
(every candidate reached, refused ones included, in walk order) and `staged_clips` (the
distinct recordings whose audio was read). v2 pair ids carry the prefix `vowel_run:` and its
own salt, so no item id or opaque file name collides with v1's.

## The instruments (reported, never gates)

- **Residual voicing.** `summary.json`'s `residual_voiced` gives, per item, the voiced
  duration of `[C1 emission end, C2 emission end + length change]` in the rendered waveform,
  in `samples` and `periods`. It is the same 456-sample-frame finder, so a residual shorter
  than 28.5 ms reads 0: the number is a floor, not a sample-exact count. The decoy keeps about
  half the vowel. Reported, never a gate.
- **The base teacher's re-decode.** `python -m tadabur.plant_v2_redecode --run-dir <run dir>
  --out tools/tadabur/plant_v2/teacher_check.json` decodes every render with the base teacher
  at the pinned `tlog_ident.BASE_REVISION`, and asks whether the dropped vowel is still
  decoded after the carrier; a carrier the join moved out of its aligned run is reported
  `null`, not guessed. Its counts are quoted in `run-note.md`. Reported, never a gate.

## The run

From `tools/` on `cuda-dev` or NAS scratch, with the shard index and staged clips under one
scratch root (the v1 recipe's staging applies; only the train frame is used here).

No `--words` is passed: #343's `planted_edits/words.json` is the eval sitting's, not the
train frame's, so the reader phonetizes the frame's 497 ayat with the installed
`quran-transcript` revision (about 16 s; a reference that disagrees raises rather than being
skipped). Passing a words file is only for a frame whose ayat it covers.

```bash
SCRATCH=/root/scratch/issue-379
python -m tadabur.plant_v2 generate \
    --timed tadabur/synthetic_edits/base_frames.json \
    --audio-dir "$SCRATCH/stage/clips" \
    --out-dir "$SCRATCH/stage/plants1" \
    --verdicts tadabur/listening_session/verdicts.jsonl \
    --count 20
python -m tadabur.plant_v2 generate \
    --timed tadabur/synthetic_edits/base_frames.json \
    --audio-dir "$SCRATCH/stage/clips" \
    --out-dir "$SCRATCH/stage/plants2" \
    --verdicts tadabur/listening_session/verdicts.jsonl \
    --count 20
cd "$SCRATCH/stage/plants1" && find . -type f -print0 | sort -z \
    | xargs -0 sha256sum > ../SHA256SUMS
```

Compare the two runs file by file; the manifests, the worklist, the words, the summary and
every rendered WAV must be byte-identical. `generate` refuses a source that is not staged for
`synthetic_edit` and runs v1's `check_split` and `check_disjoint`, so a wrong `--timed` file
cannot turn unseen-shard or another use's audio into "train" plants. Copy the committed
artifacts into `tools/tadabur/plant_v2/` (`plants.jsonl`, `blind_check.jsonl`, `words.json`,
`summary.json`, `provenance.json`, `teacher_check.json`, `SHA256SUMS`; audio stays in
scratch).

**Backups.** Both are verified against the committed `SHA256SUMS`; the cuda-dev copy is
scratch, not a backup:

- primary: `/Volumes/NetBackup/HifzGuide/plant-v2-pilot-2026-12/` (pulled by the Mac);
- second: `~/HifzGuide-backups/plant-v2-pilot-2026-12/` on the Mac.

## The page

The same blind edit-check page, port 8004, with `--keep-edit-order` (v1 holds 8003):

```bash
touch <scratch>/worklist.jsonl
python -m tadabur.listening_session fetch --audio-dir <local dir> \
    --worklist <scratch>/worklist.jsonl \
    --edit-check tadabur/plant_v2/blind_check.jsonl \
    --edit-words tadabur/plant_v2/words.json \
    --edit-remote "$SCRATCH/stage/plants1/audio"
python -m tadabur.tashkeel_audit_ui --audio-dir <the same local dir> \
    --edit-check tadabur/plant_v2/blind_check.jsonl \
    --edit-words tadabur/plant_v2/words.json \
    --worklist <scratch>/worklist.jsonl \
    --review <scratch>/review.jsonl \
    --verdicts <scratch>/verdicts.jsonl \
    --keep-edit-order --host 0.0.0.0 --port 8004
```

A plant and its decoy sit half a list apart; the page must keep the worklist's order, or its
seeded shuffle would put them side by side (`edit_check.check_page_order` refuses otherwise).
The sitting takes about 15 minutes. After it, copy the scratch verdicts over the tracked
`plant_v2/verdicts.jsonl` and commit them.

## The gate (owner-approved 2026-12-06, #343 ruling 5)

Pass when **plant admission ≥ 14/20, pair admission ≥ 12/20 and ≤ 2 items are heard as
unnatural**. `plant_v2.gate_passes` is that rule; `plant_v2.readout(verdicts, worklist,
plants)` counts through `tadabur.planted_edits_admission.read_admission_and_judged` under the
train split and this work's salt, and refuses a population that is not the pilot's 20 pairs —
14 of 19 cannot pass. Its `unnatural` is `unnatural_count` over the validated items, so an
unnatural answer still counts when the mark heard was wrong or unclear (the admission's
first-rejection buckets stop at those). Do not write a second admission reader. The readout
command applies it and writes the record:

```bash
python -m tadabur.plant_v2 readout \
    --verdicts tadabur/plant_v2/verdicts.jsonl \
    --worklist tadabur/plant_v2/blind_check.jsonl \
    --plants tadabur/plant_v2/plants.jsonl \
    --out tadabur/plant_v2/readout.json
```

The shared admission-only CLI reads the same inputs — the components of the gate, not the
gate — with the v2 paths and salt spelled out:

```bash
python -m tadabur.planted_edits_admission \
    --verdicts tadabur/plant_v2/verdicts.jsonl \
    --worklist tadabur/plant_v2/blind_check.jsonl \
    --plants tadabur/plant_v2/plants.jsonl \
    --split train --salt issue-379-plant-v2-v1 \
    --out tadabur/plant_v2/admission.json
```

The 2026-12-07 sitting failed the gate:

| criterion | measured | threshold | result |
|---|---|---|---|
| plants admitted | 14/20 | ≥ 14 | pass |
| pairs admitted | 7/20 | ≥ 12 | fail |
| items heard unnatural | 11/40 | ≤ 2 | fail |

`readout.json` and `verdicts.jsonl` are the committed record; the counts and the comparison
with the pre-listen instrument are in `run-note.md`. Per ruling 5 the synthetic dropped-vowel
route closes and this result is the second negative.

One dated exception, decided 2026-12-07 after principal r2: the **7 admitted pairs** stay as a
reported-only probe line in the #338 phase-2 and #345 readouts — per arm, never pooled, never
a bar, never a τ input, never training. See
[`decision-2026-12-07-probe-pairs.md`](decision-2026-12-07-probe-pairs.md).

- **Pass:** plants become a secondary catch source (`planted_v2`: a multi-reciter population
  with a voiceless C2, stated as such) and candidate training negatives. Each use is a new
  dated decision.
- **Fail:** close the synthetic dropped-vowel route and commit the result as a second
  negative. The 7-pair probe above is the only surviving use, and it is report-only.
