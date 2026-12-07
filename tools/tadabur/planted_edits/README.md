# Planted dropped-vowel edits and their matched decoys (#343)

The clean-tlog fine-tune (PRD #333) needs the negative example it exists for: a student drops
a short vowel, so CV.CV is heard as CVC.CV — a sukun where the reference has a haraka. These
items plant that mistake in real recitation audio by **cropping the vowel's own emission**, so
the consonant before it is heard sakin, and pair every plant with a **decoy** made from the
same vowel at the same sample so no splice artefact can stand in for the mistake.

> **v1 failed admission: 0 of 116 eval pairs (2026-12-06).** The crop is the teacher's
> emission step — one or two 40 ms CTC frames (7 of the 116 eval plants crop two) — not the
> acoustic vowel, so most of the vowel remains audible; the plants are not training material. `EVAL_SITTING.md` records the result and why.

Code: [`tools/tadabur/plant_sites.py`](../plant_sites.py) (where a vowel may be planted, from
the reference and the teacher's timing), [`planted_edits.py`](../planted_edits.py) (render,
manifest, split, worklist, the run's commands). The crop is
[`waveform_edits.crop`](../waveform_edits.py), the same one #88's edits use.

| file | what it is | written by |
|---|---|---|
| `plants.jsonl` | one row per plant or decoy: provenance, the crop, the label, the output's checksum | `generate` |
| `summary.json` | pairs and items per half, refusals by reason, render paths, audio length | `generate` |
| `blind_check.jsonl` | the owner's listen, as truth-site skeletons | `generate`, `blind-check` |
| `words.json` | the reference and word offsets of each worklist ayah | `generate`, `blind-check` |
| `eval_clips.jsonl` | the eval half's clips, in selection order | `select` |
| `eval_selection.json` | the selection's provenance: index checksum, salt, cap, count, exclusion counts, selection checksum | `select` |
| `provenance.json` | the run's parents (Tadabur index, base teacher, phonetizer) and output checksums | written from `run-note.md` |
| `verdicts.jsonl` | the owner's eval sitting: one row per judged item, answers only | the sitting (copied from scratch) |
| `admission.json` | the eval half's admission under ruling 5, per role and per haraka | `planted_edits_admission` |
| `EVAL_SITTING.md` | the sitting's readout: rates, why the plants failed, the owner's caveat | hand |
| `SHA256SUMS` | SHA-256 of every judged WAV backed up to the NAS | `sha256sum` on cuda-dev |
| `run-note.md` | the run's environment, counts, determinism evidence and the page | hand |

Both halves have been generated: `summary.json` and `run-note.md` carry the counts. The eval
half is 400 clips and 116 pairs from the 40 `h448`-unseen shards; the train half is 150
pair-bearing clips of #88's frame (600 timed clips) and 184 pairs, its audio re-cut from the
121 shards those clips sit on. `plants.jsonl` is the union (600 items, 300 pairs).
`blind_check.jsonl` and `words.json` stay the **eval sitting's** worklist, exactly as
generated for its page: a run renders one worklist for the halves it generates, and the train
half's worklist is not drawn, since v1 plants are not training material (below). The owner's
eval verdicts are committed after the sitting.

## The site: CV.CV inside one word, where the drop makes CVC.CV

A site is the C1 of a window `C0 V0 C1 V1 C2 V2` that lies inside **one word**:

- C1 is neither the first nor the last letter of its word. A dropped word-final haraka in
  wasl is confusable with a legitimate pause, which Muraja exempts;
- V0, V1 and V2 are vowels (V1 one of the three harakat, so it is the letter that is
  cropped), and C2 is a consonant other than C1 — dropping V1 cannot leave three consonants
  in a row or turn C1 into a geminate;
- a doubled consonant can sit in no half of the window: a geminate is written doubled, and the
  vowels V0, V1 and V2 on either side of C1 and C2 rule that out.

**The sukun rule is [#335](../sukun_reference.py)'s, not a second one.** A window is a site
only when the *planted* reference (V1 dropped, every later word offset moved back one) gives
`sukun_sites` a mid-word sukun at C1 and the unplanted one gives none. `check_manifest`
asserts the same oracle on every committed row, so the manifest cannot drift from the rule.

The window exists only where the base teacher emitted C1 and V1 as adjacent emissions with
both of the crop's 10 ms crossfade halves falling between emissions: nothing is cut where the
teacher heard something else, and no consonant is blended into the join. A site whose letters
were not anchored is not planted.

## The decoy: the same crop, at the same sample, shorter

| | crop | label |
|---|---|---|
| plant | `[s, s + L)` — all of V1's emission | `sukun` |
| decoy | `[s, s + ⌊n/2⌋·p + r)` — the first half of V1's `n` periods of `p` samples, plus `r`, the remainder V1 carries past those `n` periods | `unchanged` |

Both go through the same crop, the same Hann crossfade and one join at the same sample `s`,
both are rendered with the **period estimated on the whole vowel** (never a re-estimate of a
shorter crop), and the plant must be at least four periods long (`n ≥ 4`, so the decoy keeps
at least two). Otherwise the pair is `Unusable` and counted (`not_periodic`,
`too_few_periods`, `does_not_fit`).

The decoy takes `r` as well as its whole periods so that both crops lose whole periods and
retime the same `RETIME_PERIODS` periods after the join by the same remainder: the pitch
contour right of the join is identical, and the only difference is which vowel samples were
dropped. The audio left of the join is byte-identical between plant and decoy — nothing
(plant) or at least half the vowel (decoy) follows it. A listener hears the decoy as a
hurried short vowel, which is still a haraka.

`check_manifest` refuses a pair whose plant and decoy differ beyond the crop: another crop
start, another kind, another render path, a decoy that removes as much as the plant or
nothing, swapped labels, labelled references that do not follow the role, an output of the
wrong length, a name that is not the opaque one, or an output that clips.

Rows carry the source clip's `audio_filename`, `shard`, `row_index`, `reciter_id`,
`surah_ayah`, `num_samples` and `audio_sha256`; the source's `reference`, `word_offsets` and
`reference_index` (C1); `change` (`kind: crop`, the replaced span); `length_change`; `render`
(`path`, `period_samples`, `changed_start`, `changed_end`); and `output` (the file's
`audio_filename`, `num_samples`, `audio_sha256`, `peak`).

## The split: #88's frame for training, h448-unseen shards for evaluation

- `planted_edit.train` items come from #88's frame
  ([`synthetic_edits/base_frames.json`](../synthetic_edits/base_frames.json)): clips staged
  with use `synthetic_edit`, whose reciters appear in no evaluation item.
- `planted_edit.eval` items come from clips staged for this work (use `planted_edit`) out of
  the 40 shards `h448` never trained on, chosen by `select` (below) and staged from recordings
  no other use has (checked against the staging registry and the exposure registry's
  evaluation uses).

`check_split` refuses a reciter, a recording (audio checksum) or a shard row on both sides, a
pair split apart, an eval plant on a trained shard, a train plant on an unseen shard, and an
empty half. `check_unused_eval_sources` refuses an eval source another use has, and any source
on a shard `h448` trained on or on a row the registry ties to one (a checksum alias or a
probable copy): the unseen shards alone do not make a recording unseen. `planted_edit.eval` is
in [`TRAINING_BARRED_USES`](../exposure.py): no training or tuning stream may hold its
recordings, not even as an alias or a probable copy. `planted_edit.train` is a
training use of this PRD.

The exposure registry rows are `planted_edits.exposure_rows` (every source clip whole, under
its half's use), and `python -m tadabur.exposure build --index <the full shard index>`
re-derives `exposure/planted_edit.train.jsonl` and `exposure/planted_edit.eval.jsonl` from
`plants.jsonl`: the eval half's 100 source recordings and the train half's 150.

## The blind page

`blind_check.jsonl` is the owner's listen, one truth-site skeleton per item, and `words.json`
is the reference and word offsets of each ayah it names. They feed the existing page. The
committed pair is the **eval sitting's** 232 items; `--half train` can render a train-only
worklist, but the train half's listen is suspended: v1 plants are not training material.

```bash
touch <scratch>/worklist.jsonl            # empty: no session rows are fetched or queued
python -m tadabur.listening_session fetch --audio-dir <local dir> \
    --worklist <scratch>/worklist.jsonl \
    --edit-check tadabur/planted_edits/blind_check.jsonl \
    --edit-words tadabur/planted_edits/words.json \
    --edit-remote /root/scratch/issue-343/stage/plants/audio
python -m tadabur.tashkeel_audit_ui --audio-dir <the same local dir> \
    --edit-check tadabur/planted_edits/blind_check.jsonl \
    --edit-words tadabur/planted_edits/words.json \
    --worklist <scratch>/worklist.jsonl \
    --review <scratch>/review.jsonl \
    --verdicts <scratch>/verdicts.jsonl \
    --keep-edit-order --host 0.0.0.0 --port 8003
```

`--keep-edit-order` is not optional here: the page queues #88's items in a seeded shuffle,
which would put a plant beside its decoy, so it serves these in the worklist's own order and
refuses a planted worklist without the flag (`edit_check.check_page_order`).

The page shows each item's words as regular Quran text — its ayah, every tashkeel stripped,
dagger alif and every other mark as well — with the carrier letter marked on its own word, as
the truth panel does (`edit_check.edit_text` over `truth_panel_worklist.panel_text`). Resolving
those words phonetizes each ayah once at startup, about 7 s for the 232 committed items, and
the port opens after it; the worklist's phoneme reference never reaches the page. The committed
`blind_check.jsonl` and `words.json` do not change.

`--worklist`, `--review` and `--verdicts` are this work's own: an empty worklist keeps the
session's rows (`listening_session/worklist.jsonl`) out of the queue and out of `fetch`, and
the page's default review and verdicts files are #88's (`listening_session/review.jsonl`,
`listening_session/verdicts.jsonl`). The three live in the run's scratch root between
sittings. After each sitting, copy the scratch verdicts over the tracked file and commit them:

```bash
cp <scratch>/verdicts.jsonl tools/tadabur/planted_edits/verdicts.jsonl
```

`tools/tadabur/planted_edits/verdicts.jsonl` is the one tracked verdicts file (whitelisted in
`.gitignore`); `<scratch>/verdicts.jsonl` is not, and a lost scratch root loses the owner's
answers. `--host 0.0.0.0 --port 8003` serves the page to the LAN; 8000-8002 are the listening
page, the #340 panel and S5's fallback.

After the sitting, `python -m tadabur.planted_edits_admission` reads the verdicts with the
manifest's eval rows and the worklist and writes `admission.json`: the pair, plant and decoy
rates of ruling 5, the rejection reasons, and each haraka's split. `EVAL_SITTING.md` reports
those numbers and why the plants failed (the train half is suspended); the judged audio is
backed up to the NAS and `SHA256SUMS` (committed) pins it, but the audio itself is not
committed.

Each row names the item's opaque audio file and the **source's** reference, carrier, mark and
prescription — a plant and its decoy read identically — and never the pair, the role or the
source clip. The worklist order is the pairs' first items in salted hash order, then their
second items in the same order, so a plant and its decoy are `len(pairs)` apart, and the page
serves that order unchanged under `--keep-edit-order`; the first role of each pair is a hash of
a pair id that never reaches the page. A manifest of fewer than three pairs is refused: it
cannot keep two items between a pair. The listener answers what was
said at the carrier (the page offers the four marks, sukun included, and `unclear`) and whether
it sounds natural. The verdicts are committed to a later file, after the sitting.

## Reproducing (cuda-dev or NAS scratch; never the Mac's internal disk)

From `tools/`, with the scratch root defined once and, under it, the shard index of the 40
`h448`-unseen shards and the full 385-shard index:

```bash
SCRATCH=/root/scratch/issue-343
# The eval selection: select writes the clips and how it made them; both are committed.
python -m tadabur.planted_edits select --index "$SCRATCH/stage/shard_index.jsonl" \
    --out tadabur/planted_edits/eval_clips.jsonl --count 400 \
    --provenance tadabur/planted_edits/eval_selection.json
python -m tadabur.planted_edits stage --index "$SCRATCH/stage/shard_index.jsonl" \
    --clips tadabur/planted_edits/eval_clips.jsonl --audio-dir "$SCRATCH/stage/clips" \
    --shard-cache "$SCRATCH/stage/hf_cache" --workers 4
python -m tadabur.planted_edits decode --clips tadabur/planted_edits/eval_clips.jsonl \
    --audio-dir "$SCRATCH/stage/clips" --out "$SCRATCH/stage/eval_frames.json"
# The train half, later and in the background: only the frame clips that carry a pair.
python -m tadabur.planted_edits stage-train --index "$SCRATCH/stage/full_index.jsonl" \
    --train-timed tadabur/synthetic_edits/base_frames.json \
    --audio-dir "$SCRATCH/stage/clips" --shard-cache "$SCRATCH/stage/hf_cache" --workers 1
# The eval half alone first (its page is served before #88's frame is staged), then both.
python -m tadabur.planted_edits generate --half eval \
    --eval-timed "$SCRATCH/stage/eval_frames.json" --audio-dir "$SCRATCH/stage/clips" \
    --out-dir "$SCRATCH/stage/plants"
python -m tadabur.planted_edits generate \
    --train-timed tadabur/synthetic_edits/base_frames.json \
    --eval-timed "$SCRATCH/stage/eval_frames.json" --audio-dir "$SCRATCH/stage/clips" \
    --out-dir "$SCRATCH/stage/plants"
python -m tadabur.planted_edits blind-check   # redraw the worklist, no audio needed
```

`select` reads the unseen shards' index and writes the eval half's clips in selection order:
rows on an `h448`-unseen shard, 1.5-50 s, phonetizable, barred by neither the exposure
registry nor another use's staging (the bans `check_unused_eval_sources` applies), and from
reciters #88's frame does not use. Order is the salted rank of the file name under `SALT`,
at most three clips per reciter, and `--count` cuts a prefix: a longer selection only adds
tail clips, so a run can start small and be extended without reselecting the earlier clips.
`--provenance` records the index's SHA-256, `SALT`, the per-reciter cap, the count, the rows
dropped per rule and the selection's own SHA-256, so the committed `eval_clips.jsonl` can be
regenerated and checked against it. Both files are committed (`eval_clips.jsonl` is
whitelisted in `.gitignore`): they pin which clips the eval half uses and which index they
came from. `stage` then stages exactly those names (`requested_clips`); `decode` reads the
selection and writes the frames `generate` reads.

`generate --half eval` renders one half alone, writing the manifest, summary, worklist and
words the sitting needs before #88's frame is staged; `--half train` is the same for the
train half, and the default `both` writes both. A half's items are the bytes a full run gives
them: item ids are salted per pair, and neither half's planning or rendering reads the other.

`generate` needs the frames' ayat phonetized (or a `--words` file from the same phonetizer
revision) to get their word offsets; every clip's staged WAV is verified against its registry
row, and a re-run is deterministic (salted ids and order only). The audio goes to
`--out-dir/audio` and stays there: the manifest, the worklist and the checksums are what gets
committed. `stage` reads each 2.4 GB shard once, `--workers` of them at a time, and rewrites
the staging registry after every shard, so a resumed run re-verifies rather than re-downloads.

`stage-train` stages the train half the same way, shard by shard, but names far fewer clips:
#88's 600 frame clips sit one or two per shard, and only those `plan_half` makes a pair on
need their audio (the frame's timing is committed, so the plan needs no audio). It writes no
registry row -- #88 already recorded every frame clip's checksum and length, and a re-staged
clip whose bytes differ from them is refused -- and `--workers 1` because the box killed
multi-shard staging with exit 137. #88's own staged audio is gone from the box (and nowhere on
the NAS), so the train half is re-cut from the shards the frame was made from.
