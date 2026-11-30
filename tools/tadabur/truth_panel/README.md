# Owner truth panel (#339)

The blind panel the owner sits: a random stratum with Horvitz–Thompson weights plus
teacher-flagged and teacher-passed strata, drawn from the #337 look slice (`fresh.look` only —
the confirm slices stay sealed). A mid-word sukun or haraka site asks **which mark did you hear**
(fatha, damma, kasra, sukun, unclear); every other item asks the word question (correct,
mistake, unclear). This directory holds the committed draw, its blind worklist and the owner's
verdicts.

The committed draw is the real one from the #337 look slice: seed
`tlog-fresh-2026-11:truth-panel`, sizes 40/40/40, and the flag rule
`tadabur.panel_rules:teacher_disagrees_here`. Re-running the command below with the same inputs
reproduces the same bytes.

## What the draw writes

- `draw.json` — the manifest and the **key**: seed, sizes, every stratum's population, drawn
  count and weight, the items it drew (with the clip's `audio_sha256` and the teacher's
  whole-clip decode and the site's prescribed mark), and the rows it could not phrase and had to
  skip. It is the key: never show it to the listener.
- `worklist.jsonl` — the blind page's file: one row per drawn item, an opaque id, the ayah, the
  reference, the word offsets, the place questioned and the clip's SHA-256. No stratum, weight,
  teacher output or prescribed mark reaches it.
- `provenance.json` — the base teacher as the only parent.

`verdicts.jsonl` and `review.jsonl` are written by the listening UI during the sitting and
committed after it.

## Draw on cuda-dev

The draw reads only the look manifests, the fresh decode and identification trees and the sliced
references; it loads no model and no audio. From the repository on cuda-dev:

```bash
cd ~/HifzGuide/tools
python -m tadabur.truth_panel draw \
    --fresh-dir tadabur/tlog/fresh \
    --out-dir tadabur/truth_panel \
    --decodes-dir /root/scratch/issue-337-fresh/decodes \
    --ident-dir /root/scratch/issue-337-fresh/ident \
    --flag-rule tadabur.panel_rules:teacher_disagrees_here \
    --seed tlog-fresh-2026-11:truth-panel \
    --random 40 --teacher-flagged 40 --teacher-passed 40
```

`--fresh-dir` is the committed slice: the producer record binds its `look.jsonl` by a
repository-relative path, so a copy of the look manifest elsewhere refuses the gate.
`--decodes-dir` is `tlog_fresh.decode`'s out-dir (the tree whose rows carry the teacher's
`spans`) and `--ident-dir` is `tlog_fresh.identify`'s (both required); the draw joins them on the
row key and refuses a tree whose producer record does not name the pinned base teacher.
`--flag-rule module:function` is required: the rule is called with each frame item and its name is
recorded in `draw.json`. `tadabur.panel_rules:teacher_disagrees_here` is the real one: the base
teacher's decode disagrees at this item's own carrier, mark or word, after normalising what
Muraja ignores and aligning the reference inside the decode (edlib infix). `teacher-decode-mismatch`
stays available only with `--allow-synthetic`, because whole-clip inequality flags every item of
a clip for one difference.

Rows the panel cannot phrase from one ayah — straddling spans, unlabelled rows, rows above
D_max — are skipped and counted in `draw.json`'s `skipped`, never silently dropped from the
strata.
Sizes larger than a stratum's population are clamped, and every stratum's size is a prefix of one
fixed salted ordering, so enlarging a stratum later only appends items.

The sizes and the seed are the owner's; a re-draw with the same seed and sizes reproduces the
same bytes. The gate runs before anything else: the slice's `meta.json` must be bound to the
committed, owner-approved `docs/tlog-fresh-slices-amendment.md` (which lands with the real carve)
**and** its `provenance.json` must be the base teacher's label run for this look manifest, with a
carve record whose amendment, salt and bounds match the meta. The meta's salt must be the
amendment's own `**Salt:**` line, so the real carve's salt and the draw's are one value. A copied
amendment hash, a test salt (with or without a matching record), a missing `**Salt:**` line or a
missing producer record refuses.
A synthetic or test-salt slice draws only behind `--allow-synthetic`, and its manifest then says
`"synthetic": true`:

```bash
python -m tadabur.truth_panel draw --fresh-dir /tmp/fresh --out-dir /tmp/panel \
    --decodes-dir /tmp/decodes --ident-dir /tmp/ident \
    --allow-synthetic --flag-rule teacher-decode-mismatch \
    --seed test-seed --random 8 --teacher-flagged 8 --teacher-passed 8
```

Before committing a real draw, check that the flagged share
(`teacher_flagged.population / (teacher_flagged.population + teacher_passed.population)`) is at
most about 30%. A larger share means the rule is flagging what Muraja ignores, and the rule needs
revising before the sitting rather than after it.

## Serve the sitting

The panel is served by the existing listening UI (no new server), from the look clip cache where
each clip's source bytes are `<audio_sha256>.audio`, in one seeded queue with the word questions
last. The page is blind: no stratum, weight, teacher output, prescribed mark, audio path or item
id is sent, and each clip is checked against its SHA-256 before the server starts.

The draw never reads audio, so the cache must be populated before the sitting:
`tadabur.tlog_eval_decode.cache_selection` with the drawn rows (join `draw.json`'s items to
`look.jsonl` on `split`/`shard_file`/`row`) downloads only their shards and stores each clip under
its `audio_sha256`. The page refuses to start while one drawn clip is absent or differs, so build
it and check it with `tadabur.tlog_eval_decode.cache_coverage` on the same rows first.

```bash
cd ~/HifzGuide/tools
python -u -m tadabur.tashkeel_audit_ui \
    --panel tadabur/truth_panel/worklist.jsonl \
    --clip-cache /root/scratch/tlog/fresh-clips \
    --verdicts tadabur/truth_panel/verdicts.jsonl \
    --review tadabur/truth_panel/review.jsonl \
    --host 0.0.0.0 --port 8000
```

Open `http://cuda-dev:8000` (10.0.1.195) from the owner's device. Port 8000 may still be held by
the #311 UI, which is left running; when it is busy, serve the panel on `--port 8001` instead and
open `http://cuda-dev:8001`. `--verdicts` and `--review` default to
`verdicts.jsonl` and `review.jsonl` beside the worklist, which is what the commands above use;
each answer is written straight to `verdicts.jsonl`, keyed by the item's draw id, so the sitting
resumes after a restart and after every sitting commit.

## After the sitting

Commit the draw with its verdicts — never the audio, and never a re-drawn worklist beside old
verdicts:

```bash
git add tools/tadabur/truth_panel/draw.json tools/tadabur/truth_panel/worklist.jsonl \
    tools/tadabur/truth_panel/verdicts.jsonl tools/tadabur/truth_panel/review.jsonl \
    tools/tadabur/truth_panel/provenance.json
git commit -m "Truth panel: owner verdicts (#340)"
```

## Tests

```bash
scripts/test.sh tadabur/test_panel_rules.py tadabur/test_truth_panel_phase2.py \
    tadabur/test_truth_panel_artifacts.py tadabur/test_truth_panel_draw.py \
    tadabur/test_truth_panel_page.py
```

The tooling tests (`test_panel_rules.py`, `test_truth_panel_phase2.py`,
`test_truth_panel_draw.py`, `test_truth_panel_page.py`) run on `tadabur/truth_panel_fixtures.py`,
a synthetic look slice shaped like #337's `look.jsonl`: no tlog row is drawn, no audio is read,
no model is loaded, and no `fresh.confirm.*` manifest is opened.
`test_truth_panel_artifacts.py` reads only the committed look manifest and the committed draw, and
pins what the real one must say; it stays red until that draw lands.
