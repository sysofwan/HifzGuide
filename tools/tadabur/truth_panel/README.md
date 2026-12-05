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

`superseded/` holds the first draw and the owner's 26 answers on it: that draw showed every
window **one word late** (#340 — the ident tree's 1-based span was sliced as if it were
0-based), so its answers were given on words the clip did not recite. It is kept for the record
and so the carry-over below stays re-derivable; never serve it. `carried_verdicts.jsonl` holds
the answers that still ask the same question on the redrawn panel.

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
references; it loads no model and no audio. From the box's checkout on cuda-dev (it must be at
the commit that carries this draw):

```bash
cd /root/repos/HifzGuide/tools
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

Rows the panel cannot phrase from one ayah — straddling spans, unlabelled rows, rows whose page
ayah is the tlog filename the model never confirmed (`label_source == "filename"`, counted
`not_confirmed`), rows above D_max — are skipped and counted in `draw.json`'s `skipped`, never
silently dropped from the strata. A row the model confirms or identifies is drawn even when its
recitation check failed: model and filename agree on the ayah, so the clip does recite it.

Sizes larger than a stratum's population are clamped, and every stratum's size is a prefix of one
fixed salted ordering, so enlarging a stratum later only appends items.

The sizes and the seed are the owner's; a re-draw with the same seed and sizes reproduces the
same bytes. The gate runs before anything else: the slice's `meta.json` must be bound to the
committed, owner-approved `docs/tlog-fresh-slices-amendment.md`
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

## The #340 redraw

The first draw sliced the ident tree's 1-based span (`word_from..word_to`) as if it were
0-based, so every window started **one word late** and the owner's answers were given on words
the clip did not recite. The provider now slices `words[word_from - 1:word_to]` (the tanween
list alike) and refuses a span outside the ayah. A row whose page ayah is the tlog filename the
model did not confirm is skipped (`not_confirmed`), so the redraw asks only about ayat the model
hears; the owner's answers on the first draw are kept under `superseded/`.

Redraw with the commands above, unchanged — same seed `tlog-fresh-2026-11:truth-panel`, same
40/40/40 sizes and `tadabur.panel_rules:teacher_disagrees_here` — on cuda-dev. Run it twice into
two scratch directories and `cmp draw.json`, `worklist.jsonl` and `provenance.json`: the draw is
deterministic, so the committed bytes must match a second run. The redraw writes only `draw.json`,
`worklist.jsonl` and `provenance.json`; `superseded/` is never written again.

Then carry the old answers over. An answer carries only when the new item is the same question
about the same audio — same clip (`audio_sha256`), same ayah, same target word number in the
ayah, same prescribed mark and same carrier letter — never by matching word text, because an
ayah can recite one word twice (2:155 has `من` at words 3 and 7):

```bash
cd tools && python -m tadabur.truth_panel_carryover
```

It prints how many of the 26 carry and writes `carried_verdicts.jsonl` in the page's format,
keyed by the new draw's ids. Seed the redeployed page's verdicts from it (it is not the
superseded file):

```bash
cp tadabur/truth_panel/carried_verdicts.jsonl tadabur/truth_panel/verdicts.jsonl
```

Before the sitting, check the new draw: no item whose page ayah is the unconfirmed filename
(`draw.json`'s `skipped.not_confirmed` counts the refused rows), every item's target word inside
the model's span, and the flagged share at most about 30%. `tadabur.truth_panel_xcheck` checks
the drawn items against the base teacher and h448 on cuda-dev.

## Serve the sitting

The panel is served by the existing listening UI (no new server), from the look clip cache where
each clip's source bytes are `<audio_sha256>.audio`, in one seeded queue with the word questions
last. The page is blind: no stratum, weight, teacher output, prescribed mark, audio path or item
id is sent, and each clip is checked against its SHA-256 before the server starts. It shows each
item's words as regular Quran text — the Uthmani window the clip recites, every tashkeel
stripped — with the questioned place marked on that text; the worklist's phoneme reference never
reaches the page. Recovering those windows phonetizes candidate spans once at startup, which takes
about 15 s for the committed draw; the port opens after it.

The draw never reads audio, so the cache must be populated before the sitting. From `tools/` with
the `hifzguide` env active, this joins `draw.json`'s items to `look.jsonl` and caches exactly the
drawn clips, then verifies every one:

```bash
python - <<'PY'
import json
from pathlib import Path

from tadabur.tlog_eval_decode import cache_coverage, cache_selection
from tadabur.tlog_index import read_jsonl

panel = json.loads(Path("tadabur/truth_panel/draw.json").read_text(encoding="utf-8"))
wanted = {(item["split"], item["shard_file"], item["row"]) for item in panel["items"]}
rows = [row for row in read_jsonl(Path("tadabur/tlog/fresh/look.jsonl"))
        if (row["split"], row["shard_file"], row["row"]) in wanted]
cache = Path("/root/scratch/tlog/fresh-clips")
shards = Path("/root/scratch/tlog/fresh-shards")
print(cache_selection(cache, shards, rows=rows))
print(cache_coverage(rows, cache))
PY
```

`cache_selection` downloads one shard at a time and deletes it once read; pass
`shard_index=`/`shard_count=` to split the shards across processes. The page refuses to start
while one drawn clip is absent or differs, so `cache_coverage` must report `"missing": 0`.

The page must outlive the shell that starts it, so launch it detached (`setsid nohup ... &`), bound
to every interface, record its PID, and verify it from the LAN address after a few seconds:

```bash
cd /root/repos/HifzGuide/tools
setsid nohup python -u -m tadabur.tashkeel_audit_ui \
    --panel tadabur/truth_panel/worklist.jsonl \
    --clip-cache /root/scratch/tlog/fresh-clips \
    --verdicts tadabur/truth_panel/verdicts.jsonl \
    --review tadabur/truth_panel/review.jsonl \
    --host 0.0.0.0 --port 8001 > /root/scratch/tlog/panel-8001.log 2>&1 &
echo $! > /root/scratch/tlog/panel-8001.pid
sleep 5
curl -s -o /dev/null -w "HTTP %{http_code}\n" http://10.0.1.195:8001/
curl -s http://10.0.1.195:8001/api/sites \
    | python -c 'import json, sys; print(len(json.load(sys.stdin)["sites"]))'
```

Open `http://cuda-dev:8001` (10.0.1.195) from the owner's device; the site count must equal
`draw.json`'s item count. Port 8000 is held by another audit UI that is left running; when
it is free, the panel serves on 8000 instead. `--verdicts` and `--review` default to
`verdicts.jsonl` and `review.jsonl` beside the worklist, which is what the commands above use;
each answer is written straight to `verdicts.jsonl`, keyed by the item's draw id, so the sitting
resumes after a restart and after every sitting commit.

`verdicts.jsonl` is the only copy between sittings. Back it up before any restart, and never
re-draw beside old verdicts:

```bash
cp tadabur/truth_panel/verdicts.jsonl \
    /root/scratch/tlog/truth-panel-verdicts-$(date +%F).jsonl
```

## After the sitting

Commit the draw with its verdicts — never the audio, and never a re-drawn worklist beside old
verdicts:

```bash
git add tools/tadabur/truth_panel/draw.json tools/tadabur/truth_panel/worklist.jsonl \
    tools/tadabur/truth_panel/verdicts.jsonl tools/tadabur/truth_panel/review.jsonl \
    tools/tadabur/truth_panel/provenance.json
git commit -m "Truth panel: owner verdicts (#340)"
```

## Cross-checking the sitting (#340)

The owner's notes during the sitting ("wrong ayah", "trim;") can be checked against the models
without new listening. `tadabur.truth_panel_xcheck` reads the committed draw and #337 trees,
decodes every drawn clip with h448, identifies both models' decodes with S5's engine, and writes
a per-item record, the whole-slice screen and a markdown evidence file:

```bash
cd tools && python -m tadabur.truth_panel_xcheck \
    --panel-dir tadabur/truth_panel \
    --fresh-dir tadabur/tlog/fresh \
    --decodes-dir /root/scratch/issue-337-fresh/decodes \
    --ident-dir /root/scratch/issue-337-fresh/ident \
    --clip-cache /root/scratch/tlog/fresh-clips \
    --h448-checkpoint runs/h448_stream/checkpoint.pt \
    --verdicts /root/scratch/issue-340-xcheck/verdicts-snapshot.jsonl \
    --out-dir /root/scratch/issue-340-xcheck
```

It changes nothing the panel serves, and writes no manifest, verdict or decode tree. Pass
`--verdicts` only with a snapshot copied from the live file; the script never writes there.

## Tests

```bash
scripts/test.sh tadabur/test_panel_rules.py tadabur/test_truth_panel_phase2.py \
    tadabur/test_truth_panel_artifacts.py tadabur/test_truth_panel_draw.py \
    tadabur/test_truth_panel_page.py tadabur/test_tlog_fresh_artifacts.py \
    training/test_lineage_guard.py test_no_quran_lab_material.py
```

The tooling tests (`test_panel_rules.py`, `test_truth_panel_phase2.py`,
`test_truth_panel_draw.py`, `test_truth_panel_page.py`) run on `tadabur/truth_panel_fixtures.py`,
a synthetic look slice shaped like #337's `look.jsonl`: no tlog row is drawn, no audio is read,
no model is loaded, and no `fresh.confirm.*` manifest is opened.
`test_truth_panel_artifacts.py` reads only the committed look manifest and the committed draw, and
pins what the real one says; the last three files are the fresh-slice, lineage and licence guards.
