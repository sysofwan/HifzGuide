# Look-mistake set (#380)

The committed draw of real recitation mistakes on `fresh.look`, selected by **base's strict
grade only** (owner, 2026-12-06: "We can pick with base only. h448 has a lot of false
substitution that the newer models tried to fix."). h448's grade rides along in the key as a
context column and never names a stratum. This is the first half of #380: the draw, its snips
and the blind page. The second half puts the owner's rows in
`tools/tadabur/truth_sites/tlog_mistakes.jsonl`.

## The files

- `frame.jsonl.gz` — every one of the #378 manifests' 40,139 words with base's and h448's
  strict grades (`graded`, `flagged`, `causes`), built by replaying the two manifests. Both are
  committed; a re-run on a machine with the Muraja harness at `028bc51` reproduces the bytes:

  ```bash
  python -m tadabur.look_mistake_frame build
  ```

- `allocation.json` — written **before** the draw: the populations per stratum after the #340
  panel's heard words go, and the pilot's 150 words per cell (`allocate_pilot`: 20 `none` plus
  130 split in proportion to `population × expected confirmed yield`, tashkeel's yield at about
  3%). The `none` cell is a miss bound only and never enters the headline.
- `draw.json` — the manifest and the key: the selector (base, strict, fold `none`, τ = −∞,
  Muraja `028bc51`), the salt, the allocation's digest, the frame's counts, every cell's
  population, drawn count, π and HT weight, and the headline estimand.
- `key.jsonl` — never served: each drawn word's stratum, rank in its cell, frame key and Muraja
  word, its place in the clip's window, its HT weight and π, its `group_key` and both models'
  grades. Sorted by id.
- `worklist.jsonl` — the blind page's file: an opaque id, the clip by its `look.jsonl` **file**
  digest, the ayah and the printed word's 0-based place in the whole ayah. No stratum, weight or
  grade reaches it.
- `order.jsonl` — the served order, each id once, not grouped by stratum.
- `provenance.json` — base as the only parent and selector, h448 as a context grade only, the
  frame and both manifests bound by digest, and the `fresh.look` slice.

- `snips.jsonl` and `snips.report.json` — the page's word snips, written by `prepare` on
  cuda-dev (the alignment needs the base teacher and the clip cache) and fetched back. Of the
  150 drawn words, 146 play their aligned word and 4 play the whole clip with the word
  highlighted: **2.7% fallback** (3 below the confidence gate, 1 whose excerpt covers the clip).
- `verdicts.jsonl` — the owner's 150 pilot answers, committed byte-identical to the sitting's
  backup.
- `power.json` — the registered power check's `--json` line over the committed pilot draw and
  verdicts (`python -m tadabur.look_mistake_power --draw-dir tadabur/look_mistake --verdicts
  tadabur/look_mistake/verdicts.jsonl --json`).
- `readout.json` and `readout.md` — the deterministic yield readout: counts by stratum and kind,
  Wilson intervals, timing, the `none` miss bound and the A3 scale-up decision. Rebuild both and
  `tools/tadabur/truth_sites/tlog_mistakes.jsonl` from the committed inputs with:

  ```bash
  python -m tadabur.look_mistake_readout
  ```

  `--sitting-minutes M` fills seconds per snip and mistakes per owner-hour when the owner
  records the sitting time.
- `extension_1/` — the first nested-prefix extension block (#381, amendment 1 A3): the full
  150 -> 195 serving set in the same six files (`allocation.json`, `draw.json`, `key.jsonl`,
  `worklist.jsonl`, `order.jsonl`, `provenance.json`). The frozen pilot's bytes and its
  `frame.jsonl.gz` stay unchanged; `order.jsonl` keeps the frozen 150 rows verbatim and appends
  the 45 new ids by the same salted rank. Its snips are merged into `snips.jsonl`.

## The headline

Catch retention within the base-flagged set: of the real mistakes base flagged, how many a model
still flags. HT-weighted over the five base-flagged cause cells; `none` and h448 never enter it
(`look_mistake_draw.catch_retention`).

## Rebuild the draw

```bash
cd tools
python -m tadabur.look_mistake_build allocation   # commit this first
python -m tadabur.look_mistake_build draw         # binds allocation.json's digest
```

The draw is a salted prefix per cell (`tlog_pool.rank` on the recorded salt), so a larger
allocation extends every cell and the frame's own order never matters.

Growing the pilot must extend the frozen allocation, never re-sample it at a larger size:

```bash
python -m tadabur.look_mistake_build allocation --total 285 --previous <frozen allocation.json>
```

Largest remainder is not house-monotone (the Alabama paradox: a larger total can round a cell
down and drop a word the smaller pilot drew), so `extend_allocation` keeps the frozen seats and
appends the new ones.

An extension block lives in its own directory (`extension_1/` here) beside the frozen pilot,
whose files stay byte-identical. The frame stays in the frozen directory; the frozen
`order.jsonl` is the prefix of the new served order, then the new ids by the same salted rank:

```bash
python -m tadabur.look_mistake_build allocation --out-dir tadabur/look_mistake/extension_1 \
    --frame tadabur/look_mistake/frame.jsonl.gz --total 195 \
    --previous tadabur/look_mistake/allocation.json
python -m tadabur.look_mistake_build draw --out-dir tadabur/look_mistake/extension_1 \
    --frame tadabur/look_mistake/frame.jsonl.gz \
    --previous-order tadabur/look_mistake/order.jsonl
```

HT weights (`population / drawn`) and `pi` follow the extended allocation in every row, including
the pilot's; the frozen key is never rewritten.

## G1's power check (#381)

Amendment 1 A3 stops listening at the first block boundary where `P(15 pts) >= 0.85` and
`n >= 30`. The check reads base's and h448's grades from the draw's `key.jsonl` and the owner's
verdicts; tashkeel and `none` are reported beside it and counted in none of the numbers.

```bash
python -m tadabur.look_mistake_power --draw-dir tadabur/look_mistake \
    --verdicts tadabur/look_mistake/verdicts.jsonl
python -m tadabur.look_mistake_power --draw-dir tadabur/look_mistake/extension_1 \
    --verdicts tadabur/look_mistake/verdicts.jsonl --json
```

A partial verdict file prints its numbers labelled "not a block boundary" and never a stop.
The power check refuses a draw whose four files do not match :data:`look_mistake_power.APPROVED_DRAWS`
by content; a later extension block adds its signed-off entry there in the PR that commits it.

## Run the sitting (cuda-dev)

`scripts/issue-380-look-mistake.sh prepare launch` first fetches the drawn clips from their
tlog shards into the box's clip cache (each verified against the worklist digest), then aligns
each clip's **window** (not its whole ayah) under `flock /root/scratch/gpu.lock`, builds the
snips with `word_snips` and stages verified WAVs. `ui launch` serves the page on `0.0.0.0:8000`;
`ui lan` repeats the check through the box's LAN address. The owner's answers are fetched with
`ui fetch DIR` and committed here as `verdicts.jsonl`.

To prepare an extension block, give `AUDIT` and the pilot's worklist as **repo-relative** paths
(the launcher resolves them against the staged clone on cuda-dev); `prepare` fetches only the
new clips, aligns only the new rows, places only the new rows and merges them with the
committed pilot `snips.jsonl` (old rows unchanged, no pilot word-time file needed), and `ui`
serves the extended worklist/order:

First stop the running page (the orchestrator does this after backing up the verdicts), then
launch `prepare` on the same `ISSUE_ROOT`:

```bash
AUDIT=tools/tadabur/look_mistake/extension_1 \
PREVIOUS_WORKLIST=tools/tadabur/look_mistake/worklist.jsonl \
scripts/issue-380-look-mistake.sh prepare launch
```

`prepare launch` starts a background job. Wait until `prepare check` reports `exit 0` for that
same `ISSUE_ROOT` before starting `ui`; the extended UI cannot load while the sidecar is still
the pilot's 150 rows, and `ui` restages the clone `prepare` is using:

```bash
AUDIT=tools/tadabur/look_mistake/extension_1 \
PREVIOUS_WORKLIST=tools/tadabur/look_mistake/worklist.jsonl \
scripts/issue-380-look-mistake.sh prepare check
```

Only then launch `ui`:

```bash
AUDIT=tools/tadabur/look_mistake/extension_1 scripts/issue-380-look-mistake.sh ui launch
```

`$VERDICTS` stays in place with the owner's answers and is never overwritten or moved by the
launcher.
