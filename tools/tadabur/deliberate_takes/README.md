# Deliberate takes — the owner's dropped-vowel truth set (#341)

The primary dropped-vowel set for the clean-tlog fine-tune (PRD #333). It replaces the
synthetic plants of [#343](../planted_edits/README.md), which caught 0 of 116. The owner
records, per site, one take of the phrase **as written** and one with the site's short vowel
**dropped**, so three readouts fall out of the same audio: the catch of a dropped vowel (a
sukun heard where the mushaf has a haraka), the `followed_text` ceiling (is the deliberate
mistake decoded as the mushaf?), and the paired false-sukun rate on the correct takes.

Code: [`tools/tadabur/deliberate_sites.py`](../deliberate_sites.py) (the sites, the draw, the
site-list CLI), [`deliberate_takes.py`](../deliberate_takes.py) (the take log and its
checksums), [`deliberate_takes_ui.py`](../deliberate_takes_ui.py) and
[`deliberate_takes_ui_page.html`](../deliberate_takes_ui_page.html) (the capture page).

| file | what it is | written by |
|---|---|---|
| `sites.jsonl` | one row per site, each stratum in its salted selection order: the site fields (including `site_word`/`site_index`, the reference word and the exact letter), its `position` and `first_intent` | `python -m tadabur.deliberate_sites` |
| `summary.json` | the salt, first-draw caps, the A4 extension and its cap, counts, every readable site's population per stratum, and the skipped ayat | same |
| `provenance.json` | no parent, no model; `sites.jsonl`'s checksum | same |
| `references.jsonl` | one model-free realized reference per site (`reference`, `word_offsets`, `reference_index`, `prescribed`, `rule`) | `python -m tadabur.take_references` |
| `provenance.references.json` | no parent, no model; binds `sites.jsonl` and `references.jsonl` | same |
| `takes.jsonl` | append-only take log: one row per keep or redo | the capture page, copied in after a sitting (below) |
| `SHA256SUMS` | the audio's digests, `sha256sum` format, sorted by file name | the capture page, copied in after a sitting (below) |
| `decodes/<model>/manifest.json.gz`, `provenance.json` | one decode manifest and its eval provenance per baseline | `python -m training.take_decode --audio-dir ...` (below) |

## The two strata, never pooled

A **site** is the consonant C1 that turns sakin when its short vowel is dropped, named by its
index in the ayah's `hafs_segment_reference` reference:
`site_id = "<stratum>:<surah>:<ayah>:<c1_index>"`.

- **`mid_word` (200 sites: cap 5/surah through site 197, then cap 6/surah)** — exactly
  [`plant_sites`](../plant_sites.py): the #335 rule and the same oracle the synthetic plants
  used, so a site here means the same thing it does there.
- **`final_wasl` (10 sites, cap 2/surah, report-only)** — a dropped word-final short vowel
  recited in wasl. Word `j` is a site when its last reference character is a plain haraka
  after a consonant, word `j + 1` exists and starts consonant + vowel (a join into hamzat wasl
  or a sakin letter makes the vowel a helping vowel), the Uthmani word carries no waqf sign
  (U+06D6–U+06DC), and after the drop `sukun_sites` finds `WASL_FINAL` at its consonant where
  the unplanted reference has none. The five-word phrase always continues past the word, so
  the drop is heard in wasl, never at a pause.

The verb-prefix stratum was dropped (architect r5): a word-initial dropped vowel begins the
word with a sakin letter no reciter produces as a slip, and #335's oracle has no word-initial
sukun case to grade it.

## The draw, fixed before any recording

Ayat come from juz **1–3** (`1:1..3:92`) and juz **29–30** (`67:1..114:6`) — `SCOPE_SPANS` in
the code. Each stratum is ordered by `rank(site_id, "issue-341-deliberate-takes-v1")`, a site
is skipped only when its surah already holds the cap, and the first `count` are kept, so the
selection is deterministic and extends as a nested prefix (`tests` pin both). The committed
population is **1,551 `mid_word`** and **3,236 `final_wasl`** sites over the 1,366 readable
of the 1,373 in-scope ayat; the seven ayat the phonetizer cannot read (`90:8`, `90:9`,
`90:10`, `106:1`–`106:4`) are listed in `summary.json` and never fall back to the hand-made
`FALLBACK_PHONEMES` strings, whose positions are not positions in a real reference.

**The A4 extension (owner amendment 2026-12-23).** `mid_word` grows from 100 to **200** sites
in a fixed, nested order, keeping the original 110 rows as an exact prefix: sites 101–197
continue the original cap 5 rule until every surah with five sites is full, and sites 198–200
are the next three in salted-rank order at cap 6/surah. `final_wasl` stays 10 sites at cap 2.
The file is the original 110 rows (100 `mid_word`, then 10 `final_wasl`) followed by the 100
new `mid_word` rows, so the owner meets `final_wasl` after `mid_word` 100 and before 101;
their takes follow the 220 of the original list. Recording may stop at any whole site
n ≥ 100 `mid_word` (both takes kept); the pre-registration margin is −20 pts for
100 ≤ n < 160 and −15 pts for n ≥ 160, and n = 160 is still the original cap 5 draw.

The phrase is five words where the ayah allows it — `start = max(0, min(j - 2, n - 5))`,
`end = min(n, start + 5)` — the whole ayah when it has three to five words, and no site at all
in an ayah shorter than three.

## The takes (ADR-0006)

Each site gets one `correct` and one `drop` take, back to back. At a site's position `k` in its
stratum an even `k` records `correct` first and an odd `k` records `drop` first, so any prefix
of the sitting is balanced; the readout reports the order effect.

The capture page shows the phrase with the site's word highlighted and the intent, records,
replays, and asks **keep** or **redo**. Which take is recorded next comes from
`sites.jsonl`/the schedule, never from the page. The page encodes 16 kHz mono RIFF itself
(`MediaRecorder`'s WebM/Opus is unreadable to `soundfile`), and the server decodes every take
with the pipeline's own loader before writing it, so a mislabelled or unreadable take is
refused at record time.

```bash
cd tools
python -m tadabur.deliberate_takes_ui          # http://127.0.0.1:8765
```

The microphone needs a secure context, hence loopback. To record on another device, forward
the port (`ssh -L 8765:127.0.0.1:8765 <host>`) rather than binding a LAN address.

## Storage: the audio is not in this repository

This repo is public and the audio is the owner's voice, so it stays out of git and out of LFS:

- the capture writes to `~/HifzGuide-backups/deliberate-takes/` (the Mac's local disk) and the
  store **refuses** an output directory inside the checkout;
- after each sitting, rsync to `/Volumes/NetBackup/HifzGuide/deliberate-takes/` and verify
  both copies against `SHA256SUMS`:

  ```bash
  rsync -a --checksum ~/HifzGuide-backups/deliberate-takes/ \
        /Volumes/NetBackup/HifzGuide/deliberate-takes/
  cd ~/HifzGuide-backups/deliberate-takes && shasum -a 256 -c SHA256SUMS
  cd /Volumes/NetBackup/HifzGuide/deliberate-takes && shasum -a 256 -c SHA256SUMS
  ```

`.gitignore` holds `tools/tadabur/deliberate_takes/**/*.wav` and tracks only `sites.jsonl` and
the take log (`*.jsonl` is ignored by default).

**Committing the take log after a sitting.** The capture writes outside the repository, so
the log and the sums are copied in as a pair — rows without their sums, or sums without their
rows, are useless — and both copies are verified before they are committed:

```bash
cd ~/HifzGuide-backups/deliberate-takes && shasum -a 256 -c SHA256SUMS
cd /Volumes/NetBackup/HifzGuide/deliberate-takes && shasum -a 256 -c SHA256SUMS
cp ~/HifzGuide-backups/deliberate-takes/{takes.jsonl,SHA256SUMS} \
   <repo>/tools/tadabur/deliberate_takes/
git -C <repo> add tools/tadabur/deliberate_takes/{takes.jsonl,SHA256SUMS}
```

## The take log

`takes.jsonl` is append-only; one row is written when the owner presses keep or redo. Fields:
`site_id`, `intent` (`correct` | `drop`), `order` (1 | 2, from the schedule), `take_n` (1, 2, …
per site and intent), `device` (the label the page asks once), `sha256`, `duration` (seconds),
`kept`, `audio_filename`, `recorded_at` (UTC ISO-8601). A redo is a `kept: false` row and the
next take increments `take_n`; the redone audio stays on disk and in `SHA256SUMS`. Analysis
reads only `kept: true` rows, and a site is complete with exactly one kept row per intent
(`check_complete`).

## Regenerating the site list

```bash
cd tools
python -m tadabur.deliberate_sites
```

Needs `quran-transcript`; phonetizes the 1,373 in-scope ayat (about a minute) and rewrites
`sites.jsonl`, `summary.json` and `provenance.json` byte for byte. The site list is committed
**before** recording and cited in #345.

## The take references and the take decode

`references.jsonl` is the frozen grading key for the takes: build it once, model-free, on CPU,
before any model decodes a take. The window phonetizes as `plain`; the two leen windows whose
waqf lands on a leen word are phonetized with the ayah's next word appended and cut where that
word begins (`next_word_cut`).

```bash
cd tools
python -m tadabur.take_references
```

The base and h448 decodes run on cuda-dev from a clean, committed checkout; the audio is
copied there separately (it never goes through git) and `launch` verifies its `SHA256SUMS`
before anything reaches the box:

```bash
AUDIO_DIR=~/HifzGuide-backups/deliberate-takes scripts/issue-409-take-decode.sh launch
scripts/issue-409-take-decode.sh check
scripts/issue-409-take-decode.sh fetch <destination>
```

One `ISSUE_ROOT` is one run: launch claims it on the box with one atomic `mkdir` before
staging anything and refuses when the claim exists, whatever state that run is in (name a new
`ISSUE_ROOT` to try again); nothing on the box is ever deleted. `fetch` refuses a destination
that already holds any of the four output files, verifies all four in a staging directory
beside it, and publishes them only when every digest agrees.

`training.take_decode` decodes only kept takes, checks each WAV's digest against the take log
before any model loads, decodes the whole WAV untrimmed, and refuses to overwrite an existing
output.

## Limitations

One speaker (the owner), so the set reports speaker-dependent behaviour; `final_wasl` is
report-only and never pooled with `mid_word`.

## The recorded takes (2026-12-25)

`takes.jsonl` is the owner's finished log: 380 rows, 350 kept, covering the first 165 `mid_word`
sites in file order and all 10 `final_wasl` sites, both takes each. The owner stopped there, so
n = 165 (amendment 1, A4).

**One correction, made before any model decoded a take.** After keeping them, the owner reported
two misread takes: `mid_word:75:38:28` correct (take 1) and `mid_word:84:5:4` drop (take 1). The
page offers no redo after a keep, so their `kept` field was changed from `true` to `false` by
hand, the value a redo would have written, and the owner recorded take 2 of each on the page. No
other field or row was edited, and both old recordings are still stored and listed in
`SHA256SUMS`. The log before the correction has SHA-256
`50adf02fc7f3d549da4764ace968423395572ef30c9da971875317bbd0f4f863`.
