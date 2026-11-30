# Agent Instructions for HifzGuide

> **Canonical agent instructions.** This file is the single source of truth for
> both Claude Code and GitHub Copilot. Copilot loads `AGENTS.md` natively;
> Claude Code loads it via the `@AGENTS.md` import in `CLAUDE.md`. Shared skills
> live in `.claude/skills/` — the only skills directory both harnesses read.
> All paths below are relative to the repository root.

## Project Overview

HifzGuide holds the **assets and data-generation tools** for the HifzGuide / Muraja Quran
recitation checker. It is a **Python + data** repo — there is no application UI here. The iOS app
that consumes these assets lives in the separate (closed-source) `sysofwan/Muraja` repo, so
nothing iOS-specific belongs here.

- **`tools/`** — Python scripts and shell harnesses for data extraction, DB generation, quality
  filtering, fine-tuning, and ML model conversion (PyTorch → CoreML → palettized chunks).
- **`data/`** — source data (Quran text, phonemes, mushaf layout, ligatures, fonts).
- **Root docs** — `README.md`, `ml-model-transformation.md`, `quran-database.md`.

Built assets are published as [GitHub Releases](https://github.com/sysofwan/HifzGuide/releases)
(`quran.db`, `models.zip`, `fonts.zip`, `mel_filters.bin`, `window.bin`, `manifest.json`).

## Domain Language

See [`CONTEXT.md`](CONTEXT.md) for the full glossary — read it before naming domain concepts.
See [`docs/agents/domain.md`](docs/agents/domain.md) for how skills should consume domain docs
and ADRs. Key rules:

- Use **"surah"** not "chapter", **"ayah"** not "verse", **"page"** always means mushaf page (1–604).
- **"Phoneme"** means a model output token (Arabic character class, 43 CTC classes), not a
  linguistic phoneme.
- **"Muaalem"** is the upstream Wav2Vec2-BERT model; this repo uses only its **phoneme head**.
- **"Phonetizer"** = `quran_phonetizer` from `quran-transcript`, which turns Uthmani text into the
  phonetic reference labels.
- **"Chunk"** / **"palettization"** refer to the CoreML model-conversion pipeline (see
  `ml-model-transformation.md`).
- Architecture decisions are documented in [`docs/adr/`](docs/adr/) (created lazily).

## Repository Structure

```
tools/                    # Python generators, filtering & training tools
  tadabur/                # Tadabur quality-filtering pipeline (Linux + CUDA)
  training/               # LoRA fine-tune of the Muaalem phoneme head + eval (Linux + CUDA)
  environment.yml         # conda env for Linux + CUDA
  requirements-train.txt  # Linux + CUDA filtering/training deps
  requirements.txt        # macOS-only CoreML export deps
  generate_quran_db.py generate_phonemes.py convert_to_coreml.py
  palettize_chunks.py verify_coreml.py compile_models.sh
data/                     # Source data (Quran text, phonemes, mushaf layout, ligatures, fonts)
docs/adr/                 # Architecture Decision Records
docs/agents/              # Issue-tracker, triage-label & domain-doc conventions
.claude/skills/           # Agent skills — read by Claude Code and Copilot CLI
CONTEXT.md                # Canonical domain glossary
ml-model-transformation.md  # PyTorch → CoreML pipeline write-up
quran-database.md         # quran.db schema & generation
```

## Environments

Two environments target different platforms (see `tools/README.md` for full setup):

- **Linux + CUDA** — filtering & fine-tuning. GPU is Blackwell (**sm_120**), so PyTorch **must**
  come from the CUDA 12.8 (`cu128`) wheel index; a default `torch` will not run. Use the conda
  env `hifzguide` (Python 3.11) via `tools/environment.yml` + `tools/requirements-train.txt`.
- **macOS** — CoreML export (`compile_models.sh` needs Xcode's `coremlcompiler`). Use
  `tools/requirements.txt`.

## Setup & Regenerating Assets

```bash
cd tools && pip install -r requirements.txt

# Regenerate quran.db from source data
python generate_quran_db.py

# Regenerate ayah phonemes (requires: pip install quran-transcript)
python generate_phonemes.py

# Convert ML model to CoreML, then palettize
python convert_to_coreml.py
python palettize_chunks.py
```

Publishing a new asset release is handled by the **`hifzguide-asset-release`** skill.

## Conventions

### Python (`tools/`)

- Target Python 3; prefer the standard library plus the pinned deps in `tools/requirements.txt`.
- Scripts are self-contained CLIs with a `main()` and a module docstring describing usage.
- Use `pathlib.Path`, `argparse`, and `json`/`sqlite3` from the stdlib.
- Resolve paths relative to the script (`Path(__file__).parent`), not the CWD.
- Write UTF-8 explicitly (`encoding="utf-8"`, `ensure_ascii=False`) — the data is Arabic text.
- Keep generators deterministic and idempotent; re-running should reproduce identical output.

### Tests (`tools/`)

- One command, from the repo root: `scripts/test.sh` (inner loop — everything but the `slow`
  and `archive` tiers, thread-pinned xdist); `scripts/test.sh --full` adds the `slow` tier;
  `scripts/test.sh --all` adds `archive` too. All three resolve the test interpreter themselves:
  the worktree's `.venv-test`, else the primary checkout's, else `python`; `TEST_PYTHON`
  overrides, `TEST_WORKERS` sets the worker count (default 6). Every run writes its junit
  durations report to `tools/.test-durations/`.
- The full run is a judgment call, not a fixed merge gate. Before a merge, the reviewer decides
  whether the change needs it: yes when it could break code the targeted tests don't exercise
  (shared modules or helpers, public interfaces, test infrastructure such as `conftest.py`,
  fixtures, `pytest.ini` or `scripts/test.sh`, dependencies, or data, schemas and generated
  artifacts other code reads); no when it stays inside code the targeted tests cover, or is
  docs-only.
- Tier a heavy test by whether its work is active, not by its runtime. `@pytest.mark.slow` = it
  regenerates a full-corpus artifact or re-derives a whole frozen result (a parity pass) over
  **active** work; `--full` runs it. `@pytest.mark.archive("<the parked or finished work>")` =
  the same for work that is parked or finished; only `--all` runs it, weekly on an idle machine
  and before resuming that work. Both markers are declared in `tools/pytest.ini`; when parked
  work resumes, move its tests back to `slow`. See `tools/README.md` "Tests".

### Data & assets

- `data/` holds source-of-truth inputs; generated artifacts (`quran.db`, models) are release
  assets, not hand-edited.
- Never edit `quran.db` by hand — regenerate it via `generate_quran_db.py`.
- **Commit the data this repo depends on.** Gitignored run directories and the GPU box are
  disposable scratch: `tools/tadabur/audit_run/` was cleared to free disk and took
  irreplaceable human recordings with it. Commit every human verdict and recording (audio via
  Git LFS), every labelled-site definition with its population counts, frozen eval-set
  manifests, and exact audio provenance for each labelled item (Tadabur `audio_filename`,
  shard, sample span, checksum). Don't commit re-downloadable Tadabur audio or checkpoints.
  `*.jsonl` is ignored by default, so each new label file needs a `!` entry in `.gitignore`.
- Any asset change must go through a new release with a freshly generated `manifest.json`
  (checksums must match the actual files).

### Evaluation guard

- **No Quran-Lab material.** No HifzGuide model is evaluated, benchmarked, ranked or compared
  with a Quran-Lab model, benchmark or output, and none of it belongs in this repo: under
  NPL-1.3 §1(d)/§15 such a model becomes a Quran-Lab Derivative that must be free to everyone,
  and §10 requires deleting it if the licence is revoked. See
  [`docs/adr/0013-no-quran-lab-comparisons.md`](docs/adr/0013-no-quran-lab-comparisons.md).
  `tools/test_no_quran_lab_material.py` fails, naming file and line, when a tracked file mentions
  a banned name; the ADR, this file, the test itself and the frozen owner-approved
  `docs/tlog-fresh-slices-amendment.md` are the only exceptions.

### Lineage guard

- **The clean tlog fine-tune descends only from Muaalem, w2v-bert-2.0 and h448.** C95, r2, r3
  and everything built on them — including the excluded model's outputs, Muraja data graded by
  app model assets from v1.0.8 on, and benchmark-derived artifacts — are refused as parents or
  label sources. `training.lineage` holds the lists and the guard: every training or labelling
  run writes `provenance.json` beside its outputs, and `training/test_lineage_guard.py` fails,
  naming file and line, when a committed `provenance.json` or `run_config.json` names excluded
  lineage. See [`docs/adr/0014-clean-lineage.md`](docs/adr/0014-clean-lineage.md).

### Git

- Include the co-author trailer for the harness that made the commit:
  - Claude Code (any Claude model, including the `orchestrate` skill's Sonnet tester): `Co-Authored-By: Claude <noreply@anthropic.com>`
  - Copilot: `Co-authored-by: Copilot <223556219+Copilot@users.noreply.github.com>`
  - omp (DeepSeek coder, via the user-level `orchestrate` skill): `Co-authored-by: DeepSeek V4 Flash (omp) <noreply@deepseek.com>`

## Agent Skills

Agent skills live in `.claude/skills/` — the one skills directory both Claude Code and the
Copilot CLI read. Each has a `SKILL.md` (and optional reference files).

### Planning & documentation

- **`grill-with-docs`** — stress-test a plan against the project's domain model and documented
  decisions; sharpen terminology and update `CONTEXT.md` / ADRs inline as decisions crystallise.
- **`to-prd`** — turn the current conversation context into a PRD and publish it to the issue tracker.
- **`to-issues`** — break a plan, spec, or PRD into independently-grabbable issues using
  tracer-bullet vertical slices.
- **`handoff`** — compact the current conversation into a handoff document for another agent.

### Issue workflow

- **`triage`** — move issues through the triage state machine (see triage-label vocabulary).

### Code quality & architecture

- **`improve-codebase-architecture`** — find deepening opportunities and propose refactors that
  turn shallow modules into deep ones (testability, AI-navigability).
- **`thermo-nuclear-code-quality`** — write code that meets a very strict maintainability bar.
- **`thermo-nuclear-code-quality-review`** — run that strict maintainability review.

### Release

- **`hifzguide-asset-release`** — publish a new GitHub asset release (`quran.db`, models, fonts,
  `manifest.json`) with correct checksums.

### Tooling

- **`launch-audit-ui`** — serve the Tadabur poison-audit web UI (`tadabur.audit_ui`) so it is
  reachable from other machines on the LAN (`--host 0.0.0.0`, fully detached).

## Agent Workflows

### Issue tracker

Issues and PRDs live as GitHub Issues on `sysofwan/HifzGuide`. Use the `gh` CLI for all
operations. See [`docs/agents/issue-tracker.md`](docs/agents/issue-tracker.md).

### Triage labels

Canonical triage roles map to concrete repo labels in
[`docs/agents/triage-labels.md`](docs/agents/triage-labels.md).

### AFK dual-agent loop

`scripts/ralph-loop.sh` picks up `ready-for-agent` issues and runs a code→review loop. Claude Code
runs every role; the Copilot CLI runs only the GPT-6.1 Sol reviewer, so the review pair stays
cross-vendor.
