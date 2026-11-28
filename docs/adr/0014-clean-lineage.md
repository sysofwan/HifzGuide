---
status: accepted
---

# The clean tlog fine-tune descends only from Muaalem, w2v-bert-2.0 and h448

## Context

Parent PRD #333 restarts the tlog fine-tune on a clean lineage. The rounds that built v1.0.6 and
v1.0.7 are not a usable starting point any more:

- **C95** (`aug94_candidate_v2`, shipped as v1.0.6) was warm-started from **h448** and then
  scored on the material ADR-0013 excludes. The owner deleted the v1.0.6 release on 2026-11-28
  and publishes C95's weights free under the licence the excluded material carries.
- **r2** (`r2_candidate_ema`, #228) was warm-started from C95's line, through #178's
  `consonant1_candidate`; **r3** (#252) was warm-started from r2 and shipped as
  `hifzguide-muaalem-mini-v2` (the v1.0.7 `models.zip`).
- Anything trained on top of those weights — or on labels they produced — inherits the same
  history, and under the licence ADR-0013 records a model built on excluded material must be
  free to everyone and could be ordered deleted.

A run's descent is not visible in the checkpoint it produces: a distillation checkpoint stores
the student's weights, not the warm start it grew from, and a label file does not say which
weights decoded it. Recording it has to be automatic, and refusing it has to happen before the
run writes anything.

## Decision

### 1. Allowed lineage

A training or labelling run may descend only from:

| parent | identity |
|---|---|
| **Muaalem base teacher** | `obadx/muaalem-model-v3_2` at the hub revision `01a1ef9fbe40d144ef845101e89ff924aed3fef5` |
| **w2v-bert-2.0** | the backbone the base teacher was trained from; recorded by name, no revision is pinned anywhere in this repo yet |
| **h448** | `tools/runs/h448_stream/checkpoint.pt`, sha256 `eadc3f7504653cf4f88f4fb77482e1eb0f307e786ca5844d54ad72bc5483aa7a` |

and their products: a run whose parents are all from this list is itself allowed. The student
shipped today is h448, so it is the one student warm start that needs no exception.

w2v-bert-2.0 is a parent of the base teacher, not a direct parent of a run; record it only when
a run actually starts from it (ADR-0011 rejects doing so for the current objective).

### 2. Forbidden lineage

Every checkpoint, release file or label source below is refused, by SHA-256 where the repo
records one — a renamed copy is still that checkpoint — and by its run-directory name otherwise:

| lineage | SHA-256 | what it is |
|---|---|---|
| C95 | `8490b63d0664827d5a2e2e3121eb4af7b22069273db39268c7638cc7d8839cd6` | #94's `aug94_candidate_v2`, shipped as v1.0.6 |
| r2 | `893523710186cb16854dd62a258331644e2284abbee8b2cb54e8ab9d32dbea58` | `r2_candidate_ema` (#228), its live shadow beside it |
| r3 | `1193e2117b56381ccc078a5b5e21d61d0ad0903565dcca0cb110b39ce24ed4a9` | `consonant3_candidate` (#252), the basis of `mini-v2` |
| consonant1 | `057678950541569739d3bb40bed8e8bcf490d97096ea814d14df97627dc214a2` | `consonant1_candidate` (#178), warm-started from C95 |
| r2 control | `da5fb5bf02c7b078efbfb781855c44f171bc24a2d709cd71eefc7d2443c20473` | `consonant2_control` (#223), warm-started from #178 |
| v1.0.7 | `f8dc3311fe4506c505b22c4a205d30fdcf8c3b7a45b9cd1ae9008d1f7b12c439` | the v1.0.7 `models.zip` |
| mini-v2 | `7b760511334e53ca115a2dd466e57a9241c4e3c7a30498916b721d0f6d650d89` | `hifzguide-muaalem-mini-v2`'s `model.safetensors` |

Path fragments, matched case-insensitively in any string: `aug94_candidate_v2`,
`consonant1_candidate`, `consonant2_candidate`, `consonant2_control`, `consonant3_candidate`,
`r2_candidate_ema`, `r2_candidate_live`, `r3_candidate_ema`, `hifzguide-muaalem-mini-v2`.
Fragments are word-like on purpose; a bare hex fragment would match an unrelated digest by
chance.

Short aliases, matched as a token of their own: `c95` — the committed decodes name C95
`tlog.mined.c95.jsonl.gz`, `tlog.look.c95.jsonl.gz` and so on, never by its run directory —
and `candidate_ema` / `control_ema`, the arms rounds 1 and 2 decoded (#178's candidate and
#223's control). A token boundary is required because a few characters occur inside unrelated
names and digests (`abc95f…` is not the alias). A future round that wants one of these names
for an allowed model renames it, as round 3 did (`r3_candidate_ema`).

Also refused, by the names ADR-0013 already bans (the guard imports that ADR's list rather than
spell it here, because a tracked file outside ADR-0013's allowlist may not):

- **the excluded model's outputs**, in any form (ADR-0013): a data slice, parent or label path
  naming it is refused;
- **Muraja data graded by model assets from v1.0.8 on**, because those assets carry the excluded
  model. A label manifest whose `source` is `device` must name its `model_asset_version`, and
  the guard refuses a missing, unreadable or 1.0.8+ value rather than assume it old;
- **benchmark-derived artifacts** of any kind, including decodes scored against them and label
  sets built by joining them, and any local copy of the above that the tracked-file scan cannot
  see: the runtime guard refuses it from the manifest.

The chain, for the record: h448 → C95 (#94) → #178 → r2 (#228) → r3 (#252). h448 is allowed;
everything after it is not. A future candidate descends from h448 and the base teacher, never
from its descendants.

### 3. Every training or labelling run writes a provenance manifest

`training.lineage.write_provenance` writes the run's record beside its outputs. A labelling
run's record (phase B's, shown) names the weights that decoded and hashes every label file it
pooled:

```json
{
 "kind": "label",
 "source": "tlog",
 "parents": [
  {"name": "muaalem-base", "path": "obadx/muaalem-model-v3_2", "hub_revision": "01a1…"},
  {"name": "/root/repos/HifzGuide/tools/runs/h448_stream/checkpoint.pt",
   "path": "/root/repos/HifzGuide/tools/runs/h448_stream/checkpoint.pt",
   "sha256": "eadc…"}
 ],
 "data_slices": [{"name": "tranche", "value": "confirm.1"},
                 {"name": "tranche", "value": "confirm.2"}],
 "label_files": [{"path": ".../tlog.mined.base.jsonl.gz", "sha256": "…"},
                 {"path": ".../tlog.mined.h448.jsonl.gz", "sha256": "…"}]
}
```

A training run's record names its warm start (with the digest of its bytes) and the teacher,
and its `label_files` is empty: it reads rows through the tlog schedule, not pooled label
files, so its label input is the schedule's path and digest (with the consumed-keys log it
starts after) in `data_slices`; the label files it trains on carry their own manifests, which
are their provenance. It is data-in/data-out: the caller names the parents, the data slices
and the label files, and the helper computes every file's SHA-256. Sorted keys, no timestamps,
and written atomically (temp + rename, the tlog writers' `write_json`), so a rerun writes
identical bytes and a kill mid-write leaves no truncated manifest.

The manifest is keyed to its run, not to its directory: a directory holding two runs keeps
two records, named as their metas are — phase B's `provenance.json` and phase C's
`provenance.<model>.json`, the look decodes' `provenance.json` and the confirm merge's
`provenance.confirm.json`, a teacher initialisation's `provenance.init.json`. It is never part
of `RESUME_CRITICAL_FIELDS`: a checkpoint written before #334 has no manifest, and a resume
must not be refused for that. A resume continues the run the manifest describes, so it
re-checks the file and leaves it byte-identical (with the `initialisation` block in
`run_config.json`) rather than rewriting it from an `--init-from` a resume does not pass.
A resume of a run that has **no** manifest takes its lineage from the files it continues: the
checkpoint it restores (with the digest of its bytes) and the warm start `run_config.json`
recorded, both refused if they name excluded lineage. Recording the teacher alone would
certify a checkpoint that may descend from anything; a recorded warm start that has been
cleared from its scratch directory is recorded by path, and no digest is invented for it.
A resume that **does** have a manifest checks the same inputs — the checkpoint it restores and
any `--init-from` this launch was given — before it writes or loads anything, then leaves the
manifest byte-identical: an existing record certifies the run's start, not the weights a later
resume loads, so its presence must not disable the guard. Hashing a 1.9 GB restored checkpoint
costs one read per resume. A `--init-from` that resume could not record is refused: with no
checkpoint to restore it would replace the weights the record certifies while the record kept
naming the old parents, which is a new descent and belongs in a fresh `--out-dir`. With a
checkpoint present the restore overwrites it, so the record stays true.

Entry points that write it now:

- `training.distill_train.write_run_config` — beside `run_config.json`, before either is
  written, so an excluded warm start refuses the run with no config or checkpoint produced.
  It hashes the warm start's bytes; on a 1.9 GB checkpoint that costs about ten seconds once,
  at startup, and a resume hashes the checkpoint it restores (above).
- `training.teacher_init.main` — it checks the assembled record before any GPU work and writes
  the manifest beside the checkpoint it initialises *before* saving that checkpoint, so an
  excluded calibration input leaves neither an initialised checkpoint nor a manifest.
- the label merges that write label files: `tlog_mining.merge.merge_mined_decodes`,
  `tlog_mining.merge.merge_phase_c_decodes`, `tlog_eval_decode.merge_decodes`,
  `tlog_eval_decode.merge_confirm_decodes`. The parents are the producers' identity records,
  read by one strict reader: a parts directory missing a model's record, or carrying one that
  names no `model_ref` and no checkpoint digest or hub revision, refuses the merge rather than
  writing a manifest that certifies a friendly alias instead of the weights. An excluded
  decoder refuses it before any label file is written.

A future trainer or labeller (#342) uses the same helper rather than a second manifest.

### 4. The guard: runtime refusal plus a static scan

`training.lineage.require_clean(manifest)` walks every value and key of a manifest and raises
`SystemExit` naming each violation. `training.lineage.scan_text(label, text)` reports one
`<label>:<line>: <reason>` per line, and `training/test_lineage_guard.py` runs it over every
committed `provenance*.json` and `run_config.json`, failing with file and line. It passes on
h448 and on the Muaalem base.

**Legacy records are out of scope, deliberately.** `models.json` and `meta*.json` are
evaluation identities: they name C95, r2 and r3 on purpose, as the measured history of those
rounds, and a scan that refused them would refuse the repo. The same holds for the committed
decodes and readouts. The guard governs what is written from now on; it cannot un-make what was
already published, and pretending otherwise would have meant deleting the measurements that
justify this decision. Concretely: phase B's merge and the confirm merge, whose committed model
sets include C95 and r2, and phase C's, which is r3 alone, are now refused if re-run — their
committed files stay as history, and the clean round decodes with allowed models only.

### 5. Amendment to ADR-0011

Adopted 2026-11-28 by the owner, and pointed at from ADR-0011 itself: the student **memorises
only where it is unsure, and only for substitutions**. An **omission** — the reciter said
nothing where the mushaf has a mark — gets **no label**, not an "unsure" target. ADR-0011 §3's
last bullet trained an "unsure" target where the mushaf has a haraka and the teacher is silent;
that is the omission case and is withdrawn. Training a mark into a silent slot teaches the model
to hear what was not said, which is the same text prior that ADR-0011 exists to remove.

## Consequences

- An excluded warm start, teacher or decoder refuses the run before it writes anything, and a
  renamed copy of a forbidden checkpoint is caught by the digest rather than by its name.
- The guard is a **denylist**: a parent set no list here names is admitted. Adding a new lineage
  is therefore an owner decision recorded in this ADR, not a code change alone.
- The repo's own tests changed shape where the guard requires it: `distill_train`'s run-config
  tests warm-start from a real file because the manifest hashes it, and the look, confirm,
  round-3, phase B and phase C merge tests pool the allowed models — the merge refuses the
  committed model sets, which include C95 by its alias — because the committed ones are
  excluded lineage.
- Open pins, to close in the ADR when known: the w2v-bert-2.0 revision, v1.0.6's `models.zip`
  SHA-256, and the published h448 mini safetensors' SHA-256. None is invented in the guard; a
  manifest that records only a name for them is honest.
