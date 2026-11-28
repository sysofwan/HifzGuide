---
status: accepted
---

# No HifzGuide model is evaluated, benchmarked or compared with Quran-Lab material

## Context

The owner's rule (2026-11-28): no HifzGuide model is evaluated, benchmarked, ranked or compared
using a Quran-Lab model, benchmark or output, and no Quran-Lab artifact, screen or mention lives
in this repo.

The reason is the Quran-Lab No-Profit License (NPL-1.3), in plain words:

- **§1(d)** defines a *Derivative* to include any model "trained, fine-tuned, aligned, or
  evaluated using the Work or its outputs".
- **§15** and **§16** make a Derivative available to everyone under this licence, on these same
  terms.
- **§10** ends the granted rights when the terms are breached, and if the licence is revoked the
  Derivative must be deleted.

So a HifzGuide model scored against a Quran-Lab benchmark — or warm-started from weights that
were — would have to be free to everyone and could be ordered deleted. Neither is compatible
with shipping the app's models, and keeping only the comparison results private is not a
mitigation: the trained weights are the exposed artifact.

## Decision

1. **No Quran-Lab model, benchmark, output or code, in any role.** Not as a detector, reference,
   label, tie-break, gate, screen, baseline or comparison. A model's numbers are only ever
   reported against our own committed decodes and human labels.
2. **Nothing in this repo may name it.** `tools/test_no_quran_lab_material.py` fails, naming file
   and line, when a tracked file (path or bytes, gzip decompressed) mentions any banned name.
   `AGENTS.md`, this ADR and the test itself are allowlisted because they have to name what they
   ban; those are the only places the names may appear.
3. **The results live elsewhere.** What was measured before this rule is kept at
   <https://github.com/sysofwan/hifzguide-quranlab-comparison> (NPL-1.3, results only, copied from
   main at `d2585d8a`). It is not a basis for any model decision.

## What this removed, and what it left

- The #245 comparison in full: its decode modules, batch decoder, overlapping benchmark screen,
  readout, comparison doc, committed decodes, launcher scripts and tests.
- The FastConformer screen's (#267) benchmark sanity line — its module, record, gate, report
  section and doc text. The screen's own Ship A, edits and qdat results are unchanged, and no
  decode, GPU job or release was re-run or touched.
- What the FastConformer screen borrowed survives in neutral homes: the decode readers and rate
  view in `tadabur.fastconformer_screen.readout`, the recording sources and resume walk in
  `training.screen_sources`, and the students' committed edits decodes in
  `tadabur/fastconformer_screen/student_decodes/`.

## Affected published models

- **v1.0.6 (C95)** was scored directly in #245 on Quran-Lab material. The owner deleted the
  v1.0.6 GitHub release and tag on 2026-11-28; it had been public since 2026-10-23 and had 3
  downloads. The checkpoint is kept privately, which is why releases jump from v1.0.5 to v1.0.7.
- **v1.0.7** and the **mini-v2 HF weights** were warm-started from `r2_candidate_ema`, the arm
  #245 scored.
- **Owner decision, 2026-11-28: the affected models are NPL-1.3.** The **v1.0.7** release notes
  say so, and the release carries the licence text as the `models_LICENSE.txt` asset (sha256
  `009dfa9d…ebb19d4`). `models.zip` is unchanged, so its checksum still matches the release's
  `manifest.json`. To meet §15 for every model the published comparison names, the PyTorch
  weights of **C95**, **r2_candidate_ema** and **round 3 (mini-v2)** are published free under
  NPL-1.3 as the `models-v1` release of
  <https://github.com/sysofwan/hifzguide-quranlab-comparison> (checkpoint sha256 `8490b63d…`,
  `89352371…`, `1193e211…`; exported with `training.publish_hf --ema`). Each zip's notice keeps
  the training corpora's own terms and credits (Tadabur is CC BY-NC 4.0) as the dataset owners'
  terms, not as added licence terms. The private mini-v2 HF repository, which still carried the
  staged CC BY-NC card, was deleted by the owner on 2026-11-28; the NPL repo is its weights'
  only publication.
- Timeline: #245 merged 2026-11-02 12:11 UTC; round-3 training started from `r2_candidate_ema`
  at 2026-11-02 18:05 UTC. Round 3 itself was never scored on Quran-Lab material.

## Out of scope

v1.0.8 ships the zipformer itself under NPL-1.3 for the app. Distributing a Quran-Lab model as
an app feature is a licensing question, not model evaluation, and this ADR does not decide it.

## Consequences

- A new evaluation harness must score our models without a Quran-Lab artifact; the guard test
  fails the commit that reintroduces one.
- Frozen pre-registrations keep their sense with a pointer to this ADR rather than a rewrite
  naming the removed material.
