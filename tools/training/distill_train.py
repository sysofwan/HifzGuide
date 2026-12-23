"""Size-distillation training: thin Muaalem student from the 578M teacher.

Trains one of ``training.distill_student``'s width presets to reproduce
``obadx/muaalem-model-v3_2``'s phoneme head, so the deployed model can drop from six ANE
chunks to one. The objective and its rationale live in ``training.distill_loss``; this
module owns the run: the frozen teacher, the optimiser, the VRAM preflight, checkpointing
and the metrics log.

**The teacher runs online.** A live bf16 forward per step costs no gradient, no optimiser
state and no stored activations -- about 1.2 GB resident -- which the 16 GB card absorbs,
and it keeps teacher and student pointwise aligned on identical input with no
cache-staleness failure mode.

That was once also forced: caching the teacher's 43-way logits (~11 KB/window) would have
forfeited the feature-matching term, which needed its hidden states (~3 MB/window,
terabytes over the corpus). With feature matching removed the constraint is gone and
**logit caching is now viable** -- one teacher forward per window instead of one per step,
~19 GB for the staged corpus. It is not implemented, but it is the obvious speedup for
anyone sweeping objectives or learning rates.

**Preflight before commit.** ``training.whole_clip_phoneme`` established the pattern this
follows: run one real worst-case forward/backward, measure peak VRAM against a budget, and
refuse to start a multi-hour run that would OOM an hour in. ``--preflight-only`` runs just
that check.

Usage::

    # Check the step fits before committing to a run
    python -m training.distill_train --preset h384 \\
        --audio-root ../tadabur/audit_run/clips_v2 --preflight-only

    # Train
    python -m training.distill_train --preset h384 \\
        --audio-root ../tadabur/audit_run/clips_v2 \\
        --out-dir runs/h384 --batch-size 16 --steps 60000

    # Resume an interrupted run
    python -m training.distill_train --preset h384 \\
        --audio-root ../tadabur/audit_run/clips_v2 --out-dir runs/h384 --resume

**A resume continues the data stream, not only the optimiser.** The stream is deterministic
(seeded shard order, seeded shuffle buffer, worker slices by id), so a resume recreates it
and drops the checkpoint's batches before the first update; the resumed run then reads the
windows an uninterrupted run would have read next. That costs the data pipeline's work for
the dropped batches (decode, augmentation, feature extraction), not the optimiser's.

Linux + CUDA only (see ``tools/environment.yml``).
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from tadabur.phoneme_vocab import NUM_PHONEME_CLASSES, NUM_STUDENT_CLASSES
from tadabur.tlog_fresh import load_training_v2_rows, training_v2_use
from tadabur.tlog_index import sha256_file
from tadabur.tlog_pool import rows_digest
from training import lineage
from training import tlog_labels as tl
from training.decoding import averaged_state
from training.distill_data import (
    DistillWindowDataset,
    build_window_index,
    discover_clips,
    split_clips,
)
from training.distill_loss import (
    DEFAULT_TAP_LAYERS,
    DistillLossConfig,
    FeatureProjector,
    agreement_stats,
    breakout_stats,
    distillation_loss,
    fmt_term,
)
from training.distill_stream import DEFAULT_SHUFFLE_BUFFER
from training.distill_student import (
    DEPLOYED_LOGIT_FRAMES,
    PRESETS,
    TEACHER_HIDDEN_SIZE,
    TEACHER_MODEL_ID,
    build_student,
    count_parameters,
)
from training.sukun_head import HEAD_WEIGHT, expand_phoneme_head

# Matches ``training.whole_clip_phoneme``'s budget: the box is a 16 GB card and a run must
# leave headroom for allocator fragmentation rather than sitting exactly at the ceiling.
DEFAULT_VRAM_BUDGET_GIB = 15.0

DEFAULT_SEED = 1234
METRICS_FILENAME = "metrics.jsonl"
CHECKPOINT_FILENAME = "checkpoint.pt"
CONFIG_FILENAME = "run_config.json"
# A `--time-steps` run's report: measured rate and the wall time it projects for the run.
TIMING_FILENAME = "timing.json"
#: Written only after the final save: the step the run reached and the keeper's digest. An
#: interrupted run has no such record, so its last periodic checkpoint cannot be exported as
#: the final-step keeper (#346, architect r12 Q3).
COMPLETION_FILENAME = "completion.json"
#: The periodic saves kept beside ``checkpoint.pt`` for crash or diagnostic use. The final
#: step's checkpoint is the keeper and is never a snapshot; "best" is not chosen, because a
#: metric fixed after the fact turns the verdict into a forking path (#346, architect r12 Q3).
SNAPSHOT_KEEP = 2
SNAPSHOT_PATTERN = "checkpoint.step*.pt"


@dataclass
class TrainConfig:
    """Everything that defines a run, persisted so a resume cannot silently diverge."""

    preset: str
    audio_root: str
    out_dir: str
    steps: int = 60_000
    batch_size: int = 16
    grad_accum: int = 1
    # 1e-4, not 3e-4. At 3e-4 the run improved through warmup and then regressed the
    # moment the rate reached peak (non-blank agreement 0.002 -> 0.000, rank 8.19 -> 8.35
    # between steps 2000 and 4000). Even at 1e-4 the pre-clip gradient norm runs 3-7 and
    # hits the 5.0 clip about half the time, so 3e-4 was clipped on essentially every step:
    # training far below its nominal rate while the loss curve looked converged. See
    # ADR-0010.
    learning_rate: float = 1e-4
    weight_decay: float = 0.01
    warmup_steps: int = 2_000
    # 0 = cosine decay over the whole run. >0 = WSD: hold peak, then decay linearly over the
    # final `cooldown_steps`. See lr_lambda.
    cooldown_steps: int = 0
    max_grad_norm: float = 5.0
    hop_seconds: float = 2.5
    val_fraction: float = 0.02
    # When set, training windows are streamed from Tadabur parquet shards instead of read
    # from --audio-root, which stays the (held-out) validation source. Peak disk is one
    # shard per worker; see training.distill_stream.
    stream_shards: str = ""
    # The streamed windows' shuffle buffer, per worker (training.distill_stream). It orders
    # the data, so it is recorded; h448 ran with 1024, the #94 arms with 512.
    shuffle_buffer: int = DEFAULT_SHUFFLE_BUFFER
    # The exposure-registry use the streamed rows serve (acceptance rules §6): the reciters
    # it must not touch are dropped before decoding. Empty for none.
    exposure_use: str = ""
    # The augmentation recipe the student's input is perturbed under, as
    # training.augmentation.recipe_record() states it; empty for none (the teacher always
    # reads clean audio). ``noise_pool`` is where its pool's audio is on this machine: an
    # operational path, its content checked against the committed record the recipe hashes.
    augment: dict = field(default_factory=dict)
    noise_pool: str = ""
    num_workers: int = 8
    log_every: int = 50
    eval_every: int = 2_000
    save_every: int = 2_000
    eval_batches: int = 40
    seed: int = DEFAULT_SEED
    logit_weight: float = 1.0
    # Both OFF by default -- see DistillLossConfig for the measurements. The shipped
    # objective is pure weighted KL.
    feature_weight: float = 0.0
    ctc_weight: float = 0.0
    hard_weight: float = 0.0
    temperature: float = 2.0
    nonblank_weight: float = 3.0
    confirm_weight: float = 2.0
    # The teacher's hub commit. Empty fetches the default branch, which is what every run
    # before #178 did (and what the default must stay); a run whose budget was
    # pre-registered against a commit pins it, because the hub's default branch can move
    # between two loads -- including between a smoke and the run it gates.
    teacher_revision: str = ""
    # 0.0 disables averaging. 0.999 is ~1000 steps of memory, which at ~1 step/s is the
    # timescale over which this run's loss visibly oscillates.
    ema_decay: float = 0.0
    # The mixed stream (#228), empty for the control's Tadabur-only run: the per-batch
    # composition, the committed tlog shard schedule and the frame manifest the run replays.
    # The paths are operational; the mix and the two digests define the input, so they are
    # resume-critical.
    mix: str = ""
    tlog_schedule: str = ""
    tlog_schedule_sha256: str = ""
    frame_manifest: str = ""
    frame_manifest_sha256: str = ""
    # The round-3 offset (#250): the consumed-keys log the tlog walk starts after, so a run
    # trains on the frozen schedule's next rows rather than round 2's again. The log's bytes
    # are what define the stream's start, so its digest is resume-critical; the path is
    # operational and names the file the run reads.
    tlog_after: str = ""
    tlog_after_sha256: str = ""
    # The S4 arm (#346): "" for a run with no arm, else a key of
    # ``tlog_labels.ARM_TERMS``. The terms themselves are read from that table at call time
    # (:attr:`label_terms`), so there is one source of truth for what each arm trains.
    arm: str = ""
    # The label set's manifest and the digest that defines it. The path is operational, the
    # digest is not: it is what a resume and the provenance certify.
    label_manifest: str = ""
    label_manifest_sha256: str = ""
    # The #342 run directory the label set came from, recorded in the provenance beside a
    # digest of the set's shard listing: the manifest alone says which shards, not which run
    # wrote them.
    label_run_id: str = ""
    # The weight on the labeller's frame CE. No default for an arm that trains labels -- #345
    # pre-registers it -- so a missing one is refused rather than guessed.
    label_ce_weight: float | None = None

    def __post_init__(self) -> None:
        if self.arm and self.arm not in tl.ARM_TERMS:
            raise ValueError(
                f"arm must be one of {sorted(tl.ARM_TERMS)} or '' for no arm, "
                f"got {self.arm!r}"
            )
        if self.label_terms and self.label_ce_weight is None:
            raise ValueError(
                f"the {self.arm!r} arm trains the labeller's frame labels, so "
                "label_ce_weight is required: #345 pre-registers it"
            )
        if not self.label_terms and self.label_ce_weight is not None:
            raise ValueError(
                f"label_ce_weight is set but the {self.arm or 'no'} arm trains no label "
                "terms: the run would record a CE weight it never applied"
            )
        if self.arm:
            hop_samples = int(tl.SAMPLE_RATE * self.hop_seconds)
            if hop_samples % tl.SAMPLES_PER_FRAME:
                raise ValueError(
                    f"hop_seconds {self.hop_seconds} is {hop_samples} samples, not a whole "
                    f"number of {1000 * tl.SAMPLES_PER_FRAME // tl.SAMPLE_RATE} ms frames: "
                    "the clean arms' windows must lie on the label lattice "
                    f"(2.56 s = {64 * tl.SAMPLES_PER_FRAME} samples)"
                )

    @property
    def label_terms(self) -> tuple[str, ...]:
        """The label terms the arm trains, read from ``ARM_TERMS`` now (none without an arm)."""
        return tl.ARM_TERMS.get(self.arm, ())

    def loss_config(self) -> DistillLossConfig:
        return DistillLossConfig(
            logit_weight=self.logit_weight,
            feature_weight=self.feature_weight,
            ctc_weight=self.ctc_weight,
            hard_weight=self.hard_weight,
            sukun_ce_weight=self.label_ce_weight if self.label_terms else 0.0,
            temperature=self.temperature,
            nonblank_weight=self.nonblank_weight,
            confirm_weight=self.confirm_weight,
            tap_layers=DEFAULT_TAP_LAYERS,
        )


def arm_classes(arm: str) -> int:
    """The student's head width for an arm: 44 when it trains sukun, 43 otherwise.

    Read from :data:`training.tlog_labels.ARM_TERMS` -- the one table that says what each arm
    trains -- so a new arm needs no class count of its own.
    """
    return (NUM_STUDENT_CLASSES if "sukun" in tl.ARM_TERMS.get(arm, ())
            else NUM_PHONEME_CLASSES)


# Fields a resume must reproduce exactly. Changing any of them mid-run makes the metrics
# log describe two different experiments spliced together -- and the first four would
# silently corrupt the run outright, since the optimiser and LR schedule being restored
# were fitted under them. Deliberately excludes the operational knobs (num_workers,
# log_every, eval_every, save_every, eval_batches), which a resume may legitimately change.
RESUME_CRITICAL_FIELDS = (
    "preset",
    "steps",
    "batch_size",
    "grad_accum",
    "learning_rate",
    "weight_decay",
    "warmup_steps",
    "cooldown_steps",
    "max_grad_norm",
    "hop_seconds",
    "val_fraction",
    "stream_shards",
    "shuffle_buffer",
    "exposure_use",
    "augment",
    "seed",
    "audio_root",
    "logit_weight",
    "feature_weight",
    "ctc_weight",
    "hard_weight",
    "temperature",
    "nonblank_weight",
    "confirm_weight",
    "ema_decay",
    # The teacher every step was fitted against: a resume that swapped it would splice two
    # targets onto one optimiser state, which is what this guard exists to refuse.
    "teacher_revision",
    # The mixed stream's definition: a resume that changed the composition or re-read a
    # different schedule or frame would splice two input distributions onto one optimiser.
    "mix",
    "tlog_schedule_sha256",
    "frame_manifest_sha256",
    # Where the tlog walk starts: a resume that read the rows round 2 already saw, or started
    # from row one, would splice a second pass onto one optimiser.
    "tlog_after_sha256",
    # The arm and the labels it reads: a resume that changed either would splice a second
    # objective, or a second label set's targets, onto one optimiser state.
    "arm",
    "label_manifest_sha256",
    "label_run_id",
    "label_ce_weight",
)


# What a checkpoint written before these fields existed ran with. A field missing from a
# saved config is read as its legacy value, never skipped: skipping it would let a clean
# run resume augmented, under an exposure use, or with a smaller shuffle buffer than the
# one its data order came from (h448 and every run before #94 used 1024). ``teacher_revision``
# is the same kind of fact in the other direction: every run before #178 loaded the teacher's
# default branch, so a legacy checkpoint that resumes with a pinned one is a swapped target.
LEGACY_FIELD_VALUES = {
    "augment": {},
    "exposure_use": "",
    "shuffle_buffer": 1024,
    "teacher_revision": "",
    # Every run before #228 was Tadabur-only, so a checkpoint without these is the control.
    "mix": "",
    "tlog_schedule_sha256": "",
    "frame_manifest_sha256": "",
    # Every run before #250 started the tlog walk at row one.
    "tlog_after_sha256": "",
    # Every run before #346 had no arm, read no label set and trained no frame CE.
    "arm": "",
    "label_manifest_sha256": "",
    "label_run_id": "",
    "label_ce_weight": None,
}


def check_resume_compatible(saved: dict, current: TrainConfig) -> None:
    """Fail fast when a resume would splice two different experiments together.

    A silently divergent resume produces an artifact that looks fine and is not. A run
    resumed at a different ``ctc_weight`` or ``learning_rate`` carries an optimiser state and
    LR schedule fitted under the old values, and its metrics log reads as one continuous
    curve.
    """
    current_values = asdict(current)
    saved = {**LEGACY_FIELD_VALUES, **saved}
    mismatches = [
        f"  {field}: checkpoint={saved[field]!r} current={current_values[field]!r}"
        for field in RESUME_CRITICAL_FIELDS
        if field in saved and saved[field] != current_values[field]
    ]
    if mismatches:
        raise SystemExit(
            "refusing to resume: this run's config differs from the checkpoint's on "
            "fields the restored optimiser and schedule depend on.\n"
            + "\n".join(mismatches)
            + "\n\nEither match them, or start a fresh --out-dir."
        )


def _init_worker(worker_id: int) -> None:
    """Pin each DataLoader worker to a single compute thread.

    PyTorch gives every process intra-op threads up to the core count, so N workers on a
    12-core box spawn ~14 threads each and oversubscribe it by an order of magnitude --
    measured here: 8 workers, 112 threads, load average 68, and step rate dropping from
    0.95/s to 0.69/s as the contention built. A worker's job is feature extraction on one
    window at a time, which does not benefit from intra-op parallelism; the parallelism
    that matters is across workers.

    Set ``OMP_NUM_THREADS=1`` in the launching environment as well: this covers torch, but
    numpy and the feature extractor read the env var directly.
    """
    torch.set_num_threads(1)


class WeightAverage:
    """An exponential moving average of the student's weights, kept alongside the live ones.

    Distillation is optimising an argmax-derived metric -- the gate reads
    ``logits.argmax``, so a parameter that oscillates around a good value spends half its
    time producing a different decode. Averaging removes that oscillation at no training
    cost and one model's worth of memory, and it is evaluated separately so the run reports
    whether it actually helped rather than assuming it.

    The decay is ramped in (``min(decay, (1 + step) / (10 + step))``) rather than held at its
    final value from step 0. Held fixed, the average is dominated by the random
    initialisation for the first few thousand steps and reads far worse than the live weights
    for reasons that have nothing to do with averaging.
    """

    def __init__(self, student, decay: float) -> None:
        if not 0.0 < decay < 1.0:
            raise ValueError(f"ema decay must be in (0, 1), got {decay}")
        self.decay = decay
        self.step = 0
        self.shadow = {
            name: value.detach().clone().float()
            for name, value in student.state_dict().items()
            if value.is_floating_point()
        }

    @torch.no_grad()
    def update(self, student) -> None:
        self.step += 1
        rate = min(self.decay, (1.0 + self.step) / (10.0 + self.step))
        state = student.state_dict()
        for name, average in self.shadow.items():
            average.mul_(rate).add_(state[name].detach().float(), alpha=1.0 - rate)

    def apply_to(self, student) -> dict:
        """A state dict of the student with the averaged weights substituted in."""
        return {
            name: (self.shadow[name].to(value.dtype) if name in self.shadow else value)
            for name, value in student.state_dict().items()
        }

    def state_dict(self) -> dict:
        return {"decay": self.decay, "step": self.step, "shadow": self.shadow}

    def load_state_dict(self, state: dict) -> None:
        self.decay = state["decay"]
        self.step = state["step"]
        self.shadow = {name: value.clone() for name, value in state["shadow"].items()}


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_teacher(
    device: torch.device, model_id: str = TEACHER_MODEL_ID, revision: str | None = None
):
    """The frozen teacher in bf16, eval mode, gradients disabled.

    Loaded by :func:`training.decoding.load_hf_model`, the one loader every tool decodes a
    Hugging Face reference through, so training targets and evaluation see identical weights.
    ``revision`` pins the hub commit; ``None`` keeps the loader's default branch.
    """
    from training.decoding import load_hf_model

    teacher = load_hf_model(model_id, revision=revision).to(
        device=device, dtype=torch.bfloat16
    )
    for param in teacher.parameters():
        param.requires_grad_(False)
    return teacher


def load_run_teacher(device: torch.device, config: TrainConfig):
    """The run's teacher: the base model at the commit ``config.teacher_revision`` names.

    Both loads -- the preflight's and the run's -- go through here, so a pinned run cannot
    preflight against one teacher and train against another.
    """
    return load_teacher(device, revision=config.teacher_revision or None)


def build_augmenter(config: TrainConfig):
    """The student's augmentation for a run whose config carries a recipe, else ``None``."""
    if not config.augment:
        return None
    from training.augmentation import Augmenter, load_training_pool

    augmenter = Augmenter(config.seed, load_training_pool(Path(config.noise_pool)))
    print(f"[augment] {config.augment['version']}: {len(augmenter.pool)} noise recordings, "
          f"codec lags {augmenter.codec_lags}")
    return augmenter


def build_dataloaders(config: TrainConfig) -> tuple[DataLoader, DataLoader]:
    """Train and validation loaders over disjoint *clips*.

    Under ``config.mix`` the train loader is the round-2 mixed stream
    (:class:`training.distill_mixed.MixedWindowDataset`) around the same Tadabur dataset the
    control streams, plus the committed tlog schedule. Its tlog shards cache and consumed-keys
    log live under the run's out dir, so the run keeps its own prefix evidence.

    A run with ``config.tlog_after`` starts past a consumed prefix: the file at that path, whose
    bytes must be the config's ``tlog_after_sha256``, is verified here, in the main process,
    before any worker reads a shard. A keys file that is not the frozen walk's first rows
    refuses rather than training on rows an earlier round already read.
    """
    audio_root = Path(config.audio_root)
    if not audio_root.is_dir():
        raise SystemExit(f"not a directory: {audio_root}")

    if config.mix:
        from training import distill_mixed

        mix = distill_mixed.parse_mix(config.mix, config.batch_size)
        if not config.stream_shards:
            raise SystemExit(
                "--mix needs --stream-shards: the mixed stream's Tadabur side is the "
                "control's shard stream"
            )
    else:
        mix = None
    if config.arm and mix is None:
        raise SystemExit(
            f"the {config.arm!r} arm is a mixed tlog:Tadabur run and needs --mix"
        )

    clips = discover_clips(audio_root)
    if not clips:
        raise SystemExit(f"no .wav files under {audio_root}")
    labels = None
    if config.label_terms:
        from training.distill_labels import LabelJoin

        digest = label_set_digest(Path(config.label_manifest))
        if config.label_manifest_sha256 and digest != config.label_manifest_sha256:
            raise SystemExit(
                f"the label set {config.label_manifest} is {digest}, not the run config's "
                f"{config.label_manifest_sha256}: a different label set is a different arm."
            )
        labels = LabelJoin(Path(config.label_manifest), config.label_terms)
    rows = None
    v2_use = None
    if config.arm:
        # The clean arms train on the label set's own row set, `tlog.training.v2` (#337's
        # fresh carve), not the legacy `tlog.training` pool: the control must not train on
        # the evaluation rows the carve removed, and a label arm's rows must be the ones the
        # labeller saw. Armless runs keep the legacy population. The reader also binds the
        # schedule to this use, not just to the rows' keys: a schedule frozen before an
        # overlay correction has the same row keys and a different overlay.
        rows = load_training_v2_rows()
        v2_use = training_v2_use()
        if labels is not None:
            check_label_row_set(Path(config.label_manifest), rows_digest(rows))
    train_clips, val_clips = split_clips(clips, config.val_fraction)
    # Under --stream-shards, train_clips is unused: training windows come from shards
    # 20-384 and the whole of --audio-root is held out (StreamingWindowDataset refuses the
    # shards that produced it).

    val_refs = build_window_index(val_clips, config.hop_seconds)

    if config.stream_shards:
        # Streaming: the staged corpus is validation only, and the shards it was built
        # from are refused by StreamingWindowDataset so the split cannot leak.
        from tadabur.shard_reader import parse_shard_spec
        from training.distill_stream import StreamingWindowDataset

        dataset: torch.utils.data.IterableDataset = StreamingWindowDataset(
            parse_shard_spec(config.stream_shards),
            hop_seconds=config.hop_seconds,
            shuffle_buffer=config.shuffle_buffer,
            seed=config.seed,
            exposure_use=config.exposure_use or None,
            augment=build_augmenter(config),
        )
        if mix is not None:
            from tadabur.tlog_schedule import read_schedule

            schedule = read_schedule(Path(config.tlog_schedule))
            after = (None if not config.tlog_after else distill_mixed.verified_tlog_after(
                Path(config.tlog_after), schedule, sha256=config.tlog_after_sha256,
                rows=rows))
            dataset = distill_mixed.MixedWindowDataset(
                dataset,
                mix=mix,
                schedule=schedule,
                cache_dir=Path(config.out_dir) / distill_mixed.TLOG_CACHE_DIRNAME,
                run_log=Path(config.out_dir) / distill_mixed.TLOG_RUN_LOG_NAME,
                after=after,
                rows=rows,
                use=v2_use,
                labels=labels,
            )
        train_loader = DataLoader(
            dataset,
            batch_size=config.batch_size,
            num_workers=config.num_workers,
            pin_memory=True,
            drop_last=True,
            persistent_workers=config.num_workers > 0,
            worker_init_fn=_init_worker,
        )
    else:
        train_refs = build_window_index(train_clips, config.hop_seconds)
        if not train_refs:
            raise SystemExit("no training windows -- check --audio-root and --hop-seconds")
        train_loader = DataLoader(
            DistillWindowDataset(train_refs),
            batch_size=config.batch_size,
            shuffle=True,
            num_workers=config.num_workers,
            pin_memory=True,
            drop_last=True,
            persistent_workers=config.num_workers > 0,
            worker_init_fn=_init_worker,
        )
    val_loader = DataLoader(
        DistillWindowDataset(val_refs),
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=max(2, config.num_workers // 2),
        pin_memory=True,
        drop_last=False,
        persistent_workers=config.num_workers > 0,
        worker_init_fn=_init_worker,
    )
    return train_loader, val_loader


# Both schedules end here, at 1% of peak. Keeping the terminal rate common to cosine and
# WSD is what makes a run of one comparable to a run of the other: the arms then differ in
# the *shape* of the decay and not in where they stop.
LR_FLOOR = 0.01


def lr_lambda(
    step: int, warmup_steps: int, total_steps: int, cooldown_steps: int = 0
) -> float:
    """Linear warmup, then a decay to :data:`LR_FLOOR` whose shape ``cooldown_steps`` picks.

    ``cooldown_steps == 0`` gives cosine decay across the whole post-warmup run: the rate is
    already at a third of peak by the halfway point and spends the last quarter of the run
    below 8% of it. That is the right shape for a run trained once to a known budget, and the
    wrong one for measuring whether a model has stopped improving -- a run whose gains decay
    as its rate decays cannot say which caused which. ``h384_stream_warm`` finished at 5e-7.

    ``cooldown_steps > 0`` gives WSD instead (warmup-stable-decay): hold peak until
    ``cooldown_steps`` remain, then decay linearly. The hold keeps the rate constant while
    the measurement is taken, so a plateau under it is the model's and not the schedule's,
    and the run stays extendable -- a constant phase has no horizon baked into it.
    """
    if step < warmup_steps:
        return (step + 1) / max(1, warmup_steps)
    if cooldown_steps <= 0:
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        progress = min(1.0, max(0.0, progress))
        return LR_FLOOR + (1.0 - LR_FLOOR) * 0.5 * (1.0 + math.cos(math.pi * progress))
    # A cooldown longer than the post-warmup run leaves no hold phase rather than starting
    # the decay before warmup has finished.
    cooldown_start = max(warmup_steps, total_steps - cooldown_steps)
    if step < cooldown_start:
        return 1.0
    progress = (step - cooldown_start) / max(1, total_steps - cooldown_start)
    progress = min(1.0, max(0.0, progress))
    return 1.0 - (1.0 - LR_FLOOR) * progress


def teacher_student_inputs(batch) -> tuple[torch.Tensor, torch.Tensor]:
    """The teacher's and the student's input from one training batch.

    The streamed dataset yields ``(teacher, student)`` pairs -- clean and, under a recipe,
    augmented windows (:class:`training.distill_stream.StreamingWindowDataset`); the mixed
    stream yields ``(teacher, student, source)`` (:class:`training.distill_mixed.
    MixedWindowDataset`), whose third element names the source and is read by the caller;
    the staged corpus yields one tensor, which both models read.
    """
    if isinstance(batch, torch.Tensor):
        return batch, batch
    return batch[0], batch[1]


def forward_step(
    teacher_features: torch.Tensor,
    student_features: torch.Tensor,
    teacher,
    student,
    projector: FeatureProjector,
    loss_config: DistillLossConfig,
    labels: torch.Tensor | None = None,
    label_mask: torch.Tensor | None = None,
    log_label_terms: bool = False,
):
    """One teacher+student forward and the loss over them.

    The teacher reads ``teacher_features`` (always clean audio) and the student
    ``student_features`` (the same windows, augmented under a recipe, else the same tensor),
    so the student learns to give the clean audio's distribution from perturbed input.

    ``labels`` and ``label_mask`` are the labeller's frame labels for the batch's windows
    (:func:`training.tlog_labels.window_labels`), required exactly when the arm trains the
    frame CE and ``None`` otherwise. ``log_label_terms`` is True only on a step the trainer
    will serialise, so the per-kind CE split is computed once per logged step.

    Hidden states are requested only when the feature term is on. They are 25 layers x
    B x 250 x d per model -- ~410 MB for the teacher at batch 32 in bf16, plus the
    student's stack retained for autograd -- so materialising them for a disabled term
    wastes most of a gigabyte every step and inflates what ``preflight`` reports as the
    batch's true cost.
    """
    want_hidden = bool(loss_config.feature_weight)

    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        teacher_out = teacher(
            teacher_features, output_hidden_states=want_hidden, return_dict=True
        )

    with torch.autocast("cuda", dtype=torch.bfloat16):
        student_out = student(
            student_features, output_hidden_states=want_hidden, return_dict=True
        )

    return distillation_loss(
        student_logits=student_out["logits"]["phonemes"],
        teacher_logits=teacher_out["logits"]["phonemes"],
        student_hidden=student_out["hidden_states"] if want_hidden else (),
        teacher_hidden=teacher_out["hidden_states"] if want_hidden else (),
        projector=projector,
        config=loss_config,
        labels=labels,
        label_mask=label_mask,
        log_label_terms=log_label_terms,
    )


@torch.no_grad()
def distillation_logits(
    teacher_features: torch.Tensor, student_features: torch.Tensor, teacher, student
) -> tuple[torch.Tensor, torch.Tensor]:
    """One batch's teacher and student logits, detached, for per-source logging.

    :func:`forward_step` keeps only the loss, so a run that reports per-source numbers needs
    its own forward. It runs on the log cadence (every ``--log-every`` steps), under
    ``no_grad``, so it costs a fraction of a percent of the run rather than another graph.
    """
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        teacher_logits = teacher(teacher_features, return_dict=True)["logits"]["phonemes"]
        student_logits = student(student_features, return_dict=True)["logits"]["phonemes"]
    return teacher_logits, student_logits


@torch.no_grad()
def evaluate(
    val_loader: DataLoader,
    teacher,
    student,
    device: torch.device,
    max_batches: int,
) -> dict:
    """Mean student-vs-teacher agreement over held-out clips.

    Reports frame-level agreement only -- the decoded-string agreement over the deployed
    sliding-window protocol is a separate, more expensive measurement (see
    ``training.distill_eval``). This one is cheap enough to run during training.
    """
    student.eval()
    totals: dict[str, float] = {}
    count = 0

    for index, features in enumerate(val_loader):
        if index >= max_batches:
            break
        features = features.to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            teacher_logits = teacher(features, return_dict=True)["logits"]["phonemes"]
            student_logits = student(features, return_dict=True)["logits"]["phonemes"]
        # Agreement plus the continuous distance-from-breakout. While the student sits in
        # the all-blank basin, argmax agreement is a flat 0 whether the run is converging
        # or stuck; target_prob / target_rank are what move.
        stats = agreement_stats(student_logits, teacher_logits).as_dict()
        stats.update(breakout_stats(student_logits, teacher_logits).as_dict())
        for key, value in stats.items():
            totals[key] = totals.get(key, 0.0) + value
        count += 1

    student.train()
    if count == 0:
        return {}
    return {key: round(value / count, 4) for key, value in totals.items()}


def preflight(
    config: TrainConfig, device: torch.device, budget_gib: float
) -> tuple[float, bool]:
    """One real worst-case forward/backward; returns (peak GiB, fits).

    Uses a full batch of the configured size at the static 250-frame window -- which *is*
    the worst case, since the ANE shape contract means every window is the same size. There
    is no longer-sequence tail to worry about, unlike the variable-length training paths.
    """
    spec = PRESETS[config.preset]
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    teacher = load_run_teacher(device, config)
    student = build_student(spec, arm_classes(config.arm)).to(device)
    student.train()
    projector = FeatureProjector(
        spec.hidden_size, TEACHER_HIDDEN_SIZE, len(DEFAULT_TAP_LAYERS)
    ).to(device)
    optimizer = torch.optim.AdamW(
        list(student.parameters()) + list(projector.parameters()),
        lr=config.learning_rate,
    )

    features = torch.randn(config.batch_size, 250, 160, device=device)
    # A label arm's step includes the frame CE, so the probe must include it too; an
    # all-False mask is the cheapest batch that still builds the term's graph.
    labels = label_mask = None
    if config.label_terms:
        labels = torch.zeros(
            config.batch_size, DEPLOYED_LOGIT_FRAMES, dtype=torch.long, device=device
        )
        label_mask = torch.zeros(
            config.batch_size, DEPLOYED_LOGIT_FRAMES, dtype=torch.bool, device=device
        )
    try:
        output = forward_step(
            features, features, teacher, student, projector, config.loss_config(),
            labels=labels, label_mask=label_mask,
        )
        output.total.backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        peak_gib = torch.cuda.max_memory_allocated(device) / (1024**3)
        fits = peak_gib <= budget_gib
        del output
    except torch.cuda.OutOfMemoryError:
        # An OOM *is* the preflight's answer, not a crash: report the batch as not fitting
        # so the caller can say so plainly. Peak is whatever we reached before failing, so
        # it is a lower bound on the real requirement.
        peak_gib = torch.cuda.max_memory_allocated(device) / (1024**3)
        fits = False

    del teacher, student, projector, optimizer, features
    torch.cuda.empty_cache()

    return peak_gib, fits


def _path_parent(source: Path) -> dict:
    """A recorded checkpoint as a parent: its name and path, refused if that path is excluded."""
    parent = {"name": source.parent.name or source.stem, "path": str(source)}
    lineage.require_clean({"parents": [parent]})
    return parent


def _checkpoint_parent(source: Path) -> dict:
    """A checkpoint as a manifest parent: its path checked, then the digest of its bytes.

    The path is refused before hashing a 1.9 GB checkpoint; the digest is checked after,
    because a renamed copy of an excluded checkpoint is still that checkpoint.
    """
    parent = _path_parent(Path(source))
    parent["sha256"] = sha256_file(source)
    lineage.require_clean({"parents": [parent]})
    return parent


def label_set_digest(manifest_path: Path) -> str:
    """A label set's manifest digest, after refusing a set that names excluded lineage.

    Both records are checked before a run writes anything (#334, ADR-0014): the set's own
    provenance and the manifest itself, which is the input whose digest the run certifies and
    whose shard list the join reads -- a clean provenance beside an excluded manifest cannot
    certify it. The digest returned is what the run records -- the label set's identity, not
    its path, which is operational.
    """
    manifest_path = Path(manifest_path)
    provenance = manifest_path.parent / lineage.FILENAME
    if not provenance.is_file():
        raise SystemExit(
            f"the label set {manifest_path} has no {lineage.FILENAME}: a set that cannot say "
            "which labeller and which rows produced it cannot be trained on"
        )
    lineage.require_clean(json.loads(provenance.read_text(encoding="utf-8")))
    manifest = tl.read_label_manifest(manifest_path)
    lineage.require_clean(manifest)
    return sha256_file(manifest_path)


def check_label_row_set(manifest_path: Path, rows_sha256: str) -> None:
    """Refuse a label set whose declared row set is not the arm's training rows."""
    inputs = tl.read_label_manifest(Path(manifest_path))["inputs"]
    if inputs.get("row_set") != tl.PROVENANCE_SLICE or inputs.get("rows_sha256") != rows_sha256:
        raise SystemExit(
            f"the label set {manifest_path} declares rows {inputs.get('row_set')!r} with "
            f"{inputs.get('rows_sha256')!r}, not {tl.PROVENANCE_SLICE} with {rows_sha256}: "
            "the labels and the training rows are different populations"
        )


def _run_parents(config: TrainConfig, init_from: Path | None) -> list[dict]:
    """The run's parents: its warm start with the digest of its bytes, then the KL teacher."""
    parents = [] if init_from is None else [_checkpoint_parent(init_from)]
    parents.append(lineage.base_parent(config.teacher_revision))
    return parents


def _resume_parents(out_dir: Path, config: TrainConfig, init_from: Path | None,
                    recorded: dict | None) -> list[dict]:
    """What a resume continues: its warm start, the run's recorded one and the checkpoint.

    A resume must not be certified from an unrelated record. Without a manifest (a run that
    started before #334) these are the manifest's parents, taken from the files the resume
    continues rather than from the teacher alone: recording the teacher alone would certify a
    run whose checkpoint may descend from anything. With a manifest they are still checked —
    an existing record certifies the run's start, not the warm start this launch was given nor
    the checkpoint a later resume restores — but the manifest itself is not rewritten.

    A recorded warm start may have been cleared from its scratch directory; its path is still
    refused if it is excluded, and no digest is invented for it.
    """
    sources = [init_from] if init_from is not None else []
    if recorded and recorded.get("init_from"):
        sources.append(Path(recorded["init_from"]))
    checkpoint = Path(out_dir) / CHECKPOINT_FILENAME
    if checkpoint.is_file():
        sources.append(checkpoint)
    parents = []
    for source in sources:
        if any(parent["path"] == str(source) for parent in parents):
            continue
        parents.append(_checkpoint_parent(source) if source.is_file() else _path_parent(source))
    parents.append(lineage.base_parent(config.teacher_revision))
    return parents


def _run_data_slices(config: TrainConfig) -> list[dict]:
    """What the run reads: the validation clips, the streamed rows and their pinned digests."""
    slices = [{"name": "audio_root", "path": config.audio_root}]
    if config.stream_shards:
        slices.append({"name": "stream_shards", "value": config.stream_shards})
    for name in ("exposure_use", "mix"):
        if value := getattr(config, name):
            slices.append({"name": name, "value": value})
    for name in ("tlog_schedule", "frame_manifest", "tlog_after"):
        if path := getattr(config, name):
            slices.append({"name": name, "path": path,
                           "sha256": getattr(config, f"{name}_sha256")})
    if config.label_manifest:
        slices.append({"name": "label_set", "path": config.label_manifest,
                       "sha256": config.label_manifest_sha256})
        if config.label_run_id:
            # The set's run, and a digest over only its shard listing: the manifest also
            # covers statistics and its code commit, which the trained labels do not depend on.
            slices.append({"name": "label_run", "run_id": config.label_run_id,
                           "shards_sha256": tl.shard_listing_digest(
                               Path(config.label_manifest))})
    return slices


def _write_run_provenance(out_dir: Path, config: TrainConfig, parents: list[dict]) -> None:
    """Write a training run's manifest: its parents, what it reads and where its data is from."""
    lineage.write_provenance(
        out_dir, kind="train", parents=parents, data_slices=_run_data_slices(config),
        # a streamed run (or a mix with one) trains on tlog rows; a clip dir otherwise
        source="tlog" if config.stream_shards or config.mix else "audio-root",
    )


def _recorded_initialisation(config_path: Path) -> dict | None:
    """The warm start the run recorded when it first launched, if it recorded one."""
    if not config_path.is_file():
        return None
    recorded = json.loads(config_path.read_text(encoding="utf-8")).get("initialisation")
    return recorded if isinstance(recorded, dict) else None


def _initialisation(init_from: Path | None, use_ema: bool,
                    recorded: dict | None) -> dict:
    """The run config's warm-start block: this launch's, else the one the run recorded."""
    if init_from is None and recorded is not None:
        return recorded
    return {
        "init_from": None if init_from is None else str(init_from),
        "init_weights": None if init_from is None else ("ema" if use_ema else "live"),
    }


def write_run_config(
    out_dir: Path, config: TrainConfig, init_from: Path | None, use_ema: bool,
    resume: bool = False,
) -> None:
    """Write the run's provenance and config, plus the warm start it was given.

    The warm start is provenance, not config: a resume restores weights from the checkpoint
    and never reads ``--init-from``, so it must not join :data:`RESUME_CRITICAL_FIELDS` (which
    compares a checkpoint's config against a resume's). It is still recorded, because which
    weights a run learned on top of defines the run and is not recoverable from the
    checkpoint it produced.

    ``lineage.FILENAME`` beside the config records the parents with their digests, what the
    run reads and where its data comes from, and it is written first: an excluded warm start
    or teacher refuses the run before either file (or a checkpoint) exists (#334, ADR-0014).

    A resume passes no ``--init-from`` and continues the run the existing files describe, so
    it must not rewrite them from this launch's empty arguments: the recorded ``initialisation``
    is kept, and the manifest is re-checked by the guard and left byte-identical rather than
    rewritten without the checkpoint the run grew from.

    Every weight a resume would train from is checked first, manifest or not: the checkpoint it
    restores (with the digest of its bytes), any ``--init-from`` this launch was given, and the
    warm start the run's config recorded. An existing manifest certifies the run's start, not
    the checkpoint a later resume restores, so its presence must not disable the guard. Without
    a manifest (a run that started before #334) those parents are written down; with one the
    manifest stays byte-identical. Hashing the restored checkpoint costs one read per resume.

    A resume with a manifest and no checkpoint to restore is refused, whatever ``--init-from``
    says: it would train from scratch or from a warm start while the record still named the
    interrupted run's parents, so a checkpoint-free restart belongs in a fresh ``--out-dir``.
    """
    out_dir = Path(out_dir)
    config_path = out_dir / CONFIG_FILENAME
    manifest_path = out_dir / lineage.FILENAME
    if config.label_manifest:
        # Before either file is written: an excluded label set must not half-start a run.
        digest = label_set_digest(Path(config.label_manifest))
        if config.label_manifest_sha256 and digest != config.label_manifest_sha256:
            raise SystemExit(
                f"the label set at {config.label_manifest} is {digest}, not the run "
                f"config's {config.label_manifest_sha256}: a different label set is a "
                "different arm."
            )
    recorded = _recorded_initialisation(config_path) if resume else None
    if resume:
        if manifest_path.is_file() and not (out_dir / CHECKPOINT_FILENAME).is_file():
            raise SystemExit(
                "refusing --resume without a checkpoint to continue: this launch would train "
                "from scratch or from a warm start, while provenance.json still records the "
                "interrupted run's parents. Start the new run in a fresh --out-dir."
            )
        parents = _resume_parents(out_dir, config, init_from, recorded)
        if manifest_path.is_file():
            lineage.require_clean(json.loads(manifest_path.read_text(encoding="utf-8")))
        else:
            _write_run_provenance(out_dir, config, parents)
    else:
        _write_run_provenance(out_dir, config, _run_parents(config, init_from))
    initialisation = _initialisation(init_from, use_ema, recorded)
    config_path.write_text(
        json.dumps(
            {
                **asdict(config),
                "initialisation": initialisation,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )


def save_checkpoint(
    path: Path,
    step: int,
    student,
    projector,
    optimizer,
    scheduler,
    config: TrainConfig,
    averager: "WeightAverage | None" = None,
) -> None:
    """Atomic checkpoint write -- temp file then rename, so a kill mid-save cannot
    leave a truncated checkpoint that fails to load on resume.

    The averaged weights are stored **beside** the live ones, never instead of them: which of
    the two is better is an empirical question the eval tools answer with ``--ema``, and a
    checkpoint that had quietly overwritten one with the other could not be asked.

    They are stored **once**, as the averager's shadow. An earlier version also wrote a
    materialised ``student_ema`` state dict, which is the same 85.5M values a second time --
    342 MB per save on a 1.38 GB checkpoint, written every 2,000 steps onto a box that runs
    at 93% full. ``load_student_from_checkpoint`` reconstructs it, which costs nothing.
    """
    tmp = path.with_suffix(".tmp")
    payload = {
        "step": step,
        "student": student.state_dict(),
        "projector": projector.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "config": asdict(config),
    }
    if averager is not None:
        payload["ema_state"] = averager.state_dict()
    torch.save(payload, tmp)
    tmp.replace(path)


def keep_snapshot(checkpoint_path: Path, step: int) -> Path:
    """Link the checkpoint just saved as ``checkpoint.step<N>.pt`` and prune to the last two.

    A hardlink costs no bytes while ``checkpoint.pt`` still names the same inode; once a later
    save replaces it, the snapshot holds that step's weights alone. Only a periodic save gets
    one: the final step's ``checkpoint.pt`` is the keeper (bounds: ``SNAPSHOT_KEEP``).
    """
    checkpoint_path = Path(checkpoint_path)
    snapshot = checkpoint_path.with_name(f"checkpoint.step{step:07d}.pt")
    snapshot.unlink(missing_ok=True)
    os.link(checkpoint_path, snapshot)
    for stale in sorted(checkpoint_path.parent.glob(SNAPSHOT_PATTERN))[:-SNAPSHOT_KEEP]:
        stale.unlink(missing_ok=True)
    return snapshot


def _consumed_tlog_rows(out_dir: Path) -> int | None:
    """The tlog rows the run consumed, or ``None`` for a run with no mixed stream.

    The caller drops ``train_loader`` first: persistent workers keep the dataset's log open,
    and a reader racing its writer would see a truncated member. The count can lead the model
    by the prefetch depth, which the walk margin absorbs.
    """
    from training import distill_mixed

    path = Path(out_dir) / distill_mixed.TLOG_RUN_LOG_NAME
    if not path.is_file():
        return None
    try:
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            return sum(1 for line in handle if line.strip())
    except (OSError, EOFError) as error:
        raise SystemExit(
            f"cannot read the consumed-keys log {path}: {error}: a stream still writing it "
            "cannot bound the run"
        ) from None


def write_completion(out_dir: Path, step: int, checkpoint: Path,
                     tlog_rows: int | None) -> None:
    """Record that the run reached its registered final step, with the keeper's digest.

    Written atomically and only after the final save: a run killed earlier leaves no record,
    and :mod:`training.keeper_export` refuses its latest periodic checkpoint as the keeper.
    The digest costs one read of the finished checkpoint and binds the record to those bytes,
    so a later save or a swapped file cannot inherit the completion. ``tlog_rows`` is the
    post-run walk bound: the exporter refuses a keeper that read past its arm's ``walk_rows``
    even if the pre-run projection was low (#346 integration r2).
    """
    path = Path(out_dir) / COMPLETION_FILENAME
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(
            {
                "step": step,
                "checkpoint_sha256": sha256_file(Path(checkpoint)),
                "tlog_rows": tlog_rows,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    os.replace(temporary, path)


def load_student_weights(
    checkpoint_path: Path, student, projector, device, use_ema: bool = False
) -> int:
    """Warm-start weights from another run, without its optimiser or schedule.

    Distinct from ``--resume`` on purpose. A resume continues one experiment and therefore
    demands an identical config (:func:`check_resume_compatible`); this deliberately starts
    a *new* experiment -- different objective, fresh learning-rate schedule -- from another
    run's learned weights. Using resume for that would either be refused by the guard or,
    without it, silently splice two objectives onto one optimiser state.

    A 44-class student warm-starts from a 43-class checkpoint such as h448: its head is
    widened by :func:`training.sukun_head.expand_phoneme_head`, which gives the sukun class
    blank's weight row and a shut gate, so the student starts where the 43-class model left
    off. The width is the one the student being loaded into has -- never the checkpoint's.

    ``use_ema`` reads the averaged shadow the checkpoint stores beside its live weights
    (:func:`training.decoding.averaged_state`), which #174's candidate warm start names.
    It raises rather than falling back when the checkpoint kept no average.

    Returns the step the source checkpoint reached, for the log only.
    """
    state = torch.load(checkpoint_path, map_location=device, weights_only=False)
    weights = averaged_state(state) if use_ema else state["student"]
    weights = _widen_head_to(weights, student)
    student.load_state_dict(weights)
    if "projector" in state:
        projector.load_state_dict(state["projector"])
    return state.get("step", 0)


def _widen_head_to(weights: dict, student) -> dict:
    """``weights`` with its phoneme head widened to the student's width, when it must be."""
    state = student.state_dict()
    if HEAD_WEIGHT not in state or HEAD_WEIGHT not in weights:
        # Nothing here has a phoneme head to widen (the trainer's test doubles), so there is
        # no width to reconcile and the weights load as they are.
        return weights
    target = state[HEAD_WEIGHT].shape[0]
    source = weights[HEAD_WEIGHT].shape[0]
    if source == target:
        return weights
    if source == NUM_PHONEME_CLASSES and target == NUM_STUDENT_CLASSES:
        return expand_phoneme_head(weights)
    raise ValueError(
        f"the checkpoint's phoneme head is {source}-class but the student's is {target}: "
        f"only a {NUM_PHONEME_CLASSES}-class checkpoint can warm-start a "
        f"{NUM_STUDENT_CLASSES}-class student"
    )


def timing_report(steps: int, elapsed_s: float, total_steps: int) -> dict:
    """The timing gate's report: measured steps/s and the wall time it projects.

    ``steps`` are the steps the timed prefix actually ran; ``total_steps`` is the run the
    projection is for. Elapsed time includes the first step's CUDA warmup, so the rate reads
    slightly low -- the conservative direction for a gate that decides whether to commit.
    """
    rate = steps / max(elapsed_s, 1e-9)
    return {
        "steps": steps,
        "elapsed_s": float(elapsed_s),
        "steps_per_s": rate,
        "projected_wall_s": total_steps / rate,
    }


def train(
    config: TrainConfig, resume: bool = False, init_from: Path | None = None,
    use_ema: bool = False, time_steps: int = 0,
) -> None:
    """Train ``config``; ``time_steps > 0`` is the timing gate, not a run.

    A timed prefix of ``time_steps`` steps writes no checkpoint and no eval, only
    ``timing.json`` (:func:`timing_report`) beside the run's provenance, so the 200-step
    gate (#346) costs nothing but the steps themselves.
    """
    device = torch.device("cuda")
    seed_everything(config.seed)

    mix = None
    if config.mix:
        from training import distill_mixed

        mix = distill_mixed.parse_mix(config.mix, config.batch_size)
        if config.num_workers != 1:
            # Each worker would replay the whole frozen tlog schedule (the Tadabur dataset
            # slices by worker; the tlog side has no shard list to slice), training on every
            # tlog row once per worker, racing one shard's deletion and appending to one
            # consumed-keys log from several processes -- which produces an unreadable gzip.
            raise SystemExit(
                "a mixed run needs --num-workers 1: every worker would replay the whole tlog "
                "schedule from its start and append to one consumed-keys log"
            )
        if resume:
            # The consumed-keys log is opened for append, and the tlog reader cannot be
            # rewound without appending its keys again: a replay would duplicate the evidence
            # of what the run read. The round's rule is one attempt (restart from scratch),
            # so a mixed run that has to continue is a new run.
            raise SystemExit(
                "refusing to resume a mixed run: its tlog consumed-keys log cannot be "
                "replayed without duplicating rows. Start a fresh --out-dir."
            )
    if config.arm and mix is None:
        # The arms are the 3:1 tlog:Tadabur mixed runs; without it the tlog population (and
        # a label arm's labels) has no stream at all.
        raise SystemExit(f"the {config.arm!r} arm is a mixed tlog:Tadabur run and needs --mix")

    out_dir = Path(config.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_run_config(out_dir, config, init_from, use_ema, resume=resume)

    spec = PRESETS[config.preset]
    print(f"[setup] preset {config.preset}: {spec}")
    if config.arm:
        print(f"[setup] arm {config.arm}: terms {list(config.label_terms) or 'none'}, "
              f"{arm_classes(config.arm)}-class head, label CE "
              f"{fmt_term(config.label_ce_weight if config.label_terms else None, 4)}")

    teacher = load_run_teacher(device, config)
    student = build_student(spec, arm_classes(config.arm)).to(device)
    student.train()
    projector = FeatureProjector(
        spec.hidden_size, TEACHER_HIDDEN_SIZE, len(DEFAULT_TAP_LAYERS)
    ).to(device)

    print(f"[setup] teacher {count_parameters(teacher) / 1e6:.1f}M (frozen, bf16) "
          f"@ {config.teacher_revision or 'the hub default branch'}")
    print(f"[setup] student {count_parameters(student) / 1e6:.1f}M trainable")
    print(f"[setup] projector {count_parameters(projector) / 1e6:.1f}M (training only)")

    optimizer = torch.optim.AdamW(
        list(student.parameters()) + list(projector.parameters()),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda s: lr_lambda(
            s, config.warmup_steps, config.steps, config.cooldown_steps
        ),
    )

    start_step = 0
    if init_from is not None:
        source_step = load_student_weights(init_from, student, projector, device, use_ema)
        print(f"[init] warm-started from {init_from} (its step {source_step}, "
              f"weights={'ema' if use_ema else 'live'}); fresh optimiser and schedule")

    checkpoint_path = out_dir / CHECKPOINT_FILENAME
    restored_ema = None
    if resume and checkpoint_path.exists():
        state = torch.load(checkpoint_path, map_location=device, weights_only=False)
        check_resume_compatible(state.get("config", {}), config)
        student.load_state_dict(state["student"])
        projector.load_state_dict(state["projector"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        restored_ema = state.get("ema_state")
        start_step = state["step"]
        print(f"[resume] restored from step {start_step}")
        if config.ema_decay and restored_ema is None:
            # A pre-EMA checkpoint has no `ema_decay` in its config, so the resume guard
            # cannot catch this. Seeding a fresh average from the restored weights is right;
            # the danger is doing it from the *random* ones, which is what happened when the
            # averager was constructed before the restore -- a run that then saved random
            # weights as its EMA result.
            print(
                "[resume] checkpoint carries no averaged weights; starting the average from "
                "the restored student rather than from initialisation"
            )

    # Constructed AFTER the restore, so the shadow starts from the weights training will
    # actually continue from -- whether those came from --resume or --init-from.
    averager = WeightAverage(student, config.ema_decay) if config.ema_decay else None
    if averager is not None:
        if restored_ema is not None:
            averager.load_state_dict(restored_ema)
        print(f"[setup] weight averaging on, decay {config.ema_decay}")

    train_loader, val_loader = build_dataloaders(config)
    if config.stream_shards:
        print(
            f"[data] streaming shards {config.stream_shards} "
            f"(one shard per worker on disk), "
            f"{len(val_loader.dataset):,} monitoring-only val windows from --audio-root "
            f"(never streamed)"
        )
        if mix is not None:
            print(
                f"[data] mixed stream: every {mix.size}-window batch is {mix.tlog} tlog + "
                f"{mix.tadabur} Tadabur; tlog schedule "
                f"{config.tlog_schedule_sha256[:12]} "
                f"({config.tlog_schedule}), frame {config.frame_manifest_sha256[:12]}"
            )
    else:
        print(
            f"[data] {len(train_loader.dataset):,} train windows, "
            f"{len(val_loader.dataset):,} val windows"
        )

    loss_config = config.loss_config()
    metrics_path = out_dir / METRICS_FILENAME
    step = start_step
    # A resume recreates the stream instead of restoring its cursor, so the batches the
    # checkpoint's weights already trained on have to be dropped: `StreamingWindowDataset` is
    # deterministic (seeded shard order, seeded shuffle buffer, worker slices by id), so a
    # fresh loader's first `start_step` batches are exactly the ones the checkpoint saw.
    # Without this a resumed run trains its first steps again on the start of the stream and
    # silently leaves the input schedule an uninterrupted run -- and a candidate matched to
    # it -- followed. The skip pays the data pipeline's cost (decode, augmentation, feature
    # extraction) for those batches, not the optimiser's.
    to_skip = start_step
    if to_skip:
        print(f"[resume] dropping the first {to_skip} batches the checkpoint trained on",
              flush=True)
    grad_norm = 0.0
    started = time.time()

    def log(record: dict) -> None:
        with metrics_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    while step < config.steps:
        timed_out = False
        for batch in train_loader:
            if to_skip:
                to_skip -= 1
                continue
            if step >= config.steps:
                break
            teacher_in, student_in = (
                t.to(device, non_blocking=True) for t in teacher_student_inputs(batch)
            )
            sources = batch[2].to(device) if mix is not None else None
            if mix is not None:
                # Every batch, not the smoke's average: the composition is the round's
                # defining input, and a silent drift to 23 + 9 would still train.
                distill_mixed.check_batch_composition(sources, mix)
            # A labelled mixed item is (teacher, student, source, labels, mask); a Tadabur
            # window in it carries IGNORE_INDEX under an all-False mask, so its CE is zero.
            labels = label_mask = None
            if not isinstance(batch, torch.Tensor) and len(batch) == 5:
                labels, label_mask = (
                    t.to(device, non_blocking=True) for t in (batch[3], batch[4])
                )

            output = forward_step(
                teacher_in, student_in, teacher, student, projector,
                loss_config, labels=labels, label_mask=label_mask,
                log_label_terms=(step + 1) % config.log_every == 0,
            )
            (output.total / config.grad_accum).backward()

            if (step + 1) % config.grad_accum == 0:
                # Keep the pre-clip norm: it is the direct evidence for an unstable
                # learning rate, and without it a run that is being clipped every step --
                # i.e. training far below its nominal rate, or diverging and being reined
                # in -- is indistinguishable from one that has converged.
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    list(student.parameters()) + list(projector.parameters()),
                    config.max_grad_norm,
                ).item()
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                if averager is not None:
                    averager.update(student)
            scheduler.step()
            step += 1

            if step % config.log_every == 0:
                record = {
                    "step": step,
                    "lr": round(scheduler.get_last_lr()[0], 7),
                    "grad_norm_preclip": round(grad_norm, 3),
                    "clipped": grad_norm > config.max_grad_norm,
                    "elapsed_s": round(time.time() - started, 1),
                    **output.as_dict(),
                }
                if mix is not None:
                    teacher_logits, student_logits = distillation_logits(
                        teacher_in, student_in, teacher, student
                    )
                    record.update(distill_mixed.per_source_stats(
                        student_logits, teacher_logits, sources, loss_config
                    ))
                    record.update(distill_mixed.tlog_haraka_stats(
                        student_logits, teacher_logits, sources
                    ))
                    record.update(distill_mixed.batch_counts(sources))
                log(record)
                line = (
                    f"[{step:>6}/{config.steps}] loss {record['total']:.4f} "
                    f"kl {fmt_term(record['logit_loss'], 4)} "
                    f"feat {fmt_term(record['feature_loss'], 4)} "
                    f"ctc {fmt_term(record['ctc_loss'], 4)} "
                    f"hard {fmt_term(record['hard_loss'], 4)} "
                    f"cos {fmt_term(record['feature_cosine'])} "
                    f"conf-agree {record['confirmed_agreement']:.3f} "
                    f"blank-margin {record['blank_collapse_margin']:+.3f} "
                    f"|g| {record['grad_norm_preclip']:.1f}"
                    f"{'*' if record['clipped'] else ''}"
                )
                if config.label_terms:
                    line += (
                        f" sukun {fmt_term(record['sukun_ce_loss'], 4)}"
                        f" (sub {fmt_term(record['label_ce_sub'], 4)}"
                        f" sukun {fmt_term(record['label_ce_sukun'], 4)}"
                        f" blank {fmt_term(record['label_ce_blank'], 4)})"
                    )
                if mix is not None:
                    line += (
                        f" | tlog-kl {fmt_term(record['kl_tlog'], 4)}"
                        f" tadabur-kl {fmt_term(record['kl_tadabur'], 4)}"
                        f" tlog-blank {record['student_blank_ratio_tlog']:.3f}"
                        f" tadabur-blank {record['student_blank_ratio_tadabur']:.3f}"
                    )
                print(line, flush=True)
                if output.stats.is_collapsing():
                    print(
                        f"[warn] blank collapse: student blank "
                        f"{output.stats.student_blank_ratio:.3f} vs teacher "
                        f"{output.stats.teacher_blank_ratio:.3f}",
                        flush=True,
                    )

            if time_steps and step - start_step >= time_steps:
                timed_out = True
                break

            # A timed prefix is the gate, not a run: it saves no checkpoint and spends no
            # time on an eval it would have to throw away.
            if not time_steps and step % config.eval_every == 0:
                val = evaluate(val_loader, teacher, student, device, config.eval_batches)
                log({"step": step, "split": "val", **val})
                print(f"[eval {step}] {val}", flush=True)

            if not time_steps and step % config.save_every == 0:
                save_checkpoint(
                    checkpoint_path, step, student, projector, optimizer, scheduler,
                    config, averager,
                )
                if step < config.steps:
                    keep_snapshot(checkpoint_path, step)
        if timed_out:
            break

    if time_steps:
        report = timing_report(step - start_step, time.time() - started, config.steps)
        (out_dir / TIMING_FILENAME).write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(
            f"[timing] {report['steps']} steps in {report['elapsed_s']:.1f}s = "
            f"{report['steps_per_s']:.3f} steps/s -> "
            f"{report['projected_wall_s'] / 3600:.2f}h for {config.steps} steps",
            flush=True,
        )
        return

    # Persistent workers keep the dataset -- and the consumed-keys log it appends to -- alive
    # across epochs. Drop the loader so its workers shut down and flush before the completion
    # record counts the rows.
    del train_loader
    save_checkpoint(
        checkpoint_path, step, student, projector, optimizer, scheduler, config, averager
    )
    write_completion(out_dir, step, checkpoint_path, _consumed_tlog_rows(out_dir))
    val = evaluate(val_loader, teacher, student, device, config.eval_batches)
    log({"step": step, "split": "val", "final": True, **val})
    print(f"[done] {step} steps in {(time.time() - started) / 3600:.2f}h -- final {val}")


def build_parser() -> argparse.ArgumentParser:
    """The command line, separate from :func:`main` so a test can check the flags a run's
    reproducibility rests on without a GPU or a corpus."""
    parser = argparse.ArgumentParser(description="Distil a thin Muaalem student")
    parser.add_argument("--preset", choices=sorted(PRESETS), default="h384")
    parser.add_argument("--audio-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("runs/distill"))
    parser.add_argument("--steps", type=int, default=60_000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--warmup-steps", type=int, default=2_000)
    parser.add_argument(
        "--cooldown-steps",
        type=int,
        default=0,
        help="switch from cosine decay to a WSD schedule: hold the peak rate after warmup "
        "and decay linearly over this many final steps. Use it when the run has to answer "
        "whether the model stopped improving, which a decaying rate confounds.",
    )
    parser.add_argument("--hop-seconds", type=float, default=2.5)
    parser.add_argument(
        "--stream-shards",
        default="",
        help='stream training windows from Tadabur shards, e.g. "20-384", instead of '
        "reading --audio-root (which then serves only the held-out validation clips). "
        "Peak disk is one ~2.5 GB shard per worker however many shards the run covers.",
    )
    parser.add_argument(
        "--shuffle-buffer",
        type=int,
        default=DEFAULT_SHUFFLE_BUFFER,
        help="streamed windows buffered per worker for shuffling. It orders the data, so a "
        "resume must match it: runs before #94 used 1024.",
    )
    parser.add_argument(
        "--exposure-use",
        default="",
        help="the exposure-registry use the streamed rows serve (e.g. aug.training): drop "
        "the rows of reciters it must not touch, before decoding (acceptance rules §6)",
    )
    parser.add_argument(
        "--mix",
        default="",
        help="stream the round-2 mixed input (#228) instead of Tadabur alone: the per-batch "
        'composition, e.g. "tlog=24,tadabur=8". Needs --stream-shards (the Tadabur side), '
        "--tlog-schedule and --frame-manifest, and the mix's size must be --batch-size.",
    )
    parser.add_argument(
        "--tlog-schedule",
        default="",
        help="the committed tlog shard schedule (tadabur/tlog/training_schedule.json) the "
        "mixed stream's tlog side follows; its SHA-256 is recorded in the run config",
    )
    parser.add_argument(
        "--tlog-after",
        default="",
        help="the consumed-keys log the mixed stream's tlog side starts after, e.g. "
        "tadabur/tlog/consumed/consonant2.jsonl.gz for round 3 (#250). The run reads that "
        "file, which must be the frozen walk's first rows; the path and its SHA-256 are "
        "recorded in the run config and checked again before training. Needs --mix.",
    )
    parser.add_argument(
        "--frame-manifest",
        default="",
        help="the frame manifest (training.frame_manifest) the mixed stream's Tadabur side "
        "replays; it must name this run's --stream-shards and --seed, and its SHA-256 is "
        "recorded in the run config",
    )
    parser.add_argument(
        "--augment",
        action="store_true",
        help="perturb the student's input under training.augmentation's recipe (#94); the "
        "teacher reads clean audio. Needs --stream-shards, --noise-pool and ffmpeg.",
    )
    parser.add_argument(
        "--noise-pool",
        type=Path,
        help="the augmentation noise pool's .npz on this machine (training.augmentation "
        "noise-pool), checked against its committed record",
    )
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--eval-batches", type=int, default=40)
    parser.add_argument("--eval-every", type=int, default=2_000)
    parser.add_argument("--save-every", type=int, default=2_000)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--feature-weight",
        type=float,
        default=0.0,
        help="tapped hidden-state matching. Off: it earned 0.5%% of the gradient and scored "
        "0.886x the predict-the-mean baseline. Kept for ablation only.",
    )
    parser.add_argument(
        "--logit-weight",
        type=float,
        default=1.0,
        help="weight on the temperature-scaled KL. Set to 0 with --hard-weight 1 to train "
        "purely on the teacher's argmax, which is what the release gate measures.",
    )
    parser.add_argument(
        "--ctc-weight",
        type=float,
        default=0.0,
        help="CTC anchor against the teacher's decoded sequence. OFF by default: it "
        "destabilises training as the data diversifies (at 1024 fixed windows KL-only "
        "reached decoded 0.847, KL+CTC collapsed to 0.000). Set >0 only to reproduce the "
        "ablation.",
    )
    parser.add_argument("--temperature", type=float, default=2.0)
    parser.add_argument(
        "--nonblank-weight",
        type=float,
        default=3.0,
        help="loss multiplier on frames the teacher decodes as non-blank; raise it if the "
        "student parks in the all-blank basin (watch blank_collapse_margin)",
    )
    parser.add_argument("--confirm-weight", type=float, default=2.0)
    parser.add_argument(
        "--ema-decay",
        type=float,
        default=0.0,
        help="keep an exponential moving average of the student's weights alongside the "
        "live ones (0 = off, 0.999 is a sensible on). Costs one model's memory and no "
        "training time; score it with distill_eval --ema before trusting it.",
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--init-from",
        type=Path,
        help="warm-start student/projector weights from another run's checkpoint with a "
        "fresh optimiser and schedule. Use this, not --resume, when changing the objective.",
    )
    parser.add_argument(
        "--init-weights",
        choices=("live", "ema"),
        default="live",
        help="which weights --init-from reads: the live ones (the default, as every run "
        "before #178), or the averaged shadow stored beside them. A run started from the "
        "wrong one is a different experiment under the same name.",
    )
    parser.add_argument(
        "--teacher-revision",
        default="",
        help="the teacher's hub commit to load (default: the hub's default branch, as every "
        "run before #178). Pin it when the budget was pre-registered against a commit: the "
        "default branch can move between two loads, including between a smoke and its run.",
    )
    parser.add_argument(
        "--hard-weight",
        type=float,
        default=0.0,
        help="weight on cross-entropy against the teacher's argmax. Optimises the decoded "
        "metric directly; intended as a finishing objective once the student is past the "
        "blank basin.",
    )
    parser.add_argument(
        "--arm",
        choices=sorted(tl.ARM_TERMS),
        default="",
        help="the S4 arm (#346): control (folded KL only), labels (43-class head, the "
        "labeller's sub frames) or labels_sukun (44-class head, sub + sukun + blank). The "
        "arm's terms come from training.tlog_labels.ARM_TERMS; `main` refuses a non-empty "
        "--arm: launch arms with `python -m training.arm_run <arm>` so their committed file "
        "and guards apply. The flag stays for the config's own provenance.",
    )
    parser.add_argument(
        "--label-set",
        default="",
        help="the tlog-labels/1 set's manifest (training.tlog_labels) whose frame labels "
        "the label arms train on. Belongs to an arm: `main` refuses it, and "
        "`python -m training.arm_run labels_sukun` takes it with --label-run-id.",
    )
    parser.add_argument(
        "--label-ce-weight",
        type=float,
        default=None,
        help="weight on the labeller's frame CE (#346). No default: #345 pre-registers it, "
        "and a label arm without one is refused. Belongs to an arm: `main` refuses it; "
        "`python -m training.arm_run labels_sukun` reads it from the arm file.",
    )
    parser.add_argument(
        "--time-steps",
        type=int,
        default=0,
        help="run this many steps and report steps/s plus the projected wall time in "
        "timing.json, then stop: the 200-step timing gate (#346). No checkpoint, no eval. "
        "Use a scratch --out-dir: the timed prefix writes the run's provenance, run_config "
        "and metrics.jsonl there, and a real run must not share them. 0 (the default) runs "
        "the whole way.",
    )
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--budget-gib", type=float, default=DEFAULT_VRAM_BUDGET_GIB)
    return parser


def require_frame_manifest(path: Path, shards: list[int], seed: int) -> str:
    """The SHA-256 of the frame manifest at ``path``, refusing another run's frame.

    The manifest is what the round-2 replay contract is checked against, so it is compared
    field for field with the manifest this run would write: the shard list, the stream order
    and its digest, both seeds and the augmentation recipe record. A manifest differing in
    any of them names an input the run does not stream, and recording it in ``run_config``
    would certify the wrong frame. ``exposure_use`` is the manifest's own, because the run's
    use is recorded separately and the frame's membership does not depend on it.
    """
    from tadabur.tlog_index import sha256_file
    from training.frame_manifest import frame_manifest

    manifest = json.loads(Path(path).read_text(encoding="utf-8"))
    expected = frame_manifest(
        shards,
        shard_order_seed=seed,
        exposure_use=manifest.get("exposure_use", ""),
    )
    if manifest != expected:
        fields = sorted(key for key in set(manifest) | set(expected)
                        if manifest.get(key) != expected.get(key))
        raise SystemExit(
            f"{path}: frame manifest does not describe this run's frame (differs on "
            f"{', '.join(fields)}); --stream-shards {len(shards)} shards, --seed {seed}"
        )
    return sha256_file(Path(path))


def main() -> None:
    args = build_parser().parse_args()

    if args.arm:
        # One launch path, so the guards cannot be skipped: the committed arm file holds the
        # run's mechanics and `arm_run` enforces its null steps/weight, hop, row cap, warm
        # start SHA and noise-pool SHA before anything touches the GPU (#346 integration r2).
        raise SystemExit(
            f"the {args.arm!r} arm is launched by `python -m training.arm_run {args.arm}`: "
            "the arm files carry the mechanics and the driver enforces its guards"
        )
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required")
    if args.augment and (args.noise_pool is None or not args.stream_shards):
        raise SystemExit("--augment needs --noise-pool and --stream-shards")
    if args.init_weights == "ema" and args.init_from is None:
        raise SystemExit(
            "--init-weights ema needs --init-from: there is no checkpoint to read an "
            "average from"
        )
    augment = {}
    if args.augment:
        from training.augmentation import recipe_record

        augment = recipe_record()

    if args.label_set or args.label_ce_weight is not None:
        # The label arms live in `training/arms/`; `main` runs no arm at all.
        raise SystemExit(
            "--label-set and --label-ce-weight belong to an arm: launch it with "
            "`python -m training.arm_run <arm>`"
        )

    tlog_schedule = frame_manifest = ""
    tlog_schedule_sha256 = frame_manifest_sha256 = ""
    tlog_after = tlog_after_sha256 = ""
    if args.mix:
        from tadabur.shard_reader import parse_shard_spec
        from tadabur.tlog_index import sha256_file
        from training import distill_mixed

        if not args.stream_shards:
            raise SystemExit(
                "--mix needs --stream-shards: the mixed stream's Tadabur side is a shard "
                "stream, and --audio-root is validation only"
            )
        if not args.tlog_schedule or not args.frame_manifest:
            raise SystemExit(
                "--mix needs --tlog-schedule and --frame-manifest: the committed tlog "
                "schedule and the frame the Tadabur side replays"
            )
        try:
            distill_mixed.parse_mix(args.mix, args.batch_size)
        except ValueError as error:
            raise SystemExit(str(error)) from None
        tlog_schedule = str(args.tlog_schedule)
        frame_manifest = str(args.frame_manifest)
        tlog_schedule_sha256 = sha256_file(Path(tlog_schedule))
        frame_manifest_sha256 = require_frame_manifest(
            Path(frame_manifest), parse_shard_spec(args.stream_shards), args.seed
        )
        if args.tlog_after:
            path = Path(args.tlog_after)
            if not path.is_file():
                raise SystemExit(f"--tlog-after: not a file: {path}")
            tlog_after = str(path)
            tlog_after_sha256 = sha256_file(path)
    elif args.tlog_after:
        raise SystemExit(
            "--tlog-after needs --mix: a Tadabur-only run reads no tlog rows, so recording "
            "one would certify an input it never streamed"
        )

    label_manifest = ""
    label_manifest_sha256 = ""
    if args.label_set:
        label_manifest = str(args.label_set)
        label_manifest_sha256 = label_set_digest(Path(label_manifest))

    try:
        config = TrainConfig(
            preset=args.preset,
            audio_root=str(args.audio_root),
            out_dir=str(args.out_dir),
            steps=args.steps,
            batch_size=args.batch_size,
            grad_accum=args.grad_accum,
            learning_rate=args.learning_rate,
            warmup_steps=args.warmup_steps,
            cooldown_steps=args.cooldown_steps,
            hop_seconds=args.hop_seconds,
            stream_shards=args.stream_shards,
            shuffle_buffer=args.shuffle_buffer,
            exposure_use=args.exposure_use,
            augment=augment,
            noise_pool=str(args.noise_pool or ""),
            num_workers=args.num_workers,
            log_every=args.log_every,
            eval_batches=args.eval_batches,
            eval_every=args.eval_every,
            save_every=args.save_every,
            seed=args.seed,
            logit_weight=args.logit_weight,
            feature_weight=args.feature_weight,
            ctc_weight=args.ctc_weight,
            hard_weight=args.hard_weight,
            temperature=args.temperature,
            nonblank_weight=args.nonblank_weight,
            confirm_weight=args.confirm_weight,
            ema_decay=args.ema_decay,
            teacher_revision=args.teacher_revision,
            mix=args.mix,
            tlog_schedule=tlog_schedule,
            tlog_schedule_sha256=tlog_schedule_sha256,
            frame_manifest=frame_manifest,
            frame_manifest_sha256=frame_manifest_sha256,
            tlog_after=tlog_after,
            tlog_after_sha256=tlog_after_sha256,
            arm=args.arm,
            label_manifest=label_manifest,
            label_manifest_sha256=label_manifest_sha256,
            label_ce_weight=args.label_ce_weight,
        )
    except ValueError as error:
        raise SystemExit(str(error)) from None

    device = torch.device("cuda")
    peak, fits = preflight(config, device, args.budget_gib)
    if fits:
        verdict = "fits"
    elif peak > args.budget_gib:
        verdict = "EXCEEDS BUDGET"
    else:
        # Allocation failed below the stated budget: the card has less usable memory than
        # the budget claims (other processes, or fragmentation).
        verdict = "OUT OF MEMORY below budget"
    print(
        f"[preflight] peak {peak:.2f} GiB vs {args.budget_gib:.1f} GiB budget "
        f"at batch {config.batch_size} -- {verdict}"
    )
    if not fits:
        raise SystemExit("reduce --batch-size or raise --budget-gib")
    if args.preflight_only:
        return

    train(config, resume=args.resume, init_from=args.init_from,
          use_ema=args.init_weights == "ema", time_steps=args.time_steps)


if __name__ == "__main__":
    main()
