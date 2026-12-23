"""Run one #346 clean-tlog arm by name (PRD #333 S4).

An arm's mechanics live in a committed file, not in a shell command: ``training/arms/<arm>.json``
holds the preset, batch and mix, hop, schedule, seed, teacher pin, warm start and the exposure
use, and the driver turns it plus this machine's paths into a :class:`TrainConfig` and launches
the trainer. Two arms ship: ``control`` (43-class, folded KL only) and ``labels_sukun`` (44-class,
the labeller's frame CE including the omission rule). ``labels`` -- the 43-class labels-only arm
-- is dropped by the owner (2026-12-07) and refused by name; ``ARM_TERMS`` keeps its entry for
the format's locked tests.

The files hold the final registered values: ``label_ce_weight`` 0.25 and ``steps`` 15,060, set
from the non-provisional 600-step launch readout (``arm_timing/2026-12-23-launch``) as min
over both arms of floor(0.9 x 149,543 / tlog rows per step). #345's pre-registration had
planned 15,040 from the provisional timings; the final ``steps`` is the value in the arm files
before any full launch. A timing run (``--time-steps``) may stand provisional
values in for a null one, and its report carries the
arm, a digest of the shared mechanics, the measured tlog rows per step, the walk it projects
and the mean per-step KL/CE magnitudes #345 reads. A full launch reads that rate from its
``--timing`` report, refusing one measured for another arm, another mechanics digest or under
provisional values, and refuses a projection past nine tenths of the walk the labels cover
(architect r12's margin), so the control reads the same rows as the label arm. The keeper
export separately checks the consumed rows the completed run recorded against that walk.

Usage::

    python -m training.arm_run control --out-dir runs/control --audio-root val_clips \\
        --noise-pool pool.npz --init-from h448/checkpoint.pt --timing timing.json

    python -m training.arm_run labels_sukun --out-dir runs/labels_sukun ... \\
        --label-set labels/labels.manifest.json --label-run-id 2026-12-07-full-r2

    python -m training.arm_run control ... --time-steps 200 --provisional-steps 20000
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path

import torch

from tadabur import exposure, tlog_schedule
from tadabur.shard_reader import parse_shard_spec
from tadabur.tlog_index import head_sha, sha256_file
from training import augmentation
from training import distill_mixed
from training import distill_train as dt
from training import tlog_label_run
from training import tlog_labels as tl
from training.augmentation import RECIPE_VERSION
from training.frame_manifest import FILENAME as FRAME_MANIFEST_NAME
from training.frame_manifest import frame_manifest, write_frame_manifest

#: The committed arm files, read at call time so a test can point the driver at a copy.
ARMS_DIR = Path(__file__).parent / "arms"
#: The arms' frozen shard schedule: ``tlog.training.v2`` walked in the round-2 schedule's
#: shard order (``tlog_schedule.SEED``), the walk the #342 label set was cut on. The legacy
#: schedule stays beside it, frozen for the round-2 pool.
SCHEDULE_PATH = Path(__file__).parent.parent / "tadabur" / "tlog" / "training_schedule.v2.json"
#: The arms the driver runs. The file set is the list, and it is what ``keeper_export`` also
#: names a NAS folder by, so a name cannot walk out of the checkpoint root.
ARM_NAMES = tuple(sorted(path.stem for path in ARMS_DIR.glob("*.json")))

#: The walk the #342 label set covers (rows 1-149,543, #258 amendment). Both arms read only
#: these rows: the control's data must match the label arm's for the contrast to be the labels.
LABELLED_WALK_ROWS = 149_543

#: The headroom a projected walk leaves below the labelled walk (architect r12). The rate is
#: measured over 200 steps and extrapolated, so a projection that exactly fills the walk can
#: still overrun it; a tenth of the walk absorbs that.
WALK_MARGIN = 0.9

#: The arm-file fields a timing report's row rate is only valid for. The report records their
#: digest, and a full launch refuses a report measured under different mechanics.
TIMING_MECHANICS = (
    "preset", "batch_size", "mix", "hop_seconds", "tlog_schedule_sha256", "seed", "augment",
)

#: The metrics terms the timing report summarises for #345's `label_ce_weight` proposal.
LOSS_TERMS = ("logit_loss", "sukun_ce_loss", "kl_tlog", "kl_tadabur",
              "label_ce_sub", "label_ce_sukun", "label_ce_blank")

#: The per-term frame counts the 100-200 window sums so its means stay interpretable.
LABEL_FRAME_TERMS = ("label_frames_sub", "label_frames_sukun", "label_frames_blank")

#: The timing steps #345's label_ce_weight rule reads, inclusive.
LOSS_WINDOW = (100, 200)

#: The arms the owner dropped. ``labels`` stays in ``tlog_labels.ARM_TERMS`` because the
#: format's locked tests read the table, but no arm file ships for it.
DROPPED_ARMS = {
    "labels": "the owner dropped the 43-class labels-only arm on 2026-12-07 (#342/#346); "
              "it comes back only with a raised margin",
}


def load_arm(name: str, arms_dir: Path | None = None) -> dict:
    """The parsed arm file ``<arm>.json``, refusing a dropped or unknown arm by name."""
    if name in DROPPED_ARMS:
        raise SystemExit(f"the {name!r} arm is dropped: {DROPPED_ARMS[name]}")
    if name not in ARM_NAMES:
        raise SystemExit(
            f"unknown arm {name!r}: the driver runs {list(ARM_NAMES)} from "
            f"{arms_dir or ARMS_DIR}"
        )
    path = (Path(arms_dir) if arms_dir is not None else ARMS_DIR) / f"{name}.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    if record.get("arm") != name:
        raise SystemExit(f"{path} names the arm {record.get('arm')!r}, not {name!r}")
    return record


def mechanics_digest(record: dict) -> str:
    """SHA-256 over the arm-file fields a measured tlog row rate is bound to."""
    canonical = json.dumps({key: record[key] for key in TIMING_MECHANICS},
                           sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def walk_projection(rows_read: int, steps_timed: int, total_steps: int) -> dict:
    """The row rate a timed prefix measured and the walk it projects for the full run."""
    rate = rows_read / max(steps_timed, 1)
    return {"tlog_rows_per_step": rate,
            "projected_walk_rows": math.ceil(rate * total_steps)}


def _label_hop_samples(manifest: dict) -> int | None:
    window = (manifest.get("inputs") or {}).get("window")
    if not isinstance(window, dict):
        return None
    return window.get("hop_samples")


def _walk_rows(manifest: dict) -> int | None:
    value = (manifest.get("inputs") or {}).get("walk_rows")
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _check_label_walk(manifest_path: Path, manifest: dict) -> None:
    """Refuse an arm schedule whose walk is not the label set's recorded frozen walk.

    The label set records the digest of the schedule it was cut on and the row set's digest;
    the arm schedule must be for those rows and its shards, width and seed must replay the
    frozen schedule's order, so the first ``walk_rows`` rows are the labelled prefix.
    """
    inputs = manifest.get("inputs") or {}
    if inputs.get("row_set") != tl.PROVENANCE_SLICE:
        raise SystemExit(
            f"the label set {manifest_path} labels {inputs.get('row_set')!r}, not "
            f"{tl.PROVENANCE_SLICE!r}"
        )
    schedule = tlog_schedule.read_schedule(SCHEDULE_PATH)
    if schedule.rows_sha256 != inputs.get("rows_sha256"):
        raise SystemExit(
            f"the arm schedule {SCHEDULE_PATH} is for rows {schedule.rows_sha256}, not the "
            f"label set's {inputs.get('rows_sha256')}: the labels and the walk are different "
            "populations"
        )
    frozen = tlog_schedule.read_schedule(tlog_schedule.SCHEDULE_PATH)
    expected = tlog_label_run._schedule_sha256(frozen)
    if inputs.get("schedule_sha256") != expected:
        raise SystemExit(
            f"the label set {manifest_path} records schedule {inputs.get('schedule_sha256')!r}, "
            f"not the committed round-2 schedule's {expected}: the labelled walk cannot be "
            "reproduced from this checkout"
        )
    if (schedule.seed, schedule.interleave_width, schedule.shards) != (
            frozen.seed, frozen.interleave_width, frozen.shards):
        raise SystemExit(
            f"the arm schedule {SCHEDULE_PATH} walks the shards in another order than the "
            f"label set's {manifest_path}: the arms must replay the labelled walk"
        )


def build_config(
    arm: str,
    *,
    out_dir: Path,
    audio_root: Path,
    noise_pool: Path,
    init_from: Path,
    label_set: Path | None = None,
    label_run_id: str = "",
    tlog_rows_per_step: float | None = None,
    timing: bool = False,
    provisional_steps: int | None = None,
    provisional_label_ce_weight: float | None = None,
    arms_dir: Path | None = None,
) -> dt.TrainConfig:
    """An arm file plus this machine's paths, with every guard a launch must pass.

    The arm's own file is authoritative: a null ``steps`` or, for a label arm,
    ``label_ce_weight`` refuses the launch until it is filled (or a timing run stands a
    provisional value in, which ``timing=False`` refuses). The control trains no label terms
    and records no label CE weight, so its file's registered weight does not reach its config.
    A full launch also needs the row rate its timing run measured
    and refuses a projection past :data:`WALK_MARGIN` of the walk; a timing run measures one,
    so the projection is checked only for a full launch. The frame manifest is written into
    ``out_dir`` here, so the run it certifies and the file it replays are the same object.
    """
    record = load_arm(arm, arms_dir)
    labels_arm = bool(tl.ARM_TERMS.get(arm))

    if not timing and (provisional_steps is not None
                       or provisional_label_ce_weight is not None):
        raise SystemExit(
            "provisional steps and label_ce_weight belong to a timing run (--time-steps): "
            "a full launch reads the values #345 registers in the arm file"
        )

    steps = record["steps"]
    if steps is None:
        steps = provisional_steps
    if steps is None:
        raise SystemExit(
            f"the {arm!r} arm's steps is null: #345 pre-registers it, and a launch before that "
            "is a different experiment under the same name"
        )

    weight = record["label_ce_weight"] if labels_arm else None
    if labels_arm and weight is None:
        weight = provisional_label_ce_weight
    if labels_arm and weight is None:
        raise SystemExit(
            f"the {arm!r} arm's label_ce_weight is null: #345 pre-registers it, and a launch "
            "before that would train an unpriced objective"
        )

    manifest = None
    if labels_arm:
        if not label_set or not label_run_id:
            raise SystemExit(
                f"the {arm!r} arm trains a label set: --label-set and --label-run-id are "
                "required, so the run names the #342 set and the run that wrote it"
            )
        label_set = Path(label_set)
        try:
            manifest = tl.read_label_manifest(label_set)
        except ValueError as error:
            raise SystemExit(f"{label_set}: {error}") from None
        hop_samples = int(round(record["hop_seconds"] * tl.SAMPLE_RATE))
        recorded_hop = _label_hop_samples(manifest)
        if recorded_hop is None:
            raise SystemExit(
                f"the label set {label_set} records no window hop, so this arm's "
                f"{hop_samples}-sample hop cannot be checked against it"
            )
        if recorded_hop != hop_samples:
            raise SystemExit(
                f"the {arm!r} arm's hop is {hop_samples} samples but the label set "
                f"{label_set} was cut at {recorded_hop}: the labels and the windows are "
                "different lattices"
            )
    elif label_run_id:
        raise SystemExit(
            f"the {arm!r} arm trains no label set, so --label-run-id would record a label "
            "source it never reads (pass --label-set alone for its row cap)"
        )
    elif label_set:
        # A non-label arm reads the set's walk only to cap its rows at the label arm's, so the
        # contrast changes labels and not data. Nothing about it enters the run's provenance.
        label_set = Path(label_set)
        try:
            manifest = tl.read_label_manifest(label_set)
        except ValueError as error:
            raise SystemExit(f"{label_set}: {error}") from None

    if manifest is not None:
        _check_label_walk(label_set, manifest)

    walk_rows = record["walk_rows"]
    if walk_rows > LABELLED_WALK_ROWS:
        raise SystemExit(
            f"the {arm!r} arm file claims walk_rows {walk_rows:,}, past the {LABELLED_WALK_ROWS:,} "
            "rows the labels cover (#258 amendment): the control may not read further than "
            "the label arm"
        )
    if manifest is not None:
        labelled = _walk_rows(manifest)
        if labelled is None:
            raise SystemExit(
                f"the label set {label_set} records no inputs.walk_rows, so there is no row "
                "coverage to check the projection against"
            )
        walk_rows = min(walk_rows, labelled)

    if not timing:
        if tlog_rows_per_step is None:
            raise SystemExit(
                "a full launch needs the tlog rows per step a timing run measured (--timing); "
                "without it the walk this run reads cannot be projected"
            )
        projected = walk_projection(tlog_rows_per_step, 1, steps)["projected_walk_rows"]
        if projected > walk_rows * WALK_MARGIN:
            raise SystemExit(
                f"the {arm!r} arm projects {projected:,} tlog walk rows over {steps:,} steps, "
                f"past {WALK_MARGIN:.0%} of its walk_rows {walk_rows:,} ({walk_rows * WALK_MARGIN:,.0f}): "
                "shorten the run or lower the row rate"
            )

    pool = Path(noise_pool)
    if not pool.is_file():
        raise SystemExit(
            f"the noise pool {pool} is missing: build it with "
            "`python -m training.augmentation noise-pool`, or fetch its NAS copy "
            "(training.augmentation.load_training_pool verifies it)"
        )
    try:
        augmentation.load_training_pool(pool)
    except ValueError as error:
        raise SystemExit(
            f"the noise pool {pool} is not the committed record ({error}); rebuild it with "
            "`python -m training.augmentation noise-pool`"
        ) from None

    if sha256_file(Path(init_from)) != record["init_sha256"]:
        raise SystemExit(
            f"the warm start {init_from} is not h448 (its SHA-256 differs from the arm file's "
            f"{record['init_sha256']}): every arm continues h448, not another checkpoint"
        )

    schedule_sha256 = sha256_file(SCHEDULE_PATH)
    if schedule_sha256 != record["tlog_schedule_sha256"]:
        raise SystemExit(
            f"{SCHEDULE_PATH} is {schedule_sha256}, not the arm file's "
            f"{record['tlog_schedule_sha256']}: a changed schedule is a different walk"
        )
    if record["augment"] != RECIPE_VERSION:
        raise SystemExit(
            f"the {arm!r} arm file names augmentation {record['augment']!r}, not the "
            f"committed recipe {RECIPE_VERSION!r}"
        )

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / FRAME_MANIFEST_NAME
    write_frame_manifest(out_dir, frame_manifest(
        parse_shard_spec(exposure.H448_STREAM_SHARDS),
        shard_order_seed=record["seed"],
        exposure_use=record["exposure_use"],
    ))

    try:
        return dt.TrainConfig(
            preset=record["preset"],
            audio_root=str(audio_root),
            out_dir=str(out_dir),
            steps=steps,
            batch_size=record["batch_size"],
            learning_rate=record["learning_rate"],
            warmup_steps=record["warmup_steps"],
            cooldown_steps=record["cooldown_steps"],
            hop_seconds=record["hop_seconds"],
            stream_shards=exposure.H448_STREAM_SHARDS,
            exposure_use=record["exposure_use"],
            augment=augmentation.recipe_record(),
            noise_pool=str(pool),
            num_workers=1,
            log_every=10,
            seed=record["seed"],
            temperature=record["temperature"],
            nonblank_weight=record["nonblank_weight"],
            confirm_weight=record["confirm_weight"],
            ema_decay=record["ema_decay"],
            teacher_revision=record["teacher_revision"],
            mix=record["mix"],
            tlog_schedule=str(SCHEDULE_PATH),
            tlog_schedule_sha256=schedule_sha256,
            frame_manifest=str(manifest_path),
            frame_manifest_sha256=sha256_file(manifest_path),
            arm=arm,
            label_manifest=str(label_set) if labels_arm else "",
            label_manifest_sha256=dt.label_set_digest(Path(label_set)) if labels_arm else "",
            label_run_id=label_run_id if labels_arm else "",
            label_ce_weight=weight,
        )
    except ValueError as error:
        raise SystemExit(str(error)) from None


def _timing_rate(path: Path, arm: str) -> float:
    """The row rate a timing report measured, refused unless it is this arm's rate.

    A report from another arm file's mechanics, or one measured under provisional values, is
    not evidence for this launch: the projection it licenses would describe a different run.
    """
    try:
        report = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise SystemExit(f"cannot read the timing report {path}: {error}") from None
    if report.get("arm") != arm:
        raise SystemExit(
            f"the timing report {path} measured the {report.get('arm')!r} arm, not {arm!r}"
        )
    expected = mechanics_digest(load_arm(arm))
    if report.get("mechanics_sha256") != expected:
        raise SystemExit(
            f"the timing report {path} was measured under different mechanics (batch, mix, "
            "hop, schedule, seed, preset or augmentation): rerun the timing for this arm"
        )
    if "provisional" in report:
        raise SystemExit(
            f"the timing report {path} was measured under provisional steps or label_ce_weight: "
            "rerun the timing after #345 registers them, so the rate describes the real run"
        )
    rate = report.get("tlog_rows_per_step")
    if not isinstance(rate, (int, float)) or isinstance(rate, bool) or rate <= 0:
        raise SystemExit(
            f"the timing report {path} records no tlog_rows_per_step: a full launch needs the "
            "rate a timed run measured"
        )
    return float(rate)


def _measured_rows(out_dir: Path) -> int:
    """The tlog rows the timed prefix consumed, from the run's consumed-keys log."""
    path = Path(out_dir) / distill_mixed.TLOG_RUN_LOG_NAME
    if not path.is_file():
        raise SystemExit(
            f"the timed run wrote no {path.name}: without its consumed rows there is no rate "
            "to report"
        )
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return sum(1 for line in handle if line.strip())


def _numeric(value: object) -> bool:
    """True for a logged number, refusing bools and null/absent terms."""
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _step_records(out_dir: Path) -> list[dict]:
    """The logged train-step records, excluding validation rows."""
    path = Path(out_dir) / dt.METRICS_FILENAME
    if not path.is_file():
        return []
    return [record for record in (
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ) if "total" in record]


def _loss_summary(records: list[dict], frame_terms: tuple[str, ...] = ()) -> dict:
    """Plain means of the logged loss terms (nulls skipped) and optional frame totals."""
    summary = {"n_steps": len(records)}
    for term in LOSS_TERMS:
        values = [record[term] for record in records if _numeric(record.get(term))]
        if values:
            summary[term] = sum(values) / len(values)
    for term in frame_terms:
        values = [record[term] for record in records if _numeric(record.get(term))]
        if values:
            summary[term] = sum(values)
    return summary


def _loss_magnitudes(out_dir: Path) -> dict:
    """Mean per-step KL and CE over the timed prefix, for #345's label_ce_weight proposal."""
    return _loss_summary(_step_records(out_dir))


def _loss_window(out_dir: Path) -> dict:
    """The same summary over timing steps 100-200, plus the frames each term covers."""
    start, end = LOSS_WINDOW
    records = [record for record in _step_records(out_dir)
               if _numeric(record.get("step")) and start <= record["step"] <= end]
    return _loss_summary(records, LABEL_FRAME_TERMS)


def _record_timing(out_dir: Path, args: argparse.Namespace, config: dt.TrainConfig) -> dict:
    """Add the measured row rate, the walk it projects and the loss magnitudes to ``timing.json``.

    The divisor is the step count ``train`` reports, not ``--time-steps``: a prefix stops at
    ``config.steps`` when that is smaller, and dividing by the flag would understate the rate
    and let a later full launch pass the row-coverage guard reading past the labelled walk.
    The report names the arm and its mechanics digest, so a full launch cannot adopt another
    run's rate (#346 integration r2).
    """
    rows_read = _measured_rows(out_dir)
    path = Path(out_dir) / dt.TIMING_FILENAME
    report = json.loads(path.read_text(encoding="utf-8"))
    ran = report.get("steps")
    if not isinstance(ran, int) or isinstance(ran, bool) or ran <= 0:
        raise SystemExit(
            f"{path} records no positive step count, so its measured row rate has no divisor"
        )
    report["arm"] = args.arm
    report["mechanics_sha256"] = mechanics_digest(load_arm(args.arm))
    report["code_sha"] = head_sha()
    report.update(walk_projection(rows_read, ran, config.steps))
    report["loss_magnitudes"] = _loss_magnitudes(out_dir)
    report["loss_window_100_200"] = _loss_window(out_dir)
    if args.provisional_steps is not None or args.provisional_label_ce_weight is not None:
        report["provisional"] = {"steps": args.provisional_steps,
                                 "label_ce_weight": args.provisional_label_ce_weight}
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run one #346 clean-tlog arm by name")
    parser.add_argument("arm", help=f"one of {list(ARM_NAMES)}")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--audio-root", type=Path, required=True,
                        help="the held-out validation clips")
    parser.add_argument("--noise-pool", type=Path, required=True,
                        help="the augmentation noise pool's .npz on this machine")
    parser.add_argument("--init-from", type=Path, required=True,
                        help="h448's checkpoint: every arm continues it")
    parser.add_argument("--label-set", type=Path,
                        help="the #342 label set's manifest; a label arm trains it, and the "
                             "control passes it alone only to cap its walk at the same rows")
    parser.add_argument("--label-run-id", default="",
                        help="the #342 run directory the label set came from")
    parser.add_argument("--time-steps", type=int, default=0,
                        help="time this many steps and report the row rate, then stop")
    parser.add_argument("--provisional-steps", type=int,
                        help="a timing run's stand-in for a null steps; never a full launch's")
    parser.add_argument("--provisional-label-ce-weight", type=float,
                        help="a timing run's stand-in for a null label_ce_weight")
    parser.add_argument("--timing", type=Path,
                        help="a full launch's timing report, for its measured row rate")
    parser.add_argument("--budget-gib", type=float, default=dt.DEFAULT_VRAM_BUDGET_GIB)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    provisional = (args.provisional_steps is not None
                   or args.provisional_label_ce_weight is not None)
    if provisional and not args.time_steps:
        raise SystemExit(
            "--provisional-steps and --provisional-label-ce-weight belong to a timing run "
            "(--time-steps); a full launch reads the pre-registered values from the arm file"
        )
    tlog_rows_per_step = None
    if not args.time_steps:
        if args.timing is None:
            raise SystemExit(
                "a full launch needs --timing: the report a timed run wrote, with the tlog "
                "rows per step it measured"
            )
        tlog_rows_per_step = _timing_rate(args.timing, args.arm)

    if args.time_steps:
        for name in (dt.METRICS_FILENAME, dt.TIMING_FILENAME,
                     distill_mixed.TLOG_RUN_LOG_NAME):
            existing = args.out_dir / name
            if existing.exists():
                raise SystemExit(
                    f"refusing to time into a reused output directory: {existing} already "
                    "exists, and the metrics and consumed-keys logs are appended, so a "
                    "second run would mix two runs' records. Start a fresh --out-dir."
                )

    config = build_config(
        args.arm,
        out_dir=args.out_dir,
        audio_root=args.audio_root,
        noise_pool=args.noise_pool,
        init_from=args.init_from,
        label_set=args.label_set,
        label_run_id=args.label_run_id,
        tlog_rows_per_step=tlog_rows_per_step,
        timing=bool(args.time_steps),
        provisional_steps=args.provisional_steps,
        provisional_label_ce_weight=args.provisional_label_ce_weight,
    )

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required")
    device = torch.device("cuda")
    peak, fits = dt.preflight(config, device, args.budget_gib)
    verdict = "fits" if fits else "does not fit"
    print(f"[preflight] peak {peak:.2f} GiB vs {args.budget_gib:.1f} GiB budget "
          f"at batch {config.batch_size} -- {verdict}")
    if not fits:
        raise SystemExit("reduce the arm's batch size or raise --budget-gib")

    dt.train(config, init_from=args.init_from, time_steps=args.time_steps)
    if args.time_steps:
        report = _record_timing(args.out_dir, args, config)
        print(f"[timing] {report['tlog_rows_per_step']:.3f} tlog rows/step -> "
              f"{report['projected_walk_rows']:,} rows over {config.steps:,} steps",
              flush=True)


if __name__ == "__main__":
    main()
