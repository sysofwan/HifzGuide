"""The arm driver: committed arm files, run by name, and the guards that refuse a launch
(PRD #333 S4, issue #346, architect r12), written before the code.

Locked: later turns may add tests but never weaken or rewrite these. ``test_arm_config.py`` and
its siblings (PR #364) pin the trainer's arm wiring and stay as they are; this file pins the
layer above it.

Contract this file pins
-----------------------
``training/arm_run.py`` (new; ``python -m training.arm_run <arm> ...``) and the committed arm
files ``training/arms/control.json`` and ``training/arms/labels_sukun.json``:

* ``ARM_NAMES == ("control", "labels_sukun")``; ``ARMS_DIR`` holds exactly those two files, read
  at call time (a test points it at a copy). ``load_arm(name, arms_dir=None) -> dict`` is the
  parsed file; the ``labels`` arm is refused by name (``SystemExit`` naming the owner's
  2026-12-07 drop) though ``ARM_TERMS["labels"]`` stays, and so is any unknown name.
* The two files agree on every key but ``arm``. They hold the shared mechanics: ``preset``
  ``h448``, ``batch_size`` 32 with ``mix`` ``tlog=24,tadabur=8``, ``hop_seconds`` 2.56,
  ``learning_rate``, ``warmup_steps``, ``cooldown_steps``, ``ema_decay``, ``augment`` (the
  recipe version, ``aug94-mixture-v2``), ``seed``, ``teacher_revision`` (the 01a1ef9 pin),
  ``init_sha256`` (h448's checkpoint), ``exposure_use`` ``clean_tlog.training``,
  ``tlog_schedule_sha256`` (the committed schedule's) and ``walk_rows`` 149,543. ``steps`` and
  ``label_ce_weight`` hold #345's pre-registration: 15,040 is the expected value (the final
  value is min over both arms of floor(0.9 x 149,543 / tlog rows per step) from the
  non-provisional 600-step timings, set in the arm files before any full launch) and 0.25.
* ``build_config(arm, *, out_dir, audio_root, noise_pool, init_from, label_set=None,
  label_run_id="", tlog_rows_per_step=None, timing=False, provisional_steps=None,
  provisional_label_ce_weight=None, arms_dir=None) -> training.distill_train.TrainConfig``
  turns an arm file plus this machine's paths into the run's config. It writes the run's
  ``frame_manifest.json`` into ``out_dir`` (h448's 345 shards under ``clean_tlog.training``) and
  records it in the config. It refuses (``SystemExit``) when: ``steps`` or, for a label arm,
  ``label_ce_weight`` is null (a timing run may stand provisional values in); provisional
  values are given without ``timing=True``; ``init_from`` is not h448 (by SHA-256); the noise
  pool does not match its committed record (the message names ``python -m
  training.augmentation noise-pool``, the rebuild); a label arm has no label set or run id; a
  label arm's hop is not the label set's recorded ``inputs.window.hop_samples`` (or the set
  records none); the file's ``walk_rows`` is past 149,543; or the projected tlog walk rows,
  ``steps * tlog_rows_per_step``, pass ``WALK_MARGIN`` (0.9) of the cap -- the file's
  ``walk_rows``, and for a label arm also the label set's ``inputs.walk_rows``. A full launch
  needs ``tlog_rows_per_step`` (the timing run measures it) and is refused without it.
* ``walk_projection(rows_read, steps_timed, total_steps)``; ``mechanics_digest(record)``.
* ``main(argv=None)``: ``<arm> --out-dir --audio-root --noise-pool --init-from [--label-set
  --label-run-id] [--time-steps N --provisional-steps S --provisional-label-ce-weight W]
  [--timing PATH]``. It calls ``distill_train.preflight`` and ``distill_train.train`` through
  that module. A timed run (``--time-steps``) appends the arm, its
  ``mechanics_sha256``, the measured ``tlog_rows_per_step`` (consumed rows in the run's
  ``tlog_consumed.jsonl.gz`` over the steps timed), the ``projected_walk_rows``, the mean
  ``loss_magnitudes`` (#345 reads the KL/CE magnitudes) and the ``provisional`` values it ran
  with to ``timing.json``. The provisional flags are refused without ``--time-steps``, so a
  full launch cannot carry them. A full launch reads ``tlog_rows_per_step`` from ``--timing``,
  refusing a report for another arm, another mechanics digest, or a provisional one.
"""

from __future__ import annotations

import gzip
import json
import shutil
from argparse import Namespace
from dataclasses import replace
from itertools import islice
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from tadabur import exposure, tlog_pool, tlog_schedule  # noqa: E402
from tadabur.shard_reader import parse_shard_spec  # noqa: E402
from tadabur.tlog_fresh import load_training_v2_rows, training_v2_use  # noqa: E402
from tadabur.tlog_index import sha256_file  # noqa: E402
from training import arm_run  # noqa: E402
from training.arm_run import SCHEDULE_PATH  # noqa: E402
from training import augmentation as aug  # noqa: E402
from training import distill_mixed as dm  # noqa: E402
from training import distill_train as dt  # noqa: E402
from training import tlog_label_run  # noqa: E402
from training import perturbation as pt  # noqa: E402
from training import tlog_labels as tl  # noqa: E402
from training.test_augmentation import _pool  # noqa: E402
from training.test_tlog_label_set import INPUTS, _write  # noqa: E402

H448_SHA = "eadc3f7504653cf4f88f4fb77482e1eb0f307e786ca5844d54ad72bc5483aa7a"
TEACHER_PIN = "01a1ef9fbe40d144ef845101e89ff924aed3fef5"
WALK_CAP = 149_543
HOP_SAMPLES = 40_960  # 2.56 s at 16 kHz
RUN_ID = "2026-12-07-full-r2"
ARMS = ("control", "labels_sukun")


# --- the committed arm files -------------------------------------------------------------------


def test_the_driver_knows_two_arms_and_ships_a_file_for_each_and_none_for_labels():
    assert arm_run.ARM_NAMES == ARMS
    assert sorted(path.stem for path in arm_run.ARMS_DIR.glob("*.json")) == sorted(ARMS)
    assert "labels" in tl.ARM_TERMS  # the key stays for the locked tests


@pytest.mark.parametrize("arm", ARMS)
def test_an_arm_file_names_its_arm(arm):
    assert arm_run.load_arm(arm)["arm"] == arm


def test_the_two_files_differ_in_their_arm_alone():
    control, labels = (dict(arm_run.load_arm(arm)) for arm in ARMS)
    control.pop("arm")
    labels.pop("arm")

    assert control == labels


@pytest.mark.parametrize("arm", ARMS)
def test_the_files_hold_the_shared_mechanics(arm):
    record = arm_run.load_arm(arm)

    assert record["preset"] == "h448"
    assert record["batch_size"] == 32 and record["mix"] == "tlog=24,tadabur=8"
    mix = dm.parse_mix(record["mix"], record["batch_size"])
    assert (mix.tlog, mix.tadabur) == (24, 8) and mix.tlog == 3 * mix.tadabur
    assert record["hop_seconds"] * 16_000 == HOP_SAMPLES
    assert record["augment"] == aug.RECIPE_VERSION == "aug94-mixture-v2"
    assert record["teacher_revision"] == TEACHER_PIN
    assert record["init_sha256"] == H448_SHA
    assert record["exposure_use"] == exposure.CLEAN_TLOG_TRAINING
    assert record["tlog_schedule_sha256"] == sha256_file(SCHEDULE_PATH)
    assert record["walk_rows"] == WALK_CAP == arm_run.LABELLED_WALK_ROWS
    assert isinstance(record["seed"], int)
    assert record["learning_rate"] > 0 and record["warmup_steps"] > 0
    assert record["cooldown_steps"] >= 0
    assert 0 < record["ema_decay"] < 1


@pytest.mark.parametrize("arm", ARMS)
def test_the_files_hold_the_registered_steps_and_label_weight(arm):
    record = arm_run.load_arm(arm)

    assert record["steps"] == 15_040 and record["label_ce_weight"] == 0.25


def test_the_labels_arm_is_refused_by_name_and_so_is_an_unknown_one():
    with pytest.raises(SystemExit, match="labels.*dropped"):
        arm_run.load_arm("labels")
    with pytest.raises(SystemExit):
        arm_run.load_arm("omit")


# --- building the run's config -----------------------------------------------------------------


@pytest.fixture
def noise_pool(tmp_path, monkeypatch) -> Path:
    """A tiny pool with its own committed record, so the real loader checks it."""
    pool = _pool(5, 8)
    record = tmp_path / "noise_pool.json"
    record.write_text(json.dumps({"recordings": [r.as_dict() for r in pool]}), encoding="utf-8")
    monkeypatch.setattr(aug, "POOL_PATH", record)
    path = tmp_path / "pool.npz"
    pt.save_pool(pool, path)
    return path


def _arm_files(tmp_path, *, steps=None, label_ce_weight=None, **overrides) -> tuple[Path, Path]:
    """A copy of the committed arm files with this test's steps and weight in both files (so a
    populated control proves its weight does not reach ``TrainConfig`` and ``label_ce_weight=None``
    keeps the control's null case), and a stand-in h448 checkpoint whose digest they name."""
    h448 = tmp_path / "h448.pt"
    h448.write_bytes(b"h448 stands in for the warm start")
    arms = tmp_path / "arms"
    arms.mkdir(exist_ok=True)
    for arm in ARMS:
        record = dict(arm_run.load_arm(arm))
        record.update(steps=steps, label_ce_weight=label_ce_weight,
                      init_sha256=sha256_file(h448), **overrides)
        (arms / f"{arm}.json").write_text(json.dumps(record), encoding="utf-8")
    return arms, h448


def _label_set(tmp_path, *, walk_rows=1_000, hop_samples=HOP_SAMPLES,
               schedule_sha256=None) -> Path:
    """A label set under ``tmp_path / "set"`` that declares its walk, schedule and hop."""
    schedule = tlog_schedule.read_schedule(SCHEDULE_PATH)
    frozen = tlog_schedule.read_schedule(tlog_schedule.SCHEDULE_PATH)
    inputs = {
        **INPUTS,
        "rows_sha256": schedule.rows_sha256,
        "walk_rows": walk_rows,
        "schedule_sha256": (schedule_sha256 if schedule_sha256 is not None
                            else tlog_label_run._schedule_sha256(frozen)),
    }
    if hop_samples is not None:
        inputs["window"] = {"seconds": 5.0, "hop_samples": hop_samples}
    return _write(tmp_path / "set", inputs=inputs)


_NO_SET = object()  # an omitted label set gets one; an explicit None means the run has none


def _build(tmp_path, arm="control", *, steps=100, ce=0.25, file_overrides=None,
           label_set=_NO_SET, run="run", **kwargs) -> dt.TrainConfig:
    arms, h448 = _arm_files(tmp_path, steps=steps, label_ce_weight=ce, **(file_overrides or {}))
    (tmp_path / "val").mkdir(exist_ok=True)
    call = dict(out_dir=tmp_path / run, audio_root=tmp_path / "val",
                noise_pool=tmp_path / "pool.npz", init_from=h448, tlog_rows_per_step=6.0,
                arms_dir=arms)
    if arm == "labels_sukun":
        call.update(label_set=_label_set(tmp_path) if label_set is _NO_SET else label_set,
                    label_run_id=RUN_ID)
    elif label_set is not _NO_SET:
        call.update(label_set=label_set)
    call.update(kwargs)
    return arm_run.build_config(arm, **call)


@pytest.mark.parametrize("arm", ARMS)
def test_the_config_is_the_arm_files_mechanics_on_this_machines_paths(
        tmp_path, noise_pool, arm):
    config = _build(tmp_path, arm)
    record = arm_run.load_arm(arm)

    assert config.arm == arm
    for knob in ("preset", "batch_size", "mix", "hop_seconds", "learning_rate", "warmup_steps",
                 "cooldown_steps", "ema_decay", "seed", "teacher_revision", "exposure_use"):
        assert getattr(config, knob) == record[knob], knob
    assert config.steps == 100
    assert config.augment == aug.recipe_record()
    assert config.noise_pool == str(noise_pool)
    assert config.out_dir == str(tmp_path / "run")
    assert config.audio_root == str(tmp_path / "val")
    assert config.num_workers == 1  # a mixed run replays the tlog schedule once
    assert config.tlog_schedule == str(SCHEDULE_PATH)
    assert config.tlog_schedule_sha256 == sha256_file(SCHEDULE_PATH)
    assert config.exposure_use == exposure.CLEAN_TLOG_TRAINING


@pytest.mark.parametrize("arm", ARMS)
def test_the_run_streams_h448s_shards_and_records_their_frame_manifest(
        tmp_path, noise_pool, arm):
    config = _build(tmp_path, arm)

    assert parse_shard_spec(config.stream_shards) == parse_shard_spec(exposure.H448_STREAM_SHARDS)
    path = tmp_path / "run" / "frame_manifest.json"
    assert config.frame_manifest == str(path)
    assert config.frame_manifest_sha256 == sha256_file(path)
    manifest = json.loads(path.read_text(encoding="utf-8"))
    assert manifest["shards"] == parse_shard_spec(exposure.H448_STREAM_SHARDS)
    assert manifest["exposure_use"] == exposure.CLEAN_TLOG_TRAINING
    assert manifest["shard_order_seed"] == config.seed
    assert dt.require_frame_manifest(path, manifest["shards"], config.seed) == sha256_file(path)


def test_the_control_trains_no_labels(tmp_path, noise_pool):
    config = _build(tmp_path, "control")

    assert not config.label_terms and config.label_ce_weight is None
    assert not config.label_manifest and not config.label_manifest_sha256
    assert dt.arm_classes(config.arm) == 43


def test_a_label_arm_trains_the_sukun_head_on_the_label_set_it_names(tmp_path, noise_pool):
    manifest = _label_set(tmp_path)
    config = _build(tmp_path, "labels_sukun", label_set=manifest)

    assert config.label_terms == ("sub", "sukun", "blank")
    assert dt.arm_classes(config.arm) == 44
    assert config.label_ce_weight == 0.25
    assert config.label_manifest == str(manifest)
    assert config.label_manifest_sha256 == sha256_file(manifest)
    assert config.label_run_id == RUN_ID


# --- the refusals ------------------------------------------------------------------------------


def test_a_null_steps_refuses_the_launch(tmp_path, noise_pool):
    with pytest.raises(SystemExit, match="steps"):
        _build(tmp_path, "control", steps=None)


def test_a_label_arm_with_a_null_label_weight_is_refused_and_the_control_is_not(
        tmp_path, noise_pool):
    with pytest.raises(SystemExit, match="label_ce_weight"):
        _build(tmp_path, "labels_sukun", ce=None)

    assert _build(tmp_path, "control", ce=None, run="again").steps == 100


def test_provisional_values_stand_in_for_the_null_ones_of_a_timing_run(tmp_path, noise_pool):
    config = _build(tmp_path, "labels_sukun", steps=None, ce=None, tlog_rows_per_step=None,
                    timing=True, provisional_steps=1_000,
                    provisional_label_ce_weight=0.5)

    assert config.steps == 1_000 and config.label_ce_weight == 0.5


def test_the_labels_arm_is_refused_by_the_driver(tmp_path, noise_pool):
    with pytest.raises(SystemExit, match="labels.*dropped"):
        _build(tmp_path, "labels")


def test_a_warm_start_that_is_not_h448_is_refused(tmp_path, noise_pool):
    other = tmp_path / "other.pt"
    other.write_bytes(b"not h448")

    with pytest.raises(SystemExit, match="h448"):
        _build(tmp_path, "control", init_from=other)


def test_a_noise_pool_that_does_not_match_its_committed_record_is_refused_with_the_rebuild(
        tmp_path, noise_pool):
    pt.save_pool(_pool(5, 9), noise_pool)  # same ids' count, different recordings

    with pytest.raises(SystemExit, match=r"python -m training\.augmentation noise-pool"):
        _build(tmp_path, "control")


def test_a_missing_noise_pool_is_refused_before_the_run(tmp_path, noise_pool):
    noise_pool.unlink()

    with pytest.raises(SystemExit, match=r"noise-pool"):
        _build(tmp_path, "control")


@pytest.mark.parametrize("missing", ["label_set", "label_run_id"])
def test_a_label_arm_needs_its_label_set_and_the_run_it_came_from(tmp_path, noise_pool, missing):
    with pytest.raises(SystemExit, match="label"):
        _build(tmp_path, "labels_sukun", **{missing: None if missing == "label_set" else ""})


# --- the hop guard -----------------------------------------------------------------------------


def test_a_label_arm_refuses_a_label_set_cut_at_another_hop(tmp_path, noise_pool):
    manifest = _label_set(tmp_path, hop_samples=40_000)

    with pytest.raises(SystemExit, match="hop"):
        _build(tmp_path, "labels_sukun", label_set=manifest)


def test_a_label_set_that_records_no_hop_is_refused_rather_than_assumed(tmp_path, noise_pool):
    manifest = _label_set(tmp_path, hop_samples=None)

    with pytest.raises(SystemExit, match="hop"):
        _build(tmp_path, "labels_sukun", label_set=manifest)


def test_the_arms_hop_comes_from_its_file_so_a_changed_file_is_checked_against_the_set(
        tmp_path, noise_pool):
    with pytest.raises(SystemExit, match="hop"):
        _build(tmp_path, "labels_sukun", file_overrides={"hop_seconds": 2.88})


# --- the row-coverage guard --------------------------------------------------------------------


def test_the_projection_rounds_the_rows_the_full_run_reads_up():
    assert arm_run.walk_projection(300, 200, 1_000) == {
        "tlog_rows_per_step": 1.5, "projected_walk_rows": 1_500}
    assert arm_run.walk_projection(7, 3, 10)["projected_walk_rows"] == 24


def test_a_run_may_read_ninety_percent_of_the_label_sets_rows_and_no_more(
        tmp_path, noise_pool):
    """The measured rate is extrapolated with a tenth of the walk held back (architect r12)."""
    manifest = _label_set(tmp_path, walk_rows=1_000)

    assert _build(tmp_path, "labels_sukun", steps=90, tlog_rows_per_step=10.0,
                  label_set=manifest).steps == 90
    with pytest.raises(SystemExit, match="walk_rows"):
        _build(tmp_path, "labels_sukun", steps=91, tlog_rows_per_step=10.0,
               label_set=manifest, run="over")


def test_the_control_reads_the_same_rows_so_its_cap_is_the_files(tmp_path, noise_pool):
    with pytest.raises(SystemExit, match="walk_rows"):
        _build(tmp_path, "control", steps=100, tlog_rows_per_step=6.0,
               file_overrides={"walk_rows": 100})


def test_an_arm_file_cannot_raise_the_cap_past_the_labelled_walk(tmp_path, noise_pool):
    with pytest.raises(SystemExit, match="walk_rows"):
        _build(tmp_path, "control", steps=1, tlog_rows_per_step=1.0,
               file_overrides={"walk_rows": WALK_CAP + 1})


def test_a_full_launch_without_a_measured_row_rate_is_refused(tmp_path, noise_pool):
    with pytest.raises(SystemExit, match="timing"):
        _build(tmp_path, "control", tlog_rows_per_step=None)


@pytest.mark.parametrize("arm", ARMS)
def test_a_timing_run_with_a_populated_arm_needs_no_provisional_values(
        tmp_path, noise_pool, arm):
    config = _build(tmp_path, arm, steps=6_000, ce=0.25, tlog_rows_per_step=None,
                    timing=True)

    assert config.steps == 6_000


def test_the_control_caps_its_walk_at_the_label_sets_rows(tmp_path, noise_pool):
    manifest = _label_set(tmp_path, walk_rows=100)

    config = _build(tmp_path, "control", steps=9, tlog_rows_per_step=10.0,
                    label_set=manifest)
    assert config.steps == 9 and not config.label_manifest and config.label_run_id == ""
    with pytest.raises(SystemExit, match="walk_rows"):
        _build(tmp_path, "control", steps=10, tlog_rows_per_step=10.0, label_set=manifest,
               run="over")


def test_the_control_records_no_label_run(tmp_path, noise_pool):
    with pytest.raises(SystemExit, match="label"):
        _build(tmp_path, "control", label_run_id=RUN_ID)


def test_the_row_rate_divides_by_the_steps_the_trainer_ran(tmp_path):
    out = tmp_path / "run"
    out.mkdir()
    (out / dt.TIMING_FILENAME).write_text(json.dumps({"steps": 100, "steps_per_s": 1.0}),
                                          encoding="utf-8")
    (out / dt.METRICS_FILENAME).write_text(
        "\n".join(json.dumps(record) for record in (
            {"step": 50, "total": 3.0, "logit_loss": 2.0, "sukun_ce_loss": 1.0},
            {"step": 100, "total": 5.0, "logit_loss": 4.0, "sukun_ce_loss": 3.0},
        )) + "\n", encoding="utf-8")
    with gzip.open(out / dm.TLOG_RUN_LOG_NAME, "wt", encoding="utf-8") as handle:
        for row in range(300):
            handle.write(json.dumps({"row": row}) + "\n")

    report = arm_run._record_timing(
        out, Namespace(arm="control", time_steps=200, provisional_steps=None,
                       provisional_label_ce_weight=None), Namespace(steps=1_000))

    assert report["tlog_rows_per_step"] == 3.0  # 300 rows over the 100 steps actually run
    assert report["projected_walk_rows"] == 3_000
    assert report["arm"] == "control"
    assert report["mechanics_sha256"] == arm_run.mechanics_digest(arm_run.load_arm("control"))
    # #345's label_ce_weight proposal reads the magnitudes the prefix actually optimised.
    assert report["loss_magnitudes"] == {
        "n_steps": 2, "logit_loss": 3.0, "sukun_ce_loss": 2.0}


def _timing_report(tmp_path, **fields) -> Path:
    path = tmp_path / "reported-timing.json"
    path.write_text(json.dumps({"tlog_rows_per_step": 6.0, **fields}), encoding="utf-8")
    return path


def test_a_timing_report_for_another_arm_cannot_authorize_this_launch(tmp_path):
    path = _timing_report(
        tmp_path, arm="control",
        mechanics_sha256=arm_run.mechanics_digest(arm_run.load_arm("control")))

    with pytest.raises(SystemExit, match="arm"):
        arm_run._timing_rate(path, "labels_sukun")


def test_a_timing_report_measured_on_other_mechanics_is_refused(tmp_path):
    path = _timing_report(tmp_path, arm="control", mechanics_sha256="0" * 64)

    with pytest.raises(SystemExit, match="mechanics"):
        arm_run._timing_rate(path, "control")


def test_a_timing_report_measured_under_provisional_values_is_refused(tmp_path):
    path = _timing_report(
        tmp_path, arm="control",
        mechanics_sha256=arm_run.mechanics_digest(arm_run.load_arm("control")),
        provisional={"steps": 1_000, "label_ce_weight": None})

    with pytest.raises(SystemExit, match="provisional"):
        arm_run._timing_rate(path, "control")


def test_a_bound_timing_report_supplies_the_rate(tmp_path):
    path = _timing_report(
        tmp_path, arm="control",
        mechanics_sha256=arm_run.mechanics_digest(arm_run.load_arm("control")))

    assert arm_run._timing_rate(path, "control") == 6.0


def test_build_config_refuses_provisional_values_outside_a_timing_run(tmp_path, noise_pool):
    with pytest.raises(SystemExit, match="timing"):
        _build(tmp_path, "control", provisional_steps=1_000)


# --- main --------------------------------------------------------------------------------------


class _Launch:
    """What ``main`` handed ``train``; the timed run's files come from a fake ``train``."""

    def __init__(self) -> None:
        self.calls: list[tuple[dt.TrainConfig, dict]] = []


@pytest.fixture
def launch(tmp_path, monkeypatch, noise_pool) -> _Launch:
    run = _Launch()

    def train(config, **kwargs):
        run.calls.append((config, kwargs))
        if kwargs.get("time_steps"):
            out = Path(config.out_dir)
            report = dt.timing_report(kwargs["time_steps"], 100.0, config.steps)
            (out / dt.TIMING_FILENAME).write_text(json.dumps(report), encoding="utf-8")
            (out / dt.METRICS_FILENAME).write_text(
                json.dumps({"step": 200, "total": 1.0, "logit_loss": 2.0,
                            "sukun_ce_loss": 0.5}) + "\n", encoding="utf-8")
            with gzip.open(out / dm.TLOG_RUN_LOG_NAME, "wt", encoding="utf-8") as handle:
                for row in range(300):
                    handle.write(json.dumps({"split": "clean",
                                             "shard_file": "clean-00000-of-00411",
                                             "row": row}) + "\n")

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(dt, "preflight", lambda config, device, budget: (1.0, True))
    monkeypatch.setattr(dt, "train", train)
    return run


def _main(tmp_path, monkeypatch, arm, *extra, steps=100, ce=0.25, timing_rate=6.0,
          timing_extra=None):
    arms, h448 = _arm_files(tmp_path, steps=steps, label_ce_weight=ce)
    monkeypatch.setattr(arm_run, "ARMS_DIR", arms)
    (tmp_path / "val").mkdir(exist_ok=True)
    flags = ["--out-dir", str(tmp_path / "run"), "--audio-root", str(tmp_path / "val"),
             "--noise-pool", str(tmp_path / "pool.npz"), "--init-from", str(h448)]
    if arm == "labels_sukun":
        flags += ["--label-set", str(_label_set(tmp_path)), "--label-run-id", RUN_ID]
    if timing_rate is not None:
        timing = tmp_path / "timing.json"
        report = {"tlog_rows_per_step": timing_rate}
        if timing_extra is not None:
            report.update(timing_extra)
        else:
            # A full launch only adopts a report measured on this arm's mechanics.
            report.update(arm=arm,
                          mechanics_sha256=arm_run.mechanics_digest(arm_run.load_arm(arm, arms)))
        timing.write_text(json.dumps(report), encoding="utf-8")
        flags += ["--timing", str(timing)]
    arm_run.main([arm, *flags, *extra])


@pytest.mark.parametrize("arm", ARMS)
def test_main_launches_the_arm_by_name_from_its_file(tmp_path, monkeypatch, launch, arm):
    _main(tmp_path, monkeypatch, arm)

    (config, kwargs), = launch.calls
    assert config.arm == arm and config.steps == 100
    assert kwargs["init_from"] == tmp_path / "h448.pt" and not kwargs.get("time_steps")


def test_main_refuses_the_labels_arm_by_name(tmp_path, monkeypatch, launch):
    with pytest.raises(SystemExit, match="labels.*dropped"):
        _main(tmp_path, monkeypatch, "labels")

    assert not launch.calls


def test_main_refuses_a_null_steps_and_launches_nothing(tmp_path, monkeypatch, launch):
    with pytest.raises(SystemExit, match="steps"):
        _main(tmp_path, monkeypatch, "control", steps=None)

    assert not launch.calls


def test_main_refuses_a_full_launch_without_a_timing_report(tmp_path, monkeypatch, launch):
    with pytest.raises(SystemExit, match="timing"):
        _main(tmp_path, monkeypatch, "control", timing_rate=None)

    assert not launch.calls


def test_main_refuses_provisional_values_without_a_timed_run(tmp_path, monkeypatch, launch):
    with pytest.raises(SystemExit, match="provisional"):
        _main(tmp_path, monkeypatch, "control", "--provisional-steps", "1000")

    assert not launch.calls


def test_main_lets_the_control_take_a_label_set_only_for_its_cap(tmp_path, monkeypatch,
                                                                launch):
    manifest = _label_set(tmp_path, walk_rows=1_000)

    _main(tmp_path, monkeypatch, "control", "--label-set", str(manifest))

    (config, _), = launch.calls
    assert not config.label_manifest and not config.label_run_id


def test_main_times_a_populated_arm_without_provisional_flags(tmp_path, monkeypatch, launch):
    _main(tmp_path, monkeypatch, "labels_sukun", "--time-steps", "200",
          steps=6_000, ce=0.25, timing_rate=None)

    (config, kwargs), = launch.calls
    assert kwargs["time_steps"] == 200 and config.steps == 6_000
    report = json.loads((tmp_path / "run" / dt.TIMING_FILENAME).read_text(encoding="utf-8"))
    assert report["tlog_rows_per_step"] == 1.5 and "provisional" not in report
    assert report["arm"] == "labels_sukun" and report["mechanics_sha256"]
    assert report["loss_magnitudes"] == {
        "n_steps": 1, "logit_loss": 2.0, "sukun_ce_loss": 0.5}


@pytest.mark.parametrize("arm, weight", [("control", None), ("labels_sukun", 0.25)])
def test_a_timed_run_reports_the_row_projection_and_its_provisional_values(
        tmp_path, monkeypatch, launch, arm, weight):
    extra = ["--time-steps", "200", "--provisional-steps", "1000"]
    if weight is not None:
        extra += ["--provisional-label-ce-weight", str(weight)]

    _main(tmp_path, monkeypatch, arm, *extra, steps=None, ce=None, timing_rate=None)

    (config, kwargs), = launch.calls
    assert kwargs["time_steps"] == 200 and config.steps == 1_000
    report = json.loads((tmp_path / "run" / dt.TIMING_FILENAME).read_text(encoding="utf-8"))
    assert report["steps"] == 200 and report["steps_per_s"] == 2.0
    assert report["tlog_rows_per_step"] == 1.5  # 300 consumed rows over 200 steps
    assert report["projected_walk_rows"] == 1_500
    assert report["provisional"] == {"steps": 1_000, "label_ce_weight": weight}


_LABEL_MANIFEST = (Path(__file__).parent / "label_run" / "2026-12-07-full-r2"
                   / "labels.manifest.json")


def test_the_committed_arm_schedule_is_the_labelled_v2_walk():
    """Cheap binding of the committed arm schedule to the v2 use, the round-2 shard order
    and the #342 label manifest; full regeneration is the slow test below."""
    schedule = tlog_schedule.read_schedule(SCHEDULE_PATH)
    frozen = tlog_schedule.read_schedule(tlog_schedule.SCHEDULE_PATH)
    manifest = json.loads(_LABEL_MANIFEST.read_text(encoding="utf-8"))
    use = exposure.load_registry().row_sets[exposure.TLOG_TRAINING_V2]

    assert (schedule.count, schedule.rows_sha256) == (
        378_540, "f37036f3b52e0399d6b9b36153a1ff69fcffd7e17ab9a05c819fdf5c97f3ba94")
    assert (schedule.seed, schedule.interleave_width) == (
        "round2-tlog-shards-2026-10", 8)
    assert (schedule.overlay_commit, schedule.count, schedule.rows_sha256) == (
        use.overlay_commit, use.count, use.rows_sha256)
    assert schedule.rows_sha256 == manifest["inputs"]["rows_sha256"]
    assert (schedule.seed, schedule.interleave_width, schedule.shards) == (
        frozen.seed, frozen.interleave_width, frozen.shards)
    assert tlog_label_run._schedule_sha256(frozen) == manifest["inputs"]["schedule_sha256"]


@pytest.mark.slow
def test_the_arm_schedule_walks_the_label_sets_recorded_prefix_byte_for_byte(tmp_path):
    """The arms' schedule walks ``tlog.training.v2`` in the round-2 shard order the #342
    label set was cut on, and regenerates byte-for-byte from the verified v2 use."""
    rows = load_training_v2_rows()
    use = training_v2_use()
    expected = tlog_schedule.build_schedule(rows, use, seed=tlog_schedule.SEED)
    assert (expected.count, expected.rows_sha256) == (
        378_540, "f37036f3b52e0399d6b9b36153a1ff69fcffd7e17ab9a05c819fdf5c97f3ba94")
    assert (expected.seed, expected.interleave_width) == (
        "round2-tlog-shards-2026-10", 8)
    assert (expected.overlay_commit, expected.count, expected.rows_sha256) == (
        use.overlay_commit, use.count, use.rows_sha256)

    path = tmp_path / "schedule.json"
    tlog_schedule.write_schedule(expected, path)
    assert SCHEDULE_PATH.read_bytes() == path.read_bytes()
    assert tlog_schedule.read_schedule(SCHEDULE_PATH) == expected

    manifest = json.loads(_LABEL_MANIFEST.read_text(encoding="utf-8"))
    prefix = list(islice(tlog_schedule.interleave_order(rows, expected),
                         manifest["inputs"]["walk_rows"]))
    assert len(prefix) == manifest["inputs"]["walk_rows"] == 149_543
    assert tlog_pool.rows_digest(prefix) == manifest["inputs"]["labelled_rows_sha256"]


def test_the_config_refuses_a_schedule_in_another_shard_order(tmp_path, monkeypatch):
    schedule = tlog_schedule.read_schedule(SCHEDULE_PATH)
    bad_path = tmp_path / "bad_schedule.json"
    tlog_schedule.write_schedule(replace(schedule, shards=tuple(reversed(schedule.shards))),
                                 bad_path)
    monkeypatch.setattr(arm_run, "SCHEDULE_PATH", bad_path)

    with pytest.raises(SystemExit, match="another order"):
        _build(tmp_path, "labels_sukun",
               file_overrides={"tlog_schedule_sha256": sha256_file(bad_path)})


def test_the_config_refuses_a_label_set_cut_on_another_schedule(tmp_path):
    other = tmp_path / "other"
    other.mkdir()
    with pytest.raises(SystemExit, match="records schedule"):
        _build(tmp_path, "labels_sukun",
               label_set=_label_set(other, schedule_sha256="0" * 64))


# --- a timing run refuses a reused output directory (haraka-metric) -----------------------------------
#
# `metrics.jsonl` and the consumed-keys log are opened for append and the readout reads each whole
# file, so a timing written into a directory an earlier run used would mix two runs' records.

_REUSED_RECORDS = (dt.METRICS_FILENAME, dt.TIMING_FILENAME, dm.TLOG_RUN_LOG_NAME)


@pytest.mark.parametrize("arm", ARMS)
@pytest.mark.parametrize("record", _REUSED_RECORDS)
def test_a_timing_run_refuses_an_output_directory_an_earlier_run_wrote_to(
        tmp_path, monkeypatch, launch, noise_pool, arm, record):
    run = tmp_path / "run"
    run.mkdir()
    (run / record).write_bytes(b"an earlier run's record")
    extra = ["--time-steps", "200", "--provisional-steps", "1000"]
    if arm == "labels_sukun":
        extra += ["--provisional-label-ce-weight", "0.25"]

    with pytest.raises(SystemExit):
        _main(tmp_path, monkeypatch, arm, *extra, steps=None, ce=None, timing_rate=None)

    assert launch.calls == []  # refused before the trainer started
    assert not (run / arm_run.FRAME_MANIFEST_NAME).exists()  # and before `build_config` wrote
    assert (run / record).read_bytes() == b"an earlier run's record"

    # The same launch into a clean directory is not refused. It gets its own tmp directory: the
    # refused launch already wrote its label set, and a label set is never overwritten.
    clean = tmp_path / "clean"
    clean.mkdir()
    shutil.copy(noise_pool, clean / "pool.npz")
    _main(clean, monkeypatch, arm, *extra, steps=None, ce=None, timing_rate=None)
    assert len(launch.calls) == 1
