"""The arms in the trainer (PRD #333 S4, issue #346), written before the code.

Locked: later turns may add tests but never weaken or rewrite these.

Contract this file pins (``training.distill_train``)
----------------------------------------------------
* ``TrainConfig`` gains ``arm`` (``""`` for a run with no arm, else a key of
  ``tlog_labels.ARM_TERMS``), ``label_manifest`` (the label set's manifest path),
  ``label_manifest_sha256`` and ``label_ce_weight`` (``None`` when unset). A label-training arm
  (non-empty ``ARM_TERMS`` entry) **requires** ``label_ce_weight`` -- there is no default; #345
  pre-registers it -- and a ``hop_seconds`` that is a whole number of 40 ms frames; an unknown arm
  is refused. All are ``ValueError``. ``loss_config().sukun_ce_weight`` is ``label_ce_weight`` for
  an arm that trains labels and 0 for ``control`` and for no arm. The arm's terms are read from
  ``ARM_TERMS`` at call time: there is one source of truth.
* ``arm_classes(arm)``: the student's head width, ``NUM_STUDENT_CLASSES`` when the arm trains the
  ``sukun`` term and ``NUM_PHONEME_CLASSES`` otherwise. ``train`` builds the student at that width.
* ``arm``, ``label_manifest_sha256`` and ``label_ce_weight`` are resume-critical (legacy values
  ``""``, ``""``, ``None``); the manifest path is not.
* ``forward_step(..., labels=None, label_mask=None)`` hands the labeller's frame labels to the
  loss; ``train`` passes a batch's labels and mask to it as those keywords when the batch has them.
* ``train(config, ..., time_steps=0)``: ``time_steps = N`` stops after N steps, writes no
  checkpoint, and writes ``timing.json`` (``dt.TIMING_FILENAME``) from
  ``timing_report(steps, elapsed_s, total_steps)``. Provenance is still written.
* ``write_run_config`` cites the label set as the data slice ``{"name": "label_set", "path":
  <manifest>, "sha256": <the manifest's digest>}`` and refuses, before writing anything, a label
  set whose own ``provenance.json`` names excluded lineage.
* ``main`` flags: ``--arm``, ``--label-set``, ``--label-ce-weight`` (no default) and
  ``--time-steps`` (default off). A label arm needs ``--init-from`` (the h448 warm start),
  ``--label-set``, ``--label-ce-weight`` and ``--mix``; ``--label-set`` without a label arm is
  refused; all refusals are ``SystemExit``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from tadabur.phoneme_vocab import NUM_PHONEME_CLASSES, NUM_STUDENT_CLASSES  # noqa: E402
from tadabur.tlog_index import sha256_file  # noqa: E402
from tadabur.tlog_schedule import SCHEDULE_PATH  # noqa: E402
from training import distill_loss as dl  # noqa: E402
from training import distill_train as dt  # noqa: E402
from training import lineage  # noqa: E402
from training import tlog_labels as tl  # noqa: E402
from training.test_distill_train import _CPUTorch, _LabelledBatches, _PlainOutput  # noqa: E402
from training.test_distill_train_mix import MIX, SPEC, _manifest  # noqa: E402
from training.test_tlog_label_set import _write  # noqa: E402

ARMS = tuple(tl.ARM_TERMS)
LEGACY_STREAM = dict(exposure_use="", shuffle_buffer=1024)


def _config(arm: str = "", **overrides) -> dt.TrainConfig:
    values = dict(preset="h448", audio_root="/audio", out_dir="/runs/x", hop_seconds=2.56,
                  arm=arm)
    if tl.ARM_TERMS.get(arm):
        values["label_ce_weight"] = 0.25
    values.update(overrides)
    return dt.TrainConfig(**values)


# --- the config ---------------------------------------------------------------------------------


def test_a_run_with_no_arm_has_empty_arm_fields_and_trains_no_label_ce():
    config = dt.TrainConfig(preset="h448", audio_root="/audio", out_dir="/runs/x")

    assert (config.arm, config.label_manifest, config.label_manifest_sha256) == ("", "", "")
    assert config.label_ce_weight is None
    assert config.loss_config().sukun_ce_weight == 0.0


@pytest.mark.parametrize("arm", ARMS)
def test_the_arms_label_ce_follows_ARM_TERMS(arm):
    config = _config(arm)

    expected = 0.25 if tl.ARM_TERMS[arm] else 0.0
    assert config.loss_config().sukun_ce_weight == expected


@pytest.mark.parametrize("arm", [arm for arm in ARMS if tl.ARM_TERMS[arm]])
def test_a_label_arm_without_a_ce_weight_is_refused(arm):
    with pytest.raises(ValueError, match="label_ce_weight"):
        dt.TrainConfig(preset="h448", audio_root="/audio", out_dir="/runs/x", arm=arm,
                       hop_seconds=2.56)


def test_the_control_needs_no_ce_weight():
    assert _config("control").loss_config().sukun_ce_weight == 0.0


def test_an_unknown_arm_is_refused():
    with pytest.raises(ValueError):
        _config("sukun_only")


def test_the_arms_terms_have_one_source_and_it_is_ARM_TERMS(monkeypatch):
    monkeypatch.setitem(tl.ARM_TERMS, "probe", ("sub",))
    monkeypatch.setitem(tl.ARM_TERMS, "probe_sukun", ("sub", "sukun"))

    assert _config("probe", label_ce_weight=0.5).loss_config().sukun_ce_weight == 0.5
    assert dt.arm_classes("probe") == NUM_PHONEME_CLASSES
    assert dt.arm_classes("probe_sukun") == NUM_STUDENT_CLASSES


@pytest.mark.parametrize("arm,classes", [
    ("", NUM_PHONEME_CLASSES), ("control", NUM_PHONEME_CLASSES),
    ("labels", NUM_PHONEME_CLASSES), ("labels_sukun", NUM_STUDENT_CLASSES)])
def test_the_student_is_as_wide_as_the_arm_needs(arm, classes):
    assert dt.arm_classes(arm) == classes


@pytest.mark.parametrize("arm", [arm for arm in ARMS if tl.ARM_TERMS[arm]])
def test_a_label_arm_needs_a_hop_of_whole_40_ms_frames(arm):
    for hop in (2.5, 2.55):
        with pytest.raises(ValueError, match="hop"):
            _config(arm, hop_seconds=hop)
    _config(arm, hop_seconds=2.56)  # 40,960 samples = 64 frames


def test_the_arm_and_the_labels_it_read_are_resume_critical_and_the_path_is_not():
    for name in ("arm", "label_manifest_sha256", "label_ce_weight"):
        assert name in dt.RESUME_CRITICAL_FIELDS
    assert "label_manifest" not in dt.RESUME_CRITICAL_FIELDS


def test_a_checkpoint_from_before_the_arms_resumes_only_as_the_armless_run_it_was():
    saved = {"preset": "h448"}
    dt.check_resume_compatible(saved, _config("", **LEGACY_STREAM))
    with pytest.raises(SystemExit):
        dt.check_resume_compatible(saved, _config("labels", **LEGACY_STREAM))


@pytest.mark.parametrize("field,value", [
    ("arm", "labels_sukun"), ("label_manifest_sha256", "b" * 64), ("label_ce_weight", 0.5)])
def test_a_resume_that_changed_the_arm_or_its_labels_is_refused(field, value):
    current = _config("labels", label_manifest_sha256="a" * 64, **LEGACY_STREAM)
    saved = {"arm": "labels", "label_manifest_sha256": "a" * 64, "label_ce_weight": 0.25}
    dt.check_resume_compatible(saved, current)

    with pytest.raises(SystemExit):
        dt.check_resume_compatible({**saved, field: value}, current)


# --- the step ------------------------------------------------------------------------------------


class _Head(torch.nn.Module):
    """A stand-in model: 250 feature frames of 160 -> 125 logit frames of ``classes``."""

    def __init__(self, classes: int, seed: int) -> None:
        super().__init__()
        torch.manual_seed(seed)
        self.linear = torch.nn.Linear(160, classes)

    def forward(self, features, output_hidden_states=False, return_dict=True):
        return {"logits": {"phonemes": self.linear(features[:, ::2])}}


@pytest.mark.parametrize("arm", ["labels", "labels_sukun"])
def test_the_step_adds_the_label_ce_to_the_folded_kl(arm):
    classes = dt.arm_classes(arm)
    teacher, student = _Head(NUM_PHONEME_CLASSES, 1), _Head(classes, 2)
    features = torch.randn(3, 250, 160, generator=torch.Generator().manual_seed(3))
    labels = torch.randint(1, NUM_PHONEME_CLASSES, (3, 125))
    mask = torch.zeros(3, 125, dtype=torch.bool)
    mask[:, 10:14] = True
    config = _config(arm).loss_config()

    output = dt.forward_step(features, features, teacher, student,
                             dl.FeatureProjector(4, 4, 1), config, labels=labels, label_mask=mask)

    teacher_logits = teacher(features)["logits"]["phonemes"]
    student_logits = student(features)["logits"]["phonemes"]
    weights = dl.frame_weights(teacher_logits)
    kl = (dl.folded_weighted_kl if classes == NUM_STUDENT_CLASSES else dl.weighted_kl)(
        student_logits, teacher_logits, weights)
    expected = kl + 0.25 * dl.sukun_frame_ce(student_logits, labels, mask)
    assert output.total.item() == pytest.approx(expected.item(), rel=1e-4)
    assert output.sukun_ce_loss is not None


def test_a_label_ce_with_no_labels_in_the_step_is_refused():
    features = torch.randn(2, 250, 160)
    with pytest.raises(ValueError):
        dt.forward_step(features, features, _Head(NUM_PHONEME_CLASSES, 1),
                        _Head(NUM_PHONEME_CLASSES, 2), dl.FeatureProjector(4, 4, 1),
                        _config("labels").loss_config())


# --- timing ---------------------------------------------------------------------------------------


def test_the_timing_report_projects_the_wall_time_of_the_full_run():
    report = dt.timing_report(steps=200, elapsed_s=100.0, total_steps=60_000)

    assert report == {"steps": 200, "elapsed_s": 100.0, "steps_per_s": 2.0,
                      "projected_wall_s": 30_000.0}


def test_the_timing_file_has_a_fixed_name():
    assert dt.TIMING_FILENAME == "timing.json"


# --- a run on CPU doubles --------------------------------------------------------------------------


class _ArmBatches(_LabelledBatches):
    """Mixed-stream batches of 4 (3 tlog + 1 Tadabur); with ``labelled`` each carries the labeller's
    frame labels and mask, as :class:`training.distill_mixed.MixedWindowDataset` yields them."""

    def __init__(self, labelled: bool, batches: int = 4) -> None:
        super().__init__(batches)
        self.labelled = labelled

    def __iter__(self):
        sources = torch.tensor([0, 0, 0, 1])
        for index in range(1, self.batches + 1):
            features = torch.full((4, 1), float(index))
            if not self.labelled:
                yield features, features.clone(), sources
                continue
            mask = torch.zeros(4, 125, dtype=torch.bool)
            mask[:3, 5:9] = True
            yield (features, features.clone(), sources,
                   torch.full((4, 125), dl.IGNORE_INDEX), mask)


class _Run:
    """What ``train`` did against the doubles."""

    def __init__(self) -> None:
        self.widths: list[int] = []
        self.steps: list[dict] = []
        self.warm_starts: list[Path] = []


def _train(tmp_path, monkeypatch, arm: str, *, steps: int = 4, time_steps: int = 0,
           label_set: Path | None = None, init_from: Path | None = None) -> tuple[_Run, Path]:
    run = _Run()
    out_dir = tmp_path / "run"
    if label_set is None and tl.ARM_TERMS[arm]:
        label_set = _write(tmp_path / "set")
    if init_from is None:
        init_from = tmp_path / "h448" / "checkpoint.pt"
        init_from.parent.mkdir(exist_ok=True)
        init_from.write_bytes(b"h448 stands in for the warm start")
    config = _config(
        arm, out_dir=str(out_dir), mix="tlog=3,tadabur=1", batch_size=4,
        num_workers=1, steps=steps,
        label_manifest="" if label_set is None else str(label_set),
        label_manifest_sha256="" if label_set is None else sha256_file(label_set))
    loader = _ArmBatches(labelled=bool(tl.ARM_TERMS[arm]))

    def build_student(spec, num_classes=NUM_PHONEME_CLASSES):
        run.widths.append(num_classes)
        return torch.nn.Linear(1, 1)

    def forward(teacher_in, student_in, teacher, student, projector, loss_config, **kwargs):
        run.steps.append({"first": int(teacher_in.reshape(-1)[0]), **kwargs})
        return _PlainOutput(sum(p.sum() for p in student.parameters()) * 0.0)

    monkeypatch.setattr(dt, "torch", _CPUTorch())
    monkeypatch.setattr(dt, "load_run_teacher", lambda *a, **k: torch.nn.Linear(1, 1))
    monkeypatch.setattr(dt, "build_student", build_student)
    monkeypatch.setattr(dt, "FeatureProjector", lambda *a, **k: torch.nn.Linear(1, 1))
    monkeypatch.setattr(dt, "build_dataloaders", lambda config: (loader, loader))
    monkeypatch.setattr(dt, "evaluate", lambda *a, **k: {})
    monkeypatch.setattr(dt, "forward_step", forward)
    monkeypatch.setattr(
        dt, "load_student_weights", lambda path, *a, **k: run.warm_starts.append(Path(path)) or 0)
    dt.train(config, init_from=init_from, time_steps=time_steps)
    return run, out_dir


@pytest.mark.parametrize("arm", ARMS)
def test_train_builds_the_arms_student_and_warm_starts_it_from_h448(tmp_path, monkeypatch, arm):
    run, _ = _train(tmp_path, monkeypatch, arm)

    assert run.widths == [dt.arm_classes(arm)]
    assert run.warm_starts == [tmp_path / "h448" / "checkpoint.pt"]


@pytest.mark.parametrize("arm", ARMS)
def test_train_hands_a_label_arms_frame_labels_to_the_step_and_the_control_none(
        tmp_path, monkeypatch, arm):
    run, _ = _train(tmp_path, monkeypatch, arm)

    assert [step["first"] for step in run.steps] == [1, 2, 3, 4]
    for step in run.steps:
        if tl.ARM_TERMS[arm]:
            assert tuple(step["labels"].shape) == (4, 125)
            assert int(step["label_mask"].sum()) == 12 and step["label_mask"].dtype == torch.bool
        else:
            assert step.get("labels") is None and step.get("label_mask") is None


def test_the_run_records_the_arm_and_its_label_weight(tmp_path, monkeypatch):
    _, out_dir = _train(tmp_path, monkeypatch, "labels_sukun")

    record = json.loads((out_dir / dt.CONFIG_FILENAME).read_text(encoding="utf-8"))
    assert record["arm"] == "labels_sukun" and record["label_ce_weight"] == 0.25
    assert record["label_manifest_sha256"] == sha256_file(tmp_path / "set" / tl.MANIFEST_NAME)


def test_the_provenance_cites_the_warm_start_the_teacher_and_the_label_set(tmp_path, monkeypatch):
    _, out_dir = _train(tmp_path, monkeypatch, "labels")

    manifest = json.loads((out_dir / lineage.FILENAME).read_text(encoding="utf-8"))
    warm_start = tmp_path / "h448" / "checkpoint.pt"
    assert any(p.get("path") == str(warm_start) and p.get("sha256") == sha256_file(warm_start)
               for p in manifest["parents"])
    assert any(p.get("name") == "muaalem-base" for p in manifest["parents"])
    label_manifest = tmp_path / "set" / tl.MANIFEST_NAME
    assert {"name": "label_set", "path": str(label_manifest),
            "sha256": sha256_file(label_manifest)} in manifest["data_slices"]


def test_the_control_cites_no_label_set(tmp_path, monkeypatch):
    _, out_dir = _train(tmp_path, monkeypatch, "control")

    manifest = json.loads((out_dir / lineage.FILENAME).read_text(encoding="utf-8"))
    assert not any(isinstance(s, dict) and s.get("name") == "label_set"
                   for s in manifest["data_slices"])


def test_a_label_set_that_names_excluded_lineage_refuses_the_run_before_it_writes(
        tmp_path, monkeypatch):
    label_set = _write(tmp_path / "set")
    provenance = label_set.parent / lineage.FILENAME
    data = json.loads(provenance.read_text(encoding="utf-8"))
    data["parents"].append({"name": "c95"})
    provenance.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(SystemExit):
        _train(tmp_path, monkeypatch, "labels", label_set=label_set)

    assert not (tmp_path / "run" / lineage.FILENAME).exists()
    assert not (tmp_path / "run" / dt.CONFIG_FILENAME).exists()


def test_a_warm_start_that_is_excluded_lineage_is_refused_for_an_arm(tmp_path, monkeypatch):
    excluded = tmp_path / "c95" / "checkpoint.pt"
    excluded.parent.mkdir()
    excluded.write_bytes(b"not the h448 start")

    with pytest.raises(SystemExit):
        _train(tmp_path, monkeypatch, "labels", init_from=excluded)


def test_time_steps_stops_early_writes_the_timing_and_no_checkpoint(tmp_path, monkeypatch):
    run, out_dir = _train(tmp_path, monkeypatch, "labels", steps=1000, time_steps=6)

    assert [step["first"] for step in run.steps] == [1, 2, 3, 4, 1, 2]  # the loader repeats
    assert not (out_dir / dt.CHECKPOINT_FILENAME).exists()
    assert (out_dir / lineage.FILENAME).is_file()
    report = json.loads((out_dir / dt.TIMING_FILENAME).read_text(encoding="utf-8"))
    assert report["steps"] == 6
    assert report["steps_per_s"] > 0
    assert report["projected_wall_s"] == pytest.approx(1000 / report["steps_per_s"], rel=1e-3)


def test_without_time_steps_the_run_goes_the_whole_way_and_writes_no_timing(
        tmp_path, monkeypatch):
    run, out_dir = _train(tmp_path, monkeypatch, "control", steps=4)

    assert len(run.steps) == 4
    assert (out_dir / dt.CHECKPOINT_FILENAME).is_file()
    assert not (out_dir / dt.TIMING_FILENAME).exists()


# --- the command line ----------------------------------------------------------------------------


def _run_main(tmp_path, monkeypatch, *extra: str):
    """``main`` up to the point it would train: the config it builds and ``train``'s kwargs."""
    captured: list[tuple] = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(dt, "preflight", lambda config, device, budget: (1.0, True))
    monkeypatch.setattr(dt, "train", lambda config, **kwargs: captured.append((config, kwargs)))
    audio = tmp_path / "val_clips"
    audio.mkdir(exist_ok=True)
    monkeypatch.setattr(sys, "argv", [
        "distill_train", "--audio-root", str(audio), "--out-dir", str(tmp_path / "run"),
        "--stream-shards", SPEC, "--seed", "2026", "--batch-size", "32", "--num-workers", "1",
        *extra])
    dt.main()
    return captured[0]


def _arm_flags(tmp_path, arm: str = "labels", *, omit: tuple[str, ...] = ()) -> list[str]:
    warm = tmp_path / "h448.pt"
    warm.write_bytes(b"h448")
    flags = {
        "--arm": arm,
        "--init-from": str(warm),
        "--mix": MIX,
        "--tlog-schedule": str(SCHEDULE_PATH),
        "--frame-manifest": str(_manifest(tmp_path)),
        "--hop-seconds": "2.56",
    }
    if tl.ARM_TERMS[arm]:
        manifest = tmp_path / "set" / tl.MANIFEST_NAME
        flags["--label-set"] = str(manifest if manifest.exists() else _write(tmp_path / "set"))
        flags["--label-ce-weight"] = "0.25"
    return [part for flag, value in flags.items() if flag not in omit for part in (flag, value)]


def test_the_flags_default_to_a_run_with_no_arm_and_no_timing():
    args = dt.build_parser().parse_args(["--audio-root", "clips"])

    assert not args.arm and not args.label_set and not args.time_steps
    assert args.label_ce_weight is None


def test_the_arm_flag_takes_the_arms_of_ARM_TERMS_only():
    parser = dt.build_parser()
    for arm in ARMS:
        assert parser.parse_args(["--audio-root", "clips", "--arm", arm]).arm == arm
    with pytest.raises(SystemExit):
        parser.parse_args(["--audio-root", "clips", "--arm", "omit"])


@pytest.mark.parametrize("arm", ARMS)
def test_main_builds_the_arms_config_and_launches_the_run(tmp_path, monkeypatch, arm):
    config, kwargs = _run_main(tmp_path, monkeypatch, *_arm_flags(tmp_path, arm))

    assert config.arm == arm and config.hop_seconds == 2.56
    assert kwargs["init_from"] == tmp_path / "h448.pt"
    assert not kwargs.get("time_steps")
    if tl.ARM_TERMS[arm]:
        label_set = tmp_path / "set" / tl.MANIFEST_NAME
        assert config.label_manifest == str(label_set)
        assert config.label_manifest_sha256 == sha256_file(label_set)
        assert config.label_ce_weight == 0.25
    else:
        assert (config.label_manifest, config.label_manifest_sha256) == ("", "")


def test_main_passes_time_steps_to_the_run(tmp_path, monkeypatch):
    _, kwargs = _run_main(tmp_path, monkeypatch, *_arm_flags(tmp_path), "--time-steps", "200")

    assert kwargs["time_steps"] == 200


@pytest.mark.parametrize("omit", ["--label-set", "--label-ce-weight", "--init-from", "--mix"])
def test_a_label_arm_without_what_it_needs_is_refused(tmp_path, monkeypatch, omit):
    _run_main(tmp_path, monkeypatch, *_arm_flags(tmp_path))  # the complete command launches
    # the mix's own flags would otherwise be refused for another reason
    omitted = (omit, "--tlog-schedule", "--frame-manifest") if omit == "--mix" else (omit,)
    with pytest.raises(SystemExit):
        _run_main(tmp_path, monkeypatch, *_arm_flags(tmp_path, omit=omitted))


def test_a_label_set_without_a_label_arm_is_refused(tmp_path, monkeypatch):
    _run_main(tmp_path, monkeypatch, *_arm_flags(tmp_path, "control"))
    flags = _arm_flags(tmp_path, "control") + ["--label-set", str(_write(tmp_path / "set"))]

    with pytest.raises(SystemExit):
        _run_main(tmp_path, monkeypatch, *flags)


def test_a_label_arm_at_the_default_hop_is_refused(tmp_path, monkeypatch):
    _run_main(tmp_path, monkeypatch, *_arm_flags(tmp_path))
    with pytest.raises(SystemExit):
        _run_main(tmp_path, monkeypatch, *_arm_flags(tmp_path, omit=("--hop-seconds",)))


def test_main_refuses_a_label_set_that_names_excluded_lineage(tmp_path, monkeypatch):
    flags = _arm_flags(tmp_path)
    _run_main(tmp_path, monkeypatch, *flags)  # the clean set launches
    provenance = tmp_path / "set" / lineage.FILENAME
    data = json.loads(provenance.read_text(encoding="utf-8"))
    data["parents"].append({"name": "c95"})
    provenance.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(SystemExit):
        _run_main(tmp_path, monkeypatch, *flags)


# --- self-check/reviewer additions (r1) ----------------------------------------------------------


def test_the_control_arm_needs_the_same_aligned_hop():
    """The clean control sits on the label lattice too; only armless legacy runs may drift."""
    for hop in (2.5, 2.55):
        with pytest.raises(ValueError, match="hop"):
            _config("control", hop_seconds=hop)
    _config("control", hop_seconds=2.56)


def test_a_clean_arm_streams_the_v2_rows_and_an_armless_run_the_legacy_pool(
        tmp_path, monkeypatch):
    """The arm's tlog population is `tlog.training.v2`; only armless runs keep the legacy one."""
    import numpy as np
    import soundfile as sf

    from training import distill_mixed as dm
    from training import distill_stream as dstream

    audio = tmp_path / "audio"
    audio.mkdir()
    sf.write(audio / "clip.wav", np.zeros(16_000, dtype=np.float32), 16_000)
    manifest = _manifest(tmp_path)
    v2 = [{"split": "clean", "shard_file": "clean-00000-of-00411", "row": 0}]
    loaded = []
    monkeypatch.setattr(
        dt, "load_training_v2_rows", lambda: loaded.append(True) or v2)
    monkeypatch.setattr(dstream, "StreamingWindowDataset", lambda *a, **k: object())
    captured: dict = {}

    def mixed(dataset, **kwargs):
        captured.update(kwargs)
        return object()

    monkeypatch.setattr(dm, "MixedWindowDataset", mixed)
    stream = dict(
        audio_root=str(audio), stream_shards=SPEC, mix="tlog=3,tadabur=1", batch_size=4,
        num_workers=1, tlog_schedule=str(SCHEDULE_PATH), frame_manifest=str(manifest))

    dt.build_dataloaders(_config("control", **stream))
    assert captured["rows"] == v2 and loaded

    captured.clear()
    loaded.clear()
    dt.build_dataloaders(_config("", **stream))
    assert captured["rows"] is None and not loaded


def test_a_label_set_must_declare_the_arms_rows(tmp_path):
    label_set = _write(tmp_path / "set")

    dt.check_label_row_set(label_set, "12" * 32)  # the fixture set's declared row digest
    with pytest.raises(SystemExit):
        dt.check_label_row_set(label_set, "ab" * 32)


def test_a_label_manifest_that_names_excluded_lineage_refuses_the_run(tmp_path, monkeypatch):
    """A clean neighbouring provenance cannot certify an excluded manifest."""
    label_set = _write(tmp_path / "set")
    data = json.loads(label_set.read_text(encoding="utf-8"))
    data["parents"].append({"name": "c95"})
    label_set.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(SystemExit):
        _train(tmp_path, monkeypatch, "labels", label_set=label_set)

    assert not (tmp_path / "run" / dt.CONFIG_FILENAME).exists()


def test_the_control_arm_without_the_mixed_stream_is_refused(tmp_path, monkeypatch):
    _run_main(tmp_path, monkeypatch, *_arm_flags(tmp_path, "control"))

    with pytest.raises(SystemExit):
        _run_main(tmp_path, monkeypatch, *_arm_flags(
            tmp_path, "control", omit=("--mix", "--tlog-schedule", "--frame-manifest")))


# --- reviewer r2: the arm's schedule is bound to the v2 use, not only to its row keys ----------


class _QuietTadabur:
    """The mixed stream's Tadabur half, idle: the tlog side refuses before it is read."""

    augment = None
    hop_seconds = 2.56
    shuffle_buffer = 1024
    seed = 0
    rows_seen = windows_emitted = 0
    audio_seconds = 0.0

    def __iter__(self):
        return
        yield

    def close(self):
        pass


def test_the_arms_schedule_is_bound_to_the_v2_use_not_only_its_rows(tmp_path, monkeypatch):
    """A schedule frozen before an overlay correction has these row keys and another overlay.

    The rows' digest and count cannot see that: ``rows_sha256`` hashes keys, not the overlay
    data a corrected commit can change. The check must live on the real reader path, not on a
    dataset the test substitutes, so this iterates the loader's own dataset.
    """
    import numpy as np
    import soundfile as sf

    from tadabur import exposure, tlog_pool, tlog_schedule
    from training import distill_stream as dstream

    audio = tmp_path / "audio"
    audio.mkdir()
    sf.write(audio / "clip.wav", np.zeros(16_000, dtype=np.float32), 16_000)
    manifest = _manifest(tmp_path)
    rows = [{"split": "clean", "shard_file": "clean-00000-of-00411", "row": 0,
             "role": "train", "usable": True}]
    use = exposure.RowSetExposure("b" * 40, {"code": "c", "text": "t"}, 1,
                                  tlog_pool.rows_digest(rows))
    schedule = tlog_schedule.Schedule("seed", 1, "c" * 40, tlog_pool.rows_digest(rows), 1,
                                      (("clean", "clean-00000-of-00411"),))
    path = tmp_path / "schedule.json"
    tlog_schedule.write_schedule(schedule, path)
    monkeypatch.setattr(dt, "load_training_v2_rows", lambda: rows)
    monkeypatch.setattr(dt, "training_v2_use", lambda: use)
    monkeypatch.setattr(dstream, "StreamingWindowDataset", lambda *a, **k: _QuietTadabur())
    config = _config("control", **dict(
        audio_root=str(audio), stream_shards=SPEC, mix="tlog=3,tadabur=1", batch_size=4,
        num_workers=1, tlog_schedule=str(path), frame_manifest=str(manifest)))

    train_loader, _ = dt.build_dataloaders(config)
    assert (train_loader.dataset.rows, train_loader.dataset.use) == (rows, use)
    with pytest.raises(ValueError, match="overlay c"):
        next(iter(train_loader.dataset))
