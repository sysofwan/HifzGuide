"""Per-term label CE in the step record and the timing report (issue #346, task ce-terms), written
before the code.

Locked: later turns may add tests but never weaken or rewrite these.

Why: ``sukun_ce_loss`` is one pooled mean over the labeller's frames, and architect r13 found those
frames are ~82% blank, ~18% sukun and 0.2% sub. #345 pre-registers ``label_ce_weight`` as a rule on
the timing logs (w = mean KL / mean pooled CE over steps 100-200), so every logged step must say
what the pooled CE is made of, and the timing report must summarise it.

Contract this file pins
-----------------------
``training/distill_loss.py``
* ``DistillLossOutput.as_dict()`` always carries six extra keys: ``label_ce_sub``,
  ``label_ce_sukun``, ``label_ce_blank`` (the mean CE over the labelled frames of that kind, rounded
  to 5 places like ``sukun_ce_loss``) and ``label_frames_sub``, ``label_frames_sukun``,
  ``label_frames_blank`` (how many frames each mean is over). A label's kind is its class id: sukun
  is ``SUKUN_ID`` (43), blank ``PHONEME_PAD_ID`` (0), anything else under the mask is sub.
* A term with no frames of its kind is ``None`` (never 0.0), with no frames counted. With no
  ``sukun_ce_weight`` (the control arm, every non-label run) all six are ``None``.
* The terms are computed only for a step the trainer will serialise (reviewer r1, R1.2):
  ``distillation_loss(..., log_label_terms=True)``, and ``forward_step`` takes the same keyword.
  The default is ``False``, and then all six keys are ``None`` even when the label CE is on; the
  pooled ``sukun_ce_loss`` is computed every step either way.
* Pooled = frame-weighted mean of the terms. The terms are logged only: the total, the pooled CE
  and the gradient are bit-identical to the objective as it was before the terms --
  ``F.cross_entropy(student.float()[mask], labels[mask])`` weighted into the folded KL (reviewer
  r1, R1.1: the reference is that expression, never ``sukun_frame_ce``) -- whatever the weight
  and whether or not the step logs its terms.

``training/arm_run.py``
* ``LOSS_TERMS`` includes the three ``label_ce_*`` terms, so ``loss_magnitudes`` carries their mean
  over the steps that logged them (a null step is skipped, as today).
* ``timing.json`` gains ``loss_window_100_200``: over the logged records with ``100 <= step <=
  200`` (inclusive) it holds ``n_steps``, the plain mean of each logged value of ``logit_loss``
  (the pooled folded KL #345's rule divides), ``kl_tlog``, ``kl_tadabur``, ``sukun_ce_loss`` and
  the three ``label_ce_*`` terms (null values skipped, a term never logged omitted), and the total
  frames per term as ``label_frames_sub|sukun|blank``. ``loss_magnitudes`` keeps its meaning.
* ``build_config`` hands the trainer ``log_every=10`` for every arm, timing run or full, so the
  window has 11 points; it is not a ``TIMING_MECHANICS`` field.
"""

from __future__ import annotations

import gzip
import json
from argparse import Namespace

import pytest

torch = pytest.importorskip("torch")
import torch.nn.functional as F  # noqa: E402

from tadabur.phoneme_vocab import (  # noqa: E402
    NUM_PHONEME_CLASSES,
    NUM_STUDENT_CLASSES,
    PHONEME_PAD_ID,
    SUKUN_ID,
)
from training import arm_run  # noqa: E402
from training import distill_loss as dl  # noqa: E402
from training import distill_mixed as dm  # noqa: E402
from training import distill_train as dt  # noqa: E402

# The timing tests reuse the arm driver's own fixtures: a committed-record noise pool and the
# arm-file copy ``build_config`` reads.
from training.test_arm_run import ARMS, _build, noise_pool  # noqa: E402,F401

BATCH, FRAMES = 2, 16
SUB_A, SUB_B = 7, 12  # two classes that are neither blank nor sukun: kind "sub"
TERM_KEYS = ("label_ce_sub", "label_ce_sukun", "label_ce_blank")
FRAME_KEYS = ("label_frames_sub", "label_frames_sukun", "label_frames_blank")


# --- the loss side -----------------------------------------------------------------------------


def _logits(classes: int, seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(BATCH, FRAMES, classes, generator=generator)


def _teacher() -> torch.Tensor:
    return _logits(NUM_PHONEME_CLASSES, 100)


def _labelled(spec: dict[int, list[tuple[int, int]]]):
    """``spec`` maps a class id to the ``(batch, frame)`` cells carrying it; the rest is unlabelled."""
    labels = torch.full((BATCH, FRAMES), dl.IGNORE_INDEX, dtype=torch.long)
    mask = torch.zeros(BATCH, FRAMES, dtype=torch.bool)
    for class_id, cells in spec.items():
        for batch, frame in cells:
            labels[batch, frame] = class_id
            mask[batch, frame] = True
    return labels, mask


#: 2 sub frames (one per sub class), 3 sukun frames, 6 blank frames, the rest unlabelled.
ALL_KINDS = {
    SUB_A: [(0, 1)],
    SUB_B: [(1, 2)],
    SUKUN_ID: [(0, 3), (0, 4), (1, 5)],
    PHONEME_PAD_ID: [(0, 6), (0, 7), (0, 8), (1, 9), (1, 10), (1, 11)],
}
COUNTS = {"sub": 2, "sukun": 3, "blank": 6}


def _output(student, spec, *, weight=0.25, teacher=None, log_terms=True):
    labels, mask = _labelled(spec)
    projector = dl.FeatureProjector(4, 4, num_taps=len(dl.DEFAULT_TAP_LAYERS))
    return dl.distillation_loss(
        student, _teacher() if teacher is None else teacher, (), (), projector,
        dl.DistillLossConfig(sukun_ce_weight=weight), labels=labels, label_mask=mask,
        log_label_terms=log_terms)


def _ce_of(student, spec, class_ids) -> float:
    """The mean CE of the cells labelled with ``class_ids``, straight from ``F.cross_entropy``."""
    labels, mask = _labelled({c: spec[c] for c in class_ids})
    return F.cross_entropy(student[mask], labels[mask]).item()


def test_the_record_splits_the_pooled_ce_into_sub_sukun_and_blank_means():
    student = _logits(NUM_STUDENT_CLASSES, 1)

    record = _output(student, ALL_KINDS).as_dict()

    assert record["label_ce_sub"] == pytest.approx(
        round(_ce_of(student, ALL_KINDS, (SUB_A, SUB_B)), 5), abs=1e-6)
    assert record["label_ce_sukun"] == pytest.approx(
        round(_ce_of(student, ALL_KINDS, (SUKUN_ID,)), 5), abs=1e-6)
    assert record["label_ce_blank"] == pytest.approx(
        round(_ce_of(student, ALL_KINDS, (PHONEME_PAD_ID,)), 5), abs=1e-6)


def test_the_record_counts_the_frames_each_term_is_the_mean_of():
    record = _output(_logits(NUM_STUDENT_CLASSES, 2), ALL_KINDS).as_dict()

    assert {kind: record[f"label_frames_{kind}"] for kind in COUNTS} == COUNTS
    assert all(isinstance(record[key], int) for key in FRAME_KEYS)


def test_the_pooled_ce_is_the_frame_weighted_mean_of_the_terms():
    student = _logits(NUM_STUDENT_CLASSES, 3)

    record = _output(student, ALL_KINDS).as_dict()

    weighted = sum(record[f"label_frames_{kind}"] * record[f"label_ce_{kind}"] for kind in COUNTS)
    assert weighted / sum(COUNTS.values()) == pytest.approx(record["sukun_ce_loss"], abs=1e-4)


def test_a_term_with_no_frames_of_its_kind_is_null_not_zero():
    spec = {SUKUN_ID: ALL_KINDS[SUKUN_ID], PHONEME_PAD_ID: ALL_KINDS[PHONEME_PAD_ID]}

    record = _output(_logits(NUM_STUDENT_CLASSES, 4), spec).as_dict()

    assert record["label_ce_sub"] is None and not record["label_frames_sub"]
    assert record["label_ce_sukun"] is not None and record["label_frames_sukun"] == 3
    assert record["label_ce_blank"] is not None and record["label_frames_blank"] == 6


def test_a_43_way_student_has_no_sukun_term():
    spec = {SUB_A: ALL_KINDS[SUB_A], PHONEME_PAD_ID: ALL_KINDS[PHONEME_PAD_ID]}

    record = _output(_logits(NUM_PHONEME_CLASSES, 5), spec).as_dict()

    assert record["label_ce_sukun"] is None and not record["label_frames_sukun"]
    assert record["label_frames_sub"] == 1 and record["label_frames_blank"] == 6
    assert record["label_ce_sub"] is not None and record["label_ce_blank"] is not None


def test_a_batch_with_nothing_labelled_has_every_term_null():
    record = _output(_logits(NUM_STUDENT_CLASSES, 6), {}).as_dict()

    assert record["sukun_ce_loss"] == 0.0  # the pooled CE's finite zero, unchanged
    assert all(record[key] is None for key in TERM_KEYS)
    assert not any(record[key] for key in FRAME_KEYS)


@pytest.mark.parametrize("config", [
    dl.DistillLossConfig(),
    dl.DistillLossConfig(logit_weight=0.5, hard_weight=0.1),
], ids=["kl-only", "kl-and-hard"])
@pytest.mark.parametrize("log_terms", [True, False], ids=["logged", "unlogged"])
def test_a_run_without_label_ce_records_all_six_keys_as_null(config, log_terms):
    """The control arm (and every non-label run): the keys exist and say "not computed".

    The trainer passes ``log_label_terms=True`` on every serialised step whatever the arm, so a
    logged control step (no labels, no CE weight) must produce the nulls rather than raise or
    compute terms from labels it does not have (reviewer r2, R2.1).
    """
    student = _logits(NUM_STUDENT_CLASSES, 7)
    projector = dl.FeatureProjector(4, 4, num_taps=len(dl.DEFAULT_TAP_LAYERS))

    record = dl.distillation_loss(
        student, _teacher(), (), (), projector, config, log_label_terms=log_terms).as_dict()

    assert record["sukun_ce_loss"] is None
    for key in TERM_KEYS + FRAME_KEYS:
        assert key in record and record[key] is None


def test_the_step_record_serialises_to_json_with_plain_numbers():
    record = _output(_logits(NUM_STUDENT_CLASSES, 8), ALL_KINDS).as_dict()

    assert json.loads(json.dumps(record))["label_frames_blank"] == 6


# --- logged only: nothing about the objective moves --------------------------------------------


def _old_pooled_ce(student, spec):
    """The pooled label CE exactly as it was computed before the terms existed."""
    labels, mask = _labelled(spec)
    return F.cross_entropy(student.float()[mask], labels[mask])


def _old_total(student, spec, weight):
    """The objective before the terms: weighted folded KL plus ``weight`` * the old pooled CE."""
    teacher = _teacher()
    kl = dl.folded_weighted_kl(student, teacher, dl.frame_weights(teacher))
    return kl + weight * _old_pooled_ce(student, spec)


@pytest.mark.parametrize("log_terms", [True, False], ids=["logged", "unlogged"])
@pytest.mark.parametrize("weight", [0.25, 4.0])
def test_the_total_and_the_pooled_ce_are_bit_identical_to_the_objective_before_the_terms(
        weight, log_terms):
    student = _logits(NUM_STUDENT_CLASSES, 9)

    output = _output(student, ALL_KINDS, weight=weight, log_terms=log_terms)

    assert torch.equal(output.total, _old_total(student, ALL_KINDS, weight))
    assert output.sukun_ce_loss == float(_old_pooled_ce(student, ALL_KINDS))


@pytest.mark.parametrize("log_terms", [True, False], ids=["logged", "unlogged"])
@pytest.mark.parametrize("weight", [0.25, 4.0])
def test_the_gradient_is_bit_identical_to_the_objective_before_the_terms(weight, log_terms):
    student = _logits(NUM_STUDENT_CLASSES, 10)
    with_terms = student.clone().requires_grad_(True)
    before = student.clone().requires_grad_(True)

    _output(with_terms, ALL_KINDS, weight=weight, log_terms=log_terms).total.backward()
    _old_total(before, ALL_KINDS, weight).backward()

    assert torch.equal(with_terms.grad, before.grad)


# --- computed only for a step that logs --------------------------------------------------------


@pytest.mark.parametrize("explicit", [False, True], ids=["default", "log_label_terms=False"])
def test_an_unlogged_step_computes_no_terms_but_keeps_the_pooled_ce(explicit):
    student = _logits(NUM_STUDENT_CLASSES, 12)
    labels, mask = _labelled(ALL_KINDS)
    projector = dl.FeatureProjector(4, 4, num_taps=len(dl.DEFAULT_TAP_LAYERS))
    extra = {"log_label_terms": False} if explicit else {}

    output = dl.distillation_loss(
        student, _teacher(), (), (), projector, dl.DistillLossConfig(sukun_ce_weight=0.25),
        labels=labels, label_mask=mask, **extra)

    record = output.as_dict()
    assert record["sukun_ce_loss"] == pytest.approx(round(_old_pooled_ce(student, ALL_KINDS).item(), 5))
    for key in TERM_KEYS + FRAME_KEYS:
        assert key in record and record[key] is None, key


def test_the_terms_of_a_logged_step_read_that_steps_own_logits():
    first, second = _logits(NUM_STUDENT_CLASSES, 13), _logits(NUM_STUDENT_CLASSES, 14)

    a = _output(first, ALL_KINDS).as_dict()
    b = _output(second, ALL_KINDS).as_dict()

    assert a["label_ce_sukun"] == pytest.approx(
        round(_ce_of(first, ALL_KINDS, (SUKUN_ID,)), 5), abs=1e-6)
    assert b["label_ce_sukun"] == pytest.approx(
        round(_ce_of(second, ALL_KINDS, (SUKUN_ID,)), 5), abs=1e-6)
    assert a["label_ce_sukun"] != b["label_ce_sukun"]


def test_the_trainers_forward_step_can_be_told_a_step_is_logged():
    import inspect

    parameter = inspect.signature(dt.forward_step).parameters["log_label_terms"]

    assert parameter.default is False


def test_the_terms_do_not_depend_on_the_ce_weight():
    student = _logits(NUM_STUDENT_CLASSES, 11)

    light = _output(student, ALL_KINDS, weight=0.25).as_dict()
    heavy = _output(student, ALL_KINDS, weight=4.0).as_dict()

    for key in TERM_KEYS + FRAME_KEYS + ("sukun_ce_loss",):
        assert light[key] == heavy[key], key


# --- the arm driver: timing report -------------------------------------------------------------


def test_the_timing_report_summarises_the_label_terms():
    assert set(TERM_KEYS) <= set(arm_run.LOSS_TERMS)
    assert {"logit_loss", "sukun_ce_loss", "kl_tlog", "kl_tadabur"} <= set(arm_run.LOSS_TERMS)


def _record(step: int, *, labelled: bool = True, **overrides) -> dict:
    """One logged train step whose every value equals its step, so a window mean is checkable."""
    record = {"step": step, "total": float(step), "logit_loss": float(step),
              "kl_tlog": step + 1.0, "kl_tadabur": step + 2.0}
    if labelled:
        record.update(sukun_ce_loss=step + 3.0, label_ce_sub=step + 4.0,
                      label_ce_sukun=step + 5.0, label_ce_blank=step + 6.0,
                      label_frames_sub=1, label_frames_sukun=10, label_frames_blank=100)
    else:
        record.update(sukun_ce_loss=None, label_ce_sub=None, label_ce_sukun=None,
                      label_ce_blank=None, label_frames_sub=None, label_frames_sukun=None,
                      label_frames_blank=None)
    record.update(overrides)
    return record


def _timed_run(tmp_path, records, *, arm="labels_sukun", steps_ran=200):
    """A timed prefix's files, then ``_record_timing`` over them; returns the report."""
    out = tmp_path / "run"
    out.mkdir()
    (out / dt.TIMING_FILENAME).write_text(
        json.dumps({"steps": steps_ran, "steps_per_s": 1.0}), encoding="utf-8")
    (out / dt.METRICS_FILENAME).write_text(
        "\n".join(json.dumps(record) for record in records) + "\n", encoding="utf-8")
    with gzip.open(out / dm.TLOG_RUN_LOG_NAME, "wt", encoding="utf-8") as handle:
        for row in range(steps_ran * 6):
            handle.write(json.dumps({"row": row}) + "\n")
    return arm_run._record_timing(
        out, Namespace(arm=arm, time_steps=200, provisional_steps=None,
                       provisional_label_ce_weight=None), Namespace(steps=1_000))


def test_the_window_holds_the_means_over_steps_100_to_200_inclusive(tmp_path):
    records = [_record(step) for step in range(10, 221, 10)]
    records.append({"step": 100, "split": "val", "confirmed_agreement": 0.9})  # not a train step

    window = _timed_run(tmp_path, records)["loss_window_100_200"]

    assert window["n_steps"] == 11
    # Every value is its step plus an offset, and the steps 100..200 average to 150.
    assert window["logit_loss"] == pytest.approx(150.0)
    assert window["kl_tlog"] == pytest.approx(151.0)
    assert window["kl_tadabur"] == pytest.approx(152.0)
    assert window["sukun_ce_loss"] == pytest.approx(153.0)
    assert window["label_ce_sub"] == pytest.approx(154.0)
    assert window["label_ce_sukun"] == pytest.approx(155.0)
    assert window["label_ce_blank"] == pytest.approx(156.0)


def test_the_window_reports_total_frames_per_term(tmp_path):
    records = [_record(step) for step in range(10, 221, 10)]

    window = _timed_run(tmp_path, records)["loss_window_100_200"]

    assert (window["label_frames_sub"], window["label_frames_sukun"],
            window["label_frames_blank"]) == (11, 110, 1_100)


def test_the_window_skips_a_null_term_instead_of_averaging_a_zero(tmp_path):
    # Sub is absent (null) at the steps whose tens digit is odd; its mean is over the rest.
    records = [_record(step, **({"label_ce_sub": None, "label_frames_sub": 0}
                                if step % 20 else {}))
               for step in range(10, 221, 10)]

    report = _timed_run(tmp_path, records)

    window = report["loss_window_100_200"]
    assert window["n_steps"] == 11
    assert window["label_ce_sub"] == pytest.approx(
        sum(step + 4.0 for step in (100, 120, 140, 160, 180, 200)) / 6)
    assert window["label_frames_sub"] == 6
    assert report["loss_magnitudes"]["label_ce_sub"] == pytest.approx(
        sum(step + 4.0 for step in range(20, 221, 20)) / 11)


def test_the_label_terms_enter_the_whole_prefix_means_too(tmp_path):
    records = [_record(step) for step in range(10, 221, 10)]

    magnitudes = _timed_run(tmp_path, records)["loss_magnitudes"]

    assert magnitudes["n_steps"] == 22
    assert magnitudes["logit_loss"] == pytest.approx(115.0)  # mean of 10..220
    assert magnitudes["label_ce_sub"] == pytest.approx(119.0)
    assert magnitudes["label_ce_sukun"] == pytest.approx(120.0)
    assert magnitudes["label_ce_blank"] == pytest.approx(121.0)


def test_a_prefix_shorter_than_the_window_reports_an_empty_one(tmp_path):
    records = [_record(step) for step in (10, 20, 30, 40, 50)]

    report = _timed_run(tmp_path, records, steps_ran=50)

    assert report["loss_window_100_200"] == {"n_steps": 0}
    assert report["loss_magnitudes"]["n_steps"] == 5


def test_the_control_times_with_null_label_terms_and_no_label_means(tmp_path):
    records = [_record(step, labelled=False) for step in range(10, 221, 10)]

    report = _timed_run(tmp_path, records, arm="control")

    window = report["loss_window_100_200"]
    assert window["n_steps"] == 11
    assert window["logit_loss"] == pytest.approx(150.0)
    assert window["kl_tlog"] == pytest.approx(151.0) and window["kl_tadabur"] == pytest.approx(152.0)
    for key in ("sukun_ce_loss",) + TERM_KEYS + FRAME_KEYS:
        assert key not in window and key not in report["loss_magnitudes"], key
    assert report["tlog_rows_per_step"] == 6.0 and report["arm"] == "control"


# --- the arm driver: the log cadence -----------------------------------------------------------


@pytest.mark.parametrize("arm", ARMS)
@pytest.mark.parametrize("timing", [True, False], ids=["timing", "full"])
def test_every_arm_logs_every_ten_steps_so_the_window_has_eleven_points(
        tmp_path, noise_pool, arm, timing):
    config = _build(tmp_path, arm, timing=timing)

    assert config.log_every == 10


def test_the_log_cadence_is_not_part_of_the_timing_mechanics():
    assert "log_every" not in arm_run.TIMING_MECHANICS
