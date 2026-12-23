"""Acceptance tests for the tlog haraka metric and the control's haraka rail (#346), written first.

Locked: later turns may add tests but never weaken or rewrite these.

Contract this file pins
-----------------------
* ``training.distill_mixed.tlog_haraka_stats(student_logits, teacher_logits, sources)``: a
  sibling of ``per_source_stats`` over the logits it is already given at log cadence. Returns
  exactly ``{"haraka_agreement_tlog", "haraka_wrong_tlog", "haraka_frames_tlog"}``. Over the tlog
  rows' frames whose TEACHER argmax is fatha, damma or kasra (classes 32-34, no validity mask):
  ``haraka_frames_tlog`` is their count (an int), ``haraka_agreement_tlog`` the share whose student
  argmax is the same haraka and ``haraka_wrong_tlog`` the share whose student argmax is a
  different haraka. The student's argmax is on FOLDED posteriors (``teacher_space_logits``), so
  a 44-class student's sukun mass counts as blank; blank, sukun and any consonant are neither.
  With no eligible frame both shares are ``None`` (JSON null) and the count is 0. The values are
  plain Python numbers, computed under no_grad without touching the RNG or the inputs.
* The trainer wiring (``train``'s log step) needs CUDA and is not testable here; the reviewer
  checks that it ``record.update``s this function's result on the logits it already computed.
* ``training.arm_timing_readout.haraka_check(control_records)`` -> an object with ``verdict``
  (``"PASS"``, ``"FAIL"`` or ``"NO DATA"``) and the four window means ``agreement_early``,
  ``agreement_late``, ``wrong_early``, ``wrong_late`` (early = logged steps 10-100, late =
  500-600, both inclusive). PASS iff the late mean agreement is strictly above the early one OR
  the late mean wrong-haraka share is strictly below the early one; else FAIL. The means are exact
  (decimal, as the R-b gaps are). Null steps are skipped; a window with no number, or records
  without the keys, give NO DATA, which is never a PASS.
* ``training.arm_timing_readout.haraka_lines(control_records)`` -> the markdown lines of the
  section a non-provisional snapshot renders. They state the verdict (``NO DATA`` text never
  contains the word PASS). The provisional 2026-12-18 snapshots render no haraka section, so
  their committed readouts stay byte-identical.
* The metric is outside ``arm_run``'s mechanics digest.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
import torch.nn.functional as F  # noqa: E402

from tadabur.phoneme_vocab import (  # noqa: E402
    NUM_PHONEME_CLASSES,
    NUM_STUDENT_CLASSES,
    PHONEME_CHAR_TO_ID,
    PHONEME_PAD_ID,
    SUKUN_ID,
)
from training import arm_run  # noqa: E402
from training import arm_timing_readout as readout  # noqa: E402
from training import distill_mixed as dm  # noqa: E402

FATHA, DAMMA, KASRA = (PHONEME_CHAR_TO_ID[char] for char in "\u064e\u064f\u0650")
BA = PHONEME_CHAR_TO_ID["\u0628"]
BLANK = PHONEME_PAD_ID
KEYS = {"haraka_agreement_tlog", "haraka_wrong_tlog", "haraka_frames_tlog"}
TLOG, TADABUR = dm.SOURCE_TLOG, dm.SOURCE_TADABUR
SNAPSHOTS = Path(__file__).resolve().parent / "arm_timing"


def _logits(ids: list[list[int]], classes: int) -> torch.Tensor:
    """Confident logits whose argmax is ``ids`` (rows x frames)."""
    return F.one_hot(torch.tensor(ids), classes).float() * 10.0


# --- the per-batch metric -----------------------------------------------------------------------


@pytest.mark.parametrize("classes", [NUM_PHONEME_CLASSES, NUM_STUDENT_CLASSES])
def test_the_shares_count_only_tlog_frames_the_teacher_calls_a_haraka(classes):
    # The student's third frame of row 0 is blank (43-way) or sukun (44-way): neither.
    not_a_haraka = BLANK if classes == NUM_PHONEME_CLASSES else SUKUN_ID
    sources = torch.tensor([TLOG, TADABUR, TLOG, TADABUR])
    teacher = _logits([[FATHA, DAMMA, KASRA, BLANK],
                       [FATHA] * 4,
                       [FATHA, BA, KASRA, KASRA],
                       [DAMMA] * 4], NUM_PHONEME_CLASSES)
    student = _logits([[FATHA, KASRA, not_a_haraka, DAMMA],  # same, wrong, neither, (ignored)
                       [DAMMA] * 4,  # Tadabur: every frame would be wrong, none may count
                       [BA, FATHA, KASRA, FATHA],  # consonant (neither), (ignored), same, wrong
                       [FATHA] * 4], classes)

    stats = dm.tlog_haraka_stats(student, teacher, sources)

    assert set(stats) == KEYS
    assert stats["haraka_frames_tlog"] == 6 and isinstance(stats["haraka_frames_tlog"], int)
    assert stats["haraka_agreement_tlog"] == pytest.approx(2 / 6)
    assert stats["haraka_wrong_tlog"] == pytest.approx(2 / 6)


def test_the_student_argmax_is_taken_on_folded_posteriors():
    # Raw argmax is fatha (2.0), but blank + sukun hold e^1.5 * 2 > e^2 of the mass: folded, blank.
    student = torch.full((1, 3, NUM_STUDENT_CLASSES), -20.0)
    student[..., FATHA], student[..., BLANK], student[..., SUKUN_ID] = 2.0, 1.5, 1.5
    teacher = _logits([[FATHA] * 3], NUM_PHONEME_CLASSES)
    sources = torch.tensor([TLOG])

    folded = dm.tlog_haraka_stats(student, teacher, sources)
    unfolded = dm.tlog_haraka_stats(student[..., :NUM_PHONEME_CLASSES], teacher, sources)

    assert folded["haraka_frames_tlog"] == 3
    assert folded["haraka_agreement_tlog"] == 0.0 and folded["haraka_wrong_tlog"] == 0.0
    assert unfolded["haraka_agreement_tlog"] == 1.0  # a 43-class head has no sukun to fold


def test_a_43_and_a_44_class_student_with_no_sukun_mass_score_alike():
    teacher = _logits([[FATHA, DAMMA, KASRA, FATHA]], NUM_PHONEME_CLASSES)
    student43 = _logits([[FATHA, KASRA, BA, DAMMA]], NUM_PHONEME_CLASSES)
    student44 = torch.cat([student43, torch.full((1, 4, 1), -20.0)], dim=-1)
    sources = torch.tensor([TLOG])

    assert dm.tlog_haraka_stats(student44, teacher, sources) == dm.tlog_haraka_stats(
        student43, teacher, sources)


@pytest.mark.parametrize("teacher_ids, sources", [
    ([[BLANK, BA, BLANK, BA]], [TLOG]),  # no teacher haraka at all
    ([[FATHA, DAMMA, KASRA, FATHA]], [TADABUR]),  # haraka, but only on a Tadabur row
])
def test_zero_eligible_frames_give_null_shares_and_a_zero_count(teacher_ids, sources):
    teacher = _logits(teacher_ids, NUM_PHONEME_CLASSES)
    student = _logits([[FATHA] * 4], NUM_STUDENT_CLASSES)

    stats = dm.tlog_haraka_stats(student, teacher, torch.tensor(sources))

    assert stats == {"haraka_agreement_tlog": None, "haraka_wrong_tlog": None,
                     "haraka_frames_tlog": 0}
    json.dumps(stats, allow_nan=False)  # null, never NaN


def test_the_metric_reads_the_logits_and_nothing_else():
    teacher = _logits([[FATHA, DAMMA, KASRA, BLANK]], NUM_PHONEME_CLASSES)
    student = _logits([[FATHA, KASRA, BLANK, BLANK]], NUM_STUDENT_CLASSES).requires_grad_()
    sources = torch.tensor([TLOG])
    before = (student.detach().clone(), teacher.clone(), sources.clone(), torch.get_rng_state())

    stats = dm.tlog_haraka_stats(student, teacher, sources)

    assert all(value is None or type(value) in (int, float) for value in stats.values())
    assert torch.equal(student.detach(), before[0]) and torch.equal(teacher, before[1])
    assert torch.equal(sources, before[2])
    assert torch.equal(torch.get_rng_state(), before[3])  # no RNG draw
    assert student.grad is None and not student.grad_fn  # no graph was built through it
    json.dumps(stats, allow_nan=False)


# --- the metric stays out of the mechanics a timing is bound to ---------------------------------


def test_the_mechanics_digest_and_its_fields_are_unchanged():
    assert arm_run.TIMING_MECHANICS == (
        "preset", "batch_size", "mix", "hop_seconds", "tlog_schedule_sha256", "seed", "augment")
    for arm in arm_run.ARM_NAMES:
        record = arm_run.load_arm(arm)
        assert not any("haraka" in key for key in record)
        assert arm_run.mechanics_digest(record) == (
            "825dbe71fcb6e5319ada6e95c642e7417073a39cdeb29dc037b4e44ffe8da177")
    assert not any("haraka" in term for term in arm_run.LOSS_TERMS)


# --- the control's haraka check -----------------------------------------------------------------


def _row(step: int, agreement, wrong) -> dict:
    return {"step": step, "total": 1.0, "haraka_agreement_tlog": agreement,
            "haraka_wrong_tlog": wrong, "haraka_frames_tlog": 0 if agreement is None else 50}


def _records(early_agreement, late_agreement, early_wrong, late_wrong) -> list[dict]:
    """Logged steps 10-600: each window's value fixed, the steps between them silent."""
    def value(step, early, late):
        return early if step <= 100 else late if step >= 500 else None

    return [_row(step, value(step, early_agreement, late_agreement),
                 value(step, early_wrong, late_wrong)) for step in range(10, 601, 10)
            if step <= 100 or step >= 500]


@pytest.mark.parametrize("early_agreement, late_agreement, early_wrong, late_wrong, verdict", [
    (0.50, 0.60, 0.20, 0.30, "PASS"),  # agreement rose, wrong-haraka rose too
    (0.50, 0.40, 0.20, 0.10, "PASS"),  # agreement fell, wrong-haraka fell
    (0.50, 0.60, 0.20, 0.10, "PASS"),
    (0.50, 0.40, 0.20, 0.30, "FAIL"),  # worse on both
    (0.50, 0.50, 0.20, 0.20, "FAIL"),  # equal is neither above nor below
])
def test_the_check_passes_on_either_improvement_and_fails_otherwise(
        early_agreement, late_agreement, early_wrong, late_wrong, verdict):
    check = readout.haraka_check(
        _records(early_agreement, late_agreement, early_wrong, late_wrong))

    assert check.verdict == verdict
    assert float(check.agreement_early) == pytest.approx(early_agreement)
    assert float(check.agreement_late) == pytest.approx(late_agreement)
    assert float(check.wrong_early) == pytest.approx(early_wrong)
    assert float(check.wrong_late) == pytest.approx(late_wrong)


def test_the_windows_are_logged_steps_10_to_100_and_500_to_600_inclusive():
    rows = [_row(step, 0.5, 0.2) for step in (10, 50, 100, 110, 490, 500, 550, 600)]
    for row in rows:
        if row["step"] in (110, 490):  # outside both windows: must not move a mean
            row["haraka_agreement_tlog"], row["haraka_wrong_tlog"] = 0.99, 0.99
    rows[2]["haraka_agreement_tlog"] = 0.8  # step 100 is in the early window
    rows[5]["haraka_agreement_tlog"] = 0.2  # step 500 is in the late window
    rows[7]["haraka_agreement_tlog"] = 0.8  # step 600 is in the late window

    check = readout.haraka_check(rows)

    assert float(check.agreement_early) == pytest.approx((0.5 + 0.5 + 0.8) / 3)
    assert float(check.agreement_late) == pytest.approx((0.2 + 0.5 + 0.8) / 3)


def test_the_means_are_exact_not_float_rounded():
    # 0.1 + 0.2 + 0.3 sums to 0.6000000000000001 as a float, so a float mean says the late window
    # (0.2000...04) is above the early one's 0.2; exactly, both are 0.2 and the check must FAIL.
    early = [_row(step, 0.2, 0.2) for step in (10, 20, 30)]
    late = [_row(step, value, 0.2) for step, value in ((500, 0.1), (510, 0.2), (520, 0.3))]

    assert readout.haraka_check(early + late).verdict == "FAIL"


def test_null_steps_are_skipped_in_the_means():
    rows = [_row(10, 0.4, 0.1), _row(20, None, None), _row(30, 0.6, 0.3),
            _row(500, 0.7, 0.2), _row(510, None, None)]

    check = readout.haraka_check(rows)

    assert float(check.agreement_early) == pytest.approx(0.5)
    assert float(check.wrong_early) == pytest.approx(0.2)
    assert float(check.agreement_late) == pytest.approx(0.7)
    assert check.verdict == "PASS"


@pytest.mark.parametrize("records", [
    [],
    [{"step": step, "total": 1.0} for step in (10, 100, 500, 600)],  # records predate the metric
    [_row(step, None, None) for step in (10, 100, 500, 600)],  # every step had no eligible frame
    [_row(step, 0.5, 0.2) for step in (10, 100)],  # no late window
    [_row(step, 0.5, 0.2) for step in (500, 600)],  # no early window
])
def test_missing_data_is_no_data_and_never_a_pass(records):
    assert readout.haraka_check(records).verdict == "NO DATA"


@pytest.mark.parametrize("records, verdict", [
    (_records(0.5, 0.6, 0.2, 0.3), "PASS"),
    (_records(0.5, 0.4, 0.2, 0.3), "FAIL"),
    ([_row(10, 0.5, 0.2)], "NO DATA"),
])
def test_the_rendered_section_states_the_verdict(records, verdict):
    text = "\n".join(readout.haraka_lines(records))

    assert verdict in text
    for other in {"PASS", "FAIL", "NO DATA"} - {verdict}:
        assert other not in text


def test_the_provisional_snapshots_render_no_haraka_section_and_stay_byte_identical():
    for snapshot, root in readout.SNAPSHOTS.items():
        text = readout.render_readout(root)
        assert "haraka" not in text.lower(), snapshot
        assert text == (SNAPSHOTS / snapshot / "readout.md").read_text(encoding="utf-8")
