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


@pytest.mark.parametrize("missing_key", sorted(KEYS))
def test_a_row_missing_a_haraka_key_in_a_window_is_no_data(missing_key):
    rows = [_row(step, 0.5, 0.2) for step in range(10, 601, 10)]
    for row in rows:
        if row["step"] == 10:
            row["haraka_agreement_tlog"] = 1.0
        if row["step"] == 500:
            row["haraka_agreement_tlog"] = 0.6
    assert readout.haraka_check(rows).verdict == "FAIL"

    del rows[0][missing_key]
    assert readout.haraka_check(rows).verdict == "NO DATA"


def _launch_pair(tmp_path: Path) -> Path:
    import shutil

    root = tmp_path / "launch"
    for arm in ("control", "labels_sukun"):
        source = "labels_sukun_w025" if arm == "labels_sukun" else arm
        shutil.copytree(SNAPSHOTS / "2026-12-18-600" / source, root / arm)
        timing_path = root / arm / "timing.json"
        timing = json.loads(timing_path.read_text(encoding="utf-8"))
        timing.pop("provisional", None)
        timing["code_sha"] = "c" * 40
        timing_path.write_text(json.dumps(timing, indent=2), encoding="utf-8")
        config_path = root / arm / "run_config.json"
        config = json.loads(config_path.read_text(encoding="utf-8"))
        config["label_ce_weight"] = 0.25 if arm == "labels_sukun" else None
        config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
    return root


def _set_haraka_rows(arm_dir: Path, value_for_step) -> None:
    path = arm_dir / "metrics.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]
    for row in rows:
        agreement, wrong, frames = value_for_step(row["step"])
        row.update(haraka_agreement_tlog=agreement, haraka_wrong_tlog=wrong,
                   haraka_frames_tlog=frames)
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")


def _haraka_section(text: str) -> str:
    start = text.index("## 4. Haraka check")
    return text[start:text.index("## 5.", start)]


def test_the_launch_report_runs_on_an_unmarked_pair_and_uses_control_for_haraka(tmp_path):
    root = _launch_pair(tmp_path)
    _set_haraka_rows(root / "labels_sukun", lambda step: (0.9, 0.1, 50))
    text = readout.render_launch_readout(root)
    section = _haraka_section(text)
    assert "NO DATA" in section and "PASS" not in section
    assert readout.render_readout(readout.Snapshot(root, provisional=False)) == text

    _set_haraka_rows(
        root / "control",
        lambda step: (0.4, 0.2, 50) if step <= 100 else (0.6, 0.2, 50),
    )
    text = readout.render_launch_readout(root)
    section = _haraka_section(text)
    assert "PASS" in section and "0.4000" in section and "0.6000" in section
    assert "0.9000" not in section

    output = tmp_path / "launch.md"
    readout.main(["--launch", str(root), "--output", str(output)])
    assert output.read_text(encoding="utf-8") == text


def test_the_launch_report_refuses_a_provisional_or_mismatched_pair(tmp_path):
    def mutate(arm, filename, update):
        def apply(root: Path) -> None:
            path = root / arm / filename
            record = json.loads(path.read_text(encoding="utf-8"))
            update(record)
            path.write_text(json.dumps(record), encoding="utf-8")
        return apply

    cases = {
        "provisional": mutate("control", "timing.json",
                              lambda r: r.update(provisional={"steps": None,
                                                              "label_ce_weight": None})),
        "seed": mutate("labels_sukun", "run_config.json", lambda r: r.update(seed=1)),
        "steps": mutate("labels_sukun", "run_config.json", lambda r: r.update(steps=1)),
        "mechanics": mutate("labels_sukun", "timing.json",
                            lambda r: r.update(mechanics_sha256="0" * 64)),
        "commit": mutate("labels_sukun", "timing.json",
                         lambda r: r.update(code_sha="d" * 40)),
        "weight": mutate("labels_sukun", "run_config.json",
                         lambda r: r.update(label_ce_weight=0.5)),
        "rate_zero": mutate("control", "timing.json",
                            lambda r: r.update(tlog_rows_per_step=0)),
        "rate_mismatch": mutate("control", "timing.json",
                                lambda r: r.update(tlog_rows_per_step=100.0)),
    }
    for name, apply in cases.items():
        root = _launch_pair(tmp_path / name)
        apply(root)
        with pytest.raises(ValueError):
            readout.render_launch_readout(root)


def test_a_short_consumed_log_cannot_turn_a_gpu_budget_failure_into_a_pass(tmp_path):
    import gzip

    root = _launch_pair(tmp_path)
    for arm in ("control", "labels_sukun"):
        path = root / arm / "timing.json"
        timing = json.loads(path.read_text(encoding="utf-8"))
        timing["elapsed_s"] = 500.0
        path.write_text(json.dumps(timing, indent=2), encoding="utf-8")
    baseline = readout.render_launch_readout(root)
    reported = baseline[baseline.index("## 1. Rates"):baseline.index("## 2.")]
    assert "GPU-h per arm: FAIL" in reported
    assert "Overall: FAIL" in baseline and "GPU-hours budget" in baseline

    for arm in ("control", "labels_sukun"):
        path = root / arm / "tlog_consumed.jsonl.gz"
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            lines = [line for line in handle if line.strip()]
        with gzip.open(path, "wt", encoding="utf-8") as handle:
            handle.writelines(lines[: len(lines) // 2])
    with pytest.raises(ValueError, match="tlog_rows_per_step"):
        readout.render_launch_readout(root)


def test_a_config_only_mechanics_mismatch_is_refused(tmp_path):
    root = _launch_pair(tmp_path)
    path = root / "labels_sukun" / "run_config.json"
    config = json.loads(path.read_text(encoding="utf-8"))
    config["hop_seconds"] = 1.28
    path.write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(ValueError, match="mechanics"):
        readout.render_launch_readout(root)


def _haraka_rows() -> list[dict]:
    rows = []
    for step in range(10, 601, 10):
        agreement = 0.9 if step == 10 else 0.6 if step == 500 else 0.5
        rows.append({
            "step": step, "total": 1.0,
            "haraka_agreement_tlog": agreement,
            "haraka_wrong_tlog": 0.1,
            "haraka_frames_tlog": 100,
        })
    return rows


def test_inconsistent_haraka_rows_are_no_data():
    rows = _haraka_rows()
    assert readout.haraka_check(rows).verdict == "FAIL"

    rows[0]["haraka_agreement_tlog"] = None
    assert readout.haraka_check(rows).verdict == "NO DATA"

    rows = _haraka_rows()
    rows[0]["haraka_wrong_tlog"] = None
    assert readout.haraka_check(rows).verdict == "NO DATA"

    rows = _haraka_rows()
    rows[0]["haraka_frames_tlog"] = 0
    assert readout.haraka_check(rows).verdict == "NO DATA"

    rows = _haraka_rows()
    rows[0]["haraka_frames_tlog"] = None
    assert readout.haraka_check(rows).verdict == "NO DATA"

    rows = _haraka_rows()
    rows[0]["haraka_frames_tlog"] = -1
    assert readout.haraka_check(rows).verdict == "NO DATA"

    rows = _haraka_rows()
    rows[0].update(haraka_agreement_tlog=None, haraka_wrong_tlog=None,
                   haraka_frames_tlog=0)
    assert readout.haraka_check(rows).verdict == "PASS"


def _set_late_nonblank(arm_dir: Path, value: float) -> None:
    path = arm_dir / "metrics.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]
    for row in rows:
        if 500 <= row["step"] <= 600:
            row["nonblank_agreement"] = value
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")


def test_the_architect_review_flag_uses_exact_decimal_means(tmp_path):
    root = _launch_pair(tmp_path)
    _set_late_nonblank(root / "labels_sukun", 0.75)
    _set_late_nonblank(root / "control", 0.72)
    text = readout.render_launch_readout(root)
    reported = text[text.index("## 5. Reported only"):text.index("## 6.")]
    assert "Flag (|non-blank agreement gap| > 3 points): NO" in reported
    assert "architect review" not in reported

    _set_late_nonblank(root / "labels_sukun", 0.7501)
    text = readout.render_launch_readout(root)
    reported = text[text.index("## 5. Reported only"):text.index("## 6.")]
    assert "Flag (|non-blank agreement gap| > 3 points): YES" in reported
    assert "architect review required" in reported


def _set_nonblank_by_step(arm_dir: Path, value_for_step) -> None:
    path = arm_dir / "metrics.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]
    for row in rows:
        if 500 <= row["step"] <= 600:
            row["nonblank_agreement"] = value_for_step(row["step"])
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")


def test_a_missing_or_nonfinite_paired_nonblank_value_makes_the_review_incomplete(tmp_path):
    for name, corrupt in (
        ("missing", lambda record: record.pop("nonblank_agreement")),
        ("nan", lambda record: record.update(nonblank_agreement=float("nan"))),
        ("inf", lambda record: record.update(nonblank_agreement=float("inf"))),
    ):
        root = _launch_pair(tmp_path / name)
        _set_haraka_rows(
            root / "control",
            lambda step: (0.4, 0.2, 50) if step <= 100 else (0.6, 0.2, 50),
        )
        _set_nonblank_by_step(root / "control", lambda step: 0.72)
        _set_nonblank_by_step(
            root / "labels_sukun", lambda step: 0.90 if step == 600 else 0.74)
        baseline = readout.render_launch_readout(root)
        assert "Flag (|non-blank agreement gap| > 3 points): YES" in baseline
        assert "Overall: PASS — every stop rail passed." in baseline

        path = root / "labels_sukun" / "metrics.jsonl"
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
                if line.strip()]
        corrupt(next(row for row in rows if row["step"] == 600))
        path.write_text("\n".join(json.dumps(row) for row in rows) + "\n",
                        encoding="utf-8")
        text = readout.render_launch_readout(root)
        reported = text[text.index("## 5. Reported only"):text.index("## 6.")]
        assert "Flag (|non-blank agreement gap| > 3 points): NO DATA" in reported
        assert "launch review incomplete" in reported
        assert "Overall: PASS" not in text
        assert (
            "Overall: FAIL — non-blank agreement review incomplete; launch not cleared."
            in text
        )


def test_the_architect_review_flag_at_equality_with_recurring_means(tmp_path):
    root = _launch_pair(tmp_path)
    _set_nonblank_by_step(
        root / "control", lambda step: 0.0801 if step <= 550 else 0.0800)
    _set_nonblank_by_step(
        root / "labels_sukun", lambda step: 0.1101 if step <= 550 else 0.1100)
    text = readout.render_launch_readout(root)
    reported = text[text.index("## 5. Reported only"):text.index("## 6.")]
    assert "Flag (|non-blank agreement gap| > 3 points): NO (3.00 points)." in reported
    assert "architect review" not in reported


def _run_logged_mixed_step(tmp_path: Path, monkeypatch, name: str, *, no_op: bool) -> dict:
    import random

    from tadabur.phoneme_vocab import NUM_PHONEME_CLASSES
    from training import distill_loss as dl
    from training import distill_train as dt

    ids = torch.tensor([FATHA, DAMMA, KASRA, BLANK, FATHA, BA])
    teacher_logits = torch.full((len(ids), NUM_PHONEME_CLASSES), -20.0)
    teacher_logits[torch.arange(len(ids)), ids] = 10.0
    student_logits = torch.zeros(len(ids), NUM_PHONEME_CLASSES)
    sources = torch.tensor([TLOG, TADABUR, TLOG, TADABUR])

    class _Head(torch.nn.Module):
        def __init__(self, logits, trainable):
            super().__init__()
            if trainable:
                self.logits = torch.nn.Parameter(logits.clone())
            else:
                self.register_buffer("logits", logits.clone())

    class _CpuTorch:
        def __getattr__(self, item):
            if item == "device":
                return lambda *a, **k: torch.device("cpu")
            return getattr(torch, item)

    class _MixedLoader:
        dataset = list(range(1))

        def __iter__(self):
            features = torch.zeros(len(sources), 2, 1)
            yield features, features.clone(), sources.clone()

    captured = {"grads": [], "logits": [], "student": None}

    def fake_forward(teacher_in, student_in, teacher, student, projector, loss_config,
                     **kwargs):
        batch = teacher_in.shape[0]
        student_logits = student.logits.unsqueeze(0).expand(batch, -1, -1)
        output = dl.distillation_loss(
            student_logits=student_logits,
            teacher_logits=teacher.logits.unsqueeze(0).expand(batch, -1, -1),
            student_hidden=(), teacher_hidden=(), projector=projector,
            config=loss_config, labels=kwargs.get("labels"),
            label_mask=kwargs.get("label_mask"),
            log_label_terms=kwargs.get("log_label_terms", False),
        )
        student.logits.register_hook(lambda grad: captured["grads"].append(grad.detach().clone()))
        captured["student"] = student
        return output

    def fake_logits(teacher_in, student_in, teacher, student):
        batch = teacher_in.shape[0]
        teacher_out = teacher.logits.unsqueeze(0).expand(batch, -1, -1).detach().clone()
        student_out = student.logits.unsqueeze(0).expand(batch, -1, -1).detach().clone()
        captured["logits"].append((teacher_out, student_out))
        return teacher_out, student_out

    out_dir = tmp_path / name
    (tmp_path / "val").mkdir(exist_ok=True)
    config = dt.TrainConfig(
        preset="h448", audio_root=str(tmp_path / "val"), out_dir=str(out_dir),
        steps=2, batch_size=4, stream_shards="21-23", mix="tlog=2,tadabur=2",
        num_workers=1, log_every=1, ema_decay=0.0, learning_rate=1e-3,
        warmup_steps=1, cooldown_steps=0, seed=1234,
    )
    with monkeypatch.context() as m:
        m.setattr(dt, "torch", _CpuTorch())
        m.setattr(dt, "load_run_teacher",
                  lambda *a, **k: _Head(teacher_logits, trainable=False))
        m.setattr(dt, "build_student",
                  lambda spec, num_classes=43: _Head(student_logits, trainable=True))
        m.setattr(dt, "FeatureProjector", lambda *a, **k: torch.nn.Module())
        m.setattr(dt, "build_dataloaders", lambda cfg: (_MixedLoader(), _MixedLoader()))
        m.setattr(dt, "forward_step", fake_forward)
        m.setattr(dt, "distillation_logits", fake_logits)
        if no_op:
            m.setattr(dm, "tlog_haraka_stats", lambda *a, **k: {})
        dt.train(config, time_steps=1)

    record = next(
        json.loads(line) for line in (out_dir / dt.METRICS_FILENAME).read_text(
            encoding="utf-8").splitlines()
        if line.strip() and json.loads(line).get("step") == 1
    )
    return {
        "record": record,
        "logits": captured["logits"],
        "grads": captured["grads"],
        "weight": captured["student"].logits.detach().clone(),
        "torch_rng": torch.get_rng_state().clone(),
        "python_rng": random.getstate(),
        "sources": sources,
    }


def test_a_logged_mixed_step_emits_haraka_stats_without_changing_training(tmp_path, monkeypatch):
    enabled = _run_logged_mixed_step(tmp_path, monkeypatch, "enabled", no_op=False)
    disabled = _run_logged_mixed_step(tmp_path, monkeypatch, "disabled", no_op=True)
    keys = {"haraka_agreement_tlog", "haraka_wrong_tlog", "haraka_frames_tlog"}

    assert keys <= set(enabled["record"])
    assert not (keys & set(disabled["record"]))
    teacher_logits, student_logits = enabled["logits"][0]
    expected = dm.tlog_haraka_stats(student_logits, teacher_logits, enabled["sources"])
    for key in keys:
        assert enabled["record"][key] == expected[key]
    assert enabled["record"]["haraka_frames_tlog"] > 0

    assert enabled["record"]["total"] == disabled["record"]["total"]
    assert enabled["record"]["logit_loss"] == disabled["record"]["logit_loss"]
    assert torch.equal(enabled["grads"][0], disabled["grads"][0])
    assert torch.equal(enabled["weight"], disabled["weight"])
    assert torch.equal(enabled["torch_rng"], disabled["torch_rng"])
    assert enabled["python_rng"] == disabled["python_rng"]
