"""The committed #346 timing readout reproduces from the committed arm records.

The readout is a record, not hand-edited prose: every rate, CE/KL mean, step cap, weight and
clip count must be recomputable from the committed metrics and timing files.
"""

from __future__ import annotations

import gzip
import json
import math
from pathlib import Path

from training import arm_timing_readout as readout

ROOT = Path(__file__).resolve().parent / "arm_timing" / "2026-12-18"
ROOT_600 = ROOT.parent / "2026-12-18-600"


def _records(arm: str) -> list[dict]:
    path = ROOT / arm / "metrics.jsonl"
    lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def test_the_committed_readout_is_the_rendering_of_the_committed_records():
    assert readout.render_readout() == (ROOT / "readout.md").read_text(encoding="utf-8")


def test_the_readout_numbers_match_the_raw_metrics_and_timing_files():
    control = readout.summarize_arm(ROOT / "control")
    labels = readout.summarize_arm(ROOT / "labels_sukun")
    labels_rows = _records("labels_sukun")
    window = [record for record in labels_rows if 100 <= record["step"] <= 200]

    assert control.rows_per_step == labels.rows_per_step == 9.07
    expected_cap = math.floor(0.9 * 149_543 / 9.07)
    assert control.step_cap == labels.step_cap == expected_cap == 14_838

    kl = sum(record["logit_loss"] for record in window) / len(window)
    pooled_ce = sum(record["sukun_ce_loss"] for record in window) / len(window)
    assert math.isclose(labels.window.logit_loss, kl)
    assert math.isclose(labels.window.pooled_ce, pooled_ce)
    assert math.isclose(control.window.logit_loss,
                        sum(record["logit_loss"] for record in _records("control")
                            if 100 <= record["step"] <= 200) / len(window))

    rule = readout.weight_rule(labels)
    assert math.isclose(rule.ratio, kl / pooled_ce)
    assert rule.one_sig_fig == 0.1
    assert rule.weight == 0.5

    assert control.clipped_steps == 0
    assert labels.clipped_steps == len(labels_rows) == 20


def _records_at(root: Path, arm: str) -> list[dict]:
    path = root / arm / "metrics.jsonl"
    lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def _mean(rows: list[dict], key: str) -> float:
    values = [row[key] for row in rows if row.get(key) is not None]
    return sum(values) / len(values)


def test_the_600_readout_is_the_rendering_of_the_committed_records():
    assert readout.render_readout(ROOT_600) == (
        ROOT_600 / "readout.md"
    ).read_text(encoding="utf-8")


def test_the_600_readout_numbers_recompute_from_the_committed_records():
    control_dir = ROOT_600 / "control"
    labels_dir = ROOT_600 / "labels_sukun"
    control = readout.summarize_arm(control_dir, readout.LOSS_WINDOW_600)
    labels = readout.summarize_arm(labels_dir, readout.LOSS_WINDOW_600)

    for arm_dir, summary in ((control_dir, control), (labels_dir, labels)):
        timing = json.loads((arm_dir / "timing.json").read_text(encoding="utf-8"))
        with gzip.open(arm_dir / "tlog_consumed.jsonl.gz", "rt", encoding="utf-8") as handle:
            consumed = sum(1 for line in handle if line.strip())
        rows_per_step = consumed / timing["steps"]
        step_cap = math.floor(0.9 * 149_543 / rows_per_step)
        steps_per_s = timing["steps"] / timing["elapsed_s"]
        assert math.isclose(summary.rows_per_step, rows_per_step)
        assert summary.step_cap == step_cap
        assert math.isclose(summary.steps_per_s, steps_per_s)
        assert math.isclose(summary.gpu_hours, step_cap / steps_per_s / 3600)

    labels_rows = _records_at(ROOT_600, "labels_sukun")
    control_rows = _records_at(ROOT_600, "control")
    window = [row for row in labels_rows if 500 <= row["step"] <= 600]
    control_window = [row for row in control_rows if 500 <= row["step"] <= 600]
    assert len(window) == len(control_window) == 11

    assert math.isclose(labels.window.terms["sukun"].mean,
                        _mean(window, "label_ce_sukun"))
    assert math.isclose(labels.window.pooled_ce, _mean(window, "sukun_ce_loss"))
    assert math.isclose(labels.window.logit_loss, _mean(window, "logit_loss"))
    assert math.isclose(control.window.logit_loss, _mean(control_window, "logit_loss"))

    halves = readout.sukun_ce_halves(labels.records, readout.LOSS_WINDOW_600)
    midpoint = len(window) // 2
    assert halves.first_steps == (500, 540)
    assert halves.second_steps == (550, 600)
    assert halves.first_rows == midpoint == 5
    assert halves.second_rows == len(window) - midpoint == 6
    assert math.isclose(halves.first_mean, _mean(window[:midpoint], "label_ce_sukun"))
    assert math.isclose(halves.second_mean, _mean(window[midpoint:], "label_ce_sukun"))

    paired = readout.paired_kl_gap(labels.records, control.records, readout.LOSS_WINDOW_600)
    gaps = [
        label_row["logit_loss"] - control_row["logit_loss"]
        for label_row, control_row in zip(window, control_window)
    ]
    assert paired.n_steps == 11
    assert math.isclose(paired.mean, sum(gaps) / len(gaps))
    assert paired.last_step == 600
    assert math.isclose(paired.last, gaps[-1])
    assert paired.mean > 0.05
    assert paired.last > 0.08

    rule = readout.weight_rule(labels)
    pooled_ce = _mean(window, "sukun_ce_loss")
    ratio = _mean(window, "logit_loss") / pooled_ce
    assert math.isclose(rule.kl, _mean(window, "logit_loss"))
    assert math.isclose(rule.pooled_ce, pooled_ce)
    assert math.isclose(rule.ratio, ratio)
    assert rule.one_sig_fig == float(f"{ratio:.1g}") == 5.0
    assert rule.weight == min(max(rule.one_sig_fig, 0.5), 5.0) == 5.0

    assert labels.window.clipped_steps == sum(row["clipped"] for row in window) == 2
    assert control.window.clipped_steps == sum(row["clipped"] for row in control_window) == 0
    mean_g = _mean(window, "grad_norm_preclip")
    control_mean_g = _mean(control_window, "grad_norm_preclip")
    max_g = max(row["grad_norm_preclip"] for row in window)
    control_max_g = max(row["grad_norm_preclip"] for row in control_window)
    assert math.isclose(labels.window.mean_grad_norm, mean_g)
    assert math.isclose(control.window.mean_grad_norm, control_mean_g)
    assert math.isclose(labels.window.max_grad_norm, max_g)
    assert math.isclose(control.window.max_grad_norm, control_max_g)

    nonblank_gap = 100 * (
        _mean(window, "nonblank_agreement") - _mean(control_window, "nonblank_agreement")
    )
    blank_gap = 100 * (
        _mean(window, "student_blank_ratio") - _mean(control_window, "student_blank_ratio")
    )
    assert math.isclose(labels.window.nonblank_agreement, _mean(window, "nonblank_agreement"))
    assert math.isclose(control.window.nonblank_agreement,
                        _mean(control_window, "nonblank_agreement"))
    assert math.isclose(labels.window.student_blank_ratio,
                        _mean(window, "student_blank_ratio"))
    assert math.isclose(control.window.student_blank_ratio,
                        _mean(control_window, "student_blank_ratio"))
    assert math.isclose(labels.window.teacher_blank_ratio, _mean(window, "teacher_blank_ratio"))
    assert abs(nonblank_gap) > 3.0

    text = (ROOT_600 / "readout.md").read_text(encoding="utf-8")
    assert "**Validity:** mean sukun CE < 1.0 nat. Also report the first-half and second-half means." in text
    assert "**R-b (the only stop rail):** mean paired KL gap (labels_sukun − control) ≤ 0.05, and the step-600 gap ≤ 0.08." in text
    assert "**Reported only:** clipped count and |g| ratio (R-a), non-blank agreement gap, blank-ratio gap. A non-blank agreement gap > 3 points triggers an architect review before #345 signs." in text
    assert "| 500–600 | 11 | 0.2702 | PASS |" in text
    assert "| first half 500–540 | 5 | 0.2339 | — |" in text
    assert "| second half 550–600 | 6 | 0.3005 | — |" in text
    assert f"| mean paired KL gap over 500–600 (11 steps) | ≤ 0.05 | {paired.mean:.4f} | FAIL |" in text
    assert f"| step-600 KL gap | ≤ 0.08 | {paired.last:.4f} | FAIL |" in text
    assert f"Flag (|non-blank agreement gap| > 3 points): YES ({abs(nonblank_gap):.2f} points)." in text
    assert "| student blank ratio |" in text
    assert f"mean pooled label CE over steps 500–600: {pooled_ce:.6f}" in text
    assert f"unclamped ratio: {ratio:.6f}" in text

    table_lines = {
        int(line.split(" | ")[0][2:]): line
        for line in text.splitlines()
        if line.startswith("| ") and line.split(" | ")[0][2:].isdigit()
    }
    table_steps = sorted(step for step in table_lines if 300 <= step <= 600)
    assert table_steps == list(range(300, 601, 10))
    control_by_step = {row["step"]: row for row in control_rows}
    for label_row in labels_rows:
        step = label_row["step"]
        if not 300 <= step <= 600:
            continue
        control_row = control_by_step[step]
        assert table_lines[step] == (
            f"| {step} | "
            f"{readout._term_cell(readout.TermCe(label_row.get('label_ce_sub'), label_row.get('label_frames_sub') or 0))} | "
            f"{readout._term_cell(readout.TermCe(label_row.get('label_ce_sukun'), label_row.get('label_frames_sukun') or 0))} | "
            f"{readout._term_cell(readout.TermCe(label_row.get('label_ce_blank'), label_row.get('label_frames_blank') or 0))} | "
            f"{label_row['logit_loss']:.4f} | {control_row['logit_loss']:.4f} | "
            f"{label_row['kl_tlog']:.4f} | {control_row['kl_tlog']:.4f} | "
            f"{label_row['grad_norm_preclip']:.3f} | {control_row['grad_norm_preclip']:.3f} | "
            f"{'yes' if label_row['clipped'] else 'no'} | "
            f"{'yes' if control_row['clipped'] else 'no'} |"
        )
