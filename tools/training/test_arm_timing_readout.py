"""The committed #346 timing readout reproduces from the committed arm records.

The readout is a record, not hand-edited prose: every rate, CE/KL mean, step cap, weight and
clip count must be recomputable from the committed metrics and timing files.
"""

from __future__ import annotations

import gzip
import json
import math
import shutil
from decimal import Decimal
from pathlib import Path

import pytest

from training import arm_timing_readout as readout

ROOT = Path(__file__).resolve().parent / "arm_timing" / "2026-12-18"
ROOT_600 = ROOT.parent / "2026-12-18-600"
ROOT_LAUNCH = ROOT.parent / "2026-12-23-launch"
ARMS_DIR = Path(__file__).resolve().parent / "arms"
W05 = readout.ARM_W05
W025 = readout.ARM_W025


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


def _section(text: str, heading: str) -> str:
    lines = text.splitlines()
    assert heading in lines, heading
    start = lines.index(heading)
    level = len(heading) - len(heading.lstrip("#"))
    out: list[str] = []
    for line in lines[start:]:
        if out and line.startswith("#") and len(line) - len(line.lstrip("#")) <= level:
            break
        out.append(line)
    return "\n".join(out)


def _term_cell(row: dict, kind: str) -> str:
    value = row.get(f"label_ce_{kind}")
    mean = "—" if value is None else f"{value:.4f}"
    frames = row.get(f"label_frames_{kind}") or 0
    return f"{mean} ({frames})"


def _assert_rates_section(text: str, heading: str, arms: tuple[str, ...]) -> None:
    section = _section(text, heading)
    for arm in arms:
        arm_dir = ROOT_600 / arm
        timing = json.loads((arm_dir / "timing.json").read_text(encoding="utf-8"))
        with gzip.open(arm_dir / "tlog_consumed.jsonl.gz", "rt", encoding="utf-8") as handle:
            consumed = sum(1 for line in handle if line.strip())
        rows_per_step = consumed / timing["steps"]
        steps_per_s = timing["steps"] / timing["elapsed_s"]
        step_cap = math.floor(0.9 * 149_543 / rows_per_step)
        gpu_hours = step_cap / steps_per_s / 3600
        assert (
            f"| {arm} | {timing['steps']} | {timing['elapsed_s']:.1f} | "
            f"{steps_per_s:.3f} | {rows_per_step:.2f} | {step_cap:,} | {gpu_hours:.2f} |"
        ) in section


def _assert_evaluation(
    text: str,
    *,
    headings: dict[str, str],
    arm_label: str,
    column_label: str,
    labels_rows: list[dict],
    control_rows: list[dict],
) -> None:
    window = [row for row in labels_rows if 500 <= row["step"] <= 600]
    control_window = [row for row in control_rows if 500 <= row["step"] <= 600]
    assert len(window) == len(control_window) == 11

    midpoint = len(window) // 2
    sukun_mean = _mean(window, "label_ce_sukun")
    first_mean = _mean(window[:midpoint], "label_ce_sukun")
    second_mean = _mean(window[midpoint:], "label_ce_sukun")
    validity = "PASS" if sukun_mean < 1.0 else "FAIL"
    section = _section(text, headings["validity"])
    assert f"| 500–600 | 11 | {sukun_mean:.4f} | {validity} |" in section
    assert f"| first half 500–540 | 5 | {first_mean:.4f} | — |" in section
    assert f"| second half 550–600 | 6 | {second_mean:.4f} | — |" in section
    assert f"Validity rail (mean sukun CE < 1.0 nat): {validity}." in section

    gaps = [
        Decimal(str(label_row["logit_loss"])) - Decimal(str(control_row["logit_loss"]))
        for label_row, control_row in zip(window, control_window)
    ]
    mean_gap = sum(gaps, Decimal(0)) / Decimal(len(gaps))
    last_gap = gaps[-1]
    mean_result = "PASS" if mean_gap <= Decimal("0.05") else "FAIL"
    step_result = "PASS" if last_gap <= Decimal("0.08") else "FAIL"
    both_result = "PASS" if mean_result == step_result == "PASS" else "FAIL"
    section = _section(text, headings["rb"])
    assert f"Gap = `{arm_label}` − `control` on the same logged step (`logit_loss`)." in section
    assert (
        f"| mean paired KL gap over 500–600 (11 steps) | ≤ 0.05 | "
        f"{mean_gap:.4f} | {mean_result} |"
    ) in section
    assert (
        f"| step-600 KL gap | ≤ 0.08 | {last_gap:.4f} | {step_result} |"
    ) in section
    assert f"| R-b (both) | — | — | {both_result} |" in section

    section = _section(text, headings["reported"])
    clipped = {
        "control": sum(row["clipped"] for row in control_window),
        arm_label: sum(row["clipped"] for row in window),
    }
    for arm, rows in (("control", control_window), (arm_label, window)):
        assert (
            f"| {arm} | {clipped[arm]} | 11 | "
            f"{_mean(rows, 'grad_norm_preclip'):.3f} | "
            f"{max(row['grad_norm_preclip'] for row in rows):.3f} |"
        ) in section
    mean_g_ratio = (
        _mean(window, "grad_norm_preclip") / _mean(control_window, "grad_norm_preclip")
    )
    max_g_ratio = (
        max(row["grad_norm_preclip"] for row in window)
        / max(row["grad_norm_preclip"] for row in control_window)
    )
    assert (
        f"- \\|g\\| ratio, {arm_label} / control: mean {mean_g_ratio:.3f}×, "
        f"max {max_g_ratio:.3f}×."
    ) in section

    def points_gap(key: str) -> float:
        return 100 * (_mean(window, key) - _mean(control_window, key))

    nonblank_gap = points_gap("nonblank_agreement")
    blank_gap = points_gap("student_blank_ratio")
    teacher_gap = points_gap("teacher_blank_ratio")
    assert (
        f"| non-blank agreement | {_mean(window, 'nonblank_agreement'):.4f} | "
        f"{_mean(control_window, 'nonblank_agreement'):.4f} | {nonblank_gap:+.2f} |"
    ) in section
    assert (
        f"| student blank ratio | {_mean(window, 'student_blank_ratio'):.4f} | "
        f"{_mean(control_window, 'student_blank_ratio'):.4f} | {blank_gap:+.2f} |"
    ) in section
    assert (
        f"| teacher blank ratio | {_mean(window, 'teacher_blank_ratio'):.4f} | "
        f"{_mean(control_window, 'teacher_blank_ratio'):.4f} | {teacher_gap:+.2f} |"
    ) in section
    flag = abs(nonblank_gap) > 3.0
    assert (
        f"Flag (|non-blank agreement gap| > 3 points): {'YES' if flag else 'NO'} "
        f"({abs(nonblank_gap):.2f} points)."
    ) in section

    section = _section(text, headings["rule"])
    kl = _mean(window, "logit_loss")
    pooled_ce = _mean(window, "sukun_ce_loss")
    ratio = kl / pooled_ce
    one_sig_fig = float(f"{ratio:.1g}")
    clamped = min(max(one_sig_fig, 0.5), 5.0)
    assert f"- mean KL over steps 500–600: {kl:.6f}" in section
    assert f"- mean pooled label CE over steps 500–600: {pooled_ce:.6f}" in section
    assert f"- unclamped ratio: {ratio:.6f}" in section
    assert f"- 1 significant figure: {one_sig_fig:g}" in section
    assert f"- clamped `label_ce_weight`: {clamped:g}" in section

    section = _section(text, headings["table"])
    table_lines: dict[int, str] = {}
    for line in section.splitlines():
        if not line.startswith("| "):
            continue
        key = line.split(" | ")[0][2:]
        if key.isdigit():
            table_lines[int(key)] = line
    assert sorted(table_lines) == list(range(300, 601, 10))
    control_by_step = {row["step"]: row for row in control_rows}
    for label_row in labels_rows:
        step = label_row["step"]
        if not 300 <= step <= 600:
            continue
        control_row = control_by_step[step]
        expected = (
            f"| {step} | "
            f"{_term_cell(label_row, 'sub')} | "
            f"{_term_cell(label_row, 'sukun')} | "
            f"{_term_cell(label_row, 'blank')} | "
            f"{label_row['logit_loss']:.4f} | {control_row['logit_loss']:.4f} | "
            f"{label_row['kl_tlog']:.4f} | {control_row['kl_tlog']:.4f} | "
            f"{label_row['grad_norm_preclip']:.3f} | {control_row['grad_norm_preclip']:.3f} | "
            f"{'yes' if label_row['clipped'] else 'no'} | "
            f"{'yes' if control_row['clipped'] else 'no'} |"
        )
        assert table_lines[step] == expected


def test_the_600_readout_is_the_rendering_of_the_committed_records():
    assert readout.render_readout(ROOT_600) == (
        ROOT_600 / "readout.md"
    ).read_text(encoding="utf-8")


def test_the_launch_readout_is_the_rendering_of_the_committed_records():
    assert readout.render_launch_readout(ROOT_LAUNCH).encode("utf-8") == (
        ROOT_LAUNCH / "readout.md"
    ).read_bytes()


def test_the_arm_steps_are_the_launch_readout_step_cap():
    caps = []
    for arm in readout.LAUNCH_ARMS:
        timing = json.loads(
            (ROOT_LAUNCH / arm / "timing.json").read_text(encoding="utf-8"))
        caps.append(math.floor(
            0.9 * readout.LABELLED_WALK_ROWS / timing["tlog_rows_per_step"]))
    expected = min(caps)
    assert expected == 15_060
    for arm in readout.LAUNCH_ARMS:
        record = json.loads(
            (ARMS_DIR / f"{arm}.json").read_text(encoding="utf-8"))
        assert record["steps"] == expected


def _assert_summary_row(text: str, weight: str, labels_rows: list[dict],
                        control_rows: list[dict]) -> None:
    window = [row for row in labels_rows if 500 <= row["step"] <= 600]
    control_window = [row for row in control_rows if 500 <= row["step"] <= 600]
    sukun = _mean(window, "label_ce_sukun")
    gaps = [
        Decimal(str(label_row["logit_loss"])) - Decimal(str(control_row["logit_loss"]))
        for label_row, control_row in zip(window, control_window)
    ]
    mean_gap = sum(gaps, Decimal(0)) / Decimal(len(gaps))
    last_gap = gaps[-1]
    rb = (
        "PASS"
        if mean_gap <= Decimal("0.05") and last_gap <= Decimal("0.08")
        else "FAIL"
    )
    nonblank_gap = 100 * (
        _mean(window, "nonblank_agreement") - _mean(control_window, "nonblank_agreement")
    )
    expected = (
        f"| {weight} | {'PASS' if sukun < 1.0 else 'FAIL'} | "
        f"{mean_gap:.4f} | {last_gap:.4f} | {rb} | "
        f"{nonblank_gap:+.2f} | {sukun:.4f} |"
    )
    lines = text.splitlines()
    assert expected in lines, expected


def test_the_600_readout_rendered_values_recompute_from_committed_inputs():
    text = (ROOT_600 / "readout.md").read_text(encoding="utf-8")
    _assert_rates_section(text, "## 2. Rates and step cap", ("control", "labels_sukun"))
    _assert_rates_section(text, "### 8.1 Rates and step cap", ("control", W05))
    _assert_rates_section(text, "### 9.1 Rates and step cap", ("control", W025))
    control_rows = _records_at(ROOT_600, "control")
    _assert_summary_row(
        text, "1.0", _records_at(ROOT_600, "labels_sukun"), control_rows)
    _assert_summary_row(text, "0.5", _records_at(ROOT_600, W05), control_rows)
    _assert_summary_row(text, "0.25", _records_at(ROOT_600, W025), control_rows)
    _assert_evaluation(
        text,
        headings={
            "validity": "## 3. Validity: sukun CE over logged steps 500–600",
            "rb": "## 4. R-b (the only stop rail): paired KL gap",
            "reported": "## 5. Reported only",
            "rule": "## 6. label_ce_weight (architect r13 rule) — reported only",
            "table": "## 7. Logged steps 300–600: both arms",
        },
        arm_label="labels_sukun",
        column_label="labels",
        labels_rows=_records_at(ROOT_600, "labels_sukun"),
        control_rows=control_rows,
    )
    for section, arm, column_label in ((8, W05, "w05"), (9, W025, "w025")):
        _assert_evaluation(
            text,
            headings={
                "validity": (
                    f"### {section}.2 Validity: sukun CE over logged steps 500–600"
                ),
                "rb": f"### {section}.3 R-b (the only stop rail): paired KL gap",
                "reported": f"### {section}.4 Reported only",
                "rule": (
                    f"### {section}.5 label_ce_weight (architect r13 rule) — "
                    "reported only"
                ),
                "table": (
                    f"### {section}.6 Logged steps 300–600: {arm} against the same control"
                ),
            },
            arm_label=arm,
            column_label=column_label,
            labels_rows=_records_at(ROOT_600, arm),
            control_rows=control_rows,
        )

    assert "**Validity:** mean sukun CE < 1.0 nat. Also report the first-half and second-half means." in text
    assert "**R-b (the only stop rail):** mean paired KL gap (labels_sukun − control) ≤ 0.05, and the step-600 gap ≤ 0.08." in text
    assert "**Reported only:** clipped count and |g| ratio (R-a), non-blank agreement gap, blank-ratio gap. A non-blank agreement gap > 3 points triggers an architect review before #345 signs." in text


def test_summaries_and_exact_decimal_gaps_match_the_committed_arms():
    for arm in ("control", "labels_sukun", W05, W025):
        summary = readout.summarize_arm(ROOT_600 / arm, readout.LOSS_WINDOW_600)
        assert summary.window.n_steps == 11
    labels = readout.summarize_arm(ROOT_600 / "labels_sukun", readout.LOSS_WINDOW_600)
    control = readout.summarize_arm(ROOT_600 / "control", readout.LOSS_WINDOW_600)
    window = [row for row in _records_at(ROOT_600, "labels_sukun")
              if 500 <= row["step"] <= 600]
    control_window = [row for row in _records_at(ROOT_600, "control")
                      if 500 <= row["step"] <= 600]
    assert math.isclose(labels.window.terms["sukun"].mean, _mean(window, "label_ce_sukun"))
    assert math.isclose(labels.window.pooled_ce, _mean(window, "sukun_ce_loss"))
    paired = readout.paired_kl_gap(labels.records, control.records, readout.LOSS_WINDOW_600)
    gaps = [
        Decimal(str(label_row["logit_loss"])) - Decimal(str(control_row["logit_loss"]))
        for label_row, control_row in zip(window, control_window)
    ]
    assert paired.n_steps == 11
    assert paired.mean == sum(gaps, Decimal(0)) / Decimal(len(gaps))
    assert paired.last_step == 600
    assert paired.last == gaps[-1]
    rule = readout.weight_rule(labels)
    assert rule.one_sig_fig == 5.0
    assert rule.weight == 5.0


def _copy_snapshot(tmp_path: Path) -> Path:
    root = tmp_path / "snapshot"
    for arm in ("control", "labels_sukun", W05, W025):
        shutil.copytree(ROOT_600 / arm, root / arm)
    return root


def _refresh_timing_loss_summaries(arm_dir: Path) -> None:
    timing_path = arm_dir / "timing.json"
    timing = json.loads(timing_path.read_text(encoding="utf-8"))
    rows = _records_at(arm_dir.parent, arm_dir.name)
    for summary_key, window in (
        ("loss_magnitudes", None),
        ("loss_window_100_200", (100, 200)),
    ):
        summary = timing.get(summary_key)
        if not isinstance(summary, dict):
            continue
        selected = rows if window is None else [
            row for row in rows if window[0] <= row["step"] <= window[1]
        ]
        summary["n_steps"] = len(selected)
        for field in list(summary):
            if field == "n_steps":
                continue
            if field.startswith("label_frames_"):
                summary[field] = sum(row.get(field) or 0 for row in selected)
            else:
                summary[field] = _mean(selected, field)
    timing_path.write_text(json.dumps(timing, indent=2) + "\n", encoding="utf-8")


def _rewrite_logit_loss(arm_dir: Path, updates: dict[int, float]) -> None:
    path = arm_dir / "metrics.jsonl"
    rows = [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    for row in rows:
        if row["step"] in updates:
            row["logit_loss"] = updates[row["step"]]
    path.write_text(
        "\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    _refresh_timing_loss_summaries(arm_dir)


def test_rb_rails_use_exact_decimal_gaps_at_equality_and_fail_over_limit(tmp_path):
    root = _copy_snapshot(tmp_path)
    control_updates = {step: 0.75 for step in range(500, 601, 10)}
    label_updates = {step: 0.80 for step in range(500, 581, 10)}
    label_updates.update({590: 0.77, 600: 0.83})
    _rewrite_logit_loss(root / "control", control_updates)
    _rewrite_logit_loss(root / "labels_sukun", label_updates)
    text = readout.render_readout_600(root)
    rb = _section(text, "## 4. R-b (the only stop rail): paired KL gap")
    assert "| mean paired KL gap over 500–600 (11 steps) | ≤ 0.05 | 0.0500 | PASS |" in rb
    assert "| step-600 KL gap | ≤ 0.08 | 0.0800 | PASS |" in rb
    assert "| R-b (both) | — | — | PASS |" in rb

    _rewrite_logit_loss(root / "labels_sukun", {500: 0.82})
    text = readout.render_readout_600(root)
    rb = _section(text, "## 4. R-b (the only stop rail): paired KL gap")
    assert "| mean paired KL gap over 500–600 (11 steps) | ≤ 0.05 | 0.0518 | FAIL |" in rb
    assert "| step-600 KL gap | ≤ 0.08 | 0.0800 | PASS |" in rb
    assert "| R-b (both) | — | — | FAIL |" in rb


@pytest.mark.parametrize("arm", [W05, W025])
def test_weighted_arm_rejects_swapped_in_weight_1_artifacts(tmp_path, arm):
    root = _copy_snapshot(tmp_path)
    shutil.rmtree(root / arm)
    shutil.copytree(root / "labels_sukun", root / arm)
    with pytest.raises(ValueError, match="label_ce_weight"):
        readout.render_readout_600(root)


@pytest.mark.parametrize("arm", [W05, W025])
def test_weighted_arm_rejects_metrics_only_swap(tmp_path, arm):
    root = _copy_snapshot(tmp_path)
    shutil.copyfile(
        root / "labels_sukun" / "metrics.jsonl",
        root / arm / "metrics.jsonl",
    )
    with pytest.raises(ValueError, match="metrics disagree with timing.json"):
        readout.render_readout_600(root)


def test_missing_or_duplicate_logged_steps_are_rejected(tmp_path):
    labels_rows = _records_at(ROOT_600, "labels_sukun")
    control_rows = _records_at(ROOT_600, "control")
    with pytest.raises(ValueError, match="logged steps must be exactly"):
        readout.paired_kl_gap(
            labels_rows[:-1], control_rows[:-1], readout.LOSS_WINDOW_600)
    with pytest.raises(ValueError, match="logged steps must be exactly"):
        readout.paired_kl_gap(
            labels_rows + [labels_rows[-1]], control_rows, readout.LOSS_WINDOW_600)

    root = _copy_snapshot(tmp_path)
    arm_dir = root / "labels_sukun"
    missing = _records_at(root, "labels_sukun")[:-1]
    (arm_dir / "metrics.jsonl").write_text(
        "\n".join(json.dumps(row) for row in missing) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="logged steps must be exactly"):
        readout.summarize_arm(arm_dir, readout.LOSS_WINDOW_600)

    duplicate = _records_at(ROOT_600, "labels_sukun")
    duplicate.append(duplicate[-1])
    (arm_dir / "metrics.jsonl").write_text(
        "\n".join(json.dumps(row) for row in duplicate) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="logged steps must be exactly"):
        readout.summarize_arm(arm_dir, readout.LOSS_WINDOW_600)
