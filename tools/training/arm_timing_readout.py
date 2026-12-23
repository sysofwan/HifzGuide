"""Read out the #346 timing runs from their committed records.

Usage::

    (cd tools && python -m training.arm_timing_readout) [--snapshot NAME | --launch ROOT]
        [--output FILE]

Reads the committed ``arm_timing/2026-12-18/<arm>/`` (200-step) and
``arm_timing/2026-12-18-600/<arm>/`` (600-step) snapshots (``timing.json``,
``run_config.json``, ``metrics.jsonl`` and ``tlog_consumed.jsonl.gz``) and writes
``readout.md`` beside each. Every number in a readout is recomputed from those records.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path

ARM_TIMING = Path(__file__).parent / "arm_timing"
ROOT = ARM_TIMING / "2026-12-18"
ROOT_600 = ARM_TIMING / "2026-12-18-600"
ARMS = ("control", "labels_sukun")
ARM_W05 = "labels_sukun_w05"
ARM_W025 = "labels_sukun_w025"
WEIGHTED_EVALUATIONS = (
    (8, ARM_W05, 0.5, "w05"),
    (9, ARM_W025, 0.25, "w025"),
)
LABELLED_WALK_ROWS = 149_543
WALK_MARGIN = 0.9
LOSS_WINDOW = (100, 200)
LOSS_WINDOW_600 = (500, 600)
TABLE_WINDOW_600 = (300, 600)
LOGGED_STEP_INTERVAL = 10
WEIGHT_CLAMP = (0.5, 5.0)
LABEL_KINDS = ("sub", "sukun", "blank")
VALIDITY_MAX_SUKUN_CE = 1.0
RB_MEAN_GAP_MAX = Decimal("0.05")
RB_STEP_GAP_MAX = Decimal("0.08")
NONBLANK_GAP_FLAG_POINTS = 3.0
HARAKA_EARLY_WINDOW = (10, 100)
HARAKA_LATE_WINDOW = (500, 600)
HARAKA_AGREEMENT_KEY = "haraka_agreement_tlog"
HARAKA_WRONG_KEY = "haraka_wrong_tlog"
HARAKA_FRAMES_KEY = "haraka_frames_tlog"
HARAKA_KEYS = (HARAKA_AGREEMENT_KEY, HARAKA_WRONG_KEY, HARAKA_FRAMES_KEY)
LAUNCH_STEPS = 600
LAUNCH_LABEL_CE_WEIGHT = 0.25
LAUNCH_ARMS = ("control", "labels_sukun")
LAUNCH_GPU_HOURS_WINDOW = (4.0, 12.0)
_CONSUMED_LOG = "tlog_consumed.jsonl.gz"


@dataclass(frozen=True)
class Snapshot:
    """One committed timing snapshot and whether it predates the haraka rail.

    ``provisional`` is an explicit property, never inferred from whether the metric keys
    appear in ``metrics.jsonl``: provisional snapshots render no haraka section, while a
    non-provisional snapshot without the keys renders NO DATA (not a PASS).
    """

    root: Path
    provisional: bool


SNAPSHOTS = {
    "2026-12-18": Snapshot(ROOT, provisional=True),
    "2026-12-18-600": Snapshot(ROOT_600, provisional=True),
}


@dataclass(frozen=True)
class TermCe:
    mean: float | None
    frames: int


@dataclass(frozen=True)
class WindowSummary:
    n_steps: int
    logit_loss: float
    kl_tlog: float
    kl_tadabur: float
    pooled_ce: float | None
    terms: dict[str, TermCe]
    clipped_steps: int
    mean_grad_norm: float | None
    max_grad_norm: float | None
    nonblank_agreement: float | None
    student_blank_ratio: float | None
    teacher_blank_ratio: float | None


@dataclass(frozen=True)
class ArmSummary:
    arm: str
    steps: int
    elapsed_s: float
    steps_per_s: float
    rows_per_step: float
    step_cap: int
    gpu_hours: float
    max_grad_norm: float
    logged_steps: int
    clipped_steps: int
    max_preclip_norm: float
    all_logged: WindowSummary
    window: WindowSummary
    window_range: tuple[int, int]
    records: list[dict]


@dataclass(frozen=True)
class WeightRule:
    kl: float
    pooled_ce: float
    ratio: float
    one_sig_fig: float
    weight: float


@dataclass(frozen=True)
class PairedKlGap:
    n_steps: int
    mean: Decimal
    last_step: int
    last: Decimal


@dataclass(frozen=True)
class SukunCeHalves:
    first_steps: tuple[int, int]
    first_rows: int
    first_mean: float | None
    second_steps: tuple[int, int]
    second_rows: int
    second_mean: float | None


@dataclass(frozen=True)
class HarakaCheck:
    verdict: str
    agreement_early: Decimal | None
    agreement_late: Decimal | None
    wrong_early: Decimal | None
    wrong_late: Decimal | None


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_records(arm_dir: Path) -> list[dict]:
    path = arm_dir / "metrics.jsonl"
    lines = path.read_text(encoding="utf-8").splitlines()
    return [
        record for record in (json.loads(line) for line in lines if line.strip())
        if "total" in record
    ]


def _consumed_rows(arm_dir: Path) -> int:
    with gzip.open(arm_dir / _CONSUMED_LOG, "rt", encoding="utf-8") as handle:
        return sum(1 for line in handle if line.strip())


def _mean(records: list[dict], key: str) -> float | None:
    values = [record[key] for record in records if record.get(key) is not None]
    return sum(values) / len(values) if values else None


def _max(records: list[dict], key: str) -> float | None:
    values = [record[key] for record in records if record.get(key) is not None]
    return max(values) if values else None


def _term_ce(records: list[dict], kind: str) -> TermCe:
    ce_key = f"label_ce_{kind}"
    frame_key = f"label_frames_{kind}"
    values = [record[ce_key] for record in records if record.get(ce_key) is not None]
    frames = sum(record.get(frame_key) or 0 for record in records)
    return TermCe(mean=sum(values) / len(values) if values else None, frames=frames)


def _in_window(records: list[dict], window: tuple[int, int]) -> list[dict]:
    start, end = window
    return [record for record in records if start <= record["step"] <= end]


def _decimal_mean(values: list[Decimal]) -> Decimal | None:
    return sum(values, Decimal(0)) / Decimal(len(values)) if values else None


def _valid_share(value: object) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and 0.0 <= value <= 1.0
    )


def _haraka_window_values(
    window_records: list[dict],
) -> tuple[list[Decimal], list[Decimal]] | None:
    if any(any(name not in record for name in HARAKA_KEYS) for record in window_records):
        return None
    agreement: list[Decimal] = []
    wrong: list[Decimal] = []
    for record in window_records:
        frames = record[HARAKA_FRAMES_KEY]
        agreement_share = record[HARAKA_AGREEMENT_KEY]
        wrong_share = record[HARAKA_WRONG_KEY]
        if (not isinstance(frames, int) or isinstance(frames, bool) or frames < 0):
            return None
        if agreement_share is None and wrong_share is None and frames == 0:
            continue
        if frames == 0 or not _valid_share(agreement_share) or not _valid_share(wrong_share):
            return None
        agreement.append(Decimal(str(agreement_share)))
        wrong.append(Decimal(str(wrong_share)))
    if not agreement:
        return None
    return agreement, wrong


def haraka_check(records: list[dict]) -> HarakaCheck:
    """Control's haraka rail over logged steps 10-100 and 500-600, both inclusive.

    PASS iff the late mean haraka agreement is strictly above the early one OR the late
    wrong-haraka share is strictly below the early one; else FAIL. The means are exact
    decimals, matching the R-b gap arithmetic. Every logged row in a window must carry the
    three haraka keys, and its three values must agree: only a zero frame count with both
    shares null is skipped, while a positive count with a missing/null share, a zero count
    with numeric shares, or an invalid count is NO DATA (never a PASS). A window with no
    numeric rows is NO DATA.
    """
    early = _haraka_window_values(_in_window(records, HARAKA_EARLY_WINDOW))
    late = _haraka_window_values(_in_window(records, HARAKA_LATE_WINDOW))
    agreement_early = _decimal_mean(early[0]) if early is not None else None
    agreement_late = _decimal_mean(late[0]) if late is not None else None
    wrong_early = _decimal_mean(early[1]) if early is not None else None
    wrong_late = _decimal_mean(late[1]) if late is not None else None
    means = (agreement_early, agreement_late, wrong_early, wrong_late)
    if any(mean is None for mean in means):
        verdict = "NO DATA"
    elif agreement_late > agreement_early or wrong_late < wrong_early:
        verdict = "PASS"
    else:
        verdict = "FAIL"
    return HarakaCheck(
        verdict=verdict,
        agreement_early=agreement_early,
        agreement_late=agreement_late,
        wrong_early=wrong_early,
        wrong_late=wrong_late,
    )


def _fmt_decimal(value: Decimal | None) -> str:
    return "—" if value is None else f"{value:.4f}"


def haraka_lines(records: list[dict]) -> list[str]:
    """The launch stop rail's markdown section for a non-provisional snapshot."""
    check = haraka_check(records)
    lines = [
        "Control haraka agreement on tlog: logged steps 10–100 vs 500–600.",
        "",
        "| window | same haraka | wrong haraka |",
        "|---|---:|---:|",
        f"| 10–100 | {_fmt_decimal(check.agreement_early)} | "
        f"{_fmt_decimal(check.wrong_early)} |",
        f"| 500–600 | {_fmt_decimal(check.agreement_late)} | "
        f"{_fmt_decimal(check.wrong_late)} |",
        "",
        f"Rail verdict: {check.verdict}",
    ]
    if check.verdict == "NO DATA":
        lines += ["", "One or both windows have no recorded haraka values."]
    return lines


def _window_summary(records: list[dict]) -> WindowSummary:
    logit_loss = _mean(records, "logit_loss")
    kl_tlog = _mean(records, "kl_tlog")
    kl_tadabur = _mean(records, "kl_tadabur")
    if logit_loss is None or kl_tlog is None or kl_tadabur is None:
        raise ValueError("logged step record is missing a KL term")
    return WindowSummary(
        n_steps=len(records),
        logit_loss=logit_loss,
        kl_tlog=kl_tlog,
        kl_tadabur=kl_tadabur,
        pooled_ce=_mean(records, "sukun_ce_loss"),
        terms={kind: _term_ce(records, kind) for kind in LABEL_KINDS},
        clipped_steps=sum(1 for record in records if record["clipped"]),
        mean_grad_norm=_mean(records, "grad_norm_preclip"),
        max_grad_norm=_max(records, "grad_norm_preclip"),
        nonblank_agreement=_mean(records, "nonblank_agreement"),
        student_blank_ratio=_mean(records, "student_blank_ratio"),
        teacher_blank_ratio=_mean(records, "teacher_blank_ratio"),
    )


def validate_logged_steps(
    records: list[dict],
    steps: int,
    log_every: int = LOGGED_STEP_INTERVAL,
) -> None:
    expected = list(range(log_every, steps + 1, log_every))
    actual = [record["step"] for record in records]
    if actual != expected:
        raise ValueError(
            f"logged steps must be exactly {expected[0]}–{expected[-1]} every "
            f"{log_every} steps with no holes or duplicates"
        )


def validate_metrics_against_timing(
    records: list[dict],
    timing: dict,
    arm_dir: Path = Path("."),
) -> None:
    summaries = (
        ("loss_magnitudes", None),
        ("loss_window_100_200", (100, 200)),
    )
    for summary_key, window in summaries:
        summary = timing.get(summary_key)
        if not isinstance(summary, dict):
            raise ValueError(f"{arm_dir}: timing.json has no {summary_key} summary")
        rows = records if window is None else _in_window(records, window)
        if summary.get("n_steps") != len(rows):
            raise ValueError(
                f"{arm_dir}: timing.json {summary_key} n_steps has "
                f"{summary.get('n_steps')!r}, metrics give {len(rows)}"
            )
        for field, expected in summary.items():
            if field == "n_steps":
                continue
            if field.startswith("label_frames_"):
                actual = sum(record.get(field) or 0 for record in rows)
                matches = actual == expected
            else:
                actual = _mean(rows, field)
                matches = (
                    actual is not None
                    and isinstance(expected, (int, float))
                    and math.isclose(actual, expected, rel_tol=1e-9, abs_tol=1e-9)
                )
            if not matches:
                raise ValueError(
                    f"{arm_dir}: metrics disagree with timing.json {summary_key}: "
                    f"{field} has {expected!r}, metrics give {actual!r}"
                )


_UNSET = object()


def _validate_identity(
    arm_dir: Path,
    timing: dict,
    config: dict,
    expected_arm: str | None,
    expected_label_ce_weight: object,
    *,
    require_provisional: bool = True,
) -> None:
    if expected_arm is not None:
        if timing.get("arm") != expected_arm or config.get("arm") != expected_arm:
            raise ValueError(
                f"{arm_dir}: expected arm {expected_arm!r}, got timing.json "
                f"{timing.get('arm')!r} and run_config.json {config.get('arm')!r}"
            )
    if expected_label_ce_weight is _UNSET:
        return
    if require_provisional:
        provisional = timing.get("provisional")
        if not isinstance(provisional, dict) or "label_ce_weight" not in provisional:
            raise ValueError(f"{arm_dir}: timing.json has no provisional label_ce_weight")
        recorded_weight = provisional["label_ce_weight"]
    else:
        if "provisional" in timing:
            raise ValueError(
                f"{arm_dir}: timing.json is provisional; the launch readout needs the "
                "non-provisional 600-step timings"
            )
        recorded_weight = config.get("label_ce_weight", _UNSET)
    if recorded_weight != expected_label_ce_weight:
        raise ValueError(
            f"{arm_dir}: expected label_ce_weight {expected_label_ce_weight!r}, "
            f"timing.json has {recorded_weight!r}"
        )
    if (
        "label_ce_weight" not in config
        or config["label_ce_weight"] != expected_label_ce_weight
    ):
        raise ValueError(
            f"{arm_dir}: expected label_ce_weight {expected_label_ce_weight!r}, "
            f"run_config.json has {config.get('label_ce_weight')!r}"
        )


def summarize_arm(
    arm_dir: Path,
    window: tuple[int, int] = LOSS_WINDOW,
    *,
    expected_arm: str | None = None,
    expected_label_ce_weight: object = _UNSET,
    require_provisional: bool = True,
) -> ArmSummary:
    timing = _load_json(arm_dir / "timing.json")
    config = _load_json(arm_dir / "run_config.json")
    _validate_identity(
        arm_dir, timing, config, expected_arm, expected_label_ce_weight,
        require_provisional=require_provisional)
    records = _load_records(arm_dir)
    steps = timing["steps"]
    validate_logged_steps(records, steps, config.get("log_every", LOGGED_STEP_INTERVAL))
    validate_metrics_against_timing(records, timing, arm_dir)
    elapsed_s = timing["elapsed_s"]
    steps_per_s = steps / elapsed_s
    rows_per_step = _consumed_rows(arm_dir) / steps
    step_cap = math.floor(WALK_MARGIN * LABELLED_WALK_ROWS / rows_per_step)
    in_window = _in_window(records, window)
    return ArmSummary(
        arm=timing["arm"],
        steps=steps,
        elapsed_s=elapsed_s,
        steps_per_s=steps_per_s,
        rows_per_step=rows_per_step,
        step_cap=step_cap,
        gpu_hours=step_cap / steps_per_s / 3600,
        max_grad_norm=config["max_grad_norm"],
        logged_steps=len(records),
        clipped_steps=sum(1 for record in records if record["clipped"]),
        max_preclip_norm=max(record["grad_norm_preclip"] for record in records),
        all_logged=_window_summary(records),
        window=_window_summary(in_window),
        window_range=window,
        records=records,
    )


def weight_rule(summary: ArmSummary) -> WeightRule:
    pooled_ce = summary.window.pooled_ce
    if pooled_ce is None or pooled_ce <= 0:
        raise ValueError(
            f"the {summary.arm} arm logged no pooled label CE in {summary.window_range}")
    kl = summary.window.logit_loss
    ratio = kl / pooled_ce
    one_sig_fig = float(f"{ratio:.1g}")
    return WeightRule(
        kl=kl,
        pooled_ce=pooled_ce,
        ratio=ratio,
        one_sig_fig=one_sig_fig,
        weight=min(max(one_sig_fig, WEIGHT_CLAMP[0]), WEIGHT_CLAMP[1]),
    )


def _logged_gap(label_record: dict, control_record: dict) -> Decimal:
    return (
        Decimal(str(label_record["logit_loss"]))
        - Decimal(str(control_record["logit_loss"]))
    )


@dataclass(frozen=True)
class PairedNonblankGap:
    n_steps: int
    gap: Decimal | None
    flag: bool


def paired_nonblank_gap(
    labels: list[dict],
    control: list[dict],
    window: tuple[int, int] = LOSS_WINDOW_600,
) -> PairedNonblankGap:
    """Paired non-blank agreement gap in points, exact over the logged steps.

    Every paired step must have a finite agreement share in [0, 1] in both arms; otherwise
    the check is incomplete (gap None) rather than comparing unequal subsets. The > 3 point
    flag compares the sum of the signed paired point gaps with 3 × n before dividing, so
    recurring means cannot round across the equality boundary.
    """
    start, end = window
    expected_steps = list(range(start, end + 1, LOGGED_STEP_INTERVAL))
    labels_window = _in_window(labels, window)
    control_window = _in_window(control, window)
    if [record["step"] for record in labels_window] != expected_steps:
        raise ValueError(
            f"labels logged steps must be exactly {start}–{end} every "
            f"{LOGGED_STEP_INTERVAL} steps"
        )
    if [record["step"] for record in control_window] != expected_steps:
        raise ValueError(
            f"control logged steps must be exactly {start}–{end} every "
            f"{LOGGED_STEP_INTERVAL} steps"
        )
    labels_by_step = {record["step"]: record for record in labels_window}
    control_by_step = {record["step"]: record for record in control_window}
    gaps: list[Decimal] = []
    for step in expected_steps:
        label_value = labels_by_step[step].get("nonblank_agreement")
        control_value = control_by_step[step].get("nonblank_agreement")
        if not _valid_share(label_value) or not _valid_share(control_value):
            return PairedNonblankGap(n_steps=len(expected_steps), gap=None, flag=False)
        gaps.append(
            (Decimal(str(label_value)) - Decimal(str(control_value))) * Decimal(100)
        )
    total = sum(gaps, Decimal(0))
    threshold = Decimal(str(NONBLANK_GAP_FLAG_POINTS)) * Decimal(len(expected_steps))
    return PairedNonblankGap(
        n_steps=len(expected_steps),
        gap=total / Decimal(len(expected_steps)),
        flag=abs(total) > threshold,
    )


def paired_kl_gap(
    labels: list[dict],
    control: list[dict],
    window: tuple[int, int] = LOSS_WINDOW_600,
) -> PairedKlGap:
    start, end = window
    expected_steps = list(range(start, end + 1, LOGGED_STEP_INTERVAL))
    labels_window = _in_window(labels, window)
    control_window = _in_window(control, window)
    if [record["step"] for record in labels_window] != expected_steps:
        raise ValueError(
            f"labels logged steps must be exactly {start}–{end} every "
            f"{LOGGED_STEP_INTERVAL} steps"
        )
    if [record["step"] for record in control_window] != expected_steps:
        raise ValueError(
            f"control logged steps must be exactly {start}–{end} every "
            f"{LOGGED_STEP_INTERVAL} steps"
        )
    labels_by_step = {record["step"]: record for record in labels_window}
    control_by_step = {record["step"]: record for record in control_window}
    gaps = [
        _logged_gap(labels_by_step[step], control_by_step[step])
        for step in expected_steps
    ]
    return PairedKlGap(
        n_steps=len(expected_steps),
        mean=sum(gaps, Decimal(0)) / Decimal(len(gaps)),
        last_step=end,
        last=_logged_gap(labels_by_step[end], control_by_step[end]),
    )


def sukun_ce_halves(
    records: list[dict],
    window: tuple[int, int] = LOSS_WINDOW_600,
) -> SukunCeHalves:
    window_records = _in_window(records, window)
    midpoint = len(window_records) // 2
    first, second = window_records[:midpoint], window_records[midpoint:]
    if not first or not second:
        raise ValueError(f"window {window} has no logged rows to split in half")
    return SukunCeHalves(
        first_steps=(first[0]["step"], first[-1]["step"]),
        first_rows=len(first),
        first_mean=_mean(first, "label_ce_sukun"),
        second_steps=(second[0]["step"], second[-1]["step"]),
        second_rows=len(second),
        second_mean=_mean(second, "label_ce_sukun"),
    )


def sukun_trend(records: list[dict], window: tuple[int, int] = LOSS_WINDOW) -> dict:
    values = [
        (record["step"], record["label_ce_sukun"])
        for record in records
        if record.get("label_ce_sukun") is not None
    ]
    start, end = window
    window_values = [(step, value) for step, value in values if start <= step <= end]
    xs = [step for step, _ in window_values]
    ys = [value for _, value in window_values]
    mean_x = sum(xs) / len(xs)
    mean_y = sum(ys) / len(ys)
    slope = sum((x - mean_x) * (y - mean_y) for x, y in window_values) / sum(
        (x - mean_x) ** 2 for x in xs
    )
    first_step, first = values[0]
    last_step, last = values[-1]
    window_first_step, window_first = window_values[0]
    window_last_step, window_last = window_values[-1]
    return {
        "first_step": first_step,
        "first": first,
        "last_step": last_step,
        "last": last,
        "change": last - first,
        "pct": 100 * (last - first) / first,
        "window_first_step": window_first_step,
        "window_first": window_first,
        "window_last_step": window_last_step,
        "window_last": window_last,
        "window_change": window_last - window_first,
        "window_pct": 100 * (window_last - window_first) / window_first,
        "window_slope": slope,
    }


def _fmt(value: float | None, digits: int) -> str:
    return "—" if value is None else f"{value:.{digits}f}"


def _term_cell(term: TermCe, digits: int = 4) -> str:
    return f"{_fmt(term.mean, digits)} ({term.frames})"


def _gap_points(labels_value: float | None, control_value: float | None) -> float | None:
    if labels_value is None or control_value is None:
        return None
    return 100.0 * (labels_value - control_value)


def _ratio(labels_value: float | None, control_value: float | None) -> float | None:
    if labels_value is None or control_value in (None, 0):
        return None
    return labels_value / control_value


def _fmt_signed(value: float | None, digits: int = 2) -> str:
    return "—" if value is None else f"{value:+.{digits}f}"


@dataclass(frozen=True)
class EvaluationHeadings:
    validity: str
    rb: str
    reported: str
    ra: str
    agreement: str
    rule: str
    table: str


@dataclass(frozen=True)
class EvaluationMetrics:
    weight: WeightRule
    paired: PairedKlGap
    halves: SukunCeHalves
    sukun_mean: float | None
    validity_pass: bool
    mean_gap_pass: bool
    step_gap_pass: bool
    rb_pass: bool
    mean_g_ratio: float | None
    max_g_ratio: float | None
    nonblank_gap: float | None
    nonblank_flag: bool
    blank_gap: float | None
    teacher_blank_gap: float | None


def _evaluation_metrics(labels: ArmSummary, control: ArmSummary) -> EvaluationMetrics:
    window = LOSS_WINDOW_600
    weight = weight_rule(labels)
    paired = paired_kl_gap(labels.records, control.records, window)
    halves = sukun_ce_halves(labels.records, window)
    sukun_mean = labels.window.terms["sukun"].mean
    validity_pass = sukun_mean is not None and sukun_mean < VALIDITY_MAX_SUKUN_CE
    mean_gap_pass = paired.mean <= RB_MEAN_GAP_MAX
    step_gap_pass = paired.last <= RB_STEP_GAP_MAX
    nonblank_gap = _gap_points(
        labels.window.nonblank_agreement, control.window.nonblank_agreement)
    return EvaluationMetrics(
        weight=weight,
        paired=paired,
        halves=halves,
        sukun_mean=sukun_mean,
        validity_pass=validity_pass,
        mean_gap_pass=mean_gap_pass,
        step_gap_pass=step_gap_pass,
        rb_pass=mean_gap_pass and step_gap_pass,
        mean_g_ratio=_ratio(
            labels.window.mean_grad_norm, control.window.mean_grad_norm),
        max_g_ratio=_ratio(
            labels.window.max_grad_norm, control.window.max_grad_norm),
        nonblank_gap=nonblank_gap,
        nonblank_flag=(
            nonblank_gap is not None
            and abs(nonblank_gap) > NONBLANK_GAP_FLAG_POINTS
        ),
        blank_gap=_gap_points(
            labels.window.student_blank_ratio, control.window.student_blank_ratio),
        teacher_blank_gap=_gap_points(
            labels.window.teacher_blank_ratio, control.window.teacher_blank_ratio),
    )


def _verdict(passed: bool) -> str:
    return "PASS" if passed else "FAIL"


def _rates_lines(
    summaries: dict[str, ArmSummary],
    arms: tuple[str, ...],
    heading: str,
) -> list[str]:
    lines = [
        "",
        heading,
        "",
        "Step cap = floor(0.9 × 149,543 / tlog rows per step). GPU-hours at cap = step cap / "
        "steps per second / 3600.",
        "",
        "| arm | steps | elapsed (s) | steps/s | tlog rows/step | step cap | GPU-hours at cap |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in arms:
        summary = summaries[arm]
        lines.append(
            f"| {arm} | {summary.steps} | {summary.elapsed_s:.1f} | "
            f"{summary.steps_per_s:.3f} | {summary.rows_per_step:.2f} | "
            f"{summary.step_cap:,} | {summary.gpu_hours:.2f} |"
        )
    return lines


def _evaluation_lines(
    labels: ArmSummary,
    control: ArmSummary,
    *,
    metrics: EvaluationMetrics,
    arm_label: str,
    column_label: str,
    headings: EvaluationHeadings,
    rule_note: str,
) -> list[str]:
    window = LOSS_WINDOW_600
    start, end = window
    table_start, table_end = TABLE_WINDOW_600
    weight = metrics.weight
    paired = metrics.paired
    halves = metrics.halves
    sukun_mean = metrics.sukun_mean
    validity_pass = metrics.validity_pass
    mean_gap_pass = metrics.mean_gap_pass
    step_gap_pass = metrics.step_gap_pass
    rb_pass = metrics.rb_pass
    mean_g_ratio = metrics.mean_g_ratio
    max_g_ratio = metrics.max_g_ratio
    nonblank_gap = metrics.nonblank_gap
    nonblank_flag = metrics.nonblank_flag
    blank_gap = metrics.blank_gap
    control_by_step = {record["step"]: record for record in control.records}

    lines = [
        "",
        headings.validity,
        "",
        "Sukun CE is `label_ce_sukun`, the mean sukun-frame CE over logged rows that had "
        "sukun frames. First half = the first "
        f"{halves.first_rows} logged rows (steps {halves.first_steps[0]}–"
        f"{halves.first_steps[1]}); second half = the remaining {halves.second_rows} logged "
        f"rows (steps {halves.second_steps[0]}–{halves.second_steps[1]}).",
        "",
        "| window | logged rows | sukun CE (nats) | mean < 1.0 nat |",
        "|---|---:|---:|:---:|",
        f"| {start}–{end} | {labels.window.n_steps} | {_fmt(sukun_mean, 4)} | "
        f"{_verdict(validity_pass)} |",
        f"| first half {halves.first_steps[0]}–{halves.first_steps[1]} | "
        f"{halves.first_rows} | {_fmt(halves.first_mean, 4)} | — |",
        f"| second half {halves.second_steps[0]}–{halves.second_steps[1]} | "
        f"{halves.second_rows} | {_fmt(halves.second_mean, 4)} | — |",
        "",
        f"Validity rail (mean sukun CE < {VALIDITY_MAX_SUKUN_CE:.1f} nat): "
        f"{_verdict(validity_pass)}.",
        "",
        headings.rb,
        "",
        f"Gap = `{arm_label}` − `control` on the same logged step (`logit_loss`).",
        "",
        "| check | threshold | value | result |",
        "|---|---:|---:|:---:|",
        f"| mean paired KL gap over {start}–{end} ({paired.n_steps} steps) | "
        f"≤ {RB_MEAN_GAP_MAX:.2f} | {paired.mean:.4f} | {_verdict(mean_gap_pass)} |",
        f"| step-{paired.last_step} KL gap | ≤ {RB_STEP_GAP_MAX:.2f} | {paired.last:.4f} | "
        f"{_verdict(step_gap_pass)} |",
        f"| R-b (both) | — | — | {_verdict(rb_pass)} |",
        "",
        headings.reported,
        "",
        headings.ra,
        "",
        "`clipped` is `grad_norm_preclip > max_grad_norm`; metrics log every 10 steps.",
        "",
        "| arm | clipped logged steps (500–600) | logged steps | mean \\|g\\| | max \\|g\\| |",
        "|---|---:|---:|---:|---:|",
    ]
    for arm, summary in (("control", control), (arm_label, labels)):
        lines.append(
            f"| {arm} | {summary.window.clipped_steps} | {summary.window.n_steps} | "
            f"{_fmt(summary.window.mean_grad_norm, 3)} | "
            f"{_fmt(summary.window.max_grad_norm, 3)} |"
        )
    lines += [
        "",
        f"- \\|g\\| ratio, {arm_label} / control: mean {_fmt(mean_g_ratio, 3)}×, "
        f"max {_fmt(max_g_ratio, 3)}×.",
        "",
        headings.agreement,
        "",
        f"Gaps = {arm_label} − control in percentage points (mean over 500–600).",
        "",
        f"| metric | {arm_label} | control | gap (points) |",
        "|---|---:|---:|---:|",
        f"| non-blank agreement | {_fmt(labels.window.nonblank_agreement, 4)} | "
        f"{_fmt(control.window.nonblank_agreement, 4)} | {_fmt_signed(nonblank_gap)} |",
        f"| student blank ratio | {_fmt(labels.window.student_blank_ratio, 4)} | "
        f"{_fmt(control.window.student_blank_ratio, 4)} | {_fmt_signed(blank_gap)} |",
        f"| teacher blank ratio | {_fmt(labels.window.teacher_blank_ratio, 4)} | "
        f"{_fmt(control.window.teacher_blank_ratio, 4)} | "
        f"{_fmt_signed(metrics.teacher_blank_gap)} |",
        "",
        f"Flag (|non-blank agreement gap| > {NONBLANK_GAP_FLAG_POINTS:g} points): "
        f"{'YES' if nonblank_flag else 'NO'} "
        f"({_fmt(None if nonblank_gap is None else abs(nonblank_gap), 2)} points).",
        "",
        headings.rule,
        "",
        "Rule: mean KL (`logit_loss`) ÷ mean pooled label CE (`sukun_ce_loss`) over logged "
        f"timing steps {start}–{end}, rounded to 1 significant figure, clamped to [0.5, 5]. "
        f"{rule_note}",
        "",
        f"- mean KL over steps {start}–{end}: {weight.kl:.6f}",
        f"- mean pooled label CE over steps {start}–{end}: {weight.pooled_ce:.6f}",
        f"- unclamped ratio: {weight.ratio:.6f}",
        f"- 1 significant figure: {weight.one_sig_fig:g}",
        f"- clamped `label_ce_weight`: {weight.weight:g}",
        "",
        headings.table,
        "",
        "Control logs no label CE (`label_ce_*` are null), so per-term CE columns are "
        f"`{arm_label}` only. `|g|` is `grad_norm_preclip`; metrics log every 10 steps.",
        "",
        f"| step | {column_label} sub CE (frames) | {column_label} sukun CE (frames) | "
        f"{column_label} blank CE (frames) | {column_label} KL | control KL | "
        f"{column_label} kl_tlog | control kl_tlog | {column_label} \\|g\\| | "
        f"control \\|g\\| | {column_label} clipped | control clipped |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|:---:|",
    ]
    for record in labels.records:
        step = record["step"]
        if not table_start <= step <= table_end:
            continue
        other = control_by_step[step]
        cells = [
            str(step),
            _term_cell(TermCe(record.get("label_ce_sub"), record.get("label_frames_sub") or 0)),
            _term_cell(TermCe(record.get("label_ce_sukun"),
                              record.get("label_frames_sukun") or 0)),
            _term_cell(TermCe(record.get("label_ce_blank"),
                              record.get("label_frames_blank") or 0)),
            _fmt(record["logit_loss"], 4),
            _fmt(other["logit_loss"], 4),
            _fmt(record["kl_tlog"], 4),
            _fmt(other["kl_tlog"], 4),
            _fmt(record["grad_norm_preclip"], 3),
            _fmt(other["grad_norm_preclip"], 3),
            "yes" if record["clipped"] else "no",
            "yes" if other["clipped"] else "no",
        ]
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def render_readout_600(
    root: Path = ROOT_600, *, provisional: bool | None = None
) -> str:
    if provisional is None:
        provisional = _snapshot_provisional(root)
    window = LOSS_WINDOW_600
    start, end = window
    table_start, table_end = TABLE_WINDOW_600
    summaries = {
        "control": summarize_arm(
            root / "control",
            window,
            expected_arm="control",
            expected_label_ce_weight=None,
        ),
        "labels_sukun": summarize_arm(
            root / "labels_sukun",
            window,
            expected_arm="labels_sukun",
            expected_label_ce_weight=1.0,
        ),
    }
    for _, arm_name, weight, _ in WEIGHTED_EVALUATIONS:
        summaries[arm_name] = summarize_arm(
            root / arm_name,
            window,
            expected_arm="labels_sukun",
            expected_label_ce_weight=weight,
        )
    labels = summaries["labels_sukun"]
    control = summaries["control"]
    metrics_by_arm = {
        "labels_sukun": _evaluation_metrics(labels, control),
        **{
            arm_name: _evaluation_metrics(summaries[arm_name], control)
            for _, arm_name, _, _ in WEIGHTED_EVALUATIONS
        },
    }

    summary_rows = [
        "| weight | validity | mean gap | step-600 gap | R-b | agreement gap (points) "
        "| sukun CE |",
        "|---:|:---:|---:|---:|:---:|---:|---:|",
        f"| 1.0 | {_verdict(metrics_by_arm['labels_sukun'].validity_pass)} | "
        f"{metrics_by_arm['labels_sukun'].paired.mean:.4f} | "
        f"{metrics_by_arm['labels_sukun'].paired.last:.4f} | "
        f"{_verdict(metrics_by_arm['labels_sukun'].rb_pass)} | "
        f"{_fmt_signed(metrics_by_arm['labels_sukun'].nonblank_gap)} | "
        f"{_fmt(metrics_by_arm['labels_sukun'].sukun_mean, 4)} |",
    ]
    for _, arm_name, weight, _ in WEIGHTED_EVALUATIONS:
        metrics = metrics_by_arm[arm_name]
        summary_rows.append(
            f"| {weight:g} | {_verdict(metrics.validity_pass)} | "
            f"{metrics.paired.mean:.4f} | {metrics.paired.last:.4f} | "
            f"{_verdict(metrics.rb_pass)} | {_fmt_signed(metrics.nonblank_gap)} | "
            f"{_fmt(metrics.sukun_mean, 4)} |"
        )

    lines = [
        "# #346 600-step timing readout — 2026-12-18",
        "",
        *summary_rows,
        "",
        "Both arms ran the 600-step provisional timing on cuda-dev from main `af01e3ed` "
        "(`SUKUN_MARGIN = 8`), exit 0, and consumed the same `tlog.training.v2` schedule on "
        "the 149,543-row labelled walk. `labels_sukun` ran with provisional "
        "`label_ce_weight` 1.0. The committed run files are under `control/` and "
        "`labels_sukun/` (timing, config, provenance, metrics, frame manifest, consumed rows, "
        "log); no checkpoints or audio are committed. The 200-step readout "
        "(`2026-12-18/readout.md`) stays byte-identical; its `label_ce_weight` 0.5 is void "
        "because that window is saturated (decision 2026-12-18, item 6). A branch-4 "
        "re-timing of `labels_sukun` at provisional `label_ce_weight` 0.5 is committed under "
        "`labels_sukun_w05/` and evaluated in §8 against the same control run; the w=0.25 "
        "diagnostic is committed under `labels_sukun_w025/` and evaluated in §9.",
        "",
        "Regenerate this readout from the repository root with "
        "`(cd tools && python -m training.arm_timing_readout --snapshot 2026-12-18-600)`; "
        "`tools/training/test_arm_timing_readout.py` checks it reproduces from the committed "
        "records.",
        "",
        "## 1. Rules (decision 2026-12-18, item 3)",
        "",
        "**Window fixed now: logged steps 500–600.** No extension, no moving it afterwards.",
        "",
        "- **Validity:** mean sukun CE < 1.0 nat. Also report the first-half and second-half "
        "means.",
        "- **R-b (the only stop rail):** mean paired KL gap (labels_sukun − control) ≤ 0.05, "
        "and the step-600 gap ≤ 0.08.",
        "- **Reported only:** clipped count and |g| ratio (R-a), non-blank agreement gap, "
        "blank-ratio gap. A non-blank agreement gap > 3 points triggers an architect review "
        "before #345 signs.",
    ]
    lines += _rates_lines(summaries, ARMS, "## 2. Rates and step cap")
    lines += _evaluation_lines(
        labels,
        control,
        metrics=metrics_by_arm["labels_sukun"],
        arm_label="labels_sukun",
        column_label="labels",
        headings=EvaluationHeadings(
            validity=f"## 3. Validity: sukun CE over logged steps {start}–{end}",
            rb="## 4. R-b (the only stop rail): paired KL gap",
            reported="## 5. Reported only",
            ra="### R-a: clipping and |g|",
            agreement="### Agreement and blank ratio",
            rule="## 6. label_ce_weight (architect r13 rule) — reported only",
            table=f"## 7. Logged steps {table_start}–{table_end}: both arms",
        ),
        rule_note=(
            "Reported only. The 200-step readout's 0.5 is void (saturated window)."
        ),
    )
    for section, arm_name, weight, column_label in WEIGHTED_EVALUATIONS:
        lines += [
            "",
            f"## {section}. Evaluation at label_ce_weight {weight:g} "
            f"({arm_name}, same control run)",
            "",
            "Section 1 rules apply unchanged. Control is the same committed control run; "
            f"`{arm_name}` ran the 600-step provisional timing at `label_ce_weight` "
            f"{weight:g}.",
        ]
        lines += _rates_lines(
            summaries, ("control", arm_name),
            f"### {section}.1 Rates and step cap")
        lines += _evaluation_lines(
            summaries[arm_name],
            control,
            metrics=metrics_by_arm[arm_name],
            arm_label=arm_name,
            column_label=column_label,
            headings=EvaluationHeadings(
                validity=(
                    f"### {section}.2 Validity: sukun CE over logged steps {start}–{end}"
                ),
                rb=f"### {section}.3 R-b (the only stop rail): paired KL gap",
                reported=f"### {section}.4 Reported only",
                ra="#### R-a: clipping and |g|",
                agreement="#### Agreement and blank ratio",
                rule=(
                    f"### {section}.5 label_ce_weight (architect r13 rule) — reported only"
                ),
                table=(
                    f"### {section}.6 Logged steps {table_start}–{table_end}: "
                    f"{arm_name} against the same control"
                ),
            ),
            rule_note="Reported only.",
        )
    if not provisional:
        lines += [
            "",
            "## 10. Control haraka check (launch stop rail)",
            "",
            *haraka_lines(control.records),
        ]
    return "\n".join(lines) + "\n"


def _config_mechanics_digest(arm_dir: Path, config: dict) -> str:
    from training import arm_run

    record = {}
    for key in arm_run.TIMING_MECHANICS:
        if key not in config:
            raise ValueError(f"{arm_dir}: run_config.json records no {key}")
        value = config[key]
        if key == "augment" and isinstance(value, dict):
            value = value.get("version")
        if not isinstance(value, (int, float, str)) or isinstance(value, bool):
            raise ValueError(f"{arm_dir}: run_config.json has an invalid {key}")
        record[key] = value
    return arm_run.mechanics_digest(record)


def _launch_identity(root: Path) -> tuple[int, str]:
    """Validate the non-provisional control/labels_sukun 600-step pair; return seed, code_sha."""
    identities: dict[str, tuple[int, int, str, str]] = {}
    for arm in LAUNCH_ARMS:
        arm_dir = root / arm
        timing_path = arm_dir / "timing.json"
        config_path = arm_dir / "run_config.json"
        if not timing_path.is_file() or not config_path.is_file():
            raise ValueError(f"{arm_dir}: missing timing.json or run_config.json")
        timing = _load_json(timing_path)
        config = _load_json(config_path)
        if "provisional" in timing:
            raise ValueError(
                f"{arm_dir}: timing.json is provisional; the launch readout needs the "
                "non-provisional 600-step timings"
            )
        if timing.get("arm") != arm or config.get("arm") != arm:
            raise ValueError(
                f"{arm_dir}: expected arm {arm!r}, got timing.json "
                f"{timing.get('arm')!r} and run_config.json {config.get('arm')!r}"
            )
        steps = timing.get("steps")
        if (not isinstance(steps, int) or isinstance(steps, bool)
                or steps != LAUNCH_STEPS):
            raise ValueError(
                f"{arm_dir}: timing.json records {steps!r} steps, not the "
                f"{LAUNCH_STEPS} the launch readout needs"
            )
        config_steps = config.get("steps")
        if (not isinstance(config_steps, int) or isinstance(config_steps, bool)
                or config_steps <= 0):
            raise ValueError(f"{arm_dir}: run_config.json records no positive steps")
        seed = config.get("seed")
        if not isinstance(seed, int) or isinstance(seed, bool):
            raise ValueError(f"{arm_dir}: run_config.json records no seed")
        mechanics = timing.get("mechanics_sha256")
        if not isinstance(mechanics, str) or not mechanics:
            raise ValueError(f"{arm_dir}: timing.json records no mechanics_sha256")
        config_mechanics = _config_mechanics_digest(arm_dir, config)
        if config_mechanics != mechanics:
            raise ValueError(
                f"{arm_dir}: run_config.json mechanics digest {config_mechanics} disagrees "
                f"with timing.json mechanics_sha256 {mechanics}"
            )
        rate = timing.get("tlog_rows_per_step")
        if (not isinstance(rate, (int, float)) or isinstance(rate, bool)
                or not math.isfinite(rate) or rate <= 0):
            raise ValueError(
                f"{arm_dir}: timing.json records no positive finite tlog_rows_per_step: "
                f"{rate!r}"
            )
        try:
            consumed = _consumed_rows(arm_dir)
        except (OSError, EOFError) as error:
            raise ValueError(
                f"{arm_dir}: cannot read {_CONSUMED_LOG} consumed rows: {error}"
            ) from None
        consumed_rate = consumed / steps
        if not math.isclose(rate, consumed_rate, rel_tol=1e-9, abs_tol=1e-9):
            raise ValueError(
                f"{arm_dir}: timing.json tlog_rows_per_step {rate!r} disagrees with "
                f"{consumed} consumed rows over {steps} steps ({consumed_rate!r})"
            )
        code_sha = timing.get("code_sha")
        if not isinstance(code_sha, str) or not code_sha:
            raise ValueError(
                f"{arm_dir}: timing.json records no code_sha (the run's commit)"
            )
        identities[arm] = (seed, config_steps, mechanics, code_sha)
    control_id, labels_id = identities["control"], identities["labels_sukun"]
    for index, name in enumerate(("seed", "steps", "mechanics", "commit")):
        if control_id[index] != labels_id[index]:
            raise ValueError(
                f"the launch pair differs in {name}: control {control_id[index]!r} vs "
                f"labels_sukun {labels_id[index]!r}"
            )
    return control_id[0], control_id[3]


def render_launch_readout(root: Path) -> str:
    """Render the launch readout for a fresh non-provisional control/labels_sukun pair."""
    root = Path(root)
    seed, code_sha = _launch_identity(root)
    control = summarize_arm(
        root / "control", LOSS_WINDOW_600, expected_arm="control",
        expected_label_ce_weight=None, require_provisional=False)
    labels = summarize_arm(
        root / "labels_sukun", LOSS_WINDOW_600, expected_arm="labels_sukun",
        expected_label_ce_weight=LAUNCH_LABEL_CE_WEIGHT, require_provisional=False)
    window = LOSS_WINDOW_600
    start, end = window
    paired = paired_kl_gap(labels.records, control.records, window)
    haraka = haraka_check(control.records)
    sukun_mean = labels.window.terms["sukun"].mean
    validity_pass = sukun_mean is not None and sukun_mean < VALIDITY_MAX_SUKUN_CE
    mean_gap_pass = paired.mean <= RB_MEAN_GAP_MAX
    step_gap_pass = paired.last <= RB_STEP_GAP_MAX
    rb_pass = mean_gap_pass and step_gap_pass
    haraka_pass = haraka.verdict == "PASS"
    launch_steps = min(control.step_cap, labels.step_cap)
    gpu_hours = {
        arm: launch_steps / summary.steps_per_s / 3600
        for arm, summary in (("control", control), ("labels_sukun", labels))
    }
    gpu_pass = all(
        LAUNCH_GPU_HOURS_WINDOW[0] <= value <= LAUNCH_GPU_HOURS_WINDOW[1]
        for value in gpu_hours.values()
    )
    mean_g_ratio = _ratio(labels.window.mean_grad_norm, control.window.mean_grad_norm)
    max_g_ratio = _ratio(labels.window.max_grad_norm, control.window.max_grad_norm)
    nonblank = paired_nonblank_gap(labels.records, control.records, window)
    nonblank_gap = None if nonblank.gap is None else float(nonblank.gap)
    nonblank_flag = nonblank.flag
    blank_gap = _gap_points(
        labels.window.student_blank_ratio, control.window.student_blank_ratio)
    teacher_blank_gap = _gap_points(
        labels.window.teacher_blank_ratio, control.window.teacher_blank_ratio)

    lines = [
        "# #346 launch readout — 600-step non-provisional timing pair",
        "",
        f"Control (43-class, no labels) and labels_sukun (44-class, "
        f"`label_ce_weight` {LAUNCH_LABEL_CE_WEIGHT:g}), {LAUNCH_STEPS} timed steps each; "
        f"seed {seed}, commit `{code_sha}`.",
        "",
        "## 1. Rates and launch steps",
        "",
        "Step cap = floor(0.9 × 149,543 / tlog rows per step). Launch steps = min over arms.",
        "",
        "| arm | timed steps | elapsed (s) | steps/s | tlog rows/step | step cap | "
        "projected GPU-h |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in LAUNCH_ARMS:
        summary = control if arm == "control" else labels
        lines.append(
            f"| {arm} | {summary.steps} | {summary.elapsed_s:.1f} | "
            f"{summary.steps_per_s:.3f} | {summary.rows_per_step:.2f} | "
            f"{summary.step_cap:,} | {gpu_hours[arm]:.2f} |"
        )
    lines += [
        "",
        f"Launch steps = min({control.step_cap:,}, {labels.step_cap:,}) = "
        f"{launch_steps:,}.",
        f"Projected GPU-hours per arm at {launch_steps:,} steps: control "
        f"{gpu_hours['control']:.2f}, labels_sukun {gpu_hours['labels_sukun']:.2f}. "
        f"Budget {LAUNCH_GPU_HOURS_WINDOW[0]:g}–{LAUNCH_GPU_HOURS_WINDOW[1]:g} GPU-h per "
        f"arm: {_verdict(gpu_pass)}.",
        "",
        f"## 2. Validity: sukun CE over logged steps {start}–{end}",
        "",
        "| metric | value | threshold | result |",
        "|---|---:|---:|:---:|",
        f"| mean sukun CE (labels_sukun) | {_fmt(sukun_mean, 4)} | "
        f"< {VALIDITY_MAX_SUKUN_CE:.1f} nat | "
        f"{'NO DATA' if sukun_mean is None else _verdict(validity_pass)} |",
        "",
        "## 3. R-b (stop rail): paired KL gap",
        "",
        "Gap = `labels_sukun` − `control` on the same logged step (`logit_loss`).",
        "",
        "| check | threshold | value | result |",
        "|---|---:|---:|:---:|",
        f"| mean paired KL gap over {start}–{end} ({paired.n_steps} steps) | "
        f"≤ {RB_MEAN_GAP_MAX:.2f} | {paired.mean:.4f} | {_verdict(mean_gap_pass)} |",
        f"| step-{paired.last_step} KL gap | ≤ {RB_STEP_GAP_MAX:.2f} | "
        f"{paired.last:.4f} | {_verdict(step_gap_pass)} |",
        f"| R-b (both) | — | — | {_verdict(rb_pass)} |",
        "",
        "## 4. Haraka check (stop rail, control only)",
        "",
        *haraka_lines(control.records),
        "",
        "## 5. Reported only",
        "",
        "### R-a: clipping and |g|",
        "",
        "`clipped` is `grad_norm_preclip > max_grad_norm`; metrics log every 10 steps.",
        "",
        "| arm | clipped logged steps (500–600) | logged steps | mean \\|g\\| | max \\|g\\| |",
        "|---|---:|---:|---:|---:|",
    ]
    for arm, summary in (("control", control), ("labels_sukun", labels)):
        window_summary = summary.window
        lines.append(
            f"| {arm} | {window_summary.clipped_steps} | {window_summary.n_steps} | "
            f"{_fmt(window_summary.mean_grad_norm, 3)} | "
            f"{_fmt(window_summary.max_grad_norm, 3)} |"
        )
    review_incomplete = nonblank.gap is None
    if review_incomplete:
        flag = "NO DATA"
        review = (
            " — launch review incomplete: non-blank agreement is missing or invalid on at "
            "least one paired step in 500–600."
        )
    elif nonblank_flag:
        flag = "YES"
        review = " — architect review required before launch."
    else:
        flag = "NO"
        review = "."
    lines += [
        "",
        f"- \\|g\\| ratio, labels_sukun / control: mean {_fmt(mean_g_ratio, 3)}×, "
        f"max {_fmt(max_g_ratio, 3)}×.",
        "",
        "### Agreement and blank ratio",
        "",
        "Gaps = labels_sukun − control in percentage points (mean over 500–600).",
        "",
        "| metric | labels_sukun | control | gap (points) |",
        "|---|---:|---:|---:|",
        f"| non-blank agreement | {_fmt(labels.window.nonblank_agreement, 4)} | "
        f"{_fmt(control.window.nonblank_agreement, 4)} | {_fmt_signed(nonblank_gap)} |",
        f"| student blank ratio | {_fmt(labels.window.student_blank_ratio, 4)} | "
        f"{_fmt(control.window.student_blank_ratio, 4)} | {_fmt_signed(blank_gap)} |",
        f"| teacher blank ratio | {_fmt(labels.window.teacher_blank_ratio, 4)} | "
        f"{_fmt(control.window.teacher_blank_ratio, 4)} | {_fmt_signed(teacher_blank_gap)} |",
        "",
        f"Flag (|non-blank agreement gap| > {NONBLANK_GAP_FLAG_POINTS:g} points): {flag} "
        f"({_fmt(None if nonblank_gap is None else abs(nonblank_gap), 2)} points){review}",
        "",
        "## 6. Overall",
        "",
    ]
    failed = []
    if not validity_pass:
        failed.append("validity")
    if not rb_pass:
        failed.append("R-b")
    if not haraka_pass:
        failed.append("haraka check")
    if not gpu_pass:
        failed.append("GPU-hours budget")
    if failed and review_incomplete:
        lines.append(
            "Overall: FAIL — stop rail(s) failed: " + ", ".join(failed)
            + "; non-blank agreement review incomplete."
        )
    elif failed:
        lines.append("Overall: FAIL — stop rail(s) failed: " + ", ".join(failed) + ".")
    elif review_incomplete:
        lines.append(
            "Overall: FAIL — non-blank agreement review incomplete; launch not cleared."
        )
    else:
        lines.append("Overall: PASS — every stop rail passed.")
    return "\n".join(lines) + "\n"


def _snapshot_provisional(root: Path) -> bool:
    resolved = Path(root).resolve()
    for snapshot in SNAPSHOTS.values():
        if snapshot.root.resolve() == resolved:
            return snapshot.provisional
    return False


def render_readout(snapshot: Snapshot | Path = ROOT) -> str:
    if isinstance(snapshot, Snapshot):
        root, provisional = snapshot.root, snapshot.provisional
    else:
        root, provisional = Path(snapshot), _snapshot_provisional(Path(snapshot))
    resolved = root.resolve()
    if resolved == ROOT_600.resolve():
        return render_readout_600(root, provisional=provisional)
    if resolved != ROOT.resolve():
        if provisional:
            raise ValueError(f"unknown timing snapshot {snapshot}")
        return render_launch_readout(root)
    summaries = {arm: summarize_arm(root / arm) for arm in ARMS}
    labels = summaries["labels_sukun"]
    control = summaries["control"]
    weight = weight_rule(labels)
    trend = sukun_trend(labels.records)
    control_by_step = {record["step"]: record for record in control.records}
    start, end = LOSS_WINDOW

    lines = [
        "# #346 200-step timing readout — 2026-12-18",
        "",
        "Both arms ran the 200-step timing gate on cuda-dev from main `05ce6ff0`, exit 0, and "
        "consumed the same `tlog.training.v2` schedule on the 149,543-row labelled walk. "
        "`labels_sukun` ran with provisional `label_ce_weight` 1.0. The committed run files are "
        "under `control/` and `labels_sukun/` (timing, config, provenance, metrics, frame "
        "manifest, consumed rows, log); no checkpoints or audio are committed.",
        "",
        "Regenerate this readout from the repository root with "
        "`(cd tools && python -m training.arm_timing_readout)`; "
        "`tools/training/test_arm_timing_readout.py` checks it reproduces from the committed "
        "records.",
        "",
        "## 1. Rates and step cap",
        "",
        "Step cap = floor(0.9 × 149,543 / tlog rows per step). GPU-hours at cap = step cap / "
        "steps per second / 3600.",
        "",
        "| arm | steps | elapsed (s) | steps/s | tlog rows/step | step cap | GPU-hours at cap |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in ARMS:
        summary = summaries[arm]
        lines.append(
            f"| {arm} | {summary.steps} | {summary.elapsed_s:.1f} | "
            f"{summary.steps_per_s:.3f} | {summary.rows_per_step:.2f} | "
            f"{summary.step_cap:,} | {summary.gpu_hours:.2f} |"
        )

    lines += [
        "",
        "## 2. labels_sukun label CE and KL",
        "",
        "KL means are plain means over logged train-step rows (every 10 steps). "
        "Per-term label CE is the mean over logged rows that had frames of that kind, with the "
        "frame total over the window in parentheses; pooled CE is `sukun_ce_loss`, the "
        "frame-weighted label CE the objective optimises.",
        "",
        "### KL over logged steps",
        "",
        "| arm | window | logged rows | KL (logit_loss) | kl_tlog | kl_tadabur |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for arm in ARMS:
        summary = summaries[arm]
        for label, window in (("10–200", summary.all_logged), ("100–200", summary.window)):
            lines.append(
                f"| {arm} | {label} | {window.n_steps} | {window.logit_loss:.4f} | "
                f"{window.kl_tlog:.4f} | {window.kl_tadabur:.4f} |"
            )

    lines += [
        "",
        "### labels_sukun per-term label CE",
        "",
        "| window | sub CE (frames) | sukun CE (frames) | blank CE (frames) | pooled CE |",
        "|---|---:|---:|---:|---:|",
    ]
    for label, window in (("10–200", labels.all_logged), ("100–200", labels.window)):
        lines.append(
            f"| {label} | {_term_cell(window.terms['sub'])} | "
            f"{_term_cell(window.terms['sukun'])} | {_term_cell(window.terms['blank'])} | "
            f"{_fmt(window.pooled_ce, 4)} |"
        )

    lines += [
        "",
        f"### Logged steps {start}–{end}: labels_sukun next to control",
        "",
        "| step | labels sub CE (frames) | labels sukun CE (frames) | labels blank CE "
        "(frames) | labels KL | control KL | labels kl_tlog | control kl_tlog | "
        "labels \\|g\\| | clipped |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|",
    ]
    for record in labels.records:
        step = record["step"]
        if not start <= step <= end:
            continue
        other = control_by_step[step]
        cells = [
            str(step),
            _term_cell(TermCe(record.get("label_ce_sub"), record.get("label_frames_sub") or 0)),
            _term_cell(TermCe(record.get("label_ce_sukun"),
                              record.get("label_frames_sukun") or 0)),
            _term_cell(TermCe(record.get("label_ce_blank"),
                              record.get("label_frames_blank") or 0)),
            _fmt(record["logit_loss"], 4),
            _fmt(other["logit_loss"], 4),
            _fmt(record["kl_tlog"], 4),
            _fmt(other["kl_tlog"], 4),
            _fmt(record["grad_norm_preclip"], 3),
            "yes" if record["clipped"] else "no",
        ]
        lines.append("| " + " | ".join(cells) + " |")

    falling = "Yes" if trend["change"] < 0 else "No"
    lines += [
        "",
        f"Is sukun CE falling? {falling}. From step {trend['first_step']} to "
        f"{trend['last_step']}: {trend['first']:.4f} → {trend['last']:.4f} nats "
        f"({trend['change']:+.4f}, {trend['pct']:+.1f}%). In steps {start}–{end}: "
        f"{trend['window_first']:.4f} at step {trend['window_first_step']} → "
        f"{trend['window_last']:.4f} at step {trend['window_last_step']} "
        f"({trend['window_change']:+.4f}, {trend['window_pct']:+.1f}%); ordinary least-squares "
        f"slope over the {labels.window.n_steps} logged rows: {trend['window_slope']:+.4f} "
        "nats/step.",
        "",
        "## 3. label_ce_weight (architect r13 rule)",
        "",
        "Rule: mean KL (`logit_loss`) ÷ mean pooled label CE (`sukun_ce_loss`) over logged "
        "timing steps 100–200, rounded to 1 significant figure, clamped to [0.5, 5].",
        "",
        f"- mean KL over steps {start}–{end}: {weight.kl:.6f}",
        f"- mean pooled label CE over steps {start}–{end}: {weight.pooled_ce:.6f}",
        f"- unclamped ratio: {weight.ratio:.6f}",
        f"- 1 significant figure: {weight.one_sig_fig:g}",
        f"- clamped `label_ce_weight`: {weight.weight:g}",
        "",
        "## 4. Grad-norm clipping",
        "",
        "Metrics log every 10 steps. Counts and maxima below cover those logged steps only "
        f"(steps {labels.records[0]['step']}–{labels.records[-1]['step']}); `clipped` is "
        "`grad_norm_preclip > max_grad_norm`.",
        "",
        "| arm | max_grad_norm | clipped logged steps | logged steps | max logged \\|g\\| |",
        "|---|---:|---:|---:|---:|",
    ]
    for arm in ARMS:
        summary = summaries[arm]
        lines.append(
            f"| {arm} | {summary.max_grad_norm:g} | {summary.clipped_steps} | "
            f"{summary.logged_steps} | {summary.max_preclip_norm:.3f} |"
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Render the #346 timing readout from committed records")
    parser.add_argument(
        "--snapshot",
        choices=(*SNAPSHOTS, "all"),
        help="snapshot to render (default: all, or 2026-12-18 with --output)",
    )
    parser.add_argument("--output", type=Path,
                        help="where to write the readout (single snapshot only)")
    parser.add_argument("--launch", type=Path, metavar="ROOT",
                        help="render the launch readout from a fresh non-provisional "
                             "control + labels_sukun 600-step pair under ROOT")
    args = parser.parse_args(argv)
    if args.launch is not None:
        if args.snapshot is not None:
            parser.error("--launch cannot be combined with --snapshot")
        output = args.output or args.launch / "readout.md"
        output.write_text(render_launch_readout(args.launch), encoding="utf-8")
        return
    snapshot = args.snapshot
    if snapshot is None:
        snapshot = "2026-12-18" if args.output is not None else "all"
    if snapshot == "all":
        if args.output is not None:
            parser.error("--output needs a single --snapshot")
        for record in SNAPSHOTS.values():
            (record.root / "readout.md").write_text(
                render_readout(record), encoding="utf-8")
        return
    record = SNAPSHOTS[snapshot]
    output = args.output or record.root / "readout.md"
    output.write_text(render_readout(record), encoding="utf-8")


if __name__ == "__main__":
    main()
