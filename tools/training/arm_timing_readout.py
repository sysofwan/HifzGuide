"""Read out the #346 200-step timing runs from their committed records.

Usage::

    python -m training.arm_timing_readout [--root DIR] [--output FILE]

Reads ``arm_timing/<date>/<arm>/`` (``timing.json``, ``run_config.json``,
``metrics.jsonl`` and ``tlog_consumed.jsonl.gz``) and writes ``readout.md`` beside them.
Every number in the readout is recomputed from those committed records.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).parent / "arm_timing" / "2026-12-18"
ARMS = ("control", "labels_sukun")
LABELLED_WALK_ROWS = 149_543
WALK_MARGIN = 0.9
LOSS_WINDOW = (100, 200)
WEIGHT_CLAMP = (0.5, 5.0)
LABEL_KINDS = ("sub", "sukun", "blank")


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
    records: list[dict]


@dataclass(frozen=True)
class WeightRule:
    kl: float
    pooled_ce: float
    ratio: float
    one_sig_fig: float
    weight: float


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
    with gzip.open(arm_dir / "tlog_consumed.jsonl.gz", "rt", encoding="utf-8") as handle:
        return sum(1 for line in handle if line.strip())


def _mean(records: list[dict], key: str) -> float | None:
    values = [record[key] for record in records if record.get(key) is not None]
    return sum(values) / len(values) if values else None


def _term_ce(records: list[dict], kind: str) -> TermCe:
    ce_key = f"label_ce_{kind}"
    frame_key = f"label_frames_{kind}"
    values = [record[ce_key] for record in records if record.get(ce_key) is not None]
    frames = sum(record.get(frame_key) or 0 for record in records)
    return TermCe(mean=sum(values) / len(values) if values else None, frames=frames)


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
    )


def summarize_arm(arm_dir: Path) -> ArmSummary:
    timing = _load_json(arm_dir / "timing.json")
    config = _load_json(arm_dir / "run_config.json")
    records = _load_records(arm_dir)
    steps = timing["steps"]
    elapsed_s = timing["elapsed_s"]
    steps_per_s = steps / elapsed_s
    rows_per_step = _consumed_rows(arm_dir) / steps
    step_cap = math.floor(WALK_MARGIN * LABELLED_WALK_ROWS / rows_per_step)
    start, end = LOSS_WINDOW
    in_window = [record for record in records if start <= record["step"] <= end]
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
        records=records,
    )


def weight_rule(summary: ArmSummary) -> WeightRule:
    pooled_ce = summary.window.pooled_ce
    if pooled_ce is None or pooled_ce <= 0:
        raise ValueError(f"the {summary.arm} arm logged no pooled label CE in {LOSS_WINDOW}")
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


def sukun_trend(records: list[dict]) -> dict:
    values = [
        (record["step"], record["label_ce_sukun"])
        for record in records
        if record.get("label_ce_sukun") is not None
    ]
    start, end = LOSS_WINDOW
    window = [(step, value) for step, value in values if start <= step <= end]
    xs = [step for step, _ in window]
    ys = [value for _, value in window]
    mean_x = sum(xs) / len(xs)
    mean_y = sum(ys) / len(ys)
    slope = sum((x - mean_x) * (y - mean_y) for x, y in window) / sum(
        (x - mean_x) ** 2 for x in xs
    )
    first_step, first = values[0]
    last_step, last = values[-1]
    window_first_step, window_first = window[0]
    window_last_step, window_last = window[-1]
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


def render_readout(root: Path = ROOT) -> str:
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
        "Regenerate this readout with `python -m training.arm_timing_readout`; "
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
    parser.add_argument("--root", type=Path, default=ROOT,
                        help="the arm_timing date directory holding control/ and labels_sukun/")
    parser.add_argument("--output", type=Path,
                        help="where to write the readout (default: ROOT/readout.md)")
    args = parser.parse_args(argv)
    output = args.output or args.root / "readout.md"
    output.write_text(render_readout(args.root), encoding="utf-8")


if __name__ == "__main__":
    main()
