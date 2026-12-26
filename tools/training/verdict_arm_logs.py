"""STILL_LEARNING and HARAKA_AGREEMENT from the arms' committed training logs (#348, PR 3b-i).

The logs are ``tools/training/arm_runs/<arm>/metrics.jsonl``, pinned by SHA-256 and read as
committed, unmodified files.  A logged row is a training row (it carries ``total``); evaluation
rows (no ``total``) are ignored.  Decimal tokens are decoded losslessly and the arithmetic is
exact on those decimals.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Iterable, Mapping
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

from training import freeze_guard

#: The SHA-256 of the two committed training logs.
LOG_SHA256 = {
    "control": "719759eecbd69974a248c93e074aef0e50f1eb918d6609f470bfdb9f499a6ad7",
    "labels_sukun": "70ded3e6dd7073d9808b8b0cb8c5d7b9fd9158d8ae3e212b8ce6e25483938a6a",
}
#: The training logs' line cadence (prereg §8).
LOG_EVERY = 10
#: Where the committed logs sit, relative to the repository root.
ARM_RUNS = Path("tools") / "training" / "arm_runs"

_HARAKA_KEYS = (
    "haraka_agreement_tlog",
    "haraka_wrong_tlog",
    "haraka_frames_tlog",
)
_NOTE = (
    "The signed pre-registration text names no window for HARAKA_AGREEMENT; the trend windows "
    "are the two still-learning windows, disclosed as an implementation choice."
)


def windows(registered_steps: int) -> tuple[tuple[int, int], tuple[int, int]]:
    """The two 1,500-step windows before the cooldown: early then late, both ``(lo, hi]``."""
    return (
        (registered_steps - 6000, registered_steps - 4500),
        (registered_steps - 4500, registered_steps - 3000),
    )


def _exact(value, label: str) -> Fraction:
    if isinstance(value, Decimal):
        if not value.is_finite():
            raise ValueError(f"{label} {value!r} is not finite")
        return Fraction(value)
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value)):
        raise ValueError(f"{label} {value!r} is not a finite number")
    return Fraction(str(value))


def _logged(rows: Iterable[Mapping]) -> dict[int, Mapping]:
    """The training rows (``total`` present) by step; evaluation rows are ignored."""
    logged: dict[int, Mapping] = {}
    for row in rows:
        if "total" not in row:
            continue
        step = row.get("step")
        if isinstance(step, bool) or not isinstance(step, int):
            raise ValueError(f"step {step!r} is not a logged integer step")
        if step in logged:
            raise ValueError(f"step {step} is logged twice")
        logged[step] = row
    return logged


def still_learning(rows: Iterable[Mapping], registered_steps: int,
                   log_every: int = LOG_EVERY) -> dict:
    """The unweighted ``kl_tlog`` means of the two windows, their drop, and the 5% test."""
    if isinstance(log_every, bool) or not isinstance(log_every, int) or log_every <= 0:
        raise ValueError(f"log_every {log_every!r} is not a positive integer")
    logged = _logged(rows)

    def window(lo: int, hi: int) -> tuple[dict, Fraction]:
        first = (lo // log_every + 1) * log_every
        steps = list(range(first, hi + 1, log_every))
        if not steps:
            raise ValueError(f"kl_tlog window ({lo}, {hi}] has no logged steps")
        values = []
        for step in steps:
            row = logged.get(step)
            if row is None:
                raise ValueError(f"missing logged row for step {step} in the kl_tlog window")
            if "kl_tlog" not in row:
                raise ValueError(f"step {step} carries no kl_tlog")
            values.append(_exact(row["kl_tlog"], f"step {step} kl_tlog"))
        mean = sum(values, Fraction(0)) / len(values)
        return {"window": [lo, hi], "rows": len(steps), "mean": float(mean)}, mean

    (early_lo, early_hi), (late_lo, late_hi) = windows(registered_steps)
    early, early_mean = window(early_lo, early_hi)
    late, late_mean = window(late_lo, late_hi)
    if early_mean == 0:
        raise ValueError("kl_tlog early mean is zero; relative drop is undefined")
    drop = (early_mean - late_mean) / early_mean
    return {
        "early": early,
        "late": late,
        "relative_drop": float(drop),
        "still_falling": drop >= Fraction(1, 20),
    }


def _share(value, step: int, key: str) -> Fraction:
    return _exact(value, f"haraka: step {step} {key}")


def _block(selected: list[tuple[int, Mapping]], window: list[int]) -> dict:
    frames_total = 0
    match_total = Fraction(0)
    different_total = Fraction(0)
    counted = 0
    for step, row in selected:
        for key in _HARAKA_KEYS:
            if key not in row:
                raise ValueError(f"haraka: step {step} is missing {key}")
        frames = row["haraka_frames_tlog"]
        if isinstance(frames, bool) or not isinstance(frames, int) or frames < 0:
            raise ValueError(
                f"haraka: step {step} haraka_frames_tlog {frames!r} is not a non-negative "
                f"integer")
        if frames == 0:
            continue
        match = _share(row["haraka_agreement_tlog"], step, "haraka_agreement_tlog")
        different = _share(row["haraka_wrong_tlog"], step, "haraka_wrong_tlog")
        frames_total += frames
        match_total += match * frames
        different_total += different * frames
        counted += 1
    if frames_total == 0:
        raise ValueError(f"haraka: window {window} has no haraka frames")
    return {
        "window": window,
        "rows": counted,
        "frames": frames_total,
        "match_share": float(match_total / frames_total),
        "different_share": float(different_total / frames_total),
    }


def haraka_agreement(rows: Iterable[Mapping], registered_steps: int) -> dict:
    """Frame-weighted haraka match and different-haraka shares: headline to S, plus trend."""
    logged = _logged(rows)
    ordered = sorted(logged.items())
    first = next(
        (index for index, (_, row) in enumerate(ordered)
         if all(key in row for key in _HARAKA_KEYS)),
        None,
    )
    if first is None:
        raise ValueError("haraka: no logged training row carries the haraka keys")
    start_step = ordered[first][0]
    headline_rows = [(step, row) for step, row in ordered
                     if start_step <= step <= registered_steps]
    if not headline_rows:
        raise ValueError("haraka: no logged training row up to the registered steps")
    headline = _block(headline_rows, [headline_rows[0][0], headline_rows[-1][0]])
    early_window, late_window = windows(registered_steps)
    trend = {}
    for name, (lo, hi) in (("early", early_window), ("late", late_window)):
        selected = [(step, row) for step, row in ordered
                    if start_step <= step and lo < step <= hi]
        trend[name] = _block(selected, [lo, hi])
    return {"headline": headline, "trend": trend, "note": _NOTE}


def arm_lines(record: Mapping) -> dict:
    """The ``STILL_LEARNING`` and ``HARAKA_AGREEMENT`` row values for the freeze's arms."""
    learning = {}
    agreement = {}
    for arm in LOG_SHA256:
        steps = record["keepers"][arm]["registered_steps"]
        rows = read_log(arm)
        learning[arm] = {
            "registered_steps": steps,
            **still_learning(rows, steps, LOG_EVERY),
        }
        agreement[arm] = {
            "registered_steps": steps,
            **haraka_agreement(rows, steps),
        }
    return {
        "STILL_LEARNING": {"arms": learning},
        "HARAKA_AGREEMENT": {"arms": agreement},
    }


def read_log(arm: str) -> list[dict]:
    """The arm's committed, unmodified ``metrics.jsonl`` at its pinned SHA-256."""
    relative = (ARM_RUNS / arm / "metrics.jsonl").as_posix()
    path = Path(freeze_guard.REPO_ROOT) / relative
    try:
        payload = freeze_guard._require_committed_document(path)
    except RuntimeError as error:
        raise ValueError(f"{relative}: {error}") from error
    digest = hashlib.sha256(payload).hexdigest()
    pin = LOG_SHA256[arm]
    if digest != pin:
        raise ValueError(f"{relative} sha256 {digest} does not match the pinned {pin}")
    rows = []
    try:
        text = payload.decode("utf-8")
    except UnicodeDecodeError as error:
        raise ValueError(f"{relative}: not UTF-8: {error}") from error
    for number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line, parse_float=Decimal))
        except json.JSONDecodeError as error:
            raise ValueError(f"{relative} line {number}: cannot parse JSON: {error}") from error
    return rows
