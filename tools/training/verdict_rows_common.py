"""Shared constants and helpers for the clean-tlog verdict readout's site rows (#348, PR 3a)."""

from __future__ import annotations

import gzip
import json
import math
from pathlib import Path

from training import freeze_guard
from training import verdict_stats
from training.verdict_grades import GradeKey

CONFIRM_1 = "fresh_confirm_1"
MODELS = ("base", "h448", "control", "labels_sukun")
ARMS = ("control", "labels_sukun")
DIAL_MODELS = ("h448", "control", "labels_sukun")
HARAKAS = ("fatha", "damma", "kasra")
SHIP_FLAG = {"base": "off", "h448": "off", "control": "off", "labels_sukun": "on"}


def _maybe_gunzip(payload: bytes) -> bytes:
    return gzip.decompress(payload) if payload[:2] == b"\x1f\x8b" else payload


def _jsonl(payload: bytes) -> list[dict]:
    return [
        json.loads(line)
        for line in _maybe_gunzip(payload).decode("utf-8").splitlines()
        if line.strip()
    ]


def _json(payload: bytes) -> dict:
    return json.loads(_maybe_gunzip(payload).decode("utf-8"))


def _frozen_path(record: dict, name: str) -> Path:
    """The path of a frozen input, as the freeze record names it in this checkout."""
    return Path(freeze_guard.REPO_ROOT) / record["inputs"][name]["path"]


def _by_cluster(rows, value, field="cluster") -> dict:
    totals: dict = {}
    for row in rows:
        cluster = row[field]
        totals[cluster] = totals.get(cluster, 0.0) + value(row)
    return totals


def _interval(point, replicates) -> dict:
    lower, upper = verdict_stats.bounds(replicates)
    undefined = point is None or (isinstance(point, float) and math.isnan(point))
    return {
        "point": None if undefined else float(point),
        "lower": float(lower),
        "upper": float(upper),
    }


def _rate(num: int, den: int):
    return None if den == 0 else num / den


def _caught(row, tau=None) -> float:
    if not (row["graded"] and row["flagged"]):
        return 0.0
    if tau is not None and not row["margin"] > tau:
        return 0.0
    return 1.0


def _group(rows, key) -> dict:
    out: dict = {}
    for row in rows:
        out.setdefault(key(row), []).append(row)
    return out


def _gating(grades, model, scoring, flag=None, stream="checks"):
    flag = SHIP_FLAG[model] if flag is None else flag
    rows = grades.rows(GradeKey(CONFIRM_1, model, scoring, flag, stream))
    return [row for row in rows if row["gating"]]


def _finite(node):
    """Strict-JSON form: a non-finite float (an unbounded end) becomes ``None``."""
    if isinstance(node, dict):
        return {key: _finite(value) for key, value in node.items()}
    if isinstance(node, list):
        return [_finite(value) for value in node]
    if isinstance(node, float) and not math.isfinite(node):
        return None
    return node
