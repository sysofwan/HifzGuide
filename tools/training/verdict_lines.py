"""The clean-tlog reported lines computable from the grade files alone (#348, PR 3a).

PER_PAIR, OP_CLASSES and CONFIRM_1_FRAME read only fresh.confirm.1 grade rows, so they are
computed in every run, with or without ``sites.json``. The site-backed reported lines live in
``training.verdict_site_rows``.
"""

from __future__ import annotations

import math

from tadabur import truth_sites

from training import verdict_stats
from training.verdict_grades import GradeKey

CONFIRM_1 = "fresh_confirm_1"
MODELS = ("base", "h448", "control", "labels_sukun")
ARMS = ("control", "labels_sukun")
HARAKAS = ("fatha", "damma", "kasra")
SHIP_FLAG = {"base": "off", "h448": "off", "control": "off", "labels_sukun": "on"}
OP_CLASSES = ("sub_haraka", "sub_soft", "omit_haraka", "sukun", "other")


def _gating(rows) -> list[dict]:
    return [row for row in rows if row["gating"]]


def _by_cluster(rows, value) -> dict:
    totals: dict = {}
    for row in rows:
        cluster = row["cluster"]
        totals[cluster] = totals.get(cluster, 0.0) + value(row)
    return totals


def _cluster_interval(draw, rows, event, denominator, scale=1000.0) -> dict:
    graded = [row for row in rows if row["graded"]]
    num = _by_cluster(graded, event)
    den = _by_cluster(graded, denominator)
    total = sum(den.values())
    if total == 0:
        return {"point": None}
    point = scale * sum(num.values()) / total
    replicates = scale * draw.ratios(num, den)
    lower, upper = verdict_stats.bounds(replicates)
    return {
        "point": None if math.isnan(point) else float(point),
        "lower": float(lower),
        "upper": float(upper),
    }


def _ship_rows(grades, model, scoring):
    return _gating(grades.rows(
        GradeKey(CONFIRM_1, model, scoring, SHIP_FLAG[model], "checks")
    ))


def _directed_pairs() -> list[tuple[str, str]]:
    directed = set()
    for label in truth_sites.TARGET_PAIRS:
        left, right = label.split("↔")
        directed.add((left, right))
        directed.add((right, left))
    return sorted(directed)


def _per_pair(grades, draw) -> dict:
    models = {}
    directed = _directed_pairs()
    for model in MODELS:
        models[model] = {}
        for scoring in ("strict", "shipped_default"):
            rows = _ship_rows(grades, model, scoring)
            pairs = {
                f"{a}→{b}": _cluster_interval(
                    draw, rows,
                    lambda row, a=a, b=b: float([a, b] in row["pairs"]),
                    lambda row, a=a: float(row["letters"].get(a, 0) > 0),
                )
                for a, b in directed
            }
            swaps = {
                f"{a}→{b}": _cluster_interval(
                    draw, rows,
                    lambda row, a=a, b=b: float(
                        sum(1 for swap in row["swaps"] if swap[:2] == [a, b])
                    ),
                    lambda row, a=a: float(row["slots"].get(a, 0)),
                )
                for a in HARAKAS for b in HARAKAS if a != b
            }
            shown = {
                "flagged": sum(1 for row in rows if row["graded"] and row["flagged"]),
                "graded": sum(1 for row in rows if row["graded"]),
            }
            models[model][scoring] = {"pairs": pairs, "swaps": swaps, "shown": shown}
    return {"models": models}


def _op_class(row) -> str:
    causes = row["causes"]
    if "tashkeel" in causes:
        return "sub_haraka" if row["swaps"] else "omit_haraka" if row["drops"] else "sukun"
    return "sub_soft" if "soft_pair" in causes else "other"


def _op_classes(grades) -> dict:
    candidate_base = _ship_rows(grades, "h448", "strict")
    index = {(row["key"], row["word"]): row for row in candidate_base}
    candidates = {}
    for arm in ARMS:
        removed = dict.fromkeys(OP_CLASSES, 0)
        added = dict.fromkeys(OP_CLASSES, 0)
        for cand in _ship_rows(grades, arm, "strict"):
            base = index[(cand["key"], cand["word"])]
            if not (cand["graded"] and base["graded"]):
                continue
            if base["flagged"] and not cand["flagged"]:
                removed[_op_class(base)] += 1
            elif cand["flagged"] and not base["flagged"]:
                added[_op_class(cand)] += 1
        candidates[arm] = {"removed": removed, "added": added}
    return {"candidates": candidates}


def _confirm_1_frame(grades) -> dict:
    models = {}
    for model in MODELS:
        rows = grades.rows(
            GradeKey(CONFIRM_1, model, "strict", SHIP_FLAG[model], "checks")
        )
        frame = [row for row in rows if not row["gating"] and row["graded"]]
        flagged = sum(1 for row in frame if row["flagged"])
        models[model] = {
            "words": len(frame),
            "flagged": flagged,
            "per_1000_words": (1000.0 * flagged / len(frame)) if frame else None,
        }
    return {"models": models}


def reported_lines(grades, draw) -> dict:
    """PER_PAIR, OP_CLASSES and CONFIRM_1_FRAME from the grade rows and one SetDraw."""
    return {
        "PER_PAIR": _per_pair(grades, draw),
        "OP_CLASSES": _op_classes(grades),
        "CONFIRM_1_FRAME": _confirm_1_frame(grades),
    }
