"""G1 and its two cells: TASHKEEL_CELL and NONE_STRATUM (#348, PR 3a)."""

from __future__ import annotations

import math

from training import verdict_stats
from training.verdict_rows_common import ARMS, DIAL_MODELS, MODELS, _caught, _interval
from training.verdict_sites import SiteKey, Sites

TASHKEEL_STRATUM = ("base_flagged:tashkeel",)
NONE_STRATUM = ("none",)


def _look_words(sites: Sites, model: str) -> dict:
    rows = sites.rows(SiteKey("look_words", model, ""))
    return {(row["key"], row["word"]): row for row in rows}


def _retention_terms(key_rows, verdicts, words, strata, tau=None):
    num: dict = {}
    den: dict = {}
    for row in key_rows:
        if row["stratum"] not in strata or row["id"] not in verdicts:
            continue
        mistake = 1.0 if verdicts[row["id"]] == "mistake" else 0.0
        weight = float(row["weight"]) * mistake
        den[row["id"]] = weight
        num[row["id"]] = weight * _caught(words[(row["key"], row["word"])], tau)
    return num, den


def values(key_rows, verdicts, record, sites) -> dict:
    keys = {(row["key"], row["word"]) for row in key_rows}
    word_maps = {model: _look_words(sites, model) for model in MODELS}
    for model in MODELS:
        missing = keys - set(word_maps[model])
        if missing:
            raise ValueError(
                f"look_words file for {model} is missing key word {sorted(missing)[0]!r}"
            )

    cells: dict = {}
    for row in key_rows:
        if row["id"] in verdicts:
            cells.setdefault(row["stratum"], []).append(row["id"])
    draw = verdict_stats.UnitDraw({cell: sorted(ids) for cell, ids in cells.items()})

    g1_strata = tuple(f"base_flagged:{cell}" for cell in record["g1"]["cells"])
    margin_pts = record["g1"]["margin_pts"]

    def difference(strata, model, tau=None):
        cand_num, cand_den = _retention_terms(key_rows, verdicts, word_maps[model], strata, tau)
        base_num, base_den = _retention_terms(key_rows, verdicts, word_maps["h448"], strata)
        cand_total = sum(cand_den.values())
        base_total = sum(base_den.values())
        if cand_total == 0 or base_total == 0:
            point = math.nan
        else:
            point = 100.0 * (
                sum(cand_num.values()) / cand_total
                - sum(base_num.values()) / base_total
            )
        replicates = 100.0 * (
            draw.ratios(cand_num, cand_den) - draw.ratios(base_num, base_den)
        )
        return _interval(point, replicates)

    def g1_result(interval):
        interval["margin_pts"] = margin_pts
        interval["verdict"] = (
            "pass"
            if interval["point"] is not None and interval["lower"] >= margin_pts
            else "fail"
        )
        return interval

    candidates = {arm: g1_result(difference(g1_strata, arm)) for arm in ARMS}
    dial = {}
    for model in DIAL_MODELS:
        dial[model] = {}
        for tau in record["tau"]["values"]:
            dial[model][str(tau)] = g1_result(difference(g1_strata, model, tau))

    models = {}
    for model in MODELS:
        num, den = _retention_terms(key_rows, verdicts, word_maps[model], g1_strata)
        total = sum(den.values())
        mistakes = [ident for ident, weight in den.items() if weight > 0]
        models[model] = {
            "retention_pts": (None if total == 0 else 100.0 * sum(num.values()) / total),
            "mistakes": len(mistakes),
            "caught": sum(1 for ident in mistakes if num[ident] > 0),
        }

    values = {
        "G1": {"candidates": candidates, "dial": dial, "models": models},
    }

    for row_id, strata in (("TASHKEEL_CELL", TASHKEEL_STRATUM),
                           ("NONE_STRATUM", NONE_STRATUM)):
        cell_candidates = {
            arm: difference(strata, arm) for arm in ARMS
        } if row_id == "TASHKEEL_CELL" else None
        cell_models = {}
        for model in MODELS:
            answered = [
                row for row in key_rows
                if row["stratum"] in strata and row["id"] in verdicts
            ]
            mistakes = [row for row in answered if verdicts[row["id"]] == "mistake"]
            cell_models[model] = {
                "answered": len(answered),
                "mistakes": len(mistakes),
                "caught": sum(
                    1 for row in mistakes if _caught(word_maps[model][(row["key"], row["word"])])
                ),
            }
        if row_id == "TASHKEEL_CELL":
            values[row_id] = {"candidates": cell_candidates, "models": cell_models}
        else:
            values[row_id] = {"models": cell_models}
    return values


def catch_lines(key_rows, verdict_rows, record, sites) -> dict:
    """PER_PAIR's catch side (R1.8): the owner's mistake kind caught, per model and scoring."""
    verdict_by_id = {row["id"]: row for row in verdict_rows}
    cells: dict = {}
    for row in key_rows:
        if row["id"] in verdict_by_id:
            cells.setdefault(row["stratum"], []).append(row["id"])
    draw = verdict_stats.UnitDraw({cell: sorted(ids) for cell, ids in cells.items()})
    g1_strata = tuple(f"base_flagged:{cell}" for cell in record["g1"]["cells"])
    word_maps = {model: _look_words(sites, model) for model in MODELS}
    out = {}
    for model in MODELS:
        words = word_maps[model]
        out[model] = {}
        for kind in ("letter", "haraka"):
            out[model][kind] = {}
            for scoring, flag in (("strict", "flagged"), ("shipped_default", "flagged_balanced")):
                num: dict = {}
                den: dict = {}
                for row in key_rows:
                    if row["stratum"] not in g1_strata:
                        continue
                    verdict_row = verdict_by_id.get(row["id"])
                    if verdict_row is None or verdict_row["verdict"] != "mistake":
                        continue
                    if kind not in verdict_row.get("kinds", ()):
                        continue
                    word = words[(row["key"], row["word"])]
                    weight = float(row["weight"])
                    den[row["id"]] = weight
                    num[row["id"]] = weight * float(word["graded"] and word[flag])
                total = sum(den.values())
                point = None if total == 0 else 100.0 * sum(num.values()) / total
                replicates = 100.0 * draw.ratios(num, den)
                interval = _interval(point, replicates)
                out[model][kind][scoring] = {
                    "mistakes": len(den),
                    "caught": sum(1 for ident in den if num[ident] > 0),
                    "rate_pts": interval["point"],
                    "lower": interval["lower"],
                    "upper": interval["upper"],
                }
    return out
