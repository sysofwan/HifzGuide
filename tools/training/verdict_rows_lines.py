"""PLANTS, PER_MARK and OP_CLASSES reported lines (#348, PR 3a)."""

from __future__ import annotations

import hashlib
from collections import Counter
from pathlib import Path

from tadabur import plant_v2
from tadabur import planted_edits_admission as admission

from training import freeze_guard
from training import verdict_lines
from training.verdict_grades import GradeKey
from training.verdict_rows_common import (
    HARAKAS,
    MODELS,
    SHIP_FLAG,
    _frozen_path,
    _gating,
    _group,
    _json,
    _rate,
)
from training.verdict_sites import FLAG_TASHKEEL_MODELS, SiteKey, Sites

PLANT_DIR = "tools/tadabur/plant_v2"


def _admitted_pairs(record: dict, load_input) -> list[str]:
    load_input("plant_pairs")
    directory = Path(freeze_guard.REPO_ROOT) / PLANT_DIR
    verdicts = directory / "verdicts.jsonl"
    blind = directory / "blind_check.jsonl"
    readout_path = directory / "readout.json"
    try:
        readout = _json(readout_path.read_bytes())
    except OSError as error:
        raise ValueError(f"plants: cannot read {readout_path}: {error}") from error
    expected_sha = readout.get("admission", {}).get("verdicts_sha256")
    try:
        actual_sha = hashlib.sha256(verdicts.read_bytes()).hexdigest()
    except OSError as error:
        raise ValueError(f"verdicts_sha256: cannot read {verdicts}: {error}") from error
    if expected_sha is None or actual_sha != expected_sha:
        raise ValueError(
            f"plants verdicts_sha256 {actual_sha} is not the readout's {expected_sha!r}"
        )
    sums = directory / "SHA256SUMS"
    try:
        sums_text = sums.read_text(encoding="utf-8")
    except OSError as error:
        raise ValueError(f"plants blind_check.jsonl SHA256SUMS cannot be read: {error}") from error
    entries = []
    for line in sums_text.splitlines():
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) != 2:
            raise ValueError(
                f"plants {sums.name} has a malformed entry for blind_check.jsonl: {line!r}"
            )
        if Path(parts[1]).name == blind.name:
            entries.append(parts[0])
    if len(entries) != 1:
        raise ValueError(
            f"plants {sums.name} must name blind_check.jsonl exactly once, got {len(entries)}"
        )
    try:
        digest = hashlib.sha256(blind.read_bytes()).hexdigest()
    except OSError as error:
        raise ValueError(f"plants blind_check.jsonl cannot be read: {error}") from error
    if digest != entries[0]:
        raise ValueError(
            f"plants blind_check.jsonl sha256 {digest} is not its SHA256SUMS {entries[0]}"
        )
    plants_path = _frozen_path(record, "plant_pairs")
    train = getattr(plant_v2, "TRAIN", "train")
    _, judged = admission.read_admission_and_judged(
        verdicts, blind, plants_path, train, plant_v2.SALT)
    pairs: dict[str, list] = {}
    for item in judged:
        pairs.setdefault(item.item["pair_id"], []).append(item)
    admitted = sorted(
        pair for pair, items in pairs.items()
        if all(item.answered and item.rejection() is None for item in items)
    )
    if len(admitted) != 7:
        raise ValueError(
            f"plants: the committed inputs admit {len(admitted)} pairs, not the 7 #379 pairs"
        )
    return admitted


def plants(sites: Sites, record: dict, load_input) -> dict:
    admitted = _admitted_pairs(record, load_input)
    expected = {(pair, role) for pair in admitted for role in ("plant", "decoy")}
    models = {}
    for model in MODELS:
        rows = sites.rows(SiteKey("plants", model, ""))
        ids = {(row["pair_id"], row["role"]) for row in rows}
        if ids != expected:
            raise ValueError(
                f"plants file for {model} does not hold both roles of exactly the admitted "
                f"pairs: extra={sorted(ids - expected)[:3]} missing={sorted(expected - ids)[:3]}"
            )
        by_pair: dict = {}
        for row in rows:
            by_pair.setdefault(row["pair_id"], {})[row["role"]] = row
        pairs = {}
        moved = 0
        for pair_id, sides in by_pair.items():
            plant, decoy = sides["plant"], sides["decoy"]
            plant_flagged = bool(plant["graded"] and plant["flagged"])
            decoy_flagged = bool(decoy["graded"] and decoy["flagged"])
            pairs[pair_id] = {
                "plant": {"flagged": plant_flagged, "margin": plant["margin"]},
                "decoy": {"flagged": decoy_flagged, "margin": decoy["margin"]},
                "margin_delta": plant["margin"] - decoy["margin"],
            }
            if plant_flagged and not decoy_flagged:
                moved += 1
        models[model] = {"pairs": pairs, "flag_moved": moved}
    return {"models": models}


def _validate_flag_tashkeel(grades, sites: Sites) -> dict:
    indexes = {}
    for model in FLAG_TASHKEEL_MODELS:
        grade_rows = grades.rows(
            GradeKey("fresh_confirm_1", model, "strict", SHIP_FLAG[model], "checks"))
        expected = {
            (row["key"], row["word"])
            for row in grade_rows
            if row["graded"] and row["flagged"] and "tashkeel" in row["causes"]
        }
        rows = sites.rows(SiteKey("flag_tashkeel", model, ""))
        ids = {(row["key"], row["word"]) for row in rows}
        if ids != expected:
            raise ValueError(
                f"flag_tashkeel file for {model} is not the model's flagged tashkeel words: "
                f"extra={sorted(ids - expected)[:3]} missing={sorted(expected - ids)[:3]}"
            )
        index = {}
        for row in rows:
            if not row["tashkeel_errors"]:
                raise ValueError(
                    f"flag_tashkeel row for {model} {row['key']} word {row['word']} has an "
                    f"empty error list"
                )
            index[(row["key"], row["word"])] = row["tashkeel_errors"]
        indexes[model] = index
    return indexes


def _op_class(row, flag_tashkeel: dict, model: str) -> str:
    causes = row["causes"]
    if "tashkeel" in causes:
        if row["swaps"]:
            return "sub_haraka"
        if row["drops"]:
            return "omit_haraka"
        errors = flag_tashkeel[model].get((row["key"], row["word"]), ())
        if any("sukun" in error[:2] for error in errors):
            return "sukun"
        return "other"
    return "sub_soft" if "soft_pair" in causes else "other"


def op_classes(grades, sites: Sites) -> dict:
    flag_tashkeel = _validate_flag_tashkeel(grades, sites)
    base_index = {
        (row["key"], row["word"]): row
        for row in verdict_lines._ship_rows(grades, "h448", "strict")
    }
    candidates = {}
    for arm in verdict_lines.ARMS:
        removed = dict.fromkeys(verdict_lines.OP_CLASSES, 0)
        added = dict.fromkeys(verdict_lines.OP_CLASSES, 0)
        for cand in verdict_lines._ship_rows(grades, arm, "strict"):
            base = base_index[(cand["key"], cand["word"])]
            if not (cand["graded"] and base["graded"]):
                continue
            if base["flagged"] and not cand["flagged"]:
                removed[_op_class(base, flag_tashkeel, "h448")] += 1
            elif cand["flagged"] and not base["flagged"]:
                added[_op_class(cand, flag_tashkeel, arm)] += 1
        candidates[arm] = {"removed": removed, "added": added}
    return {"candidates": candidates}


def _cell(rows, good_key, good):
    committed = [row for row in rows if row.get("committed") is not None]
    correct = [row for row in committed if row["committed"] == good]
    return {
        "slots": len(rows),
        "committed": len(committed),
        "commit_rate": _rate(len(committed), len(rows)),
        "correct": len(correct),
        "accuracy": _rate(len(correct), len(committed)),
    }


def per_mark(sites: Sites, grades, panel_heard, look_verdict_rows,
             sukun_cells=None) -> dict:
    confirm = {}
    for model in MODELS:
        stream = "checks_sukun_stripped" if model == "labels_sukun" else "checks"
        drop_rows = [
            row for row in _gating(grades, model, "strict", "off", stream)
            if row["graded"]
        ]
        haraka = {}
        for mark in HARAKAS:
            slots = sum(row["drop_slots"].get(mark, 0) for row in drop_rows)
            eligible = sum(row["slots"].get(mark, 0) for row in drop_rows)
            drops = sum(
                1 for row in drop_rows for drop in row["drops"] if drop[0] == mark
            )
            swaps = sum(
                1 for row in drop_rows for swap in row["swaps"] if swap[0] == mark
            )
            haraka[mark] = {
                "slots": slots,
                "commit_rate": None if slots == 0 else 1 - drops / slots,
                "accuracy": None if eligible == drops else 1 - swaps / (eligible - drops),
            }
        cells = (sukun_cells or {}).get(model, {})
        sukun = {
            case: cell for case, cell in cells.items() if case != "geminate"
        }
        shaddah = {}
        if "geminate" in cells:
            shaddah["geminate"] = cells["geminate"]
        confirm[model] = {"haraka": haraka, "sukun": sukun, "shaddah": shaddah}

    takes_value = {"correct_recitation": {}, "mistakes": {}}
    for model in MODELS:
        mid = [
            row for row in sites.rows(SiteKey("takes", model, ""))
            if row["stratum"] == "mid_word"
        ]
        correct = {}
        for mark, rows in _group(
            [row for row in mid if row["intent"] == "correct"],
            lambda row: row["prescribed"],
        ).items():
            committed = [row for row in rows if row["committed"] is not None]
            hits = [row for row in committed if row["committed"] == mark]
            correct[mark] = {
                "sites": len(rows),
                "committed": len(committed),
                "commit_rate": _rate(len(committed), len(rows)),
                "correct": len(hits),
                "accuracy": _rate(len(hits), len(committed)),
            }
        mistakes = {}
        for mark, rows in _group(
            [row for row in mid if row["intent"] == "drop"],
            lambda row: row["prescribed"],
        ).items():
            committed = [row for row in rows if row["committed"] is not None]
            mistakes[mark] = {
                "sites": len(rows),
                "committed": len(committed),
                "commit_rate": _rate(len(committed), len(rows)),
                "followed_text": sum(1 for row in rows if row["followed_text"]),
            }
        takes_value["correct_recitation"][model] = correct
        takes_value["mistakes"][model] = mistakes

    panel_value = {"correct_recitation": {}, "mistakes": {}}
    for model in MODELS:
        rows = [
            row for row in sites.rows(SiteKey("panel", model, ""))
            if panel_heard.get(row["site_id"]) != "unclear"
            and row["prescribed"] is not None
        ]
        right = [
            row for row in rows
            if panel_heard.get(row["site_id"]) == row["prescribed"]
        ]
        wrong = [
            row for row in rows
            if panel_heard.get(row["site_id"]) != row["prescribed"]
        ]
        for label, subset in (("correct_recitation", right), ("mistakes", wrong)):
            table = {}
            for mark, group in _group(subset, lambda row: row["prescribed"]).items():
                committed = [row for row in group if row["committed"] is not None]
                hits = [
                    row for row in committed
                    if row["committed"] == panel_heard.get(row["site_id"])
                ]
                table[mark] = {
                    "sites": len(group),
                    "committed": len(committed),
                    "commit_rate": _rate(len(committed), len(group)),
                    "correct": len(hits),
                    "accuracy": _rate(len(hits), len(committed)),
                }
            panel_value[label][model] = table

    kinds: Counter = Counter()
    for row in look_verdict_rows:
        if row["verdict"] == "mistake":
            for kind in row["kinds"]:
                kinds[kind] += 1

    return {
        "confirm_1": {"correct_recitation": confirm},
        "takes": takes_value,
        "panel": panel_value,
        "mistakes_381": {
            "kinds": dict(kinds),
            "per_mark": "not available: #381 verdicts record no heard mark",
        },
    }
