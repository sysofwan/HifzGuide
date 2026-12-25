"""PLANTS and PER_MARK reported lines (#348, PR 3a)."""

from __future__ import annotations

from collections import Counter

from training.verdict_rows_common import HARAKAS, MODELS, _gating, _group, _rate
from training.verdict_sites import SiteKey, Sites


def plants(sites: Sites) -> dict:
    models = {}
    for model in MODELS:
        by_pair: dict = {}
        for row in sites.rows(SiteKey("plants", model, "")):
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


def _sukun_line(rows, good):
    committed = [row for row in rows if row["committed"] is not None]
    correct = [row for row in committed if row["committed"] == good]
    return {
        "slots": len(rows),
        "committed": len(committed),
        "commit_rate": _rate(len(committed), len(rows)),
        "correct": len(correct),
        "accuracy": _rate(len(correct), len(committed)),
    }


def per_mark(sites: Sites, grades, panel_heard, look_verdict_rows) -> dict:
    confirm = {}
    for model in MODELS:
        stream = "checks_sukun_stripped" if model == "labels_sukun" else "checks"
        drop_rows = [row for row in _gating(
            grades, model, "strict", "off", stream
        ) if row["graded"]]
        haraka = {}
        for mark in HARAKAS:
            slots = sum(row["drop_slots"].get(mark, 0) for row in drop_rows)
            drops = sum(
                1 for row in drop_rows for drop in row["drops"] if drop[0] == mark
            )
            swaps = sum(
                1 for row in drop_rows for swap in row["swaps"] if swap[0] == mark
            )
            haraka[mark] = {
                "slots": slots,
                "commit_rate": None if slots == 0 else 1 - drops / slots,
                "accuracy": None if slots == drops else 1 - swaps / (slots - drops),
            }

        slots_rows = sites.rows(SiteKey("sukun_slots", model, ""))
        sukun = {
            case: _sukun_line(rows, "sukun")
            for case, rows in _group(
                [row for row in slots_rows if row["case"] != "geminate"],
                lambda row: row["case"],
            ).items()
        }
        geminate = [row for row in slots_rows if row["case"] == "geminate"]
        confirm[model] = {
            "haraka": haraka,
            "sukun": sukun,
            "shaddah": {"geminate": _sukun_line(geminate, "held")},
        }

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
