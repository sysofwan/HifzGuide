"""S1, S2, S3 and TAU_S_REPORTED, read from the panel and sukun_slots site files (#348)."""

from __future__ import annotations

import math

from training import counterfactual_eval
from training.verdict_rows_common import (
    HARAKAS,
    MODELS,
    _by_cluster,
    _gating,
    _interval,
)
from training.verdict_sites import SiteKey, Sites

S3_MARGIN_PTS = 5.0


def _s3_terms(rows):
    pool = [row for row in rows if row["s3_slot"] and row["base_heard"] is None]
    seen = [row for row in pool if row["seen"]]
    unseen = [row for row in pool if not row["seen"]]
    return seen, unseen


def _s3_statistic(draw, rows):
    seen, unseen = _s3_terms(rows)

    def sums(group, event):
        totals: dict = {}
        for row in group:
            totals[row["surah"]] = totals.get(row["surah"], 0.0) + event(row)
        return totals

    hit = lambda row: float(row["committed"] == "sukun")  # noqa: E731
    one = lambda row: 1.0  # noqa: E731
    seen_num, seen_den = sums(seen, hit), sums(seen, one)
    unseen_num, unseen_den = sums(unseen, hit), sums(unseen, one)
    seen_rate = sum(seen_num.values()) / len(seen) if seen else math.nan
    unseen_rate = sum(unseen_num.values()) / len(unseen) if unseen else math.nan
    point = 100.0 * (seen_rate - unseen_rate)
    replicates = 100.0 * (
        draw.ratios(seen_num, seen_den) - draw.ratios(unseen_num, unseen_den)
    )
    return {
        "point": point,
        "replicates": replicates,
        "seen_slots": len(seen),
        "unseen_slots": len(unseen),
        "seen_rate_pts": 100.0 * seen_rate,
        "unseen_rate_pts": 100.0 * unseen_rate,
    }


def values(record, sites: Sites, grades, draw, panel_draw, heard) -> dict:
    panel = {
        model: {
            row["site_id"]: row
            for row in sites.rows(SiteKey("panel", model, ""))
        }
        for model in MODELS
    }
    population = sorted(
        item["item_id"] for item in panel_draw["items"]
        if heard.get(item["item_id"]) in HARAKAS
        and (panel["base"][item["item_id"]]["harness_dropped"]
             or panel["h448"][item["item_id"]]["harness_dropped"])
    )
    if len(population) != record["s1"]["population_n"]:
        raise ValueError(
            f"s1 population_n {record['s1']['population_n']!r} is not the panel's "
            f"{len(population)} items"
        )
    weights = {
        item["item_id"]: panel_draw["strata"][item["strata"][0]]["weight"]
        for item in panel_draw["items"]
    }

    def s1_count(panel_rows):
        return sum(
            1 for site in population
            if panel_rows[site]["harness_heard_at_site"] == "sukun"
        )

    hits = [
        site for site in population
        if panel["labels_sukun"][site]["harness_heard_at_site"] == "sukun"
    ]
    count = len(hits)
    ceiling = record["s1"]["ceiling_items"]
    demoted = bool(record["s1"]["demoted"])
    total_weight = sum(weights[site] for site in population)
    s1_candidate = {
        "count": count,
        "population_n": len(population),
        "ceiling_items": ceiling,
        "demoted": demoted,
        "verdict": (
            "reported" if demoted else ("pass" if count <= ceiling else "fail")
        ),
        "ht_weighted_rate": (
            None if total_weight == 0
            else sum(weights[site] for site in hits) / total_weight
        ),
        "wilson": list(counterfactual_eval.wilson_interval(count, len(population))),
    }

    slot_rows = {
        model: sites.rows(SiteKey("sukun_slots", model, "")) for model in MODELS
    }
    slot_index = {
        model: {(row["key"], row["word"]): row for row in slot_rows[model]}
        for model in MODELS
    }
    reference_keys = set(slot_index["h448"])
    for model in MODELS:
        if set(slot_index[model]) != reference_keys:
            raise ValueError(
                f"sukun_slots files disagree on their slot keys: {model}"
            )
        for ident, row in slot_index[model].items():
            if row["base_heard"] != slot_index["h448"][ident]["base_heard"]:
                raise ValueError(
                    f"sukun_slots files disagree on base_heard for {ident}: {model}"
                )

    s3 = _s3_statistic(draw, slot_rows["labels_sukun"])
    s3_interval = _interval(s3["point"], s3["replicates"])
    s3_demoted = bool(record["s3"]["demoted"])
    s3_interval.update({
        "seen_slots": s3["seen_slots"],
        "unseen_slots": s3["unseen_slots"],
        "seen_rate_pts": s3["seen_rate_pts"],
        "unseen_rate_pts": s3["unseen_rate_pts"],
        "margin_pts": S3_MARGIN_PTS,
        "demoted": s3_demoted,
    })
    if s3_demoted:
        s3_interval["verdict"] = "reported"
    else:
        s3_interval["verdict"] = (
            "pass"
            if s3["point"] is not None and not math.isnan(s3["point"])
            and s3["point"] <= S3_MARGIN_PTS
            else "fail"
        )

    # S2: decode level; the harness cannot observe a correct sukun.
    slots_ls = slot_rows["labels_sukun"]
    pool = [row for row in slots_ls if row["s3_slot"]]
    heard_slots = [row for row in pool if row["base_heard"] in HARAKAS]
    none_slots = [row for row in pool if row["base_heard"] is None]
    p_haraka = (
        sum(1 for row in heard_slots if row["committed"] == "sukun") / len(heard_slots)
        if heard_slots else None
    )
    p_none = (
        sum(1 for row in none_slots if row["committed"] == "sukun") / len(none_slots)
        if none_slots else None
    )
    ratio = (
        p_haraka / p_none
        if p_haraka is not None and p_none not in (None, 0) else None
    )

    not_applicable = {"verdict": "not_applicable"}
    values = {
        "S1": {
            "candidates": {
                "control": dict(not_applicable),
                "labels_sukun": s1_candidate,
            },
            "h448_dial": {
                str(tau): dict(not_applicable) for tau in record["tau"]["values"]
            },
        },
        "S2": {
            "model": "labels_sukun",
            "harness": {"status": "not observable", "value": None},
            "decode_level": {
                "p_sukun_given_base_haraka": p_haraka,
                "p_sukun_given_base_none": p_none,
                "ratio": ratio,
            },
        },
        "S3": {
            "candidates": {
                "control": dict(not_applicable),
                "labels_sukun": s3_interval,
            },
            "h448_dial": {
                str(tau): dict(not_applicable) for tau in record["tau"]["values"]
            },
        },
    }

    # TAU_S_REPORTED
    h448_strict = _gating(grades, "h448", "strict", "off", "checks")
    labels_strict_on = {
        (row["key"], row["word"]): row["graded"]
        for row in _gating(grades, "labels_sukun", "strict", "on", "checks")
    }
    tau_s_values = {}
    for tau in record["tau_s"]["reported"]:
        variant = f"tau_s={tau}"
        tau_words = sites.rows(SiteKey("tau_s_words", "labels_sukun", variant))
        tau_map = {(row["key"], row["word"]): row["graded"] for row in tau_words}
        if set(tau_map) != set(labels_strict_on) or any(
            tau_map[ident] != labels_strict_on[ident] for ident in labels_strict_on
        ):
            raise ValueError(
                f"tau_s_words file for {variant} is not labels_sukun's strict flag-on "
                f"confirm.1 gating grade words"
            )

        num = _by_cluster(
            tau_words, lambda row: float(row["graded"] and row["flagged"]), field="surah"
        )
        den = _by_cluster(
            h448_strict, lambda row: float(row["graded"] and row["flagged"])
        )
        den_total = sum(den.values())
        h1_point = math.nan if den_total == 0 else sum(num.values()) / den_total
        h1 = _interval(h1_point, draw.ratios(num, den))

        variant_panel = {
            row["site_id"]: row
            for row in sites.rows(SiteKey("panel", "labels_sukun", variant))
        }
        variant_takes = sites.rows(SiteKey("takes", "labels_sukun", variant))
        variant_slots = sites.rows(
            SiteKey("sukun_slots", "labels_sukun", variant)
        )
        tau_s_values[str(tau)] = {
            "H1": h1,
            "S1": {"count": s1_count(variant_panel)},
            "S3": {"point": _s3_statistic(draw, variant_slots)["point"]},
            "S4": {
                "count": sum(
                    1 for row in variant_takes
                    if row["stratum"] == "mid_word" and row["intent"] == "correct"
                    and row["harness_heard_at_site"] == "sukun"
                )
            },
        }
    values["TAU_S_REPORTED"] = {"tau_s": tau_s_values}
    return values
