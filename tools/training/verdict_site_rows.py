"""The clean-tlog verdict readout's site rows and site-backed reported lines (#348, PR 3a).

Every computation here reads the committed site files (``training.verdict_sites``) and the
frozen inputs the freeze record binds for them; nothing decodes audio or loads a model. The
preregistered bars, margins, ceilings, k and cell names are read from the freeze record.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter

from training import counterfactual_eval
from training import verdict_stats
from training.verdict_grades import GradeKey
from training.verdict_sites import SiteKey, Sites

CONFIRM_1 = "fresh_confirm_1"
MODELS = ("base", "h448", "control", "labels_sukun")
ARMS = ("control", "labels_sukun")
DIAL_MODELS = ("h448", "control", "labels_sukun")
HARAKAS = ("fatha", "damma", "kasra")
SHIP_FLAG = {"base": "off", "h448": "off", "control": "off", "labels_sukun": "on"}
TASHKEEL_STRATUM = ("base_flagged:tashkeel",)
NONE_STRATUM = ("none",)
RERECORDED_SITES = ("mid_word:75:38:28", "mid_word:84:5:4")
S3_MARGIN_PTS = 5.0
A8_LISTS = (
    "letter_swap", "shaddah_not_prescribed", "mushaf_letter", "shaddah_as_prescribed",
)
A8_SELECTORS = ("h448_drawn", "base_only", "p35")


# --- shared helpers ---------------------------------------------------------------------------


def _jsonl(payload: bytes) -> list[dict]:
    return [json.loads(line) for line in payload.decode("utf-8").splitlines() if line.strip()]


def _json(payload: bytes) -> dict:
    return json.loads(payload.decode("utf-8"))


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


# --- G1 and its cells (#381) ------------------------------------------------------------------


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


def _look_rows(key_rows, verdicts, record, sites) -> dict:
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


# --- G2, X1, S4 and FINAL_WASL (#341) ---------------------------------------------------------


def _by_site(rows, stratum="mid_word") -> dict:
    out: dict = {}
    for row in rows:
        if row["stratum"] == stratum:
            out.setdefault(row["site_id"], {})[row["intent"]] = row
    return out


def _site_net(rows_by_site, site_ids, tau=None) -> dict:
    return {
        site: _caught(rows_by_site[site]["drop"], tau)
        - _caught(rows_by_site[site]["correct"], tau)
        for site in site_ids
    }


def _takes_values(record, sites, load_input) -> dict:
    deliberate = _jsonl(load_input("deliberate_sites"))
    mid_sites = [
        row["site_id"] for row in deliberate if row["stratum"] == "mid_word"
    ][:record["g2"]["n_mid_word"]]
    mid_universe = sorted(set(mid_sites))
    expected_pairs = {
        (row["site_id"], intent) for row in deliberate for intent in ("correct", "drop")
    }

    take_rows = {model: sites.rows(SiteKey("takes", model, "")) for model in MODELS}
    for model in MODELS:
        pairs = {(row["site_id"], row["intent"]) for row in take_rows[model]}
        if pairs != expected_pairs:
            missing = sorted(expected_pairs - pairs)
            extra = sorted(pairs - expected_pairs)
            raise ValueError(
                f"takes file for {model} does not hold exactly the kept takes of the site "
                f"list: missing={missing[:5]} extra={extra[:5]}"
            )

    draw = verdict_stats.SetDraw(mid_universe)
    by_site = {model: _by_site(take_rows[model]) for model in MODELS}
    nets = {model: _site_net(by_site[model], mid_universe) for model in MODELS}

    def net_difference(model, tau=None, exclude=()):
        cand = {
            site: value for site, value in _site_net(by_site[model], mid_universe, tau).items()
            if site not in exclude
        }
        base = {
            site: value for site, value in nets["h448"].items() if site not in exclude
        }
        den = {site: 1.0 for site in cand}
        if not cand or not base:
            point = math.nan
        else:
            point = 100.0 * (
                sum(cand.values()) / len(cand) - sum(base.values()) / len(base)
            )
        replicates = 100.0 * (
            draw.ratios(cand, den) - draw.ratios(base, den)
        )
        return _interval(point, replicates)

    margin_pts = record["g2"]["margin_pts"]

    def g2_result(interval):
        interval["margin_pts"] = margin_pts
        interval["verdict"] = (
            "pass"
            if interval["point"] is not None and interval["lower"] >= margin_pts
            else "fail"
        )
        return interval

    candidates = {arm: g2_result(net_difference(arm)) for arm in ARMS}
    dial = {}
    for model in DIAL_MODELS:
        dial[model] = {}
        for tau in record["tau"]["values"]:
            dial[model][str(tau)] = g2_result(net_difference(model, tau))

    models = {}
    for model in MODELS:
        mid = [row for row in take_rows[model] if row["stratum"] == "mid_word"]
        drops = [row for row in mid if row["intent"] == "drop"]
        net = nets[model]
        models[model] = {
            "sites": len(mid_universe),
            "net_catch_pts": (None if not net else 100.0 * sum(net.values()) / len(net)),
            "drop_catch_sites": sum(
                1 for row in drops if row["graded"] and row["flagged"]
            ),
            "balanced_drop_catch_sites": sum(
                1 for row in drops if row["graded"] and row["flagged_balanced"]
            ),
            "tashkeel_catch_sites": sum(
                1 for row in drops
                if row["graded"] and row["flagged"] and row["tashkeel_at_site"]
            ),
            "ungraded": {
                "correct": sum(
                    1 for row in mid if row["intent"] == "correct" and not row["graded"]
                ),
                "drop": sum(1 for row in drops if not row["graded"]),
            },
        }

    excluded = sorted(RERECORDED_SITES)
    without_rerecorded = {
        "sites_excluded": excluded,
        "candidates": {
            arm: net_difference(arm, exclude=set(excluded)) for arm in ARMS
        },
    }

    # X1
    drop_rows = {
        model: [
            row for row in take_rows[model]
            if row["stratum"] == "mid_word" and row["intent"] == "drop"
        ]
        for model in MODELS
    }

    def x1_diff(model):
        count = sum(1 for row in drop_rows[model] if row["followed_text"])
        h448_count = sum(1 for row in drop_rows["h448"] if row["followed_text"])
        unaligned = sum(1 for row in drop_rows[model] if not row["carrier_aligned"])
        k = record["x1"]["k"]
        return {
            "count": count,
            "h448_count": h448_count,
            "k": k,
            "unaligned": unaligned,
            "verdict": "pass" if count <= h448_count + k else "fail",
        }

    x1_candidates = {arm: x1_diff(arm) for arm in ARMS}
    x1_dial = {str(tau): x1_diff("h448") for tau in record["tau"]["values"]}
    x1_models = {
        model: {
            "followed_text": sum(1 for row in drop_rows[model] if row["followed_text"]),
            "unaligned": sum(
                1 for row in drop_rows[model] if not row["carrier_aligned"]
            ),
        }
        for model in MODELS
    }

    # S4
    def s4_candidate(model):
        correct = [
            row for row in take_rows[model]
            if row["stratum"] == "mid_word" and row["intent"] == "correct"
        ]
        count = sum(
            1 for row in correct if row["harness_heard_at_site"] == "sukun"
        )
        ceiling = record["s4"]["ceiling_sites"]
        return {
            "count": count,
            "ceiling": ceiling,
            "verdict": "pass" if count <= ceiling else "fail",
            "harness_blind_sites": sum(1 for row in correct if row["harness_blind"]),
            "decode_level_sukun": sum(
                1 for row in correct if row["committed"] == "sukun"
            ),
            "sites": len(correct),
        }

    s4_value = {
        "candidates": {
            "control": {"verdict": "not_applicable"},
            "labels_sukun": s4_candidate("labels_sukun"),
        },
        "h448_dial": {
            str(tau): {"verdict": "not_applicable"}
            for tau in record["tau"]["values"]
        },
    }

    # FINAL_WASL
    final_models = {}
    for model in MODELS:
        final = [
            row for row in take_rows[model] if row["stratum"] == "final_wasl"
        ]
        final_models[model] = {
            "sites": len({row["site_id"] for row in final}),
            "drop_flagged": sum(
                1 for row in final
                if row["intent"] == "drop" and row["graded"] and row["flagged"]
            ),
            "correct_flagged": sum(
                1 for row in final
                if row["intent"] == "correct" and row["graded"] and row["flagged"]
            ),
        }

    return {
        "G2": {
            "candidates": candidates,
            "dial": dial,
            "models": models,
            "without_rerecorded": without_rerecorded,
        },
        "X1": {
            "candidates": x1_candidates,
            "h448_dial": x1_dial,
            "models": x1_models,
            "invariant_across_dial": True,
        },
        "S4": s4_value,
        "FINAL_WASL": {"models": final_models},
    }


# --- S1, S2, S3 and TAU_S_REPORTED (#340 and slots) -------------------------------------------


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


def _slot_values(record, sites, grades, draw, panel_draw, heard) -> dict:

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


# --- X2 ---------------------------------------------------------------------------------------


def _x2_difference(draw, cand_rows, ref_rows):
    num_c = _by_cluster(
        cand_rows, lambda row: float(row["correct"]), field="surah"
    )
    den_c = _by_cluster(cand_rows, lambda row: 1.0, field="surah")
    num_r = _by_cluster(
        ref_rows, lambda row: float(row["correct"]), field="surah"
    )
    den_r = _by_cluster(ref_rows, lambda row: 1.0, field="surah")
    point = 100.0 * (
        sum(num_c.values()) / len(cand_rows) - sum(num_r.values()) / len(ref_rows)
    )
    replicates = 100.0 * (
        draw.ratios(num_c, den_c) - draw.ratios(num_r, den_r)
    )
    return point, _interval(point, replicates)


def _both_reached_difference(cand_rows, ref_rows):
    ref = {(row["key"], row["word"]): row for row in ref_rows}
    pairs = [
        (row, ref[(row["key"], row["word"])])
        for row in cand_rows
        if row["reached"] and ref[(row["key"], row["word"])]["reached"]
    ]
    if not pairs:
        return None
    return 100.0 * (
        sum(row["correct"] for row, _ in pairs) / len(pairs)
        - sum(other["correct"] for _, other in pairs) / len(pairs)
    )


def _x2_values(record, sites, draw, comparator, ceiling_pts) -> dict:
    files = {model: sites.rows(SiteKey("x2", model, "")) for model in MODELS}
    reference = {(row["key"], row["word"]) for row in files["h448"]}
    for model in MODELS:
        ids = {(row["key"], row["word"]) for row in files[model]}
        if ids != reference:
            raise ValueError(
                f"x2 file for {model} does not hold the same (key, word) set as h448"
            )
        for row in files[model]:
            if row["correct"] and not row["reached"]:
                raise ValueError(
                    f"x2 row for {model} {row['key']!r} word {row['word']} is correct but "
                    f"not reached"
                )
    priors = {row["priors_sha256"] for rows in files.values() for row in rows}
    if len(priors) != 1:
        raise ValueError(
            f"x2 priors_sha256 is not one value across the run: {sorted(priors)}"
        )
    priors_sha256 = next(iter(priors))

    def comparison(arm, ref_model):
        point, interval = _x2_difference(draw, files[arm], files[ref_model])
        interval["both_reached_diff_pts"] = _both_reached_difference(
            files[arm], files[ref_model]
        )
        return point, interval

    candidates = {}
    for arm in ARMS:
        point, main = comparison(arm, comparator)
        main["comparator"] = comparator
        main["ceiling_pts"] = ceiling_pts
        main["verdict"] = "pass" if point <= ceiling_pts else "fail"
        main["vs_base"] = comparison(arm, "base")[1]
        main["vs_h448"] = comparison(arm, "h448")[1]
        candidates[arm] = main

    models = {}
    for model in MODELS:
        rows = files[model]
        reached = [row for row in rows if row["reached"]]
        models[model] = {
            "words": len(rows),
            "accuracy_pts": 100.0 * sum(row["correct"] for row in rows) / len(rows),
            "coverage_pts": 100.0 * len(reached) / len(rows),
            "own_reached_accuracy_pts": (
                None if not reached
                else 100.0 * sum(row["correct"] for row in reached) / len(reached)
            ),
        }

    h448_rows = files["h448"]
    context_prior_accuracy = (
        100.0 * sum(row["context_prior_correct"] for row in h448_rows) / len(h448_rows)
    )

    dial = {}
    for tau in record["tau"]["values"]:
        point, entry = comparison("h448", comparator)
        entry["ceiling_pts"] = ceiling_pts
        entry["verdict"] = "pass" if point <= ceiling_pts else "fail"
        dial[str(tau)] = entry

    return {
        "candidates": candidates,
        "models": models,
        "context_prior_accuracy_pts": context_prior_accuracy,
        "priors_sha256": priors_sha256,
        "h448_dial": dial,
        "invariant_across_dial": True,
    }


# --- A8 ---------------------------------------------------------------------------------------


def _a8_selector(row) -> str:
    if row["source"] == "p35_fixture":
        return "p35"
    stratum = row["stratum"]
    if stratum.startswith("new_audit:") and stratum.endswith(":base_partner"):
        return "base_only"
    if stratum.startswith("ship_a") and ":h448_" in stratum:
        return "h448_drawn"
    raise ValueError(
        f"a8 worklist site {row['site_id']!r} has no a8 selector: "
        f"source={row['source']!r} stratum={stratum!r}"
    )


def _a8_values(record, sites, load_input) -> tuple[dict | None, str | None]:
    worklist = _jsonl(load_input("ship_a_worklist"))
    listening_rows = _jsonl(load_input("listening_verdicts"))
    sites_input = _jsonl(load_input("ship_a_sites"))
    heard = {row["site_id"]: row["heard"] for row in listening_rows}
    work = {row["site_id"]: row for row in worklist}

    lists = {name: [] for name in A8_LISTS}
    for row in worklist:
        site = row["site_id"]
        if row["mark"] == "shaddah":
            name = (
                "shaddah_as_prescribed"
                if heard.get(site) == row["prescribed"] else "shaddah_not_prescribed"
            )
        else:
            name = (
                "mushaf_letter"
                if heard.get(site) == row["prescribed"] else "letter_swap"
            )
        lists[name].append(site)

    record_lists = record["a8"]["lists"]
    if set(record_lists) != set(A8_LISTS):
        raise ValueError(
            f"a8 freeze record lists {sorted(record_lists)} are not {sorted(A8_LISTS)}"
        )
    for name, ids in lists.items():
        digest = hashlib.sha256("\n".join(sorted(ids)).encode("utf-8")).hexdigest()
        expected = record_lists[name]
        if digest != expected["sha256"] or len(ids) != expected["sites"]:
            raise ValueError(
                f"a8 list {name} has {len(ids)} sites and digest {digest}, not the freeze "
                f"record's {expected['sites']} and {expected['sha256']}"
            )

    selectors = {row["site_id"]: _a8_selector(row) for row in worklist}
    list_sites = set().union(*(set(ids) for ids in lists.values()))

    ship = {}
    for model in MODELS:
        rows = sites.rows(SiteKey("ship_a", model, ""))
        ship[model] = {row["site_id"]: row for row in rows}
        missing = sorted(list_sites - set(ship[model]))
        if missing:
            raise ValueError(
                f"ship_a file for {model} is missing site(s) {missing[:5]}"
            )

    if len(sites_input) != record["a8"]["h448_check_sites"]:
        raise ValueError(
            f"a8 h448_check_sites checked {len(sites_input)} sites, not the freeze "
            f"record's {record['a8']['h448_check_sites']}"
        )
    checked = len(sites_input)
    mismatches = 0
    for row in sites_input:
        site = row["site_id"]
        committed = ship["h448"].get(site, {}).get("committed")
        if committed != row["h448_committed"]:
            mismatches += 1
    if mismatches:
        return None, (
            f"A8 is not reported: the h448 decode does not reproduce its committed result "
            f"on {mismatches} of {checked} checked sites"
        )

    checksum_bad = False
    for model in MODELS:
        for site, row in ship[model].items():
            source = work.get(site)
            if source is not None and row["clip_sha256"] != source["audio_sha256"]:
                checksum_bad = True
                break
        if checksum_bad:
            break
    if checksum_bad:
        return None, (
            "A8 is not reported: a ship_a clip cannot be restaged with its committed checksum"
        )

    def outcome_f(model, site):
        committed = ship[model][site]["committed"]
        return committed is not None and committed != work[site]["prescribed"]

    def outcome_a(model, site):
        committed = ship[model][site]["committed"]
        return committed is not None and committed == heard.get(site)

    def tally(sites_list, model):
        sites_list = list(sites_list)
        return {
            "sites": len(sites_list),
            "F": sum(1 for site in sites_list if outcome_f(model, site)),
            "A": sum(1 for site in sites_list if outcome_a(model, site)),
        }

    list_values = {}
    for name, ids in lists.items():
        models_stats = {}
        for model in MODELS:
            totals = tally(ids, model)
            models_stats[model] = {"F": totals["F"], "A": totals["A"]}
        discordant = {}
        for label, outcome in (("F", outcome_f), ("A", outcome_a)):
            control = {site for site in ids if outcome("control", site)}
            labels = {site for site in ids if outcome("labels_sukun", site)}
            discordant[label] = {
                "control_only": len(control - labels),
                "labels_sukun_only": len(labels - control),
            }
        list_values[name] = {
            "sites": len(ids),
            "models": models_stats,
            "discordant": discordant,
        }

    by_selector = {}
    for selector in A8_SELECTORS:
        selected = [
            row["site_id"] for row in worklist if selectors[row["site_id"]] == selector
        ]
        by_selector[selector] = {
            model: tally(selected, model) for model in MODELS
        }
    early = [row["site_id"] for row in worklist if row["shard"] < 20]
    shards = {model: tally(early, model) for model in MODELS}

    checked_ids = {row["site_id"] for row in sites_input}
    return {
        "lists": list_values,
        "by_selector": by_selector,
        "shards_0_19": shards,
        "h448_check": {"checked": checked, "mismatches": mismatches},
        "unchecked_sites": {
            "sites": sorted(list_sites - checked_ids),
            "note": "h448 not checked against a committed result",
        },
    }, None


# --- PLANTS -----------------------------------------------------------------------------------


def _plants_values(sites) -> dict:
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


# --- PER_MARK ---------------------------------------------------------------------------------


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


def _per_mark_values(record, sites, grades, panel_heard, look_verdict_rows) -> dict:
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


# --- entry point ------------------------------------------------------------------------------


def compute(grades, record, sites: Sites, draw, load_input, *,
            x2_comparator: str, x2_ceiling_pts: float) -> tuple[dict, dict]:
    """Compute every site row and site-backed reported line; return ``(values, unavailable)``."""
    look_key_rows = _jsonl(load_input("look_mistake_key"))
    look_verdict_rows = _jsonl(load_input("look_mistake_verdicts"))
    key_ids = {row["id"] for row in look_key_rows}
    verdicts = {}
    for row in look_verdict_rows:
        if row["id"] not in key_ids:
            raise ValueError(
                f"look_mistake verdict id {row['id']!r} is outside the key row ids"
            )
        verdicts[row["id"]] = row["verdict"]

    panel_draw = _json(load_input("truth_panel_draw"))
    panel_verdicts = _jsonl(load_input("truth_panel_verdicts"))
    panel_heard = {row["site_id"]: row["heard"] for row in panel_verdicts}

    values = {}
    values.update(_look_rows(look_key_rows, verdicts, record, sites))
    values.update(_takes_values(record, sites, load_input))
    values.update(_slot_values(record, sites, grades, draw, panel_draw, panel_heard))
    values["X2"] = _x2_values(record, sites, draw, x2_comparator, x2_ceiling_pts)

    a8_value, a8_reason = _a8_values(record, sites, load_input)
    unavailable = {}
    if a8_value is None:
        unavailable["A8"] = a8_reason
    else:
        values["A8"] = a8_value

    values["PLANTS"] = _plants_values(sites)
    values["PER_MARK"] = _per_mark_values(
        record, sites, grades, panel_heard, look_verdict_rows
    )
    return values, unavailable
