"""The clean-tlog S6 verdict readout (#348, PR 2, PR 3a and PR 3b-i).

Reads committed verdict grade files (``training.verdict_grades``), the optional committed site
files (``training.verdict_sites``), the arms' committed training logs and the committed freeze
pair (``docs/clean-tlog-freeze.md`` / ``.json``) through ``training.freeze_guard``.  It never
loads a model, decodes audio or runs the harness.  PR 2 computes the flag, word and slot rows;
PR 3a adds the site rows, A8 and the reported lines; PR 3b-i adds the frame-list groups, pin
checks, amendment attestation and the two training-log lines.  The ship rule and G7 draw wait
for PR 3b-ii and are listed as ``not_yet_available``.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import math
import subprocess
from pathlib import Path

import numpy as np

from training import confirm_decode
from training import freeze_guard
from training import verdict_amendments
from training import verdict_arm_logs
from training import verdict_frame
from training import verdict_grades
from training import verdict_lines
from training import verdict_registry
from training import verdict_site_rows
from training import verdict_sites
from training import verdict_stats
from training.verdict_grades import GradeKey

SCHEMA = "clean-tlog-verdict-readout/1"
CONFIRM_1 = "fresh_confirm_1"
QDAT = "qdat"
MODELS = verdict_grades.MODELS
ARMS = ("control", "labels_sukun")
DIAL_MODELS = ("h448", "control", "labels_sukun")
SHIP_FLAG = {"base": "off", "h448": "off", "control": "off", "labels_sukun": "on"}
HARAKAS = ("fatha", "damma", "kasra")
DROP_SCORINGS = ("strict", "shipped_default")

CITATIONS = {
    "dose_response": {
        "source": (
            "docs/clean-tlog-preregistration.md §8 (Training dose-response, 600-step "
            "provisional timings, readout 2026-12-18-600)"
        ),
        "weights": [1.0, 0.5, 0.25],
        "note": "cited only; never re-derived and never used to choose a threshold",
    },
}

#: The one named place for X2's comparator and signed ceiling (owner 2026-12-25).
X2_COMPARATOR = "base"
X2_CEILING_PTS = 1.0

#: Rows that still wait, with what they wait for; never silently deferred.
_NOT_YET_AVAILABLE = {
    "G7": "PR 3b: the G7 draw and its verdict intake are not in PR 3a",
    "RESIDUE_TRIGGERS": "PR 3b: residue triggers need the shipping row from the ship rule",
    "RULE_2": "PR 3b: the ship rule is not in PR 3a",
    "RULE_3": "PR 3b: the ship rule is not in PR 3a",
    "RULE_4": "PR 3b: the ship rule is not in PR 3a",
    "RULE_5": "PR 3b: the ship rule is not in PR 3a",
}

SITE_ROWS = (
    "G1", "G2", "X1", "X2", "S1", "S2", "S3", "S4", "A8", "FINAL_WASL",
    "NONE_STRATUM", "TASHKEEL_CELL", "PER_MARK", "PLANTS", "TAU_S_REPORTED",
    "OP_CLASSES",
)
_SITE_ROWS_REASON = "waits for sites.json from #410 (the committed site-level grade files)"

_FORMULA_GAP_CLOSED = (
    "(h448 - candidate) / (h448 - base) on G9's measure (wrong vowels per 1,000 slots); "
    "each difference on the words graded by both of its two models, one shared draw per set; "
    "a replicate whose base gap is <= 0 is undefined"
)


def _check_statistics(record: dict) -> None:
    statistics = record["statistics"]
    if statistics.get("seed_int") != verdict_stats.SEED_INT:
        raise ValueError(
            f"freeze record statistics.seed_int {statistics.get('seed_int')!r} is not "
            f"section 7's seed_int {verdict_stats.SEED_INT!r}"
        )
    if statistics.get("seed") != verdict_stats.SEED:
        raise ValueError(
            f"freeze record statistics.seed {statistics.get('seed')!r} is not "
            f"section 7's {verdict_stats.SEED!r}"
        )
    if statistics.get("replicates") != verdict_stats.REPLICATES:
        raise ValueError(
            f"freeze record statistics.replicates {statistics.get('replicates')!r} is not "
            f"section 7's {verdict_stats.REPLICATES!r}"
        )


def _gating(rows) -> list[dict]:
    return [row for row in rows if row["gating"]]


def _by_cluster(rows, value) -> dict:
    totals: dict = {}
    for row in rows:
        cluster = row["cluster"]
        totals[cluster] = totals.get(cluster, 0.0) + value(row)
    return totals


def _flags(row) -> float:
    return float(bool(row["graded"]) and bool(row["flagged"]))


def _kept(row, tau) -> float:
    return float(bool(row["graded"]) and bool(row["flagged"]) and row["margin"] > tau)


def _tah_to_qaf(row) -> float:
    return float(["ط", "ق"] in row["pairs"])


def _has_tah(row) -> float:
    return float(row["letters"].get("ط", 0) > 0)


def _swaps(row) -> float:
    return float(len(row["swaps"]))


def _drops(row) -> float:
    return float(len(row["drops"]))


def _slots(row) -> float:
    return float(sum(row["slots"].values()))


def _drop_slots(row) -> float:
    return float(sum(row["drop_slots"].values()))


def _commits(row) -> float:
    return _drop_slots(row) - _drops(row)


def _net(row) -> float:
    return _swaps(row) + _drops(row)


def _paired(left_rows, right_rows) -> list[tuple[dict, dict]]:
    index = {(row["key"], row["word"]): row for row in right_rows}
    return [
        (row, index[(row["key"], row["word"])])
        for row in left_rows
        if row["graded"] and index[(row["key"], row["word"])]["graded"]
    ]


def _components(draw, num_rows, den_rows, num_value, den_value):
    numerator = _by_cluster(num_rows, num_value)
    denominator = _by_cluster(den_rows, den_value)
    total = sum(denominator.values())
    point = math.nan if total == 0 else sum(numerator.values()) / total
    return point, draw.ratios(numerator, denominator)


def _interval(point, replicates) -> dict:
    lower, upper = verdict_stats.bounds(replicates)
    undefined = point is None or math.isnan(point)
    return {
        "point": None if undefined else float(point),
        "lower": float(lower), "upper": float(upper),
    }


def _ratio_interval(draw, numerator_rows, denominator_rows,
                    num_value=_flags, den_value=_flags) -> dict:
    point, replicates = _components(
        draw, numerator_rows, denominator_rows, num_value, den_value
    )
    return _interval(point, replicates)


def _paired_components(draw, pairs, event, denominator, scale):
    left = [pair[0] for pair in pairs]
    right = [pair[1] for pair in pairs]
    left_num = _by_cluster(left, event)
    left_den = _by_cluster(left, denominator)
    right_num = _by_cluster(right, event)
    right_den = _by_cluster(right, denominator)
    left_total = sum(left_den.values())
    right_total = sum(right_den.values())
    if left_total == 0 or right_total == 0:
        point = math.nan
    else:
        point = scale * (
            sum(left_num.values()) / left_total
            - sum(right_num.values()) / right_total
        )
    replicates = scale * (
        draw.ratios(left_num, left_den) - draw.ratios(right_num, right_den)
    )
    return point, replicates


def _paired_interval(draw, pairs, event, denominator, scale) -> dict:
    point, replicates = _paired_components(draw, pairs, event, denominator, scale)
    return _interval(point, replicates)


def _paired_two_event_interval(draw, pairs, candidate_event, h448_event, denominator,
                               scale=1000.0) -> dict:
    left = [pair[0] for pair in pairs]
    right = [pair[1] for pair in pairs]
    left_num = _by_cluster(left, candidate_event)
    left_den = _by_cluster(left, denominator)
    right_num = _by_cluster(right, h448_event)
    right_den = _by_cluster(right, denominator)
    left_total = sum(left_den.values())
    right_total = sum(right_den.values())
    if left_total == 0 or right_total == 0:
        point = math.nan
    else:
        point = scale * (
            sum(left_num.values()) / left_total
            - sum(right_num.values()) / right_total
        )
    replicates = scale * (
        draw.ratios(left_num, left_den) - draw.ratios(right_num, right_den)
    )
    return _interval(point, replicates)


def _own_rate(rows, event, denominator, scale=1000.0):
    graded = [row for row in rows if row["graded"]]
    total = sum(denominator(row) for row in graded)
    if total == 0:
        return None
    return scale * sum(event(row) for row in graded) / total


def _gap_closed(draw, arm_pairs, base_pairs) -> dict:
    cand_diff_point, cand_diff_reps = _paired_components(
        draw, arm_pairs, _swaps, _slots, 1000.0
    )
    base_diff_point, base_diff_reps = _paired_components(
        draw, base_pairs, _swaps, _slots, 1000.0
    )
    cand_gap_point, cand_gap_reps = -cand_diff_point, -cand_diff_reps
    base_gap_point, base_gap_reps = -base_diff_point, -base_diff_reps
    if not (base_gap_point > 0):
        reason = ("base gap is undefined" if math.isnan(base_gap_point)
                  else f"base gap {base_gap_point} is <= 0")
        return {
            "point": None, "lower": None, "upper": None,
            "reason": reason,
            "formula": _FORMULA_GAP_CLOSED,
        }
    point = cand_gap_point / base_gap_point
    with np.errstate(divide="ignore", invalid="ignore"):
        replicates = np.where(
            base_gap_reps > 0,
            cand_gap_reps / np.where(base_gap_reps > 0, base_gap_reps, 1.0),
            np.nan,
        )
    lower, upper = verdict_stats.bounds(replicates)
    if math.isnan(point):
        return {
            "point": None, "lower": float(lower), "upper": float(upper),
            "reason": "candidate gap is undefined",
            "formula": _FORMULA_GAP_CLOSED,
        }
    return {
        "point": float(point), "lower": float(lower), "upper": float(upper),
        "formula": _FORMULA_GAP_CLOSED,
    }


def _load_frozen_input(record: dict, name: str) -> bytes:
    entry = record["inputs"][name]
    path = Path(freeze_guard.REPO_ROOT) / entry["path"]
    if not path.is_file():
        raise ValueError(f"frozen input {name} is missing at {entry['path']}")
    payload = path.read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    if digest != entry["sha256"]:
        raise ValueError(
            f"frozen input {name} sha256 {digest} does not match the freeze record "
            f"{entry['sha256']}"
        )
    return payload


def _jsonl_rows(payload: bytes, *, compressed: bool) -> list[dict]:
    if compressed:
        payload = gzip.decompress(payload)
    return [
        json.loads(line)
        for line in payload.decode("utf-8").splitlines()
        if line.strip()
    ]


def _expected_universe(record: dict) -> dict[str, dict[str, dict]]:
    manifest = _jsonl_rows(
        _load_frozen_input(record, "fresh_confirm_1_manifest"), compressed=False
    )
    qdat = _jsonl_rows(
        _load_frozen_input(record, "qdat_decodes_base"), compressed=True
    )
    expected: dict[str, dict[str, dict]] = {CONFIRM_1: {}, QDAT: {}}
    for row in manifest:
        key = f"{row['split']}:{row['shard_file']}:{row['row']}"
        ayah = confirm_decode.parse_ayah(row.get("assigned_label"))
        expected[CONFIRM_1][key] = {
            "cluster": ayah[0] if ayah is not None else None,
            "gating": row.get("stratum") == "gating",
            "ayah": ayah,
        }
    for row in qdat:
        expected[QDAT][row["key"]] = {
            "cluster": row["reciter"],
            "gating": True,
            "ayah": confirm_decode.parse_ayah(row.get("surah_ayah")),
        }
    return expected


def _check_universe(grades, expected: dict[str, dict[str, dict]], record: dict,
                    *, listed=frozenset()) -> None:
    graded_rows = {
        CONFIRM_1: grades.rows(GradeKey(CONFIRM_1, "h448", "strict", "off", "checks")),
        QDAT: grades.rows(GradeKey(QDAT, "h448", "shipped_default", "off", "checks")),
    }
    graded_keys = {
        set_name: {row["key"] for row in rows}
        for set_name, rows in graded_rows.items()
    }
    rule = verdict_frame.parse_rule(record["ungradable"]["rule"])
    declared: dict[str, set[str]] = {CONFIRM_1: set(), QDAT: set()}

    for set_name, key, reason in grades.ungradable:
        if set_name not in expected or key not in expected[set_name]:
            raise ValueError(
                f"ungradable item {key!r} of set {set_name!r} is not in the frozen universe"
            )
        item = expected[set_name][key]
        if not verdict_frame.reason_matches(rule, reason, item["ayah"]):
            raise ValueError(
                f"ungradable reason {reason!r} does not match {key!r}'s ayah in the "
                f"frozen universe"
            )
        if key in graded_keys[set_name]:
            raise ValueError(
                f"ungradable item {key!r} of set {set_name!r} is still graded in the "
                f"grade files"
            )
        declared[set_name].add(key)

    for set_name, items in expected.items():
        for key, item in items.items():
            if verdict_frame.covers(rule, item["ayah"]) and key in graded_keys[set_name]:
                raise ValueError(
                    f"ungradable item {key!r} of set {set_name!r} matches the signed "
                    f"rule but is graded in the grade files"
                )

    for set_name, items in expected.items():
        expected_keys = set(items)
        present = graded_keys[set_name] | declared[set_name]
        if set_name == CONFIRM_1:
            present |= set(listed)
        if present != expected_keys:
            missing = sorted(expected_keys - present)
            extra = sorted(present - expected_keys)
            raise ValueError(
                f"grade files and ungradable declarations do not cover the frozen "
                f"{set_name} universe: missing={missing[:5]} extra={extra[:5]}"
            )

    for set_name, items in expected.items():
        for row in graded_rows[set_name]:
            item = items[row["key"]]
            if row["cluster"] != item["cluster"]:
                raise ValueError(
                    f"grade row {row['key']!r} has cluster {row['cluster']!r}, not "
                    f"the frozen {item['cluster']!r}"
                )
            if bool(row["gating"]) != item["gating"]:
                raise ValueError(
                    f"grade row {row['key']!r} has gating {row['gating']!r}, not "
                    f"the frozen {item['gating']!r}"
                )


def _publish(node):
    """Encode a result as strict JSON: unbounded interval ends become null with a status."""
    if isinstance(node, dict):
        published = {key: _publish(value) for key, value in node.items()}
        if "lower" in published and "upper" in published:
            for end in ("lower", "upper"):
                value = published[end]
                if (isinstance(value, (int, float)) and not isinstance(value, bool)
                        and math.isfinite(float(value))):
                    published[end] = float(value)
                    published[f"{end}_status"] = "bounded"
                else:
                    published[end] = None
                    published[f"{end}_status"] = "unbounded"
        return published
    if isinstance(node, list):
        return [_publish(value) for value in node]
    if isinstance(node, float) and not math.isfinite(node):
        return None
    return node


def _confirm_universe(grades) -> list[int]:
    rows = _gating(grades.rows(GradeKey(CONFIRM_1, "h448", "strict", "off", "checks")))
    return sorted({row["cluster"] for row in rows})


def _qdat_universe(grades) -> list[int]:
    rows = grades.rows(GradeKey(QDAT, "h448", "shipped_default", "off", "checks"))
    return sorted({row["cluster"] for row in rows})


def _compute_rows(grades, record: dict, sites=None, confirm_1=None):
    draws = {
        CONFIRM_1: verdict_stats.SetDraw(_confirm_universe(grades)),
        QDAT: verdict_stats.SetDraw(_qdat_universe(grades)),
    }
    draw = draws[CONFIRM_1]
    values: dict[str, dict] = {}

    def confirm_rows(model, scoring="strict", flag=None, stream="checks"):
        flag = SHIP_FLAG[model] if flag is None else flag
        return _gating(grades.rows(GradeKey(CONFIRM_1, model, scoring, flag, stream)))

    def drop_rows(model, scoring="strict"):
        stream = "checks_sukun_stripped" if model == "labels_sukun" else "checks"
        return _gating(grades.rows(GradeKey(CONFIRM_1, model, scoring, "off", stream)))

    def qdat_rows(model):
        return grades.rows(GradeKey(QDAT, model, "shipped_default", SHIP_FLAG[model], "checks"))

    ship_rows = {model: confirm_rows(model) for model in MODELS}
    drop_model_rows = {model: drop_rows(model, "strict") for model in MODELS}
    h448_strict = ship_rows["h448"]
    base_strict = ship_rows["base"]

    # --- headline and attribution -------------------------------------------------------------
    h1_candidates = {}
    for arm in ARMS:
        interval = _ratio_interval(draw, ship_rows[arm], h448_strict)
        passed = (interval["point"] is not None
                  and interval["point"] <= record["h1"]["bar_point"]
                  and interval["upper"] < record["h1"]["bar_upper"])
        interval["verdict"] = "pass" if passed else "fail"
        h1_candidates[arm] = interval
    dial = {}
    for model in MODELS:
        model_rows = confirm_rows(model)
        dial[model] = {}
        for tau in record["tau"]["values"]:
            interval = _ratio_interval(
                draw, model_rows, h448_strict,
                num_value=lambda row, tau=tau: _kept(row, tau),
            )
            passed = (interval["point"] is not None
                      and interval["point"] <= record["h1"]["bar_point"]
                      and interval["upper"] < record["h1"]["bar_upper"])
            interval["verdict"] = "pass" if passed else "fail"
            dial[model][str(tau)] = interval
    values["H1"] = {"candidates": h1_candidates, "dial": dial}

    values["H2"] = {
        "labels_sukun_over_control": _ratio_interval(
            draw, confirm_rows("labels_sukun", flag="on"), confirm_rows("control", flag="on")
        ),
        "control_flag_on_over_off": _ratio_interval(
            draw, confirm_rows("control", flag="on"), confirm_rows("control", flag="off")
        ),
        "h448_flag_on_over_off": _ratio_interval(
            draw, confirm_rows("h448", flag="on"), confirm_rows("h448", flag="off")
        ),
    }

    base_strict = ship_rows["base"]
    values["H3"] = {
        "candidates": {
            arm: _ratio_interval(draw, ship_rows[arm], base_strict)
            for arm in ARMS
        }
    }

    h1_per_1000 = {}
    for model in MODELS:
        rows = ship_rows[model]
        flags = sum(1 for row in rows if row["graded"] and row["flagged"])
        graded_count = sum(1 for row in rows if row["graded"])
        h1_per_1000[model] = {
            "flags": flags,
            "graded": graded_count,
            "per_1000": None if graded_count == 0 else 1000.0 * flags / graded_count,
        }
    values["H1_PER_1000_WORDS"] = {"models": h1_per_1000}

    # --- flag-count guards --------------------------------------------------------------------
    for row_id, scoring in (("G4", "shipped_default"), ("G5", "lenient")):
        h448_scoring = confirm_rows("h448", scoring)
        h448_flags = int(sum(_flags(row) for row in h448_scoring))
        candidates = {}
        for arm in ARMS:
            candidate_flags = int(sum(_flags(row) for row in confirm_rows(arm, scoring)))
            candidates[arm] = {
                "candidate_flags": candidate_flags,
                "h448_flags": h448_flags,
                "verdict": "pass" if candidate_flags <= h448_flags else "fail",
            }
        dial_rows = {}
        for model in DIAL_MODELS:
            model_scoring = confirm_rows(model, scoring)
            dial_rows[model] = {}
            for tau in record["tau"]["values"]:
                kept_flags = int(sum(_kept(row, tau) for row in model_scoring))
                dial_rows[model][str(tau)] = {
                    "candidate_flags": kept_flags,
                    "h448_flags": h448_flags,
                    "verdict": "pass" if kept_flags <= h448_flags else "fail",
                }
        values[row_id] = {"candidates": candidates, "dial": dial_rows}

    h448_qdat = qdat_rows("h448")
    graded = lambda row: float(row["graded"])  # noqa: E731
    h448_qdat_num = _by_cluster(h448_qdat, _flags)
    h448_qdat_den = _by_cluster(h448_qdat, graded)
    h448_qdat_total = sum(h448_qdat_den.values())
    g6_candidates = {}
    for arm in ARMS:
        arm_qdat = qdat_rows(arm)
        arm_num = _by_cluster(arm_qdat, _flags)
        arm_den = _by_cluster(arm_qdat, graded)
        arm_total = sum(arm_den.values())
        if arm_total == 0 or h448_qdat_total == 0:
            point = math.nan
        else:
            point = 1000.0 * (
                sum(arm_num.values()) / arm_total
                - sum(h448_qdat_num.values()) / h448_qdat_total
            )
        replicates = 1000.0 * (
            draws[QDAT].ratios(arm_num, arm_den)
            - draws[QDAT].ratios(h448_qdat_num, h448_qdat_den)
        )
        interval = _interval(point, replicates)
        interval["margin"] = record["g6"]["margin_per_1000"]
        interval["verdict"] = (
            "pass"
            if interval["point"] is not None and interval["upper"] <= interval["margin"]
            else "fail"
        )
        g6_candidates[arm] = interval
    g6_dial = {}
    for model in DIAL_MODELS:
        model_qdat = qdat_rows(model)
        model_den = _by_cluster(model_qdat, graded)
        model_total = sum(model_den.values())
        g6_dial[model] = {}
        for tau in record["tau"]["values"]:
            model_num = _by_cluster(
                model_qdat, lambda row, tau=tau: _kept(row, tau)
            )
            if model_total == 0 or h448_qdat_total == 0:
                point = math.nan
            else:
                point = 1000.0 * (
                    sum(model_num.values()) / model_total
                    - sum(h448_qdat_num.values()) / h448_qdat_total
                )
            replicates = 1000.0 * (
                draws[QDAT].ratios(model_num, model_den)
                - draws[QDAT].ratios(h448_qdat_num, h448_qdat_den)
            )
            interval = _interval(point, replicates)
            interval["margin"] = record["g6"]["margin_per_1000"]
            interval["verdict"] = (
                "pass"
                if interval["point"] is not None
                and interval["upper"] <= interval["margin"]
                else "fail"
            )
            g6_dial[model][str(tau)] = interval
    values["G6"] = {"candidates": g6_candidates, "dial": g6_dial}

    values["GRADED_COVERAGE"] = {}
    for model in MODELS:
        rows = confirm_rows(model)
        values["GRADED_COVERAGE"][model] = {
            "graded": sum(1 for row in rows if row["graded"]),
            "gating": len(rows),
        }

    values["A3"] = {
        "margin_pts": record["g1"]["margin_pts"],
        "n": record["g1"]["n"],
        "x": record["g1"]["x"],
        "se_used": record["g1"]["se_used"],
    }
    values["A4"] = {
        "margin_pts": record["g2"]["margin_pts"],
        "n_mid_word": record["g2"]["n_mid_word"],
        "planning_discordant_per_100": record["g2"]["planning_discordant_per_100"],
    }

    # --- word and slot rows on words graded by both --------------------------------------------
    base_pairs = _paired(base_strict, h448_strict)
    h448_drop = drop_model_rows["h448"]
    h448_self_pairs = _paired(h448_strict, h448_strict)
    h448_drop_self_pairs = _paired(h448_drop, h448_drop)

    def hurdle_result(record_key, interval):
        interval["margin"] = record[record_key]["margin"]
        interval["demoted"] = bool(record[record_key]["demoted"])
        if interval["demoted"]:
            interval["verdict"] = "reported"
        else:
            interval["verdict"] = (
                "pass"
                if interval["point"] is not None
                and interval["upper"] <= interval["margin"]
                else "fail"
            )
        return interval

    taus = record["tau"]["values"]

    for row_id, event, denominator, record_key in (
        ("G9", _swaps, _slots, "g9"),
        ("G8", _tah_to_qaf, _has_tah, "g8"),
    ):
        candidates = {}
        models = {
            model: {
                "graded": sum(1 for row in ship_rows[model] if row["graded"]),
                "rate_per_1000": _own_rate(ship_rows[model], event, denominator),
            }
            for model in MODELS
        }
        for arm in ARMS:
            arm_rows = ship_rows[arm]
            candidates[arm] = hurdle_result(
                record_key,
                _paired_interval(
                    draw, _paired(arm_rows, h448_strict), event, denominator, 1000.0
                ),
            )
        displayed = {}
        for model in DIAL_MODELS:
            model_pairs = _paired(ship_rows[model], h448_strict)
            displayed[model] = {}
            for tau in taus:
                displayed[model][str(tau)] = _paired_two_event_interval(
                    draw, model_pairs,
                    lambda row, tau=tau: event(row) * _kept(row, tau),
                    lambda row: event(row) * _flags(row),
                    denominator,
                )
        h448_self = hurdle_result(
            record_key,
            _paired_interval(
                draw, h448_self_pairs, event, denominator, 1000.0
            ),
        )
        values[row_id] = {
            "candidates": candidates,
            "h448_dial": {str(tau): dict(h448_self) for tau in taus},
            "models": models,
            "displayed": displayed,
            "invariant_across_dial": True,
        }

    g3_candidates = {}
    margin_pts = record["g3"]["m3_pts"]

    def g3_result(interval):
        interval["margin_pts"] = margin_pts
        interval["verdict"] = (
            "pass"
            if interval["point"] is not None and interval["lower"] >= -margin_pts
            else "fail"
        )
        return interval

    for arm in ARMS:
        g3_candidates[arm] = g3_result(_paired_interval(
            draw, _paired(drop_model_rows[arm], h448_drop),
            _commits, _drop_slots, 100.0,
        ))
    g3_h448_self = g3_result(_paired_interval(
        draw, h448_drop_self_pairs, _commits, _drop_slots, 100.0,
    ))
    values["G3"] = {
        "candidates": g3_candidates,
        "h448_dial": {str(tau): dict(g3_h448_self) for tau in taus},
        "models": {
            model: {
                "graded": sum(1 for row in drop_model_rows[model] if row["graded"]),
                "commit_rate_pts": _own_rate(
                    drop_model_rows[model], _commits, _drop_slots, 100.0
                ),
            }
            for model in MODELS
        },
        "invariant_across_dial": True,
    }

    h4_candidates = {}
    h5_candidates = {}
    for arm in ARMS:
        arm_rows = ship_rows[arm]
        arm_pairs = _paired(arm_rows, h448_strict)
        wrong_vowel = _paired_interval(
            draw, arm_pairs, _swaps, _slots, 1000.0
        )
        net = _paired_interval(
            draw, _paired(drop_model_rows[arm], h448_drop),
            _net, _slots, 1000.0,
        )
        gap_closed = _gap_closed(draw, arm_pairs, base_pairs)
        if wrong_vowel["upper"] < 0:
            if net["point"] is None:
                outcome = "inconclusive"
            else:
                outcome = (
                    "improved" if net["point"] <= 0 else "traded_for_empty_slots"
                )
        elif wrong_vowel["lower"] > 0:
            outcome = "worse"
        else:
            outcome = "inconclusive"
        h4_candidates[arm] = {
            "wrong_vowel": wrong_vowel,
            "net": net,
            "gap_closed": gap_closed,
            "outcome": outcome,
        }

        h5 = _paired_interval(
            draw, arm_pairs, _tah_to_qaf, _has_tah, 1000.0
        )
        if h5["upper"] < 0:
            h5["outcome"] = "improved"
        elif h5["lower"] > 0:
            h5["outcome"] = "worse"
        else:
            h5["outcome"] = "inconclusive"
        h5_candidates[arm] = h5
    values["H4"] = {
        "candidates": h4_candidates,
        "models": {
            model: {
                "graded": sum(1 for row in ship_rows[model] if row["graded"]),
                "wrong_vowel_per_1000": _own_rate(
                    ship_rows[model], _swaps, _slots
                ),
                "net_per_1000": _own_rate(
                    drop_model_rows[model], _net, _slots
                ),
            }
            for model in MODELS
        },
    }
    values["H5"] = {
        "candidates": h5_candidates,
        "models": {
            model: {
                "graded": sum(1 for row in ship_rows[model] if row["graded"]),
                "rate_per_1000": _own_rate(
                    ship_rows[model], _tah_to_qaf, _has_tah
                ),
            }
            for model in MODELS
        },
    }

    drop_rates = {}
    for model in MODELS:
        drop_rates[model] = {}
        for scoring in DROP_SCORINGS:
            graded_rows = [
                row for row in drop_rows(model, scoring) if row["graded"]
            ]
            entry = {}
            for mark in HARAKAS:
                slots = sum(row["drop_slots"].get(mark, 0) for row in graded_rows)
                dropped = sum(
                    1 for row in graded_rows for drop in row["drops"]
                    if drop[0] == mark
                )
                entry[mark] = None if slots == 0 else 1000.0 * dropped / slots
            drop_rates[model][scoring] = entry
    values["DROP_RATES"] = drop_rates

    values.update(verdict_lines.reported_lines(
        grades, draw, sites_present=sites is not None))

    unavailable = {}
    if sites is not None:
        site_values, site_unavailable = verdict_site_rows.compute(
            grades, record, sites, draw,
            lambda name: _load_frozen_input(record, name),
            x2_comparator=X2_COMPARATOR,
            x2_ceiling_pts=X2_CEILING_PTS,
            confirm_1=confirm_1,
        )
        catch = site_values.pop("PER_PAIR_CATCH", None)
        if catch is not None:
            for model, entry in values["PER_PAIR"]["models"].items():
                entry["catch"] = catch[model]
        values.update(site_values)
        unavailable.update(site_unavailable)
    return values, unavailable


def _readout_rows(values: dict[str, dict], unavailable: dict) -> dict:
    rows = {}
    for row_id, value in values.items():
        rows[row_id] = {
            "role": verdict_registry.ROWS[row_id].role,
            "status": "computed",
            "value": value,
        }
    for row_id, reason in {**_NOT_YET_AVAILABLE, **unavailable}.items():
        rows[row_id] = {
            "role": verdict_registry.ROWS[row_id].role,
            "status": "not_yet_available",
            "reason": reason,
        }
    return rows


_SITE_VERDICT_ROWS = ("G1", "G2", "X1", "X2", "S1", "S3", "S4")


def _verdicts(values: dict[str, dict]) -> dict:
    verdicts = {}
    for arm in ARMS:
        entry = {
            "H1": values["H1"]["candidates"][arm]["verdict"],
            "G3": values["G3"]["candidates"][arm]["verdict"],
            "G4": values["G4"]["candidates"][arm]["verdict"],
            "G5": values["G5"]["candidates"][arm]["verdict"],
            "G6": values["G6"]["candidates"][arm]["verdict"],
            "G8": values["G8"]["candidates"][arm]["verdict"],
            "G9": values["G9"]["candidates"][arm]["verdict"],
        }
        for row_id in _SITE_VERDICT_ROWS:
            if row_id in values:
                entry[row_id] = values[row_id]["candidates"][arm]["verdict"]
        verdicts[arm] = entry
    return verdicts


def _maybe_gunzip(payload: bytes) -> bytes:
    return gzip.decompress(payload) if payload[:2] == b"\x1f\x8b" else payload


def _open_committed(ref: dict, what: str) -> bytes:
    path = Path(freeze_guard.REPO_ROOT) / ref["path"]
    try:
        payload = freeze_guard._require_committed_document(path)
    except RuntimeError as error:
        raise ValueError(f"{what}: {error}") from error
    digest = hashlib.sha256(payload).hexdigest()
    if digest != ref["sha256"]:
        raise ValueError(
            f"{what}: {ref['path']} sha256 {digest} does not match the committed "
            f"{ref['sha256']}"
        )
    return payload


def _parse_json(payload: bytes, what: str):
    try:
        return json.loads(_maybe_gunzip(payload).decode("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"{what}: cannot parse JSON: {error}") from error


def _parse_jsonl(payload: bytes, what: str):
    try:
        return [
            json.loads(line)
            for line in _maybe_gunzip(payload).decode("utf-8").splitlines()
            if line.strip()
        ]
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"{what}: cannot parse JSONL: {error}") from error


def check_producer(model: str, producer, identity: dict, record: dict, decode_set: str,
                   what: str) -> None:
    """Require a decode manifest's producer to be the model's own engine for the freeze's
    ``decode_set`` (architect r30 §4; selfcheck r2 S2.3; Sol r2 R2.11).

    The producer block is ``{model, model_ref, identity, fingerprints: {checks, posteriors}}``;
    the decode fingerprint is ``fingerprints.checks`` with the freeze's five fields plus the
    decoder's ``model`` and ``policy`` (and labels_sukun's two tau_s fields).
    """
    if not isinstance(producer, dict):
        raise ValueError(f"{what} has no producer")
    fingerprints = producer.get("fingerprints")
    if not isinstance(fingerprints, dict):
        raise ValueError(f"{what} producer has no fingerprints object")
    if set(fingerprints) != {"checks", "posteriors"}:
        raise ValueError(
            f"{what} producer fingerprints must name checks and posteriors, got "
            f"{sorted(fingerprints)}"
        )
    checks = fingerprints["checks"]
    if not isinstance(checks, dict):
        raise ValueError(f"{what} producer fingerprints.checks is not an object")
    if not isinstance(fingerprints["posteriors"], dict):
        raise ValueError(f"{what} producer fingerprints.posteriors is not an object")

    producer_identity = producer.get("identity")
    if not isinstance(producer_identity, dict):
        raise ValueError(f"{what} producer identity is not an object")
    if model == "base":
        expected_identity = identity.get("revision") if isinstance(identity, dict) else None
        got_identity = producer_identity.get("hub_revision")
        if expected_identity is None or got_identity != expected_identity:
            raise ValueError(
                f"{what} producer identity hub_revision {got_identity!r} is not the "
                f"header's {expected_identity!r}"
            )
    else:
        expected_identity = identity.get("sha256") if isinstance(identity, dict) else None
        got_identity = producer_identity.get("checkpoint_sha256")
        if expected_identity is None or got_identity != expected_identity:
            raise ValueError(
                f"{what} producer identity checkpoint_sha256 {got_identity!r} is not "
                f"the header's {expected_identity!r}"
            )

    expected = dict(record["decode"][decode_set])
    if model == "labels_sukun":
        tau_s = checks.get("tau_s")
        reported = checks.get("reported_tau_s")
        if (tau_s != record["tau_s"]["value"]
                or reported != list(record["tau_s"]["reported"])):
            raise ValueError(
                f"{what} for labels_sukun must carry tau_s "
                f"{record['tau_s']['value']!r} and reported_tau_s "
                f"{list(record['tau_s']['reported'])!r}, got {tau_s!r} and {reported!r}"
            )
        expected.update(
            tau_s=record["tau_s"]["value"],
            reported_tau_s=list(record["tau_s"]["reported"]),
        )
    elif "tau_s" in checks or "reported_tau_s" in checks:
        raise ValueError(
            f"{what} for {model} carries tau_s but the model has no dial"
        )
    rest = {
        name: value for name, value in checks.items()
        if name not in ("model", "policy")
    }
    if rest != expected:
        raise ValueError(
            f"{what} fingerprint for {model} is not the freeze's {decode_set} decode"
        )


def _check_ship_a_manifests(sites, identities: dict, cache: dict) -> None:
    for model in MODELS:
        key = verdict_sites.SiteKey("ship_a", model, "")
        ref = sites.decode_manifest(key)
        payload = cache.get((ref["path"], ref["sha256"]))
        if payload is None:
            payload = _open_committed(ref, f"decode_manifest for {tuple(key)}")
            cache[(ref["path"], ref["sha256"])] = payload
        manifest = _parse_json(payload, f"decode_manifest for {tuple(key)}")
        producer = manifest.get("producer") if isinstance(manifest, dict) else None
        if not isinstance(producer, dict):
            raise ValueError(f"ship_a manifest for {model} has no producer")
        if producer.get("identity") != identities[model]:
            raise ValueError(f"ship_a manifest for {model} identity is not the header's")
        if producer.get("fingerprint") != verdict_sites.SHIP_A_ENGINE:
            raise ValueError(
                f"ship_a manifest for {model} fingerprint is not Ship A's own engine"
            )
        margin = producer.get("segment_margin_s")
        if isinstance(margin, bool) or margin != verdict_sites.SHIP_A_PRODUCER[
                "segment_margin_s"]:
            raise ValueError(
                f"ship_a manifest for {model} segment_margin_s {margin!r} is not "
                f"{verdict_sites.SHIP_A_PRODUCER['segment_margin_s']}"
            )
        block = producer.get("block")
        if isinstance(block, bool) or block != verdict_sites.SHIP_A_PRODUCER["block"]:
            raise ValueError(
                f"ship_a manifest for {model} block {block!r} is not "
                f"{verdict_sites.SHIP_A_PRODUCER['block']}"
            )
        stripped = producer.get("sukun_stripped")
        if stripped is not (model == "labels_sukun"):
            raise ValueError(
                f"ship_a manifest for {model} sukun_stripped is {stripped!r}, not "
                f"{model == 'labels_sukun'}"
            )
        if model == "base":
            if "checkpoint_sha256" in producer:
                raise ValueError(
                    "ship_a manifest for base checkpoint_sha256 must be absent "
                    "(a hub revision)"
                )
        else:
            expected = identities[model].get("sha256")
            if expected is None or producer.get("checkpoint_sha256") != expected:
                raise ValueError(
                    f"ship_a manifest for {model} checkpoint_sha256 "
                    f"{producer.get('checkpoint_sha256')!r} is not the model identity's "
                    f"{expected!r}"
                )


def _check_take_margins(sites, record: dict) -> None:
    take_log = _jsonl_rows(
        _load_frozen_input(record, "deliberate_take_log"), compressed=False
    )
    kept = {}
    for row in take_log:
        if not row.get("kept"):
            continue
        identity = (row["site_id"], row["intent"], row["take_n"])
        if identity in kept:
            raise ValueError(
                f"wav_sha256: the take log repeats kept take {identity!r}"
            )
        kept[identity] = row["sha256"]
    keys = [verdict_sites.SiteKey("takes", model, "") for model in MODELS]
    keys += [
        verdict_sites.SiteKey("takes", "labels_sukun", f"tau_s={tau}")
        for tau in record["tau_s"]["reported"]
    ]
    cache: dict = {}

    def payload_for(ref: dict, what: str) -> bytes:
        ident = (ref["path"], ref["sha256"])
        if ident not in cache:
            cache[ident] = _open_committed(ref, what)
        return cache[ident]

    for key in keys:
        artifact = sites.take_margins(key)
        if not isinstance(artifact, dict):
            raise ValueError(f"take_margins for {tuple(key)} is missing")
        artifact_payload = payload_for(artifact, f"take_margins for {tuple(key)}")
        artifact_json = _parse_json(artifact_payload, f"take_margins for {tuple(key)}")
        if not isinstance(artifact_json, dict):
            raise ValueError(f"take_margins for {tuple(key)} is not an object")
        ref = sites.decode_manifest(key)
        manifest_payload = payload_for(ref, f"decode_manifest for {tuple(key)}")
        manifest_json = _parse_json(manifest_payload, f"decode_manifest for {tuple(key)}")
        items = manifest_json.get("items") if isinstance(manifest_json, dict) else None
        if not isinstance(items, list):
            raise ValueError(
                f"take_margins for {tuple(key)}: the take decode manifest holds no items"
            )
        manifest_digests = {}
        for item in items:
            if not isinstance(item, dict):
                raise ValueError(
                    f"wav_sha256: take decode manifest for {tuple(key)} has a malformed item"
                )
            identity = (item.get("site_id"), item.get("intent"), item.get("take_n"))
            if identity in manifest_digests:
                raise ValueError(
                    f"wav_sha256: take decode manifest for {tuple(key)} repeats take "
                    f"{identity!r}"
                )
            manifest_digests[identity] = item.get("wav_sha256")
        if set(manifest_digests) != set(kept):
            missing = sorted(set(kept) - set(manifest_digests))
            extra = sorted(set(manifest_digests) - set(kept))
            raise ValueError(
                f"wav_sha256: take decode manifest for {tuple(key)} is not the kept take "
                f"log: missing={missing[:3]} extra={extra[:3]}"
            )
        for identity, digest in manifest_digests.items():
            if digest != kept[identity]:
                raise ValueError(
                    f"wav_sha256: take decode manifest for {tuple(key)} take {identity!r} "
                    f"carries {digest!r}, not the kept log's {kept[identity]!r}"
                )
        wavs = [item.get("wav_sha256") for item in items]
        if artifact_json.get("wav_sha256") != wavs:
            raise ValueError(
                f"take_margins for {tuple(key)} wav_sha256 list does not equal the take "
                f"decode manifest's items"
            )
        margins = artifact_json.get("margins")
        if not isinstance(margins, list):
            raise ValueError(f"take_margins for {tuple(key)} has no margins list")
        if len(margins) != len(items):
            raise ValueError(
                f"take_margins for {tuple(key)} margins list has {len(margins)} values, "
                f"not the manifest's {len(items)} takes"
            )
        rows = {(row["site_id"], row["intent"]): row for row in sites.rows(key)}
        seen_pairs = set()
        for item, margin in zip(items, margins):
            pair = (item.get("site_id"), item.get("intent"))
            if pair in seen_pairs:
                raise ValueError(
                    f"take_margins for {tuple(key)}: the manifest names take {pair} twice"
                )
            seen_pairs.add(pair)
            if (isinstance(margin, bool) or not isinstance(margin, (int, float))
                    or not math.isfinite(margin)):
                raise ValueError(
                    f"take_margins for {tuple(key)} take {pair} margin {margin!r} is not "
                    f"a finite number"
                )
            row = rows.get(pair)
            if row is None:
                raise ValueError(
                    f"take_margins for {tuple(key)} names take {pair} the takes site file "
                    f"does not hold"
                )
            if margin != row["margin"]:
                raise ValueError(
                    f"take_margins for {tuple(key)} take {pair} margin {margin!r} is not "
                    f"the site row's {row['margin']!r}"
                )
        missing = set(rows) - seen_pairs
        if missing:
            raise ValueError(
                f"take_margins for {tuple(key)} lacks takes the site file holds: "
                f"{sorted(missing)[:5]}"
            )


def _tree_has_path(commit: str, path: str) -> bool:
    result = subprocess.run(
        ["git", "-C", str(freeze_guard.REPO_ROOT), "cat-file", "-e", f"{commit}:{path}"],
        capture_output=True,
    )
    return result.returncode == 0


def _commit_parents(commit: str) -> list[str]:
    result = subprocess.run(
        ["git", "-C", str(freeze_guard.REPO_ROOT), "rev-list", "--parents", "-n", "1", commit],
        capture_output=True, text=True,
    )
    if result.returncode != 0:
        raise ValueError(f"ancestor: cannot read the parents of commit {commit[:12]}")
    return result.stdout.split()[1:]


def _added_commit(path: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(freeze_guard.REPO_ROOT), "--literal-pathspecs", "log",
         "--full-history", "--format=%H", "--", path],
        capture_output=True, text=True,
    )
    candidates = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    if result.returncode != 0:
        raise ValueError(
            f"ancestor: cannot find the commit that added the confirm_1 manifest {path}"
        )
    commits = [
        commit for commit in candidates
        if _tree_has_path(commit, path)
        and all(not _tree_has_path(parent, path) for parent in _commit_parents(commit))
    ]
    if not commits:
        raise ValueError(
            f"ancestor: cannot find the commit that added the confirm_1 manifest {path}"
        )
    if len(commits) != 1:
        raise ValueError(
            f"ancestor: {path} was added {len(commits)} times; refusing multiple additions"
        )
    return commits[0]


def _proper_ancestor(earlier: str, later: str) -> bool:
    if earlier == later:
        return False
    result = subprocess.run(
        ["git", "-C", str(freeze_guard.REPO_ROOT), "merge-base", "--is-ancestor",
         earlier, later],
        capture_output=True,
    )
    return result.returncode == 0


def _git_blob(commit: str, path: str, what: str) -> bytes:
    result = subprocess.run(
        ["git", "-C", str(freeze_guard.REPO_ROOT), "show", f"{commit}:{path}"],
        capture_output=True,
    )
    if result.returncode != 0:
        raise ValueError(
            f"ancestor: cannot read the {what} {path} at commit {commit[:12]}"
        )
    return result.stdout


def _commit_parent(commit: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(freeze_guard.REPO_ROOT), "rev-parse", "--verify", f"{commit}^"],
        capture_output=True, text=True,
    )
    parent = result.stdout.strip()
    if result.returncode != 0 or not parent:
        raise ValueError(f"ancestor: cannot find the parent of commit {commit[:12]}")
    return parent


def _check_order(confirm_refs: dict, frame_ref: dict) -> None:
    commits = {
        model: _added_commit(confirm_refs[model]["path"]) for model in MODELS
    }
    frame_commit = _added_commit(frame_ref["path"])
    early = {
        "base": confirm_refs["base"], "h448": confirm_refs["h448"],
        "frame_list": frame_ref,
    }
    for arm in ARMS:
        arm_commit = commits[arm]
        parent = _commit_parent(arm_commit)
        for name, ref in early.items():
            added = frame_commit if name == "frame_list" else commits[name]
            if not _proper_ancestor(added, arm_commit):
                raise ValueError(
                    f"ancestor: the {name} commit {added[:12]} is not a proper ancestor "
                    f"of {arm}'s confirm_1 manifest commit {arm_commit[:12]}"
                )
            blob = _git_blob(parent, ref["path"], name)
            if hashlib.sha256(blob).hexdigest() != ref["sha256"]:
                raise ValueError(
                    f"ancestor: the {name} {ref['path']} bytes at the parent of {arm}'s "
                    f"adding commit are not the header's sha256"
                )
        blob = _git_blob(arm_commit, confirm_refs[arm]["path"], f"{arm} confirm_1 manifest")
        if hashlib.sha256(blob).hexdigest() != confirm_refs[arm]["sha256"]:
            raise ValueError(
                f"ancestor: the {arm} confirm_1 manifest changed after its adding commit "
                f"{arm_commit[:12]}"
            )


def _positive_frame_int(row: dict, field: str, key: str) -> int:
    value = row[field]
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"frame item {key} {field} {value!r} is not a positive integer")
    return value


def _check_site_manifests(sites, record: dict, grades, universe: dict) -> dict:
    """Open, hash and bind every named decode manifest; return the confirm.1 reads."""
    identities = sites.identities()
    if not isinstance(identities, dict):
        raise ValueError("decode_manifest: the site header's model identities are missing")
    confirm_refs = sites.confirm_1_manifests()
    if not isinstance(confirm_refs, dict) or set(confirm_refs) != set(MODELS):
        raise ValueError(
            f"confirm_1_manifests must name exactly {MODELS}, got {confirm_refs!r}"
        )
    for arm in ARMS:
        basename = Path(confirm_refs[arm]["path"]).name
        canonical = (f"{arm}.confirm_1.json", f"{arm}.confirm_1.json.gz")
        if basename not in canonical:
            raise ValueError(
                f"confirm_1_manifests[{arm}] path {confirm_refs[arm]['path']!r} must be "
                f"named {canonical[0]} or {canonical[1]}"
            )
    cache: dict = {}

    def payload_for(ref: dict, what: str) -> bytes:
        ident = (ref["path"], ref["sha256"])
        if ident not in cache:
            cache[ident] = _open_committed(ref, what)
        return cache[ident]

    non_frozen: dict = {}
    for key in sites.keys():
        ref = sites.decode_manifest(key)
        payload = payload_for(ref, f"decode_manifest for {tuple(key)}")
        if (key.kind, key.model) in verdict_sites.MANIFEST_INPUTS:
            continue  # the format module bound it to the frozen input; its bytes are hashed above
        if key.kind in ("look_words", "panel", "takes", "plants"):
            non_frozen.setdefault(
                (key.kind, key.model, ref["path"], ref["sha256"]), (key, payload))

    for model in MODELS:
        look_ref = sites.decode_manifest(verdict_sites.SiteKey("look_words", model, ""))
        panels = [sites.decode_manifest(verdict_sites.SiteKey("panel", model, ""))]
        if model == "labels_sukun":
            panels += [
                sites.decode_manifest(
                    verdict_sites.SiteKey("panel", "labels_sukun", f"tau_s={tau}"))
                for tau in record["tau_s"]["reported"]
            ]
        if any(ref != look_ref for ref in panels):
            raise ValueError(
                f"site files look_words and panel for {model} do not name the same manifest"
            )
        takes_ref = sites.decode_manifest(verdict_sites.SiteKey("takes", model, ""))
        if model == "labels_sukun":
            for tau in record["tau_s"]["reported"]:
                ref = sites.decode_manifest(
                    verdict_sites.SiteKey("takes", "labels_sukun", f"tau_s={tau}"))
                if ref != takes_ref:
                    raise ValueError(
                        f"takes files for labels_sukun do not name the same manifest"
                    )

    confirm_manifests = {}
    for model in MODELS:
        ref = confirm_refs[model]
        payload = payload_for(
            ref, f"decode_manifest confirm_1_manifests[{model}]")
        confirm_manifests[model] = _parse_json(
            payload, f"decode_manifest confirm_1_manifests[{model}]")
        verdict_frame.check_pins(
            confirm_manifests[model], record, f"confirm_1 manifest for {model}")

    for model in verdict_sites.FLAG_TASHKEEL_MODELS:
        ref = sites.decode_manifest(verdict_sites.SiteKey("flag_tashkeel", model, ""))
        if ref != confirm_refs[model]:
            raise ValueError(
                f"flag_tashkeel file for {model} does not name the model's confirm_1 manifest"
            )
    for tau in record["tau_s"]["reported"]:
        key = verdict_sites.SiteKey("tau_s_words", "labels_sukun", f"tau_s={tau}")
        if sites.decode_manifest(key) != confirm_refs["labels_sukun"]:
            raise ValueError(
                f"tau_s_words file for {key.variant} does not name labels_sukun's confirm_1 "
                f"manifest"
            )

    for (kind, model, _, _), (key, payload) in non_frozen.items():
        what = f"{kind} decode manifest for {model}"
        manifest = _parse_json(payload, f"decode_manifest for {tuple(key)}")
        producer = manifest.get("producer") if isinstance(manifest, dict) else None
        check_producer(
            model, producer, identities[model], record, verdict_sites.DECODE_OF[kind], what,
        )

    items_by_model = {}
    for model in MODELS:
        manifest = confirm_manifests[model]
        producer = manifest.get("producer") if isinstance(manifest, dict) else None
        check_producer(
            model, producer, identities[model], record, "fresh_look",
            f"confirm_1 manifest for {model}",
        )
        items = manifest.get("items")
        if not isinstance(items, list):
            raise ValueError(f"confirm_1 manifest for {model} has no frame items")
        mapping = {}
        for item in items:
            if not isinstance(item, dict) or "key" not in item:
                raise ValueError(
                    f"confirm_1 manifest for {model} frame item is malformed"
                )
            if item["key"] in mapping:
                raise ValueError(
                    f"confirm_1 manifest for {model} frame has duplicate item {item['key']}"
                )
            mapping[item["key"]] = item
        items_by_model[model] = mapping

    frame_ref = sites.frame_list()
    if not isinstance(frame_ref, dict):
        raise ValueError("frame_list is missing from the site header")
    frame_rows = _parse_jsonl(
        payload_for(frame_ref, "frame_list"), "frame_list")

    expected_provenance = {
        "list_sha256": frame_ref["sha256"],
        "base_manifest_sha256": confirm_refs["base"]["sha256"],
        "h448_manifest_sha256": confirm_refs["h448"]["sha256"],
    }
    for arm in ARMS:
        relative = verdict_frame.arm_provenance_path(confirm_refs[arm]["path"])
        provenance_path = Path(freeze_guard.REPO_ROOT) / relative
        try:
            provenance_payload = freeze_guard._require_committed_document(provenance_path)
        except RuntimeError as error:
            raise ValueError(
                f"{arm} confirm_1_frame provenance {relative}: {error}") from error
        provenance = _parse_json(provenance_payload, f"{arm} confirm_1_frame provenance")
        verdict_frame.check_provenance(provenance, expected_provenance, arm)

    grade_rows = grades.rows(GradeKey(CONFIRM_1, "h448", "strict", "off", "checks"))
    graded_keys = {row["key"] for row in grade_rows}
    frame_groups = verdict_frame.groups(
        universe, record["ungradable"]["rule"], frame_rows, graded_keys)
    placement_fields = frozenset(
        {"key", "surah", "ayah", "start_word", "words", "gating"})
    placements = {
        row["key"]: row for row in frame_rows
        if isinstance(row, dict) and set(row) == placement_fields
    }
    for model in MODELS:
        actual = set(items_by_model[model])
        expected_keys = set(placements)
        if actual != expected_keys:
            missing = sorted(expected_keys - actual)
            extra = sorted(actual - expected_keys)
            raise ValueError(
                f"frame: confirm_1 manifest for {model} does not hold exactly the frame "
                f"placements: missing={missing[:3]} extra={extra[:3]}"
            )
    frame = {}
    for key, frame_row in placements.items():
        for model in MODELS:
            if key not in items_by_model[model]:
                raise ValueError(
                    f"confirm_1 manifest for {model} frame is missing item {key}"
                )
        base_margins = items_by_model["base"][key].get("margins")
        if not isinstance(base_margins, dict):
            raise ValueError(f"frame item {key} has no margins")
        start_word = _positive_frame_int(frame_row, "start_word", key)
        words = _positive_frame_int(frame_row, "words", key)
        expected_words = {str(word) for word in range(start_word, start_word + words)}
        for model in MODELS:
            item = items_by_model[model][key]
            if (item.get("surah") != frame_row["surah"]
                    or item.get("ayah") != frame_row["ayah"]
                    or item.get("start_word") != frame_row["start_word"]
                    or bool(item.get("gating")) != bool(frame_row["gating"])):
                raise ValueError(
                    f"confirm_1 manifest for {model} frame item {key} does not match the "
                    f"frame list"
                )
            margins = item.get("margins")
            if not isinstance(margins, dict):
                raise ValueError(
                    f"confirm_1 manifest for {model} frame item {key} has no margins"
                )
            if set(margins) != expected_words:
                raise ValueError(
                    f"frame: confirm_1 manifest for {model} frame item {key} margin words "
                    f"are not the contiguous window {start_word}..{start_word + words - 1}"
                )
            for word, value in margins.items():
                if (isinstance(value, bool)
                        or not isinstance(value, (int, float))
                        or not math.isfinite(value)):
                    raise ValueError(
                        f"confirm_1 manifest for {model} frame item {key} margin {word!r} "
                        f"is not a finite number"
                    )
        frozen_item = universe.get(key)
        if frozen_item is None:
            raise ValueError(
                f"frame item {key} is not in the frozen confirm.1 manifest"
            )
        ayah = (int(frame_row["surah"]), int(frame_row["ayah"]))
        if ayah != frozen_item["ayah"]:
            raise ValueError(
                f"frame item {key} is at {ayah[0]}:{ayah[1]}, not the frozen confirm.1 "
                f"manifest's {frozen_item['ayah']}"
            )
        if bool(frame_row["gating"]) != frozen_item["gating"]:
            raise ValueError(
                f"frame item {key} gating {frame_row['gating']!r} is not the frozen "
                f"confirm.1 manifest's {frozen_item['gating']!r}"
            )
        if (not base_margins
                or start_word != min(int(word) for word in base_margins)):
            raise ValueError(
                f"frame item {key} start_word {frame_row['start_word']!r} is not the "
                f"smallest margins word"
            )
        frame[key] = {
            "key": key, "surah": frame_row["surah"], "ayah": frame_row["ayah"],
            "start_word": frame_row["start_word"], "margins": dict(base_margins),
            "gating": frame_row["gating"],
        }

    grade_words = {(row["key"], row["word"]) for row in grade_rows}
    frame_words = {
        (key, int(word)) for key, item in frame.items() for word in item["margins"]
    }
    if grade_words != frame_words:
        raise ValueError(
            "the confirm_1 grade universe is not the frame's margins words"
        )

    _check_ship_a_manifests(sites, identities, cache)
    _check_order(confirm_refs, frame_ref)
    return {
        "manifests": confirm_manifests,
        "items": items_by_model,
        "frame": frame,
        "listed": frozenset(frame_groups.listed),
    }


def run(run_dir) -> dict:
    """Run the verdict readout over ``run_dir`` and the committed freeze."""
    record = freeze_guard._validated_freeze()
    record_sha256 = hashlib.sha256(
        Path(freeze_guard.FREEZE_RECORD).read_bytes()
    ).hexdigest()
    _check_statistics(record)
    amendments = verdict_amendments.read_amendments()
    grades = verdict_grades.read_run(run_dir, record, record_sha256)
    expected = _expected_universe(record)
    sites = None
    confirm_1 = None
    listed = frozenset()
    if (Path(run_dir) / verdict_sites.SITES_FILE).is_file():
        sites = verdict_sites.read_sites(run_dir, record, record_sha256)
        confirm_1 = _check_site_manifests(
            sites, record, grades, expected[CONFIRM_1])
        listed = confirm_1["listed"]
    _check_universe(grades, expected, record, listed=listed)
    values, unavailable = _compute_rows(grades, record, sites, confirm_1=confirm_1)
    values.update(verdict_arm_logs.arm_lines(record))
    if sites is not None:
        _check_take_margins(sites, record)
    if sites is None:
        unavailable = {
            **{row_id: _SITE_ROWS_REASON for row_id in SITE_ROWS},
            **unavailable,
        }
    rows = _readout_rows(values, unavailable)
    verdict_registry.check_complete(rows)
    verdict_registry.check_sublines(rows)
    return {
        "schema": SCHEMA,
        "freeze_record_sha256": record_sha256,
        "statistics": record["statistics"],
        "documents": {
            "freeze": record["documents"],
            "amendments": amendments,
        },
        "attestation": verdict_amendments.attestation(record),
        "rows": _publish(rows),
        "verdicts": _verdicts(values),
        "citations": CITATIONS,
    }
