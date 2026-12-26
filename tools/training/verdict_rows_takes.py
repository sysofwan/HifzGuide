"""G2, X1, S4 and FINAL_WASL, read from the #341 takes site files (#348, PR 3a)."""

from __future__ import annotations

import math

from training import freeze_calc
from training import verdict_stats
from training.verdict_rows_common import (
    ARMS,
    DIAL_MODELS,
    MODELS,
    _caught,
    _frozen_path,
    _interval,
    _jsonl,
)
from training.verdict_sites import SiteKey, Sites

RERECORDED_SITES = ("mid_word:75:38:28", "mid_word:84:5:4")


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


def _registered_sites(record, deliberate, load_input) -> tuple[list[str], list[str]]:
    """The #341 registered mid-word and final-wasl sites, by amendment A4's take-log rule."""
    load_input("deliberate_take_log")  # digest-checked before the canonical reader opens it
    take_log = freeze_calc.read_take_log(_frozen_path(record, "deliberate_take_log"))
    mid_listed = [row["site_id"] for row in deliberate if row["stratum"] == "mid_word"]
    n_mid_word = record["g2"]["n_mid_word"]
    if len(mid_listed) < n_mid_word:
        raise ValueError(
            f"deliberate_sites lists {len(mid_listed)} mid_word sites, fewer than the g2 "
            f"n_mid_word {n_mid_word}"
        )
    recorded = freeze_calc.g2_n(take_log, mid_listed)
    if recorded != n_mid_word:
        raise ValueError(
            f"the take log records {recorded} whole mid_word sites, not the g2 n_mid_word "
            f"{n_mid_word}"
        )
    final = [row["site_id"] for row in deliberate if row["stratum"] == "final_wasl"]
    registered_mid = mid_listed[:n_mid_word]
    kept = freeze_calc.kept_take_intents(take_log)
    for site in (*registered_mid, *final):
        intents = kept.get(site, set())
        if not {"correct", "drop"} <= intents:
            missing = ", ".join(sorted({"correct", "drop"} - intents))
            raise ValueError(
                f"takes intent: the take log does not keep the {missing} take of site {site!r}"
            )
    whole = {
        site for site, intents in kept.items()
        if {"correct", "drop"} <= intents
    }
    registered = set(registered_mid) | set(final)
    if whole != registered:
        raise ValueError(
            f"takes intent: the take log's whole sites differ from the registered sites: "
            f"extra={sorted(whole - registered)[:5]} missing={sorted(registered - whole)[:5]}"
        )
    return registered_mid, final


def values(record, sites: Sites, load_input) -> dict:
    deliberate = _jsonl(load_input("deliberate_sites"))
    prescribed = {
        row["site_id"]: row["prescribed"]
        for row in _jsonl(load_input("deliberate_take_references"))
    }
    mid_sites, final_sites = _registered_sites(record, deliberate, load_input)
    mid_universe = sorted(set(mid_sites))
    expected_pairs = {
        (site, intent) for site in (*mid_sites, *final_sites) for intent in ("correct", "drop")
    }

    take_rows = {model: sites.rows(SiteKey("takes", model, "")) for model in MODELS}
    strata = {row["site_id"]: row["stratum"] for row in deliberate}
    take_keys = [SiteKey("takes", model, "") for model in MODELS] + [
        SiteKey("takes", "labels_sukun", f"tau_s={tau}")
        for tau in record["tau_s"]["reported"]
    ]
    for key in take_keys:
        rows = sites.rows(key)
        pairs = {(row["site_id"], row["intent"]) for row in rows}
        if pairs != expected_pairs:
            missing = sorted(expected_pairs - pairs)
            extra = sorted(pairs - expected_pairs)
            raise ValueError(
                f"takes file {tuple(key)} does not hold exactly the kept takes of the site "
                f"list: missing={missing[:5]} extra={extra[:5]}"
            )
        for row in rows:
            expected_stratum = strata.get(row["site_id"])
            if row["stratum"] != expected_stratum:
                raise ValueError(
                    f"takes file {tuple(key)} site {row['site_id']} stratum "
                    f"{row['stratum']!r} is not the frozen site's {expected_stratum!r}"
                )
            expected_prescribed = prescribed.get(row["site_id"])
            if row["prescribed"] != expected_prescribed:
                raise ValueError(
                    f"takes file {tuple(key)} site {row['site_id']} prescribed "
                    f"{row['prescribed']!r} is not the frozen reference's "
                    f"{expected_prescribed!r}"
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
    x1_h448 = x1_diff("h448")
    x1_dial = {str(tau): dict(x1_h448) for tau in record["tau"]["values"]}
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
