"""S1, S2, S3 and TAU_S_REPORTED, and the confirm.1 sukun slots (#348, PR 3a).

S1 is derived from the frozen truth-panel inputs and the model-free sizing rule. S2, S3,
TAU_S_REPORTED and the per-mark sukun/shaddah cells are computed from each model's committed
confirm.1 decode manifest with the freeze's own S3 loop (``freeze_calc.s3_slot_records``) and
the ``site_outcomes`` engine (architect r30 §1, §3).
"""

from __future__ import annotations

import math
from bisect import bisect_right

from tadabur import sukun_reference
from tadabur.truth_sites import HELD, SHADDAH, SUKUN, TruthSite

from training import clean_tlog_freeze
from training import counterfactual_eval
from training import decoding
from training import freeze_calc
from training import muraja_policy
from training import site_outcomes
from training import verdict_stats
from training.verdict_grades import GradeKey
from training.verdict_rows_common import (
    HARAKAS,
    MODELS,
    _frozen_path,
    _interval,
    _json,
    _jsonl,
)
from training.verdict_sites import SiteKey, Sites

S3_MARGIN_PTS = 5.0
_NOT_APPLICABLE = {"verdict": "not_applicable"}


def _case_truth_site(key: str, reference: str, site) -> TruthSite:
    geminate = site.case == sukun_reference.GEMINATE
    prescribed = HELD if geminate else SUKUN
    return TruthSite(
        site_id=f"{key}#{site.index}", source="fresh_look", assumes_competent_reciter=True,
        audio_filename="", shard=None, start_sample=0, end_sample=None, audio_sha256=None,
        surah_ayah="", reference=reference, reference_index=site.index,
        mark=SHADDAH if geminate else SUKUN, prescribed=prescribed, heard=prescribed,
        stratum="", stratum_population=1,
    )


def _panel_inputs(record: dict, load_input):
    """The frozen truth-panel draw, the owner's heard marks, and the derived S1 population."""
    draw = _json(load_input("truth_panel_draw"))
    worklist = _jsonl(load_input("truth_panel_worklist"))
    verdict_rows = _jsonl(load_input("truth_panel_verdicts"))
    dial = _json(load_input("dial_manifest_base_look"))
    start_words = {item["key"]: int(item["start_word"]) for item in dial["items"]}
    panel_sites = clean_tlog_freeze._panel_sites(draw, worklist, verdict_rows, start_words)
    sizing_rows = _jsonl(load_input("substitution_sizing_words"))
    dropped = {"base": set(), "h448": set()}
    for row in sizing_rows:
        if row.get("scoring") == "strict" and row.get("model") in dropped:
            for slot in row.get("slot_outcomes", []):
                if slot.get("outcome") == "dropped":
                    dropped[row["model"]].add((row["key"], row["word"], slot.get("mark")))
    heard = {row["site_id"]: row.get("heard") for row in verdict_rows}
    flags = {"base": {}, "h448": {}}
    population = []
    for site in panel_sites:
        identity = (site["key"], site["word"], site["prescribed"])
        for model in flags:
            flags[model][site["id"]] = identity in dropped[model]
        if (site.get("prescribed") in HARAKAS and site.get("heard") in HARAKAS
                and (flags["base"][site["id"]] or flags["h448"][site["id"]])):
            population.append(site["id"])
    return draw, heard, flags, sorted(population)


def _panel_rows(sites: Sites, record: dict, draw: dict) -> dict:
    """Read and validate the panel files: the draw's items, prescribed marks, S1 population."""
    draw_by_id = {item["item_id"]: item for item in draw["items"]}
    draw_ids = set(draw_by_id)
    keys = [SiteKey("panel", model, "") for model in MODELS]
    keys += [
        SiteKey("panel", "labels_sukun", f"tau_s={tau}")
        for tau in record["tau_s"]["reported"]
    ]
    maps = {}
    for key in keys:
        rows = sites.rows(key)
        ids = {row["site_id"] for row in rows}
        if ids != draw_ids:
            raise ValueError(
                f"panel file {tuple(key)} does not hold exactly the truth-panel draw's items"
            )
        for row in rows:
            expected = draw_by_id[row["site_id"]].get("prescribed")
            if row["prescribed"] != expected:
                raise ValueError(
                    f"panel file {tuple(key)} site {row['site_id']} prescribed "
                    f"{row['prescribed']!r} is not the draw's {expected!r}"
                )
        maps[key] = {row["site_id"]: row for row in rows}
    return maps


def _compute_slots(grades, record: dict, load_input, confirm_1: dict):
    """The S3/S2 slots and the per-mark sukun cells, from the confirm.1 decode manifests.

    S3 and the per-mark cells are the freeze's own S3 loop on the WHOLE-AYAH phonemes and
    global word numbers (architect r30 §1, §3; selfcheck r2 S2.1); the window reference is
    X2's alone.
    """
    frame = confirm_1["frame"]
    items = confirm_1["items"]
    keys = sorted(key for key, row in frame.items() if row.get("gating"))
    text = muraja_policy.MurajaText(_frozen_path(record, "quran_db"))
    graded = {}
    for row in grades.rows(GradeKey("fresh_confirm_1", "base", "strict", "off", "checks")):
        if row["gating"] and row["graded"]:
            graded.setdefault(row["key"], set()).add(row["word"])
    load_input("label_set_seen_ayat")
    seen = freeze_calc.read_seen_ayat(
        _frozen_path(record, "label_set_seen_ayat"),
        label_set_manifest_sha256=record["inputs"]["label_set_manifest"]["sha256"],
    )
    taus = record["tau_s"]["reported"]
    slots = []
    cells = {model: {} for model in MODELS}
    for key in keys:
        frame_item = frame[key]
        surah, ayah = int(frame_item["surah"]), int(frame_item["ayah"])
        whole = text.phonemes(surah, ayah)
        offsets = freeze_calc.word_offsets(whole)
        graded_words = graded.get(key, set())
        waqf_words = clean_tlog_freeze._waqf_words(text, surah, ayah, graded_words)
        base_decode = decoding.committed_text(items["base"][key]["checks"])
        base_rows = freeze_calc.s3_slot_records(
            frame_item, base_decode, whole, offsets=offsets,
            graded_words=graded_words, waqf_words=waqf_words,
        )
        if base_rows:
            truth = [
                freeze_calc._sukun_truth_site(
                    f"{key}#{row['ref_index']}", whole, row["ref_index"])
                for row in base_rows
            ]

            def committed(checks):
                outcomes = site_outcomes.item_outcomes(
                    truth, decoding.committed_text(checks))
                return {
                    row["ref_index"]: outcomes[f"{key}#{row['ref_index']}"].committed
                    for row in base_rows
                }

            labels_item = items["labels_sukun"][key]
            main = committed(labels_item["checks"])
            reported = labels_item.get("checks_reported_tau_s")
            if not isinstance(reported, list):
                raise ValueError(
                    f"confirm.1 manifest for labels_sukun has no checks_reported_tau_s list"
                )
            reported_by_tau = {}
            for entry in reported:
                if (not isinstance(entry, dict)
                        or set(entry) != {"tau_s", "checks"}
                        or isinstance(entry["tau_s"], bool)
                        or not isinstance(entry["tau_s"], (int, float))):
                    raise ValueError(
                        f"confirm.1 manifest for labels_sukun has a malformed "
                        f"checks_reported_tau_s entry"
                    )
                value = float(entry["tau_s"])
                if value in reported_by_tau:
                    raise ValueError(
                        f"confirm.1 manifest for labels_sukun repeats checks_reported_tau_s "
                        f"for tau_s {value!r}"
                    )
                reported_by_tau[value] = entry["checks"]
            variants = {}
            for tau in taus:
                if float(tau) not in reported_by_tau:
                    raise ValueError(
                        f"confirm.1 manifest for labels_sukun lacks "
                        f"checks_reported_tau_s for tau_s {float(tau)!r}"
                    )
                variants[tau] = committed(reported_by_tau[float(tau)])
            for row in base_rows:
                ref_index = row["ref_index"]
                slots.append({
                    "key": key, "ref_index": ref_index, "surah": surah, "ayah": ayah,
                    "base_heard": row["heard"],
                    "labels_committed": main[ref_index],
                    "variants": {tau: variants[tau][ref_index] for tau in taus},
                    "seen": (surah, ayah) in seen,
                })

        placed = {int(word) for word in frame_item["margins"]}
        sites = [
            site for site in sukun_reference.sukun_sites(whole, offsets)
            if bisect_right(offsets, site.index) in placed
        ]
        if not sites:
            continue
        truth_sites = [_case_truth_site(key, whole, site) for site in sites]
        for model in MODELS:
            decode = decoding.committed_text(items[model][key]["checks"])
            outcomes = site_outcomes.item_outcomes(truth_sites, decode)
            table = cells[model]
            for site, truth_site in zip(sites, truth_sites):
                outcome = outcomes[truth_site.site_id]
                cell = table.setdefault(
                    site.case, {"slots": 0, "committed": 0, "correct": 0})
                cell["slots"] += 1
                cell["committed"] += outcome.committed is not None
                cell["correct"] += outcome.committed == truth_site.prescribed

    for model, table in cells.items():
        for cell in table.values():
            cell["commit_rate"] = (
                None if cell["slots"] == 0 else cell["committed"] / cell["slots"]
            )
            cell["accuracy"] = (
                None if cell["committed"] == 0 else cell["correct"] / cell["committed"]
            )
    return slots, cells


def _s3_statistic(draw, slots, committed_of):
    pool = [slot for slot in slots if slot["base_heard"] is None]
    seen = [slot for slot in pool if slot["seen"]]
    unseen = [slot for slot in pool if not slot["seen"]]
    seen_hits = sum(1 for slot in seen if committed_of(slot) == "sukun")
    unseen_hits = sum(1 for slot in unseen if committed_of(slot) == "sukun")

    def sums(group, event):
        totals: dict = {}
        for slot in group:
            totals[slot["surah"]] = totals.get(slot["surah"], 0.0) + event(slot)
        return totals

    hit = lambda slot: float(committed_of(slot) == "sukun")  # noqa: E731
    one = lambda slot: 1.0  # noqa: E731
    seen_num, seen_den = sums(seen, hit), sums(seen, one)
    unseen_num, unseen_den = sums(unseen, hit), sums(unseen, one)
    seen_rate = seen_hits / len(seen) if seen else math.nan
    unseen_rate = unseen_hits / len(unseen) if unseen else math.nan
    point = 100.0 * (seen_rate - unseen_rate)
    replicates = 100.0 * (
        draw.ratios(seen_num, seen_den) - draw.ratios(unseen_num, unseen_den)
    )
    return {
        "point": point,
        "replicates": replicates,
        "seen_slots": len(seen),
        "unseen_slots": len(unseen),
        "seen_hits": seen_hits,
        "unseen_hits": unseen_hits,
        "seen_rate_pts": 100.0 * seen_rate,
        "unseen_rate_pts": 100.0 * unseen_rate,
    }


def values(record, sites: Sites, grades, draw, load_input, confirm_1=None) -> dict:
    draw_value, heard, flags, population = _panel_inputs(record, load_input)
    panel = _panel_rows(sites, record, draw_value)
    if len(population) != record["s1"]["population_n"]:
        raise ValueError(
            f"s1 population_n {record['s1']['population_n']!r} is not the derived panel's "
            f"{len(population)} items"
        )
    for model in ("base", "h448"):
        rows = panel[SiteKey("panel", model, "")]
        for item_id in population:
            if rows[item_id]["harness_dropped"] != flags[model][item_id]:
                raise ValueError(
                    f"panel file for {model} harness_dropped at {item_id} disagrees with the "
                    f"frozen sizing rows"
                )
    weights = {
        item["item_id"]: draw_value["strata"][item["strata"][0]]["weight"]
        for item in draw_value["items"]
    }
    main_panel = panel[SiteKey("panel", "labels_sukun", "")]
    hits = [site for site in population if main_panel[site]["harness_heard_at_site"] == "sukun"]
    count = len(hits)
    ceiling = record["s1"]["ceiling_items"]
    demoted = bool(record["s1"]["demoted"])
    total_weight = sum(weights[site] for site in population)
    s1_candidate = {
        "count": count,
        "population_n": len(population),
        "ceiling_items": ceiling,
        "demoted": demoted,
        "verdict": "reported" if demoted else ("pass" if count <= ceiling else "fail"),
        "ht_weighted_rate": (
            None if total_weight == 0
            else sum(weights[site] for site in hits) / total_weight
        ),
        "wilson": list(counterfactual_eval.wilson_interval(count, len(population))),
    }

    out = {
        "S1": {
            "candidates": {
                "control": dict(_NOT_APPLICABLE),
                "labels_sukun": s1_candidate,
            },
            "h448_dial": {
                str(tau): dict(_NOT_APPLICABLE) for tau in record["tau"]["values"]
            },
        },
    }

    if confirm_1 is not None:
        slots, cells = _compute_slots(grades, record, load_input, confirm_1)
        s3 = _s3_statistic(draw, slots, lambda slot: slot["labels_committed"])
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
            passed = verdict_stats.gap_within_ceiling(
                s3["seen_hits"], s3["seen_slots"],
                s3["unseen_hits"], s3["unseen_slots"], S3_MARGIN_PTS,
            )
            s3_interval["verdict"] = "pass" if passed else "fail"

        heard_slots = [slot for slot in slots if slot["base_heard"] in HARAKAS]
        none_slots = [slot for slot in slots if slot["base_heard"] is None]
        p_haraka = (
            sum(1 for slot in heard_slots if slot["labels_committed"] == "sukun")
            / len(heard_slots) if heard_slots else None
        )
        p_none = (
            sum(1 for slot in none_slots if slot["labels_committed"] == "sukun")
            / len(none_slots) if none_slots else None
        )
        ratio = (
            p_haraka / p_none
            if p_haraka is not None and p_none not in (None, 0) else None
        )
        out["S2"] = {
            "model": "labels_sukun",
            "harness": {"status": "not observable", "value": None},
            "decode_level": {
                "p_sukun_given_base_haraka": p_haraka,
                "p_sukun_given_base_none": p_none,
                "ratio": ratio,
            },
        }
        out["S3"] = {
            "candidates": {
                "control": dict(_NOT_APPLICABLE),
                "labels_sukun": s3_interval,
            },
            "h448_dial": {
                str(tau): dict(_NOT_APPLICABLE) for tau in record["tau"]["values"]
            },
        }
        out["_SUKUN_CELLS"] = cells

        # TAU_S_REPORTED
        h448_strict = [
            row for row in grades.rows(
                GradeKey("fresh_confirm_1", "h448", "strict", "off", "checks"))
            if row["gating"]
        ]
        labels_strict = {
            (row["key"], row["word"])
            for row in grades.rows(
                GradeKey("fresh_confirm_1", "labels_sukun", "strict", "on", "checks"))
            if row["gating"]
        }
        frame = confirm_1["frame"]
        den: dict = {}
        for row in h448_strict:
            den[row["cluster"]] = den.get(row["cluster"], 0.0) + float(
                row["graded"] and row["flagged"])
        den_total = sum(den.values())
        tau_s_values = {}
        for tau in record["tau_s"]["reported"]:
            variant = f"tau_s={tau}"
            tau_words = sites.rows(SiteKey("tau_s_words", "labels_sukun", variant))
            identities = {(row["key"], row["word"]) for row in tau_words}
            if identities != labels_strict:
                raise ValueError(
                    f"tau_s_words file for {variant} is not labels_sukun's strict flag-on "
                    f"confirm.1 gating word set"
                )
            for row in tau_words:
                expected_surah = int(frame[row["key"]]["surah"])
                if row["surah"] != expected_surah:
                    raise ValueError(
                        f"tau_s_words file for {variant} site {row['key']} surah "
                        f"{row['surah']!r} is not the frame's {expected_surah}"
                    )
            num: dict = {}
            for row in tau_words:
                num[row["surah"]] = num.get(row["surah"], 0.0) + float(
                    row["graded"] and row["flagged"])
            point = math.nan if den_total == 0 else sum(num.values()) / den_total
            h1 = _interval(point, draw.ratios(num, den))
            variant_panel = panel[SiteKey("panel", "labels_sukun", variant)]
            variant_takes = sites.rows(SiteKey("takes", "labels_sukun", variant))
            variant_s3 = _s3_statistic(
                draw, slots, lambda slot, tau=tau: slot["variants"][tau])
            tau_s_values[str(tau)] = {
                "H1": h1,
                "S1": {
                    "count": sum(
                        1 for site in population
                        if variant_panel[site]["harness_heard_at_site"] == "sukun"
                    )
                },
                "S3": {"point": variant_s3["point"]},
                "S4": {
                    "count": sum(
                        1 for row in variant_takes
                        if row["stratum"] == "mid_word" and row["intent"] == "correct"
                        and row["harness_heard_at_site"] == "sukun"
                    )
                },
            }
        out["TAU_S_REPORTED"] = {"tau_s": tau_s_values}
    return out
