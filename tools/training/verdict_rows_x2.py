"""X2: ambiguous-skeleton accuracy against the baseline comparator (#348, PR 3a)."""

from __future__ import annotations

from training.verdict_rows_common import ARMS, MODELS, _by_cluster, _interval
from training.verdict_sites import SiteKey, Sites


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


def values(record, sites: Sites, draw, comparator, ceiling_pts) -> dict:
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

    comparator_rows = {(row["key"], row["word"]): row for row in files[comparator]}
    models = {}
    for model in MODELS:
        rows = files[model]
        reached = [row for row in rows if row["reached"]]
        both = [
            row for row in rows
            if row["reached"] and comparator_rows[(row["key"], row["word"])]["reached"]
        ]
        models[model] = {
            "words": len(rows),
            "accuracy_pts": 100.0 * sum(row["correct"] for row in rows) / len(rows),
            "coverage_pts": 100.0 * len(reached) / len(rows),
            "own_reached_accuracy_pts": (
                None if not reached
                else 100.0 * sum(row["correct"] for row in reached) / len(reached)
            ),
            "both_reached": {
                "words": len(both),
                "accuracy_pts": (
                    None if not both
                    else 100.0 * sum(row["correct"] for row in both) / len(both)
                ),
                "coverage_pts": 100.0 * len(both) / len(rows),
            },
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
