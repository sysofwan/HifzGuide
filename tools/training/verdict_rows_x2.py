"""X2: ambiguous-skeleton accuracy from the committed confirm.1 decode manifests (#348, PR 3a).

The registered universe is every vowel-bearing reference word of a gating item whose skeleton
is in the committed text prior's ambiguity set; a word a model's decode never reached scores
wrong. The scoring is ``x2_sizing``'s own code and ``minimal_pairs.decoded_words``; the
comparator and ceiling are passed in from their one named place in ``verdict_readout``.
"""

from __future__ import annotations

import gzip
import hashlib
import importlib.metadata
import json
from bisect import bisect_right
from pathlib import Path

from training import decoding
from training import minimal_pairs
from training import verdict_stats
from training import x2_sizing
from training import x2_text_prior
from training.verdict_rows_common import (
    ARMS,
    MODELS,
    _frozen_path,
    _interval,
    _json,
)
from training.verdict_sites import Sites

PINNED_PHONETIZER = "0.5.2"
#: Amendment 2 §B1 pins the committed text-prior artifact's bytes.
SIGNED_PRIORS_SHA256 = "c27d487326e95c0b145204a043b6e677cbfff3815078f1e98e2162ac055bbc35"
STREAMS = {"base": "checks", "h448": "checks", "control": "checks",
           "labels_sukun": "checks_sukun_stripped"}


def _scored_rows(references, items, manifest, stream, ambiguous):
    rows = []
    for item in items:
        key = item["key"]
        reference, offsets = references[key]
        decode = decoding.committed_text(manifest[key][stream])
        pairs = x2_sizing.decoded_words(decode, reference, offsets)
        for (start, _, site), (_, vowels) in zip(
                minimal_pairs.reference_sites(reference, offsets), pairs):
            if site.skeleton not in ambiguous:
                continue
            rows.append({
                "key": key,
                "surah": int(item["surah"]),
                "word": int(item["start_word"]) - 1 + bisect_right(offsets, start),
                "correct": vowels == site.reference_vowels,
                "reached": vowels != "",
            })
    return rows


def _difference(draw, cand, ref):
    universe = len(cand)
    cand_hits = sum(1 for row in cand if row["correct"])
    ref_hits = sum(1 for row in ref if row["correct"])
    point = 100.0 * (cand_hits / universe - ref_hits / universe)

    def by_surah(rows, value):
        totals: dict = {}
        for row in rows:
            totals[row["surah"]] = totals.get(row["surah"], 0.0) + value(row)
        return totals

    num_c = by_surah(cand, lambda row: float(row["correct"]))
    den_c = by_surah(cand, lambda row: 1.0)
    num_r = by_surah(ref, lambda row: float(row["correct"]))
    den_r = by_surah(ref, lambda row: 1.0)
    replicates = 100.0 * (
        draw.ratios(num_c, den_c) - draw.ratios(num_r, den_r)
    )
    both = [
        (left, right) for left, right in zip(cand, ref)
        if left["reached"] and right["reached"]
    ]
    both_diff = (
        None if not both
        else 100.0 * (
            sum(left["correct"] for left, _ in both) / len(both)
            - sum(right["correct"] for _, right in both) / len(both)
        )
    )
    return {
        "cand_hits": cand_hits, "ref_hits": ref_hits, "universe": universe,
        "interval": _interval(point, replicates),
        "both_reached_diff_pts": both_diff,
    }


def values(record, sites: Sites, draw, load_input, comparator, ceiling_pts,
           confirm_1: dict) -> dict:
    version = importlib.metadata.version("quran-transcript")
    if version != PINNED_PHONETIZER:
        raise ValueError(
            f"quran-transcript version {version!r} is not the frozen pin "
            f"{PINNED_PHONETIZER!r}"
        )
    stub = _json(load_input("x2_text_prior_references"))
    path = Path(x2_text_prior.ARTIFACT_PATH)
    try:
        raw = path.read_bytes()
    except OSError as error:
        raise ValueError(f"priors_sha256: cannot read {path}: {error}") from error
    priors_sha256 = hashlib.sha256(raw).hexdigest()
    if priors_sha256 != SIGNED_PRIORS_SHA256:
        raise ValueError(
            f"the text-prior artifact's priors_sha256 {priors_sha256} is not the signed "
            f"{SIGNED_PRIORS_SHA256}"
        )
    if path.suffix == ".gz":
        raw = gzip.decompress(raw)
    try:
        artifact = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"the text-prior artifact cannot be parsed: {error}") from error
    if artifact.get("rows_sha256") != stub.get("rows_sha256"):
        raise ValueError(
            f"the text-prior artifact's rows_sha256 {artifact.get('rows_sha256')!r} is not "
            f"the frozen reference stub's {stub.get('rows_sha256')!r}"
        )
    priors = x2_text_prior.priors(artifact)

    frame = confirm_1["frame"]
    items = [
        frame[key] for key in sorted(frame) if frame[key].get("gating")
    ]
    database = _frozen_path(record, "quran_db")
    window_reference = x2_sizing.quran_window_reference(database)
    references = x2_sizing.look_references(items, window_reference)

    # The reference sites of the registered universe (for the prior's accuracy).
    universe_sites = [
        site
        for item in items
        for _, _, site in minimal_pairs.reference_sites(
            references[item["key"]][0], references[item["key"]][1])
        if site.skeleton in priors.ambiguous_skeletons
    ]

    scored = {}
    for model in MODELS:
        scored[model] = _scored_rows(
            references, items, confirm_1["items"][model], STREAMS[model],
            priors.ambiguous_skeletons,
        )
    checks_stream = _scored_rows(
        references, items, confirm_1["items"]["labels_sukun"], "checks",
        priors.ambiguous_skeletons,
    )
    reference_ids = [(row["key"], row["word"]) for row in scored["base"]]
    for model in MODELS:
        ids = [(row["key"], row["word"]) for row in scored[model]]
        if ids != reference_ids:
            raise ValueError(f"X2 universe for {model} is not the registered ambiguous words")

    def comparison(cand_model, ref_model):
        return _difference(draw, scored[cand_model], scored[ref_model])

    cache: dict = {}

    def cached(cand_model, ref_model):
        key = (cand_model, ref_model)
        if key not in cache:
            cache[key] = comparison(cand_model, ref_model)
        return cache[key]

    candidates = {}
    for arm in ARMS:
        main = cached(arm, comparator)
        entry = dict(main["interval"])
        entry["comparator"] = comparator
        entry["ceiling_pts"] = ceiling_pts
        entry["both_reached_diff_pts"] = main["both_reached_diff_pts"]
        entry["verdict"] = (
            "pass"
            if verdict_stats.gap_within_ceiling(
                main["cand_hits"], main["universe"],
                main["ref_hits"], main["universe"], ceiling_pts)
            else "fail"
        )
        for label, ref_model in (("vs_base", "base"), ("vs_h448", "h448")):
            result = cached(arm, ref_model)
            diff = dict(result["interval"])
            diff["both_reached_diff_pts"] = result["both_reached_diff_pts"]
            entry[label] = diff
        candidates[arm] = entry

    comparator_rows = scored[comparator]
    comparator_by_id = {
        (row["key"], row["word"]): row for row in comparator_rows
    }
    models = {}
    for model in MODELS:
        rows = scored[model]
        reached = [row for row in rows if row["reached"]]
        both = [
            row for row in rows
            if row["reached"] and comparator_by_id[(row["key"], row["word"])]["reached"]
        ]
        entry = {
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
        if model == "labels_sukun":
            entry["accuracy_checks_stream"] = (
                100.0 * sum(row["correct"] for row in checks_stream) / len(checks_stream)
            )
        models[model] = entry

    def prior_accuracy(guess):
        return 100.0 * sum(
            1 for site in universe_sites
            if guess(site) == site.reference_vowels
        ) / len(universe_sites)

    unigram_prior_accuracy = prior_accuracy(priors.guess_unigram)
    context_prior_accuracy = prior_accuracy(priors.guess_context)

    h448_vs = cached("h448", comparator)
    dial_entry = dict(h448_vs["interval"])
    dial_entry["ceiling_pts"] = ceiling_pts
    dial_entry["verdict"] = (
        "pass"
        if verdict_stats.gap_within_ceiling(
            h448_vs["cand_hits"], h448_vs["universe"],
            h448_vs["ref_hits"], h448_vs["universe"], ceiling_pts)
        else "fail"
    )
    dial = {
        str(tau): dict(dial_entry) for tau in record["tau"]["values"]
    }
    return {
        "candidates": candidates,
        "models": models,
        "unigram_prior_accuracy_pts": unigram_prior_accuracy,
        "context_prior_accuracy_pts": context_prior_accuracy,
        "strongest_text_prior_accuracy_pts": max(
            unigram_prior_accuracy, context_prior_accuracy
        ),
        "priors_sha256": priors_sha256,
        "priors_rows_sha256": artifact["rows_sha256"],
        "h448_dial": dial,
        "invariant_across_dial": True,
    }
