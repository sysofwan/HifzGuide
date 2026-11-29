"""The sweep's input and verdict guards, and the panel's weighted false-flag estimate (#338).

``test_confidence_dial_sweep.py`` covers the tables from well-formed words; this file covers what
the sweep must refuse instead of reporting (a NaN margin, a misspelt verdict, a word labelled
twice) and the HT-weighted false-flag total a panel's weights give.
"""

from __future__ import annotations

import json
import math

import pytest

from training.confidence_dial_produce import require_producer
from training.confidence_dial_run import run
from training.confidence_dial_sweep import (
    DialWord,
    WordLabel,
    manifest_items,
    sweep_rows,
)
from training.test_confidence_dial_runner import _manifest


def _word(page=12, word=1, margin=0.0, flagged=False, label="none", source="none",
          weight=1.0) -> DialWord:
    return DialWord(model="base", scoring="strict", fold="none", item="i", page=page, word=word,
                    margin=margin, flagged=flagged, label=label, label_source=source,
                    weight=weight)


def _manifest_item(**overrides) -> dict:
    item = {"key": "item-a", "surah": 2, "ayah": 80, "start_word": 1, "checks": [],
            "margins": {"1": 0.0}, "audio_sha256": "0" * 64}
    item.update(overrides)
    return {"items": [item]}


# --- the margin is a measurement, not a decision ------------------------------------------------
def test_a_nan_margin_is_refused_naming_the_item_and_word():
    with pytest.raises(ValueError, match="'item-a' word 3"):
        manifest_items(_manifest_item(margins={"1": 0.0, "3": math.nan}))


@pytest.mark.parametrize("margin", [math.inf, -math.inf])
def test_an_infinite_margin_is_refused(margin):
    with pytest.raises(ValueError, match="not a finite number"):
        manifest_items(_manifest_item(margins={"1": margin}))


def test_a_directly_constructed_nan_word_cannot_bypass_the_check():
    with pytest.raises(ValueError, match="'i' word 2"):
        sweep_rows([_word(word=2, margin=math.nan)], [0.0])


def test_a_directly_constructed_misspelt_verdict_cannot_bypass_the_check():
    with pytest.raises(ValueError, match="mistkae"):
        sweep_rows([_word(word=2, label="mistkae")], [0.0])


# --- a verdict is a declared value, and one per word --------------------------------------------
def test_a_misspelt_verdict_is_refused():
    with pytest.raises(ValueError, match="mistkae"):
        WordLabel(word=3, label="mistkae")


def test_a_misspelt_verdict_in_a_manifest_is_refused():
    with pytest.raises(ValueError, match="mistkae"):
        manifest_items(_manifest_item(labels=[{"word": 1, "label": "mistkae"}]))


def test_two_verdicts_for_one_word_are_refused_rather_than_one_silently_dropped():
    with pytest.raises(ValueError, match="word 1: more than one label"):
        manifest_items(_manifest_item(labels=[
            {"word": 1, "label": "mistake", "source": "planted"},
            {"word": 1, "label": "correct", "source": "owner_panel"},
        ]))


@pytest.mark.parametrize("weight", [0.0, -1.0, math.nan])
def test_an_ht_weight_that_is_not_positive_and_finite_is_refused(weight):
    with pytest.raises(ValueError, match="HT weight"):
        WordLabel(word=1, label="correct", weight=weight)


# --- the panel's weights estimate false flags per page ------------------------------------------
def test_the_ht_weighted_false_flags_per_page_follow_the_flagged_word_s_weight():
    flagged_heavy = [
        _word(page=12, word=1, margin=5.0, flagged=True, label="correct", source="owner_panel",
              weight=100.0),
        _word(page=13, word=1, margin=5.0, flagged=False, label="correct", source="owner_panel",
              weight=1.0),
    ]
    flagged_light = [
        _word(page=12, word=1, margin=5.0, flagged=False, label="correct", source="owner_panel",
              weight=100.0),
        _word(page=13, word=1, margin=5.0, flagged=True, label="correct", source="owner_panel",
              weight=1.0),
    ]
    heavy, light = (sweep_rows(words, [-math.inf])[0] for words in (flagged_heavy, flagged_light))
    # the raw counts cannot tell the two panels apart; the weights can
    assert heavy["false_flags"]["owner_panel"] == light["false_flags"]["owner_panel"]
    assert heavy["false_flags"]["owner_panel"] == {"correct": 2, "flagged": 1, "rate": 0.5}
    assert heavy["false_flags_weighted"]["owner_panel"] == {
        "correct_weight": 101.0, "flagged_weight": 100.0, "exposure_pages": 2,
        "false_flags_per_page": 50.0}
    assert light["false_flags_weighted"]["owner_panel"] == {
        "correct_weight": 101.0, "flagged_weight": 1.0, "exposure_pages": 2,
        "false_flags_per_page": 0.5}
    assert heavy["pages"] == light["pages"] == 2


def test_the_weighted_totals_keep_the_sources_separate():
    ws = [_word(word=1, margin=5.0, flagged=True, label="correct", source="owner_panel", weight=4.0),
          _word(word=2, margin=5.0, flagged=True, label="correct", source="hard_case", weight=1.0)]
    (row,) = sweep_rows(ws, [-math.inf])
    assert row["false_flags_weighted"] == {
        "hard_case": {"correct_weight": 1.0, "flagged_weight": 1.0, "exposure_pages": 1,
                      "false_flags_per_page": 1.0},
        "owner_panel": {"correct_weight": 4.0, "flagged_weight": 4.0, "exposure_pages": 1,
                        "false_flags_per_page": 4.0},
    }


# --- the runner refuses another baseline's measurements ----------------------------------------
def test_a_manifest_produced_for_base_is_refused_as_h448():
    with pytest.raises(ValueError, match="produced by 'base', not 'h448'"):
        require_producer(_manifest(), "h448")


def test_a_manifest_without_a_producer_is_refused():
    manifest = _manifest()
    del manifest["producer"]
    with pytest.raises(ValueError, match="no producer"):
        require_producer(manifest, "base")


def test_a_producer_of_another_reference_is_refused():
    manifest = _manifest()
    manifest["producer"]["identity"]["model_ref"] = "obadx/another-model"
    with pytest.raises(ValueError, match="no identity"):
        require_producer(manifest, "base")


def test_a_producer_with_a_malformed_fingerprint_is_refused():
    manifest = _manifest()
    manifest["producer"]["fingerprints"]["checks"] = {"model": manifest["producer"]["model_ref"]}
    with pytest.raises(ValueError, match="malformed"):
        require_producer(manifest, "base")


def test_a_producer_fingerprint_of_another_mode_is_refused():
    manifest = _manifest()
    fingerprints = manifest["producer"]["fingerprints"]
    fingerprints["checks"] = fingerprints["posteriors"]
    with pytest.raises(ValueError, match="records mode"):
        require_producer(manifest, "base")


def test_an_item_without_an_audio_digest_is_refused():
    manifest = _manifest()
    del manifest["items"][0]["audio_sha256"]
    with pytest.raises(ValueError, match="no audio SHA-256"):
        require_producer(manifest, "base")


def test_the_runner_refuses_base_measurements_as_h448_before_the_harness_opens(tmp_path):
    path = tmp_path / "slice.json"
    path.write_text(json.dumps(_manifest(), ensure_ascii=False), encoding="utf-8")
    out = tmp_path / "h448.json"
    with pytest.raises(ValueError, match="produced by 'base', not 'h448'"):
        run(path, model="h448", out=out)
    assert not out.exists()
