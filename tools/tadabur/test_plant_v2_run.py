"""Tests for the v2 run's guards, its gate readout and the residual instrument's floor (#379).

The acceptance tests pin the finder, filter and renders; these pin what the run does around
them: a source staged for another use or on an ``h448``-unseen shard is refused as train
material, a reciter of an evaluation item is refused, and the post-sitting gate reads a v2
manifest through the one shared admission reader (with the pilot's 20-pair denominator).
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest

from tadabur import plant_v2
from tadabur.listening_session import NATURAL, Verdict, write_verdicts
from tadabur.planted_edits import TRAIN
from tadabur.planted_edits_admission import read_admission
from tadabur.planted_fixtures import UNSEEN_SHARD
from tadabur.plant_v2_fixtures import vowel_recitation
from tadabur.synthetic_edit_plan import EDIT
from tadabur.synthetic_edits import evaluation_reciters
from tadabur.test_plant_v2 import (
    _empty_verdicts,
    _free_reciter,
    _generate,
    _read,
    _stage,
)
from tadabur.truth_sites import SUKUN, load_truth_sites

VOWEL = 3


def _answered(out: Path) -> dict[str, Verdict]:
    """The verdicts a perfect sitting gives: sukun for a plant, its mark for a decoy."""
    roles = {item["output"]["audio_filename"]: item["role"]
             for item in _read(out, "plants.jsonl")}
    return {site.site_id: Verdict(
        site.site_id, SUKUN if roles[site.audio_filename] == EDIT else site.mark,
        "", NATURAL)
        for site in load_truth_sites(out / "blind_check.jsonl")}


# --- the run's guards ------------------------------------------------------------------


def test_a_source_staged_for_another_use_is_not_train_material(tmp_path, monkeypatch):
    base = _free_reciter()
    registry, timed, words, audio = _stage(tmp_path, monkeypatch, [base + i for i in range(3)])
    name = sorted(registry)[0]
    registry[name] = dataclasses.replace(registry[name], uses=("mining_pool",))
    with pytest.raises(ValueError, match="not staged for the train half"):
        _generate(tmp_path, monkeypatch, "out", timed, words, audio,
                  _empty_verdicts(tmp_path), count=3)


def test_a_train_plant_from_an_unseen_shard_is_refused(tmp_path, monkeypatch):
    base = _free_reciter()
    registry, timed, words, audio = _stage(tmp_path, monkeypatch, [base + i for i in range(3)])
    name = sorted(registry)[0]
    registry[name] = dataclasses.replace(registry[name], shard=UNSEEN_SHARD)
    with pytest.raises(ValueError, match="train plant on shard"):
        _generate(tmp_path, monkeypatch, "out", timed, words, audio,
                  _empty_verdicts(tmp_path), count=3)


def test_a_reciter_of_an_evaluation_item_is_refused(tmp_path, monkeypatch):
    reciter = min(evaluation_reciters() - plant_v2.PLANT_SITTING_NOT_HAFS)
    _, timed, words, audio = _stage(tmp_path, monkeypatch, [reciter])
    with pytest.raises(ValueError, match="also appear in evaluation items"):
        _generate(tmp_path, monkeypatch, "out", timed, words, audio,
                  _empty_verdicts(tmp_path), count=3)


# --- the gate readout ------------------------------------------------------------------


def test_the_readout_counts_a_v2_manifest_through_the_shared_admission(tmp_path, monkeypatch):
    base = _free_reciter()
    _, timed, words, audio = _stage(tmp_path, monkeypatch, [base + i for i in range(3)])
    out = _generate(tmp_path, monkeypatch, "out", timed, words, audio,
                    _empty_verdicts(tmp_path), count=3)
    verdicts = tmp_path / "answered.jsonl"
    write_verdicts(_answered(out), verdicts)

    record = read_admission(verdicts, out / "blind_check.jsonl", out / "plants.jsonl",
                            TRAIN, plant_v2.SALT)
    assert record["pairs"]["pairs"] == 3
    assert record["plants"]["admitted"] == record["decoys"]["admitted"] == 3

    readout = plant_v2.readout(verdicts, out / "blind_check.jsonl", out / "plants.jsonl",
                               count=3)
    assert readout["gate"] == {"plants": 3, "pairs": 3, "unnatural": 0, "passes": False}


def test_the_readout_refuses_a_population_that_is_not_the_pilots_20(tmp_path, monkeypatch):
    base = _free_reciter()
    _, timed, words, audio = _stage(tmp_path, monkeypatch, [base + i for i in range(3)])
    out = _generate(tmp_path, monkeypatch, "out", timed, words, audio,
                    _empty_verdicts(tmp_path), count=3)
    verdicts = tmp_path / "answered.jsonl"
    write_verdicts(_answered(out), verdicts)
    with pytest.raises(ValueError, match="not the pilot's 20"):
        plant_v2.readout(verdicts, out / "blind_check.jsonl", out / "plants.jsonl")


# --- the instrument's floor ------------------------------------------------------------


def test_the_residual_reads_zero_below_its_frame_and_the_whole_frame_above_it():
    v = vowel_recitation("a.wav")
    onset, _ = v.vowels[VOWEL]
    assert plant_v2.residual_voiced_samples(v.samples, onset, onset + 320) == 0
    assert plant_v2.residual_voiced_samples(
        v.samples, onset, onset + plant_v2.WINDOW) == plant_v2.WINDOW
