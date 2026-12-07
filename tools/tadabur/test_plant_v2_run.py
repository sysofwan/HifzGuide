"""Tests for the v2 run's guards, its gate readout and the residual instrument's floor (#379).

The acceptance tests pin the finder, filter and renders; these pin what the run does around
them: a source staged for another use or on an ``h448``-unseen shard is refused as train
material, a reciter of an evaluation item is refused, and the post-sitting gate reads a v2
manifest through the one shared admission reader (with the pilot's 20-pair denominator).
"""

from __future__ import annotations

import dataclasses
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from tadabur import plant_v2, plant_v2_redecode
from tadabur.listening_session import NATURAL, UNNATURAL, Verdict, write_verdicts
from tadabur.plant_sites import plan_plants
from tadabur.planted_edits import TRAIN
from tadabur.planted_edits_admission import read_admission
from tadabur.planted_fixtures import UNSEEN_SHARD
from tadabur.plant_v2_fixtures import ONE_SITE, vowel_recitation
from tadabur.resegment import BASE_TEACHER
from tadabur.synthetic_edit_plan import EDIT, Token
from tadabur.synthetic_edits import evaluation_reciters
from tadabur.tlog_ident import BASE_REVISION
from tadabur.test_plant_v2 import (
    _empty_verdicts,
    _free_reciter,
    _generate,
    _read,
    _recitations,
    _stage,
    _walk,
)
from tadabur.truth_sites import SUKUN, load_truth_sites
from training import decoding, lineage

VOWEL = 3
#: The repo root, for the committed provenance's repo-relative input paths.
REPO = Path(__file__).resolve().parents[2]


def _roles(out: Path) -> dict[str, str]:
    return {item["output"]["audio_filename"]: item["role"]
            for item in _read(out, "plants.jsonl")}


def _answered(out: Path) -> dict[str, Verdict]:
    """The verdicts a perfect sitting gives: sukun for a plant, its mark for a decoy."""
    roles = _roles(out)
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
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    sources = {item["source"]["audio_filename"] for item in _read(out, "plants.jsonl")}
    assert set(summary["staged_clips"]) == set(summary["walked_clips"]) == sources


def test_an_unnatural_answer_counts_even_when_the_mark_was_wrong(tmp_path, monkeypatch):
    base = _free_reciter()
    _, timed, words, audio = _stage(tmp_path, monkeypatch, [base + i for i in range(3)])
    out = _generate(tmp_path, monkeypatch, "out", timed, words, audio,
                    _empty_verdicts(tmp_path), count=3)
    roles = _roles(out)
    verdicts = {}
    for site in load_truth_sites(out / "blind_check.jsonl"):
        plant = roles[site.audio_filename] == EDIT
        # A plant heard with its own haraka is a wrong mark; the naturalness still counts.
        verdicts[site.site_id] = Verdict(
            site.site_id, site.mark, "", UNNATURAL if plant else NATURAL)
    verdicts_path = tmp_path / "wrong-mark.jsonl"
    write_verdicts(verdicts, verdicts_path)

    readout = plant_v2.readout(verdicts_path, out / "blind_check.jsonl",
                               out / "plants.jsonl", count=3)
    assert readout["gate"]["plants"] == 0
    assert readout["gate"]["unnatural"] == 3
    assert readout["gate"]["passes"] is False


def test_the_readout_refuses_a_population_that_is_not_the_pilots_20(tmp_path, monkeypatch):
    base = _free_reciter()
    _, timed, words, audio = _stage(tmp_path, monkeypatch, [base + i for i in range(3)])
    out = _generate(tmp_path, monkeypatch, "out", timed, words, audio,
                    _empty_verdicts(tmp_path), count=3)
    verdicts = tmp_path / "answered.jsonl"
    write_verdicts(_answered(out), verdicts)
    with pytest.raises(ValueError, match="not the pilot's 20"):
        plant_v2.readout(verdicts, out / "blind_check.jsonl", out / "plants.jsonl")


# --- the walk's population and audit trail ---------------------------------------------


def test_a_site_without_v1s_join_clearance_is_no_pair():
    """The population is #343's planned pairs, not every structural window: a vowel emission
    abutting C1's fails ``plan_plants``' join clearance and must not reach the walk."""
    v = vowel_recitation("fixture.wav")
    carrier = v.clip.token(2)
    tokens = list(v.clip.tokens)
    index = v.clip.anchors[VOWEL]
    tokens[index] = Token(tokens[index].char, carrier.end, carrier.end + 640)
    tight = dataclasses.replace(v.clip, tokens=tuple(tokens))
    assert plan_plants(tight, (0, len(ONE_SITE))) == []
    walk = plant_v2.walk_pairs([tight], {"fixture.wav": (0, len(ONE_SITE))},
                               lambda name: v.samples, frozenset(), 20)
    assert walk.pairs == []


def test_a_refused_candidate_stays_in_the_walked_and_staged_lists():
    recitations = _recitations(3) + [
        vowel_recitation("noise.wav", reciter=40, voiced=False, seed=9)]
    walk = _walk(recitations)
    assert walk.refused["no_voicing_run"] == 1
    assert "noise.wav" in walk.walked_clips
    assert "noise.wav" in walk.staged_clips


# --- the instrument's floor ------------------------------------------------------------


def test_the_residual_reads_zero_below_its_frame_and_the_whole_frame_above_it():
    v = vowel_recitation("a.wav")
    onset, _ = v.vowels[VOWEL]
    assert plant_v2.residual_voiced_samples(v.samples, onset, onset + 320) == 0
    assert plant_v2.residual_voiced_samples(
        v.samples, onset, onset + plant_v2.WINDOW) == plant_v2.WINDOW


# --- the committed run's provenance and re-decode ---------------------------------------


def test_the_redecode_answers_whether_the_vowel_was_heard_or_is_unanchored():
    # Carrier X at index 2, its vowel v at 3; the plant's label drops the vowel.
    plant = {"reference": "abXvcd", "labelled_reference": "abXcd", "reference_index": 2}
    assert plant_v2_redecode.vowel_heard(plant, "abXcd") is False
    decoy = {"reference": "abXvcd", "labelled_reference": "abXvcd", "reference_index": 2}
    assert plant_v2_redecode.vowel_heard(decoy, "abXvcd") is True
    # The join moved the carrier out of any run with two characters either side.
    assert plant_v2_redecode.vowel_heard(plant, "abYcd") is None


def test_the_redecode_pins_the_recorded_base_revision(tmp_path, monkeypatch):
    run = tmp_path / "run"
    run.mkdir()
    item = {"item_id": "vowel_run:x.wav:2:edit", "role": "edit",
            "reference": "abXvcd", "labelled_reference": "abXcd", "reference_index": 2,
            "output": {"audio_filename": "a.wav", "audio_sha256": "0" * 64}}
    (run / "plants.jsonl").write_text(json.dumps(item) + "\n", encoding="utf-8")
    monkeypatch.setattr(plant_v2_redecode, "audio_sha256", lambda path: "0" * 64)
    monkeypatch.setattr(plant_v2_redecode, "read_audio", lambda path, dtype: (None, 16000))
    calls = {}

    class FakeDecoder:
        def decode_spans(self, spans):
            return ["abXcd"]

        def fingerprint(self, mode):
            return SimpleNamespace(as_dict=lambda: {"model": "fake"})

    def load(model_ref, device, **kwargs):
        calls.update(model_ref=model_ref, device=device, **kwargs)
        return FakeDecoder()

    monkeypatch.setattr(decoding.Decoder, "load", staticmethod(load))
    record = plant_v2_redecode.re_decode(run, "cpu")
    assert calls["model_ref"] == BASE_TEACHER
    assert calls["revision"] == BASE_REVISION
    assert calls["weights_dtype"] == "fp32"
    assert record["items"][item["item_id"]]["vowel_heard"] is False


def test_the_committed_provenance_pins_the_inputs_outputs_and_lineage():
    root = Path(__file__).parent / "plant_v2"
    record = json.loads((root / "provenance.json").read_text(encoding="utf-8"))
    lineage.require_clean(record)
    (teacher,) = record["parents"]
    assert teacher == lineage.base_parent(teacher["hub_revision"])
    assert teacher["hub_revision"] == BASE_REVISION
    outputs = record["outputs"]
    for name, digest in outputs.items():
        if name != "audio":
            assert lineage.sha256_file(root / name) == digest
    assert lineage.sha256_file(root / "SHA256SUMS") == outputs["audio"]["sha256sums"]
    for spec in record["inputs"].values():
        assert lineage.sha256_file(REPO / spec["path"]) == spec["sha256"]
    summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
    assert record["exclusions"]["reciters"] == summary["excluded_reciters"]
    assert record["exclusions"]["unresolved_not_hafs_ids"] == summary["unresolved_not_hafs_ids"]
    teacher_check = json.loads((root / "teacher_check.json").read_text(encoding="utf-8"))
    assert record["teacher_check"]["decode_fingerprint"] == teacher_check["decode_fingerprint"]


# --- the readout command ---------------------------------------------------------------


def test_the_readout_command_reads_the_v2_paths_and_writes_the_gate(tmp_path, monkeypatch):
    base = _free_reciter()
    _, timed, words, audio = _stage(tmp_path, monkeypatch, [base + i for i in range(3)])
    out = _generate(tmp_path, monkeypatch, "out", timed, words, audio,
                    _empty_verdicts(tmp_path), count=3)
    verdicts = tmp_path / "answered.jsonl"
    write_verdicts(_answered(out), verdicts)
    destination = tmp_path / "readout.json"
    monkeypatch.setattr(sys, "argv", [
        "plant_v2", "readout", "--verdicts", str(verdicts),
        "--worklist", str(out / "blind_check.jsonl"), "--plants", str(out / "plants.jsonl"),
        "--count", "3", "--out", str(destination)])
    plant_v2.main()
    assert json.loads(destination.read_text(encoding="utf-8")) == plant_v2.readout(
        verdicts, out / "blind_check.jsonl", out / "plants.jsonl", count=3)
