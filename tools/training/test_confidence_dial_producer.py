"""The dial's producer stage (#338): a decoder's audio decode becomes a bound manifest.

The sweep reads checks and margins; this stage is what measures them
(:func:`training.confidence_dial_produce.produce`) and what the report keeps
(``require_producer``). The fake decoder below stands in for a loaded baseline so the stage is
tested without weights or a GPU; the end-to-end case uses the built harness.
"""

from __future__ import annotations

import json
import math
from hashlib import sha256

import numpy as np
import pytest

from muraja_harness.make_parity_fixtures import recited, words
from tadabur.phoneme_vocab import (
    NUM_PHONEME_CLASSES,
    PHONEME_CHAR_TO_ID,
    SUKUN_CHAR,
    SUKUN_ID,
)
from training import muraja_policy as mp
from training import truth_baseline
from training.confidence_dial_produce import AudioItem, produce, require_producer
from training.confidence_dial_run import run
from training.confidence_dial_sweep import WordLabel, manifest_items
from training.decoding import DecodeFingerprint

HARNESS = mp.Harness.locate(commit=mp.CURRENT_COMMIT)
needs_harness = pytest.mark.skipif(HARNESS is None, reason="the Muraja harness is not built here")
BASE_REF = truth_baseline.DEFAULT_MODELS["base"]
REVISION = "0123456789abcdef0123456789abcdef01234567"
BLANK = "_"
CONFIDENT = 0.97


class _Config:
    _commit_hash = REVISION


class _Model:
    config = _Config()


class FakeDecoder:
    """A loaded baseline: recorded checks, one synthetic posterior row, a hub revision."""

    def __init__(self, model_ref: str = BASE_REF, checks: list[dict] | None = None) -> None:
        self.model_ref = model_ref
        self.model = _Model()
        self.checks = recited(words(1, 7)) if checks is None else checks

    def app_checks(self, samples: np.ndarray) -> list[dict]:
        return self.checks

    def span_log_posteriors(self, spans) -> list[np.ndarray]:
        return [_posteriors("بَ_نَ") for _ in spans]

    def fingerprint(self, mode: str) -> DecodeFingerprint:
        return DecodeFingerprint(self.model_ref, mode, "bf16", 1, "cuda", True)


def _posteriors(chars: str) -> np.ndarray:
    """One frame per character of ``chars``: 0.97 on it, the rest spread evenly (``_`` blank)."""
    def class_id(char: str) -> int:
        if char == BLANK:
            return 0
        return SUKUN_ID if char == SUKUN_CHAR else PHONEME_CHAR_TO_ID[char]

    rows = np.full((len(chars), NUM_PHONEME_CLASSES), (1 - CONFIDENT) / (NUM_PHONEME_CLASSES - 1))
    for frame, char in enumerate(chars):
        rows[frame, class_id(char)] = CONFIDENT
    return np.log(rows)


def _source(reference: str = "بَنَ", offsets: tuple[int, ...] = (0, 2, 4), *,
            start_word: int = 1, labels: tuple[WordLabel, ...] = ()) -> AudioItem:
    return AudioItem(key="clean", surah=2, ayah=80, start_word=start_word,
                     samples=np.zeros(16000), reference=reference, offsets=offsets,
                     labels=labels)


def _produced() -> dict:
    return produce([_source()], model="base", decoder=FakeDecoder())


def test_the_producer_measures_checks_and_finite_margins_from_one_decode():
    produced = _produced()
    item = produced["items"][0]
    assert item["checks"] == recited(words(1, 7))
    assert list(item["margins"]) == ["1", "2"]
    assert all(math.isfinite(margin) for margin in item["margins"].values())
    assert item["audio_sha256"] == sha256(np.zeros(16000, np.float32).tobytes()).hexdigest()
    assert item["audio_samples"] == 16000


def test_the_producer_record_binds_the_model_its_weights_and_both_decode_modes():
    producer = _produced()["producer"]
    assert (producer["model"], producer["model_ref"]) == ("base", BASE_REF)
    assert producer["identity"] == {"model_ref": BASE_REF, "hub_revision": REVISION}
    assert {key: value["mode"] for key, value in producer["fingerprints"].items()} == {
        "checks": "muraja-app-checks-v2", "posteriors": "whole-spans"}


def test_a_decoder_loaded_from_another_reference_is_refused():
    with pytest.raises(ValueError, match="not 'obadx/muaalem-model-v3_2'"):
        produce([_source()], model="base", decoder=FakeDecoder("other/model"))


def test_the_produced_manifest_is_what_the_sweep_accepts():
    produced = _produced()
    assert require_producer(produced, "base") == produced["producer"]
    assert [item.key for item in manifest_items(produced)] == ["clean"]
    with pytest.raises(ValueError, match="produced by 'base', not 'h448'"):
        require_producer(produced, "h448")


@needs_harness
def test_the_producers_identity_and_audio_digests_are_persisted_with_the_report(tmp_path):
    produced = _produced()
    path = tmp_path / "slice.json"
    path.write_text(json.dumps(produced, ensure_ascii=False), encoding="utf-8")
    out = tmp_path / "reports" / "base.json"
    report = run(path, model="base", out=out, taus=(-math.inf, 0.0))

    assert report["producer"] == produced["producer"]
    assert report["audio_sha256"] == {"clean": produced["items"][0]["audio_sha256"]}
    assert json.loads(out.read_text(encoding="utf-8"))["producer"] == produced["producer"]
    text = out.with_suffix(".md").read_text(encoding="utf-8")
    assert f"`{BASE_REF}`" in text and REVISION in text


# --- the slice's word coordinates are absolute ---------------------------------------------------
def test_margins_are_numbered_from_the_slices_start_word():
    produced = produce([_source(start_word=4)], model="base", decoder=FakeDecoder())
    item = produced["items"][0]
    assert item["start_word"] == 4
    assert list(item["margins"]) == ["4", "5"]


@needs_harness
def test_a_slice_starting_at_word_four_is_graded_at_word_four(tmp_path):
    # the engine is started at word 4, so a wrong word 4 is the catch the harness must keep
    decoder = FakeDecoder(checks=recited(words(4, 7, w4="تَمَسسنَ")))
    produced = produce([_source(start_word=4, labels=(
        WordLabel(word=4, label="mistake", source="planted"),))],
        model="base", decoder=decoder)
    path = tmp_path / "slice.json"
    path.write_text(json.dumps(produced, ensure_ascii=False), encoding="utf-8")
    report = run(path, model="base", out=tmp_path / "base.json", taus=(-math.inf,))

    strict = next(row for row in report["rows"]
                  if (row["scoring"], row["fold"], row["tau"]) == ("strict", "none", None))
    assert strict["catches"]["planted"]["caught"] == 1


# --- a revision pin survives produce -> require --------------------------------------------------
def test_a_revision_pinned_decoder_round_trips_with_its_pin():
    pinned = f"{BASE_REF}@{REVISION}"
    produced = produce([_source()], model="base", decoder=FakeDecoder(pinned))
    assert produced["producer"]["fingerprints"]["checks"]["model"] == pinned
    assert produced["producer"]["fingerprints"]["posteriors"]["model"] == pinned
    assert require_producer(produced, "base") == produced["producer"]


def test_a_pin_that_is_not_the_resolved_commit_is_refused_by_the_producer():
    with pytest.raises(ValueError, match="pin the resolved commit"):
        produce([_source()], model="base", decoder=FakeDecoder(f"{BASE_REF}@{'a' * 40}"))


def test_a_fingerprint_pin_that_disagrees_with_the_identity_is_refused():
    produced = _produced()
    for fingerprint in produced["producer"]["fingerprints"].values():
        fingerprint["model"] = f"{BASE_REF}@{'b' * 40}"
    with pytest.raises(ValueError, match="pin and the identity"):
        require_producer(produced, "base")


def _h448_checkpoint(tmp_path, monkeypatch) -> str:
    """A staged h448 checkpoint, bound as the baseline's canonical reference for this test."""
    checkpoint = tmp_path / "checkpoint.pt"
    checkpoint.write_bytes(b"h448 weights")
    monkeypatch.setitem(truth_baseline.DEFAULT_MODELS, "h448", str(checkpoint))
    return str(checkpoint)


def test_a_revision_pinned_checkpoint_decoder_round_trips_with_its_feature_revision(
    tmp_path, monkeypatch
):
    ref = _h448_checkpoint(tmp_path, monkeypatch)
    pinned = f"{ref}@{REVISION}"
    produced = produce([_source()], model="h448", decoder=FakeDecoder(pinned))

    assert produced["producer"]["identity"] == {
        "model_ref": ref, "checkpoint_sha256": sha256(b"h448 weights").hexdigest()}
    assert produced["producer"]["feature_revision"] == REVISION
    assert produced["producer"]["fingerprints"]["checks"]["model"] == pinned
    assert require_producer(produced, "h448") == produced["producer"]


def test_a_checkpoint_feature_revision_that_disagrees_with_the_pin_is_refused(tmp_path, monkeypatch):
    ref = _h448_checkpoint(tmp_path, monkeypatch)
    produced = produce([_source()], model="h448", decoder=FakeDecoder(f"{ref}@{REVISION}"))
    produced["producer"]["feature_revision"] = "c" * 40
    with pytest.raises(ValueError, match="feature_revision"):
        require_producer(produced, "h448")


def test_a_pinned_checkpoint_manifest_without_its_feature_revision_is_refused(tmp_path, monkeypatch):
    ref = _h448_checkpoint(tmp_path, monkeypatch)
    produced = produce([_source()], model="h448", decoder=FakeDecoder(f"{ref}@{REVISION}"))
    del produced["producer"]["feature_revision"]
    with pytest.raises(ValueError, match="feature_revision"):
        require_producer(produced, "h448")
