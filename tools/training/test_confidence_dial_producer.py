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
from training.confidence_dial_sweep import manifest_items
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

    def __init__(self, model_ref: str = BASE_REF) -> None:
        self.model_ref = model_ref
        self.model = _Model()

    def app_checks(self, samples: np.ndarray) -> list[dict]:
        return recited(words(1, 7))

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


def _source(reference: str = "بَنَ", offsets: tuple[int, ...] = (0, 2, 4)) -> AudioItem:
    return AudioItem(key="clean", surah=2, ayah=80, start_word=1, samples=np.zeros(16000),
                     reference=reference, offsets=offsets,
                     labels=())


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
    with pytest.raises(ValueError, match="loaded from 'other/model'"):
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
