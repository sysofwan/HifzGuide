"""One model pass, four check streams, for a 44-class head (#361, architect r25).

The verdict decode (#410) reads a 44-class arm at tau_s 0.5 (``checks``, the signed decode), at
0.1 and 0.9 (``checks_reported_tau_s``, reported only) and with every sukun frame read as blank
before collapse (``checks_sukun_stripped``, the "flag-off re-grade" whose letters and haraka
equal the 43-class decode). Grading reads streams, never a score: each stream must equal what a
decoder built for it alone would emit, because the gate is per frame and a blank between two
sukun frames separates them, so one stream cannot be filtered into another.

Pinned here, with no GPU and no arm checkpoint:

* the pure edge cases where frame-level stripping differs from stripping the text afterwards
  (a gate that dips .6 .3 .6, trailing ``ۦن`` + sukun, a sukun-only window, the hallucination
  gate), on ids from :func:`tadabur.phoneme_vocab.frame_id_streams` and ``app_checks``;
* ``Decoder(..., reported_tau_s=)`` and ``Decoder.app_check_streams(samples)``, whose record keys
  are the manifest's: ``checks``, ``checks_reported_tau_s`` (``[{"tau_s", "checks"}]`` ascending)
  and ``checks_sukun_stripped``, the last two only for a 44-class head;
* ``Decoder.load`` guards the primary threshold and every reported one;
* a 43-class decode gains no key, no fingerprint field and no extra model pass.

Locked: later turns may add tests but never weaken or rewrite these.
"""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("tadabur.muaalem")

from tadabur import phoneme_vocab
from tadabur.phoneme_vocab import (
    FOLD_ONLY_TAU_S,
    NUM_STUDENT_CLASSES,
    SUKUN_CHAR,
    frame_id_streams,
)
from tadabur.test_phoneme_vocab_streams import gated_logits
from training import decoding as dc
from training import distill_student as ds
from training.decoding import (
    PREVIEW,
    STOP,
    WINDOW,
    WINDOW_SAMPLES,
    CheckSpan,
    app_checks,
)
from training.distill_data import SAMPLE_RATE
from training.distill_student import DEPLOYED_LOGIT_FRAMES
from training.test_arm_checkpoints import SPEC, TINY, _checkpoint, _state
from training.test_decoding import CPU, _FixedShapeModel, _PairExtractor

BA, TA, NUN, MADD_YA = 2, 3, 25, 30
TAUS = (0.1, 0.9)
PREVIEW_SPAN = CheckSpan(PREVIEW, 0, 2 * SAMPLE_RATE)


def streams_of(span: CheckSpan, *frames: int | float) -> dict[str, list[dict]]:
    """The check sequence each frame-id stream gives for one scheduled inference."""
    streams = frame_id_streams(gated_logits(*frames), tau_s=0.5, reported=TAUS)
    return {
        "primary": app_checks([span], [streams["primary"]]),
        "low": app_checks([span], [streams["reported"][0.1]]),
        "high": app_checks([span], [streams["reported"][0.9]]),
        "stripped": app_checks([span], [streams["stripped"]]),
    }


def stripped_as_text(checks: list[dict]) -> list[dict]:
    """The wrong way to strip: drop the sukun mark from each check's text afterwards."""
    return [{**check, "hop": check["hop"].replace(SUKUN_CHAR, ""),
             "overlap": check["overlap"].replace(SUKUN_CHAR, "")} for check in checks]


# --- the edge cases that make the strip frame-level ---------------------------------------


def test_a_gate_that_dips_keeps_each_threshold_its_own_stream():
    """Gates .6 .3 .6: two sukun at 0.5, one at 0.1, none at 0.9, so no stream filters into another."""
    streams = streams_of(PREVIEW_SPAN, BA, BA, 0.6, 0.3, 0.6, TA, TA)

    overlap = {name: checks[0]["overlap"] for name, checks in streams.items()}
    assert overlap == {
        "primary": "ب" + SUKUN_CHAR * 2 + "ت",
        "low": "ب" + SUKUN_CHAR + "ت",
        "high": "بت",
        "stripped": "بت",
    }


def test_trailing_madd_ya_and_nun_with_sukun_strip_at_frame_level():
    """The padding strip compares Swift Characters: ``نْ`` is not a bare ``ن``, so it survives."""
    streams = streams_of(PREVIEW_SPAN, BA, BA, MADD_YA, MADD_YA, NUN, NUN, 0.99, 0.99)

    assert streams["primary"][0]["overlap"] == "بۦن" + SUKUN_CHAR
    assert streams["stripped"][0]["overlap"] == "ب"
    assert stripped_as_text(streams["primary"])[0]["overlap"] == "بۦن" != "ب"


def test_a_window_holding_only_sukun_is_sent_but_its_stripped_stream_sends_nothing():
    streams = streams_of(
        CheckSpan(WINDOW, 0, WINDOW_SAMPLES), *([0] * 5), *([0.99] * 3), *([0] * 117)
    )

    assert streams["primary"] == [{"hop": SUKUN_CHAR, "overlap": "", "flush": False}]
    assert streams["stripped"] == []
    # stripping the text afterwards would send an empty update the 43-class decode never sends
    assert stripped_as_text(streams["primary"]) == [{"hop": "", "overlap": "", "flush": False}]


def test_sukun_frames_count_toward_the_hallucination_gate_only_when_they_are_kept():
    """Seven non-blank frames of 100 are 93% blank (suppressed); the two letter frames are not."""
    frames = [0] * 100
    frames[10:12] = [BA, BA]
    frames[50:55] = [0.99] * 5
    streams = streams_of(CheckSpan(STOP, 0, 4 * SAMPLE_RATE), *frames)

    assert streams["primary"] == [{"hop": "", "overlap": "", "flush": False, "stop": True}]
    assert streams["stripped"] == [{"hop": "ب", "overlap": "", "flush": False, "stop": True}]
    assert stripped_as_text(streams["primary"]) != streams["stripped"]


# --- the decoder: one pass, four streams --------------------------------------------------


class ScriptedHead44:
    """A 44-class head that ignores its features and emits one scripted 125-step row, counting passes."""

    def __init__(self, logits: np.ndarray):
        self.logits = torch.from_numpy(logits).float()
        self.batches: list[int] = []

    def parameters(self):
        return iter([torch.zeros(1)])  # the fingerprint reads the weights' dtype

    def __call__(self, features, attention_mask=None, return_dict=True):
        self.batches.append(features.shape[0])
        return {"logits": {"phonemes": self.logits.expand(features.shape[0], -1, -1)}}


def scripted_row() -> np.ndarray:
    """Letters, a nasal, and blank frames whose sukun gates cover every threshold and dip."""
    gates = ((0.95,) * 3, (0.6, 0.3, 0.6), (0.2,) * 3, (0.7,) * 3, (0.05,) * 3, (0.95, 0.4, 0.95))
    frames: list[int | float] = []
    step = 0
    while len(frames) < DEPLOYED_LOGIT_FRAMES:
        frames += [BA + step % 5] * 3 + list(gates[step % len(gates)]) + [NUN, NUN, 0]
        step += 1
    return gated_logits(*frames[:DEPLOYED_LOGIT_FRAMES])


def decoder_for(row: np.ndarray, **settings) -> tuple[dc.Decoder, ScriptedHead44]:
    model = ScriptedHead44(row)
    return dc.Decoder("arm", model, _PairExtractor(), CPU, batch_size=3, **settings), model


ITEM = np.zeros(7 * SAMPLE_RATE, dtype=np.float32)
STREAM_KEYS = {"checks", "checks_reported_tau_s", "checks_sukun_stripped"}


def test_each_stream_equals_the_decode_of_a_decoder_built_for_it_alone():
    row = scripted_row()
    decoder, _ = decoder_for(row, tau_s=0.5, reported_tau_s=TAUS)

    record = decoder.app_check_streams(ITEM)

    alone = {tau: decoder_for(row, tau_s=tau)[0].app_checks(ITEM) for tau in (*TAUS, 0.5)}
    assert set(record) == STREAM_KEYS
    assert record["checks"] == alone[0.5] == decoder.app_checks(ITEM)
    assert record["checks_reported_tau_s"] == [
        {"tau_s": 0.1, "checks": alone[0.1]}, {"tau_s": 0.9, "checks": alone[0.9]},
    ]
    fold_only = decoder_for(row, tau_s=FOLD_ONLY_TAU_S)[0].app_checks(ITEM)
    assert record["checks_sukun_stripped"] == fold_only
    # the four streams differ, or this would pass for a decoder that ignored its thresholds
    streams = [record["checks"], *(r["checks"] for r in record["checks_reported_tau_s"]), fold_only]
    assert len({json.dumps(stream) for stream in streams}) == 4
    assert SUKUN_CHAR not in "".join(c["hop"] + c["overlap"] for c in fold_only)


def test_the_streams_come_from_one_model_pass():
    row = scripted_row()
    single, single_model = decoder_for(row, tau_s=0.5)
    single.app_checks(ITEM)
    many, many_model = decoder_for(row, tau_s=0.5, reported_tau_s=TAUS)

    many.app_check_streams(ITEM)

    assert many_model.batches == single_model.batches != []


def test_the_stripped_stream_is_derived_from_the_primary_never_decoded_at_1(monkeypatch):
    """On an evaluation set the guard refuses 1.0 for an arm, so no stream may be decoded at it."""
    taus: list[float] = []
    real = phoneme_vocab.student_frame_ids

    def spy(logits, *, tau_s):
        taus.append(tau_s)
        return real(logits, tau_s=tau_s)

    monkeypatch.setattr(phoneme_vocab, "student_frame_ids", spy)
    monkeypatch.setattr(dc, "student_frame_ids", spy, raising=False)
    decoder, _ = decoder_for(scripted_row(), tau_s=0.5, reported_tau_s=TAUS)

    decoder.app_check_streams(ITEM)

    assert taus and set(taus) <= {0.5, 0.1, 0.9}


def test_the_reported_thresholds_do_not_change_the_primary_rows():
    row = scripted_row()
    with_reported, _ = decoder_for(row, tau_s=0.5, reported_tau_s=TAUS)
    alone, _ = decoder_for(row, tau_s=0.5)
    pieces = [ITEM[:SAMPLE_RATE], ITEM[: 3 * SAMPLE_RATE]]

    assert [r.tolist() for r in with_reported.device_rows(pieces)] == [
        r.tolist() for r in alone.device_rows(pieces)
    ]
    assert with_reported.fingerprint(dc.APP_CHECKS).reported_tau_s == TAUS


def test_a_43_class_decode_gains_no_key_and_no_extra_pass():
    """A 43-class head has no sukun, so thresholds are ignored and its record is the old one."""
    plain = dc.Decoder("base", _FixedShapeModel(), _PairExtractor(), CPU, batch_size=3)
    asked = dc.Decoder("base", _FixedShapeModel(), _PairExtractor(), CPU, batch_size=3,
                       tau_s=0.5, reported_tau_s=TAUS)

    assert asked.app_check_streams(ITEM) == {"checks": plain.app_checks(ITEM)}
    assert plain.app_check_streams(ITEM) == {"checks": plain.app_checks(ITEM)}


def test_a_43_class_check_sequence_is_byte_identical_to_the_one_before_the_streams():
    """Digest of the six-second sequence recorded from the code before #361's change."""
    decoder = dc.Decoder("base", _FixedShapeModel(), _PairExtractor(), CPU, batch_size=3)

    checks = decoder.app_checks(np.zeros(6 * SAMPLE_RATE, dtype=np.float32))

    encoded = json.dumps(checks, ensure_ascii=False, sort_keys=True).encode("utf-8")
    assert hashlib.sha256(encoded).hexdigest() == (
        "eda63738010caad3fefdb8d32a34ccbe4597c355223cf2118b4fb464554df4ff"
    )


# --- the fingerprint ----------------------------------------------------------------------


def test_reported_thresholds_are_fingerprinted_only_when_there_are_some():
    gateless = dc.DecodeFingerprint("m", dc.APP_CHECKS, "fp32", 3, "cpu", False)
    gated = dc.DecodeFingerprint("m", dc.APP_CHECKS, "fp32", 3, "cpu", False, tau_s=0.5)
    reported = dc.DecodeFingerprint("m", dc.APP_CHECKS, "fp32", 3, "cpu", False, tau_s=0.5,
                                    reported_tau_s=TAUS)

    assert "reported_tau_s" not in gateless.as_dict() and "reported_tau_s" not in gated.as_dict()
    assert list(reported.as_dict()["reported_tau_s"]) == list(TAUS)
    stored = json.loads(json.dumps(reported.as_dict()))
    assert dc.DecodeFingerprint.from_dict(stored, "x") == reported
    assert dc.DecodeFingerprint.from_dict(gated.as_dict(), "x").reported_tau_s == ()


def test_decodes_at_different_reported_thresholds_are_not_comparable():
    a = dc.DecodeFingerprint("m", dc.APP_CHECKS, "fp32", 3, "cpu", False, tau_s=0.5,
                             reported_tau_s=TAUS)
    b = dc.DecodeFingerprint("m", dc.APP_CHECKS, "fp32", 3, "cpu", False, tau_s=0.5)

    with pytest.raises(ValueError, match="reported_tau_s"):
        a.check_comparable(b, "two decodes")


# --- the guard ----------------------------------------------------------------------------


@pytest.fixture
def guard_calls(monkeypatch, tmp_path):
    """A 44-class checkpoint on disk and a recorder in place of ``require_tau_s``."""
    from transformers import SeamlessM4TFeatureExtractor

    from training import freeze_guard

    monkeypatch.setitem(ds.PRESETS, TINY, SPEC)
    SeamlessM4TFeatureExtractor().save_pretrained(tmp_path / "extractor")
    monkeypatch.setattr(dc, "STUDENT_FEATURE_EXTRACTOR", str(tmp_path / "extractor"))
    calls: list[float | None] = []
    monkeypatch.setattr(freeze_guard, "require_frozen", lambda *args, **kwargs: None)
    monkeypatch.setattr(freeze_guard, "require_tau_s", lambda model_ref, _set, tau: calls.append(tau))
    return _checkpoint(tmp_path, _state(NUM_STUDENT_CLASSES, seed=1)), calls


def test_load_guards_the_primary_threshold_and_every_reported_one(guard_calls):
    path, calls = guard_calls

    decoder = dc.Decoder.load(path, CPU, weights_dtype="fp32", tau_s=0.5, reported_tau_s=TAUS,
                              evaluation_set="fresh.confirm.1")

    assert calls == [0.5, 0.1, 0.9]
    assert decoder.tau_s == 0.5 and decoder.reported_tau_s == TAUS


def test_a_load_with_no_reported_thresholds_is_guarded_as_before(guard_calls):
    path, calls = guard_calls

    decoder = dc.Decoder.load(path, CPU, weights_dtype="fp32", tau_s=0.5,
                              evaluation_set="fresh.confirm.1")

    assert calls == [0.5] and decoder.reported_tau_s == ()
