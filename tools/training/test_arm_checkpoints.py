"""44-class checkpoints load and decode where 43-class ones do (PRD #333 S4, issue #346), written
before the code.

Locked: later turns may add tests but never weaken or rewrite these.

Contract this file pins
-----------------------
* ``distill_train.load_student_weights`` (same signature) warm-starts a 44-class student from a
  43-class checkpoint -- live or averaged weights -- by widening the head with
  :func:`training.sukun_head.expand_phoneme_head`; a 44-class checkpoint loads into a 44-class
  student as is, and 43 into 43 is unchanged.
* ``decoding.load_student_from_checkpoint`` builds the student at the width the checkpoint's head
  has (read from the state dict, not from the config), live or averaged.
* ``decoding.tokens_to_phonemes`` maps the student's sukun id (43) to the sukun character.
* ``decoding.Decoder(model_ref, model, extractor, device, batch_size=16, tau_s=None)`` and
  ``Decoder.load(..., tau_s=None)`` (kept as ``decoder.tau_s``): a 44-class model decodes with #336's two-step decode
  (``tadabur.phoneme_vocab.student_frame_ids``): letters and haraka are the fold's argmax, and a
  frame the fold calls blank is sukun when the gate clears ``tau_s``. ``tau_s`` is required for a
  44-class model -- each arm's sukun rate is an explicit choice -- so decoding one without it is a
  ``ValueError`` naming ``tau_s``. Every row the decoder returns (``window_rows``,
  ``span_class_ids``) and every string it decodes (``decode_spans``, ``decode_stream``) is the
  two-step one. 43-class decoding is unchanged.
"""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("tadabur.muaalem")

from tadabur.phoneme_vocab import (  # noqa: E402
    FOLD_ONLY_TAU_S,
    NUM_PHONEME_CLASSES,
    NUM_STUDENT_CLASSES,
    STUDENT_ID_TO_CHAR,
    SUKUN_CHAR,
    SUKUN_ID,
)
from training import decoding as dc  # noqa: E402
from training import distill_student as ds  # noqa: E402
from training import distill_train as dt  # noqa: E402
from training.distill_data import SAMPLE_RATE, WINDOW_SAMPLES  # noqa: E402
from training.sukun_head import HEAD_WEIGHT, expand_phoneme_head  # noqa: E402
from training.test_decoding import _RawExtractor  # noqa: E402

CPU = torch.device("cpu")
TINY = "arm-tiny"
SPEC = ds.StudentSpec(TINY, hidden_size=32, intermediate_size=64, num_attention_heads=2,
                      num_hidden_layers=2)


@pytest.fixture(autouse=True)
def tiny_preset(monkeypatch):
    monkeypatch.setitem(ds.PRESETS, TINY, SPEC)


def _state(classes: int, seed: int) -> dict:
    torch.manual_seed(seed)
    return {k: v.clone() for k, v in ds.build_student(SPEC, num_classes=classes).state_dict().items()}


def _assert_same(got: dict, expected: dict) -> None:
    assert got.keys() == expected.keys()
    for name in expected:
        assert torch.equal(got[name], expected[name]), name


def _checkpoint(tmp_path, state: dict, *, averaged: dict | None = None):
    payload = {"config": {"preset": TINY}, "student": state, "step": 3}
    if averaged is not None:
        payload["ema_state"] = {"decay": 0.9, "step": 1, "shadow": {
            name: value for name, value in averaged.items() if value.is_floating_point()}}
    path = tmp_path / "checkpoint.pt"
    torch.save(payload, path)
    return path


def _average_of(state: dict) -> dict:
    return {name: value + 1.0 if value.is_floating_point() else value
            for name, value in state.items()}


# --- warm starting a student --------------------------------------------------------------------


def _warm_start(path, classes: int, use_ema: bool = False) -> dict:
    student = ds.build_student(SPEC, num_classes=classes)
    dt.load_student_weights(path, student, torch.nn.Linear(1, 1), CPU, use_ema=use_ema)
    return student.state_dict()


def test_a_44_class_student_warm_starts_from_a_43_class_checkpoint_by_widening_its_head(tmp_path):
    base = _state(NUM_PHONEME_CLASSES, seed=1)

    loaded = _warm_start(_checkpoint(tmp_path, base), NUM_STUDENT_CLASSES)

    _assert_same(loaded, expand_phoneme_head(base))
    assert loaded[HEAD_WEIGHT].shape[0] == NUM_STUDENT_CLASSES


def test_the_averaged_weights_of_a_43_class_checkpoint_are_widened_too(tmp_path):
    base = _state(NUM_PHONEME_CLASSES, seed=2)
    averaged = _average_of(base)
    path = _checkpoint(tmp_path, base, averaged=averaged)

    loaded = _warm_start(path, NUM_STUDENT_CLASSES, use_ema=True)

    _assert_same(loaded, expand_phoneme_head(dc.averaged_state(torch.load(path, weights_only=False))))
    assert not torch.equal(loaded[HEAD_WEIGHT], expand_phoneme_head(base)[HEAD_WEIGHT])


def test_a_44_class_checkpoint_loads_into_a_44_class_student_as_it_is(tmp_path):
    wide = _state(NUM_STUDENT_CLASSES, seed=3)

    _assert_same(_warm_start(_checkpoint(tmp_path, wide), NUM_STUDENT_CLASSES), wide)


def test_a_43_class_checkpoint_still_loads_into_a_43_class_student(tmp_path):
    base = _state(NUM_PHONEME_CLASSES, seed=4)

    _assert_same(_warm_start(_checkpoint(tmp_path, base), NUM_PHONEME_CLASSES), base)


# --- rebuilding a student from a checkpoint -----------------------------------------------------


@pytest.mark.parametrize("classes", [NUM_PHONEME_CLASSES, NUM_STUDENT_CLASSES])
def test_the_student_is_rebuilt_at_the_width_of_the_checkpoints_head(tmp_path, classes):
    state = _state(classes, seed=5)

    student, config, step = dc.load_student_from_checkpoint(_checkpoint(tmp_path, state), CPU)

    assert student.config.level_to_vocab_size[ds.PHONEME_LEVEL] == classes
    _assert_same(student.state_dict(), state)
    assert (config, step) == ({"preset": TINY}, 3)


def test_the_averaged_weights_of_a_44_class_checkpoint_load_too(tmp_path):
    state = _state(NUM_STUDENT_CLASSES, seed=6)
    averaged = _average_of(state)

    student, _, _ = dc.load_student_from_checkpoint(
        _checkpoint(tmp_path, state, averaged=averaged), CPU, use_ema=True)

    _assert_same(student.state_dict(), averaged)


# --- decoding with the two-step decode ----------------------------------------------------------


def test_the_sukun_id_decodes_to_the_sukun_character():
    assert dc.tokens_to_phonemes([SUKUN_ID]) == SUKUN_CHAR
    assert dc.tokens_to_phonemes([3, SUKUN_ID, 5]) == "".join(
        STUDENT_ID_TO_CHAR[token] for token in (3, SUKUN_ID, 5))


def _one_hot(class_ids: np.ndarray, classes: int) -> torch.Tensor:
    return torch.nn.functional.one_hot(torch.from_numpy(class_ids), classes).float() * 10.0


class _FrameModel44:
    """Reads each feature frame as a class id (confident), halving the frame rate."""

    def __call__(self, features, attention_mask=None, return_dict=True):
        ids = features[:, ::2, 0].round().long().numpy()
        return {"logits": {"phonemes": torch.stack([_one_hot(row, NUM_STUDENT_CLASSES)
                                                    for row in ids])}}

    @staticmethod
    def _get_feat_extract_output_lengths(lengths):
        return (lengths + 1) // 2


class _WindowModel44:
    """One scripted 125-step row: sukun at steps 10-11 and class 4 at steps 20-22."""

    def __call__(self, features, attention_mask=None, return_dict=True):
        row = np.zeros(125, dtype=np.int64)
        row[10:12], row[20:23] = SUKUN_ID, 4
        return {"logits": {"phonemes": torch.stack(
            [_one_hot(row, NUM_STUDENT_CLASSES)] * len(features))}}


SPAN = np.array([3, 3, 0, 0, SUKUN_ID, SUKUN_ID, 5, 5], dtype=np.float32)  # frames 3, 0, sukun, 5


def test_spans_decode_with_the_two_step_decode():
    decoder = dc.Decoder("wide", _FrameModel44(), _RawExtractor(), CPU, tau_s=0.5)

    assert [row.tolist() for row in decoder.span_class_ids([SPAN])] == [[3, 0, SUKUN_ID, 5]]
    assert decoder.decode_spans([SPAN]) == ["".join(
        STUDENT_ID_TO_CHAR[token] for token in (3, SUKUN_ID, 5))]


def test_a_gate_that_never_clears_tau_s_leaves_the_sukun_frame_blank():
    decoder = dc.Decoder("wide", _FrameModel44(), _RawExtractor(), CPU, tau_s=1.0)

    assert [row.tolist() for row in decoder.span_class_ids([SPAN])] == [[3, 0, 0, 5]]
    assert decoder.decode_spans([SPAN]) == ["".join(STUDENT_ID_TO_CHAR[token] for token in (3, 5))]


def test_windows_and_the_stream_decode_with_the_two_step_decode():
    decoder = dc.Decoder("wide", _WindowModel44(), _RawExtractor(), CPU, tau_s=0.5)
    clip = np.zeros(WINDOW_SAMPLES, dtype=np.float32)

    (row,) = decoder.window_rows(dc.window_audio(clip))

    assert row[10:12].tolist() == [SUKUN_ID, SUKUN_ID] and row[20:23].tolist() == [4, 4, 4]
    assert int((row != 0).sum()) == 5
    assert decoder.decode_stream(clip) == SUKUN_CHAR + STUDENT_ID_TO_CHAR[4]


def test_a_44_class_model_without_tau_s_is_refused():
    decoder = dc.Decoder("wide", _FrameModel44(), _RawExtractor(), CPU)

    with pytest.raises(ValueError, match="tau_s"):
        decoder.span_class_ids([SPAN])


def test_a_checkpoint_loads_into_a_decoder_that_decodes_with_tau_s(tmp_path, monkeypatch):
    from transformers import SeamlessM4TFeatureExtractor

    SeamlessM4TFeatureExtractor().save_pretrained(tmp_path / "extractor")
    monkeypatch.setattr(dc, "STUDENT_FEATURE_EXTRACTOR", str(tmp_path / "extractor"))
    path = _checkpoint(tmp_path, _state(NUM_STUDENT_CLASSES, seed=7))
    clip = np.random.default_rng(0).normal(scale=0.1, size=3 * SAMPLE_RATE).astype(np.float32)

    decoder = dc.Decoder.load(path, CPU, weights_dtype="fp32", batch_size=2, tau_s=0.5)

    assert decoder.tau_s == 0.5
    rows = decoder.window_rows(dc.window_audio(clip))
    assert rows and all(0 <= int(i) < NUM_STUDENT_CLASSES for r in rows for i in r)
    assert all(isinstance(text, str) for text in decoder.decode_spans([clip]))
    with pytest.raises(ValueError, match="tau_s"):
        dc.Decoder.load(path, CPU, weights_dtype="fp32", batch_size=2).decode_spans([clip])


def test_a_43_class_decoders_fingerprint_ignores_a_tau_s_and_reported_thresholds(tmp_path, monkeypatch):
    """A CLI default may hand a 43-class decoder a tau_s; its fingerprint keeps the old key set."""
    from transformers import SeamlessM4TFeatureExtractor

    SeamlessM4TFeatureExtractor().save_pretrained(tmp_path / "extractor")
    monkeypatch.setattr(dc, "STUDENT_FEATURE_EXTRACTOR", str(tmp_path / "extractor"))
    path = _checkpoint(tmp_path, _state(NUM_PHONEME_CLASSES, seed=8))

    decoder = dc.Decoder.load(
        path, CPU, weights_dtype="fp32", tau_s=FOLD_ONLY_TAU_S, reported_tau_s=(0.1, 0.9)
    )

    fingerprint = decoder.fingerprint(dc.APP_CHECKS)
    assert fingerprint.tau_s is None and fingerprint.reported_tau_s == ()
    assert "tau_s" not in fingerprint.as_dict()
    assert "reported_tau_s" not in fingerprint.as_dict()


def test_reported_thresholds_serialise_as_a_json_list():
    fingerprint = dc.DecodeFingerprint(
        "m", dc.APP_CHECKS, "fp32", 3, "cpu", False, tau_s=0.5, reported_tau_s=(0.1, 0.9)
    )

    stored = fingerprint.as_dict()
    assert stored["reported_tau_s"] == [0.1, 0.9]
    assert isinstance(stored["reported_tau_s"], list)
    assert dc.DecodeFingerprint.from_dict(stored, "x") == fingerprint


def test_a_43_class_app_check_streams_adds_no_model_pass():
    from training.test_decoding import _FixedShapeModel, _PairExtractor

    item = np.zeros(7 * SAMPLE_RATE, dtype=np.float32)
    plain_model, asked_model = _FixedShapeModel(), _FixedShapeModel()
    plain = dc.Decoder("base", plain_model, _PairExtractor(), CPU, batch_size=3)
    asked = dc.Decoder(
        "base", asked_model, _PairExtractor(), CPU, batch_size=3,
        tau_s=0.5, reported_tau_s=(0.1, 0.9),
    )

    expected = plain.app_checks(item)
    plain_passes = len(plain_model.inputs)

    assert asked.app_check_streams(item) == {"checks": expected}
    assert len(asked_model.inputs) == plain_passes


def test_an_unknown_width_model_that_decodes_43_class_gains_no_gate_in_its_fingerprint():
    from training.test_decoding import _FixedShapeModel, _PairExtractor

    class _Head(_FixedShapeModel):
        def parameters(self):
            return iter([torch.zeros(1)])

    model = _Head()
    decoder = dc.Decoder(
        "base", model, _PairExtractor(), CPU, batch_size=3,
        tau_s=0.5, reported_tau_s=(0.1, 0.9),
    )

    decoder.app_checks(np.zeros(3 * SAMPLE_RATE, dtype=np.float32))

    fingerprint = decoder.fingerprint(dc.APP_CHECKS)
    assert fingerprint.tau_s is None and fingerprint.reported_tau_s == ()
    assert "tau_s" not in fingerprint.as_dict()
    assert "reported_tau_s" not in fingerprint.as_dict()


def test_reported_thresholds_are_canonicalised_and_duplicates_refused():
    from types import SimpleNamespace

    from training.test_decoding import _PairExtractor

    class _Head44:
        level_to_lm_head = {"phonemes": SimpleNamespace(out_features=NUM_STUDENT_CLASSES)}

        def parameters(self):
            return iter([torch.zeros(1)])

        def __call__(self, features, attention_mask=None, return_dict=True):
            return {"logits": {"phonemes": torch.zeros(
                features.shape[0], 125, NUM_STUDENT_CLASSES)}}

    unsorted = dc.Decoder(
        "h44", _Head44(), _PairExtractor(), CPU, batch_size=3,
        tau_s=0.5, reported_tau_s=(0.9, 0.1),
    )
    sorted_one = dc.Decoder(
        "h44", _Head44(), _PairExtractor(), CPU, batch_size=3,
        tau_s=0.5, reported_tau_s=(0.1, 0.9),
    )

    assert unsorted.reported_tau_s == (0.1, 0.9)
    assert unsorted.fingerprint(dc.APP_CHECKS).reported_tau_s == (0.1, 0.9)
    unsorted.fingerprint(dc.APP_CHECKS).check_comparable(
        sorted_one.fingerprint(dc.APP_CHECKS), "two decodes"
    )
    record = unsorted.app_check_streams(np.zeros(3 * SAMPLE_RATE, dtype=np.float32))
    assert [entry["tau_s"] for entry in record["checks_reported_tau_s"]] == [0.1, 0.9]

    with pytest.raises(ValueError, match="duplicate"):
        dc.Decoder(
            "h44", _Head44(), _PairExtractor(), CPU, tau_s=0.5,
            reported_tau_s=(0.9, 0.1, 0.1),
        )
