"""``distill_eval`` and ``distill_gate`` decode a 44-class student with an explicit ``tau_s`` (#361).

Both CLIs compare the student's decoded stream with the 43-class teacher's. ``Decoder`` refuses a
44-class model without ``tau_s`` (each arm's sukun rate is an explicit choice), so both crashed on
an arm checkpoint. They now take ``--tau-s``; its default is ``FOLD_ONLY_TAU_S`` (1.0), at which no
frame is promoted to sukun, so the student's ids stay comparable with the teacher's. The teacher's
decoder takes none. The freeze guard is untouched: an arm on an evaluation set is still refused
before any of this runs.

The CLIs are run end to end up to the point they build their decoders, with every loader stubbed:
no GPU, no checkpoint, no hub.

Locked: later turns may add tests but never weaken or rewrite these.
"""

from __future__ import annotations

import sys

import pytest

torch = pytest.importorskip("torch")

from tadabur.phoneme_vocab import FOLD_ONLY_TAU_S
from training import decode_evalset, distill_eval, distill_gate, distill_train


class _Stop(Exception):
    """Raised by the stand-in decoder for the student: the CLI got as far as decoding."""


@pytest.fixture
def decoders(monkeypatch):
    """Stub every loader and record each ``Decoder`` the CLIs build; the student's is the last."""
    import tadabur.reference_phonemes
    import transformers

    built: list[dict] = []

    class RecordingDecoder:
        def __init__(self, model_ref, model, extractor, device, batch_size=16, tau_s=None):
            built.append({"model_ref": str(model_ref), "tau_s": tau_s})
            if str(model_ref) == "arm.pt":
                raise _Stop

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        transformers.SeamlessM4TFeatureExtractor, "from_pretrained",
        classmethod(lambda cls, *args, **kwargs: object()),
    )
    student = (object(), {"preset": "h256", "stream_shards": None}, 0)
    for module in (distill_eval, distill_gate):
        monkeypatch.setattr(module, "Decoder", RecordingDecoder)
        monkeypatch.setattr(module, "load_student_from_checkpoint", lambda *a, **k: student)
        monkeypatch.setattr(module, "check_split_matches_checkpoint", lambda *a, **k: None)
    monkeypatch.setattr(distill_eval, "discover_clips", lambda root: [])
    monkeypatch.setattr(distill_gate, "discover_clips", lambda root: [])
    monkeypatch.setattr(distill_train, "load_teacher", lambda device: object())
    monkeypatch.setattr(tadabur.reference_phonemes, "load_reference_phonemes", lambda: {})
    manifest = type("Manifest", (), {"clips": []})()
    monkeypatch.setattr(decode_evalset, "load_manifest", lambda path: manifest)
    monkeypatch.setattr(decode_evalset, "check_provenance", lambda *a, **k: None)
    monkeypatch.setattr(decode_evalset, "scoring_batch_size", lambda *a, **k: 4)
    return built


def run(monkeypatch, main, *argv: str) -> None:
    monkeypatch.setattr(sys, "argv", ["cli.py", "--checkpoint", "arm.pt", *argv])
    with pytest.raises(_Stop):
        main()


@pytest.mark.parametrize(
    "main, argv",
    [
        (distill_eval.main, ("--eval-set", "frozen", "--split", "dev")),
        (distill_eval.main, ("--audio-root", "clips", "--split", "val")),
        (distill_gate.main, ("--audio-root", "clips")),
    ],
    ids=["distill_eval --eval-set", "distill_eval --audio-root", "distill_gate"],
)
def test_the_student_decodes_fold_only_unless_a_tau_s_is_asked_for(monkeypatch, decoders, main, argv):
    run(monkeypatch, main, *argv)
    assert decoders[-1] == {"model_ref": "arm.pt", "tau_s": FOLD_ONLY_TAU_S}

    decoders.clear()
    run(monkeypatch, main, *argv, "--tau-s", "0.5")
    assert decoders[-1] == {"model_ref": "arm.pt", "tau_s": 0.5}


@pytest.mark.parametrize(
    "main, argv",
    [
        (distill_eval.main, ("--audio-root", "clips", "--split", "val")),
        (distill_gate.main, ("--audio-root", "clips")),
    ],
    ids=["distill_eval", "distill_gate"],
)
def test_the_teachers_decoder_takes_no_tau_s(monkeypatch, decoders, main, argv):
    run(monkeypatch, main, *argv, "--tau-s", "0.5")

    teacher, student = decoders
    assert teacher["tau_s"] is None and student["tau_s"] == 0.5
