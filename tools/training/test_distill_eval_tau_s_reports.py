"""44-class teacher-comparison reports record their sukun threshold (reviewer r1 R1.3)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from tadabur.phoneme_vocab import NUM_PHONEME_CLASSES, NUM_STUDENT_CLASSES
from training import distill_eval, distill_gate


class _Student:
    def __init__(self, classes: int):
        self.config = SimpleNamespace(level_to_vocab_size={"phonemes": classes})
        self.level_to_lm_head = {"phonemes": SimpleNamespace(out_features=classes)}


class _Clip:
    def __init__(self, filename: str = "a.wav"):
        self.filename = filename
        self.teacher_text = "ب"
        self.reciter_id = 1


class _EvalSet:
    clips = (_Clip(),)

    def subset(self, split: str):
        return self.clips

    def fingerprint(self) -> dict:
        return {"clips": [["a.wav", "ب"]]}


class _Decoder:
    def __init__(self, *args, **kwargs):
        self.tau_s = kwargs.get("tau_s")

    def decode_stream(self, samples, **kwargs):
        return "x"

    def emissions(self, samples, **kwargs):
        return []


def _patch_hub(monkeypatch):
    import transformers

    from training import distill_train

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        transformers.SeamlessM4TFeatureExtractor, "from_pretrained",
        classmethod(lambda cls, *a, **k: object()),
    )
    monkeypatch.setattr(distill_train, "load_teacher", lambda device: object())


@pytest.mark.parametrize("classes, present", [(NUM_STUDENT_CLASSES, True), (NUM_PHONEME_CLASSES, False)])
def test_report_threshold_is_recorded_only_for_a_44_class_head(classes, present):
    student = _Student(classes)

    fields = distill_eval.report_threshold(student, 0.5)

    assert ("tau_s" in fields) is present
    if present:
        assert fields == {"tau_s": 0.5}


def test_threshold_mismatches_leave_43_class_comparisons_unchanged():
    assert distill_eval.threshold_mismatches({}, {}) == []
    assert distill_eval.threshold_mismatches({"tau_s": 0.5}, {"tau_s": 0.5}) == []
    assert distill_eval.threshold_mismatches({"tau_s": 1.0}, {"tau_s": 0.5})
    assert distill_eval.threshold_mismatches({}, {"tau_s": 0.5})


def test_the_eval_set_report_and_saved_decodes_record_tau_s(tmp_path, monkeypatch, capsys):
    import training.decode_evalset as de

    monkeypatch.setattr(de, "load_manifest", lambda _p: _EvalSet())
    monkeypatch.setattr(de, "check_provenance", lambda *a, **k: None)
    monkeypatch.setattr(de, "scoring_batch_size", lambda *a, **k: 1)
    monkeypatch.setattr(de, "read_clip_audio", lambda *a, **k: [])
    monkeypatch.setattr(distill_eval, "Decoder", _Decoder)
    monkeypatch.setattr(
        distill_eval, "load_student_from_checkpoint",
        lambda *a, **k: (_Student(NUM_STUDENT_CLASSES), {"preset": "h448"}, 3),
    )
    _patch_hub(monkeypatch)
    saved = tmp_path / "decodes.json"
    args = SimpleNamespace(
        checkpoint=tmp_path / "student.pt", eval_set=tmp_path, ema=False, batch_size=0,
        split="dev", compare_decodes=None, save_decodes=saved, json=True, tau_s=1.0,
    )

    distill_eval.run_evalset(args, torch.device("cpu"))

    payload = json.loads(capsys.readouterr().out)
    assert payload["tau_s"] == 1.0
    assert json.loads(saved.read_text(encoding="utf-8"))["tau_s"] == 1.0


def test_compare_decodes_refuses_a_different_tau_s(tmp_path, monkeypatch):
    import training.decode_evalset as de

    monkeypatch.setattr(de, "load_manifest", lambda _p: _EvalSet())
    monkeypatch.setattr(de, "check_provenance", lambda *a, **k: None)
    monkeypatch.setattr(de, "scoring_batch_size", lambda *a, **k: 1)
    monkeypatch.setattr(de, "read_clip_audio", lambda *a, **k: [])
    monkeypatch.setattr(distill_eval, "Decoder", _Decoder)
    monkeypatch.setattr(
        distill_eval, "load_student_from_checkpoint",
        lambda *a, **k: (_Student(NUM_STUDENT_CLASSES), {"preset": "h448"}, 3),
    )
    _patch_hub(monkeypatch)
    previous = tmp_path / "previous.json"
    previous.write_text(json.dumps({
        "evalset_fingerprint": _EvalSet().fingerprint(),
        "protocol_version": distill_eval.PROTOCOL_VERSION,
        "batch_size": 1,
        "tau_s": 1.0,
        "decodes": {"a.wav": "x"},
    }), encoding="utf-8")
    args = SimpleNamespace(
        checkpoint=tmp_path / "student.pt", eval_set=tmp_path, ema=False, batch_size=0,
        split="dev", compare_decodes=previous, save_decodes=None, json=True, tau_s=0.5,
    )

    with pytest.raises(SystemExit, match="tau_s"):
        distill_eval.run_evalset(args, torch.device("cpu"))


def test_gate_report_records_tau_s_only_for_a_44_class_head(monkeypatch, capsys):
    monkeypatch.setattr(distill_gate, "Decoder", _Decoder)
    monkeypatch.setattr(distill_gate, "check_split_matches_checkpoint", lambda *a, **k: None)
    monkeypatch.setattr(distill_gate, "discover_clips", lambda _root: [])
    import tadabur.reference_phonemes as rp

    monkeypatch.setattr(rp, "load_reference_phonemes", lambda: {})
    _patch_hub(monkeypatch)

    for classes, present in ((NUM_STUDENT_CLASSES, True), (NUM_PHONEME_CLASSES, False)):
        monkeypatch.setattr(
            distill_gate, "load_student_from_checkpoint",
            lambda *a, _c=classes, **k: (_Student(_c), {"preset": "h448"}, 3),
        )
        monkeypatch.setattr(
            sys, "argv",
            ["cli.py", "--checkpoint", "student.pt", "--audio-root", "clips",
             "--tau-s", "0.5", "--json"],
        )
        distill_gate.main()
        payload = json.loads(capsys.readouterr().out)
        assert ("tau_s" in payload) is present
        if present:
            assert payload["tau_s"] == 0.5


@pytest.mark.parametrize("classes", [NUM_STUDENT_CLASSES, NUM_PHONEME_CLASSES])
def test_eval_set_text_report_prints_tau_s_only_for_a_44_class_head(
    tmp_path, monkeypatch, capsys, classes
):
    import training.decode_evalset as de

    monkeypatch.setattr(de, "load_manifest", lambda _p: _EvalSet())
    monkeypatch.setattr(de, "check_provenance", lambda *a, **k: None)
    monkeypatch.setattr(de, "scoring_batch_size", lambda *a, **k: 1)
    monkeypatch.setattr(de, "read_clip_audio", lambda *a, **k: [])
    monkeypatch.setattr(distill_eval, "Decoder", _Decoder)
    monkeypatch.setattr(
        distill_eval, "load_student_from_checkpoint",
        lambda *a, **k: (_Student(classes), {"preset": "h448"}, 3),
    )
    _patch_hub(monkeypatch)
    args = SimpleNamespace(
        checkpoint=tmp_path / "student.pt", eval_set=tmp_path, ema=False, batch_size=0,
        split="dev", compare_decodes=None, save_decodes=None, json=False, tau_s=0.5,
    )

    distill_eval.run_evalset(args, torch.device("cpu"))

    out = capsys.readouterr().out
    assert ("tau_s" in out) is (classes == NUM_STUDENT_CLASSES)
    if classes == NUM_STUDENT_CLASSES:
        assert "0.5" in out


@pytest.mark.parametrize("classes", [NUM_STUDENT_CLASSES, NUM_PHONEME_CLASSES])
def test_audio_root_text_report_prints_tau_s_only_for_a_44_class_head(
    tmp_path, monkeypatch, capsys, classes
):
    monkeypatch.setattr(distill_eval, "Decoder", _Decoder)
    monkeypatch.setattr(distill_eval, "check_split_matches_checkpoint", lambda *a, **k: None)
    monkeypatch.setattr(distill_eval, "discover_clips", lambda _root: [Path("a.wav")])
    monkeypatch.setattr(
        distill_eval, "split_clips", lambda _paths, _f: ([], [Path("a.wav")])
    )
    monkeypatch.setattr(
        distill_eval, "load_student_from_checkpoint",
        lambda *a, **k: (_Student(classes), {"preset": "h448"}, 3),
    )
    monkeypatch.setattr(
        distill_eval, "read_audio",
        lambda *a, **k: (__import__("numpy").zeros(1600, dtype="float32"), 16000),
    )
    _patch_hub(monkeypatch)
    monkeypatch.setattr(
        sys, "argv",
        ["cli.py", "--checkpoint", "student.pt", "--audio-root", str(tmp_path),
         "--split", "val", "--tau-s", "0.5"],
    )

    distill_eval.main()

    out = capsys.readouterr().out
    assert ("tau_s" in out) is (classes == NUM_STUDENT_CLASSES)
    if classes == NUM_STUDENT_CLASSES:
        assert "0.5" in out


@pytest.mark.parametrize("classes", [NUM_STUDENT_CLASSES, NUM_PHONEME_CLASSES])
def test_gate_text_report_prints_tau_s_only_for_a_44_class_head(
    monkeypatch, capsys, classes
):
    monkeypatch.setattr(distill_gate, "Decoder", _Decoder)
    monkeypatch.setattr(distill_gate, "check_split_matches_checkpoint", lambda *a, **k: None)
    monkeypatch.setattr(distill_gate, "discover_clips", lambda _root: [])
    import tadabur.reference_phonemes as rp

    monkeypatch.setattr(rp, "load_reference_phonemes", lambda: {})
    _patch_hub(monkeypatch)
    monkeypatch.setattr(
        distill_gate, "load_student_from_checkpoint",
        lambda *a, **k: (_Student(classes), {"preset": "h448"}, 3),
    )
    monkeypatch.setattr(
        sys, "argv",
        ["cli.py", "--checkpoint", "student.pt", "--audio-root", "clips",
         "--tau-s", "0.5"],
    )

    distill_gate.main()

    out = capsys.readouterr().out
    assert ("tau_s" in out) is (classes == NUM_STUDENT_CLASSES)
    if classes == NUM_STUDENT_CLASSES:
        assert "0.5" in out


def test_audio_root_report_records_tau_s_for_a_44_class_head(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(distill_eval, "Decoder", _Decoder)
    monkeypatch.setattr(distill_eval, "check_split_matches_checkpoint", lambda *a, **k: None)
    monkeypatch.setattr(distill_eval, "discover_clips", lambda _root: [Path("a.wav")])
    monkeypatch.setattr(distill_eval, "split_clips", lambda _paths, _f: ([], [Path("a.wav")]))
    monkeypatch.setattr(
        distill_eval, "load_student_from_checkpoint",
        lambda *a, **k: (_Student(NUM_STUDENT_CLASSES), {"preset": "h448"}, 3),
    )
    monkeypatch.setattr(
        distill_eval, "read_audio",
        lambda *a, **k: (__import__("numpy").zeros(1600, dtype="float32"), 16000),
    )
    _patch_hub(monkeypatch)
    monkeypatch.setattr(
        sys, "argv",
        ["cli.py", "--checkpoint", "student.pt", "--audio-root", str(tmp_path),
         "--split", "val", "--tau-s", "0.5", "--json"],
    )

    distill_eval.main()

    payload = json.loads(capsys.readouterr().out)
    assert payload["tau_s"] == 0.5
