"""The CoreML export of a 44-class student (class 43 = sukun) is pinned (#361).

``export_student_coreml`` has no class count in it, so a 44-class head should export as is -- but
nothing tested it, and the shipped package's last dimension is what the app's decoder reads. The
tests trace and convert a tiny synthetic 44-class student (the architecture is not the point) and
check the head's width at each stage: the loaded model, the TorchScript trace, the mlprogram's
declared output. Tracing and converting are separate tests over one shared trace so the slow
conversion can be skipped where ``coremltools`` is absent.

Locked: later turns may add tests but never weaken or rewrite these.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

import export_student_coreml
from tadabur.phoneme_vocab import NUM_STUDENT_CLASSES
from training import distill_student as ds
from training.test_arm_checkpoints import SPEC, TINY, _average_of, _checkpoint, _state


@pytest.fixture(scope="module")
def student(tmp_path_factory):
    """The EMA-loaded 44-class student, as the exporter's ``--ema`` path builds it."""
    directory = tmp_path_factory.mktemp("arm44")
    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(ds.PRESETS, TINY, SPEC)
        state = _state(NUM_STUDENT_CLASSES, seed=5)
        path = _checkpoint(directory, state, averaged=_average_of(state))
        model, preset, step = export_student_coreml.load_student(path, None, use_ema=True)
    return model, preset, step, directory


@pytest.fixture(scope="module")
def traced_path(student):
    model, _, _, directory = student
    return export_student_coreml.trace_student(model, directory / "student_traced.pt")


def test_the_loaded_student_keeps_its_44_class_head(student):
    model, preset, step, _ = student

    assert (preset, step) == (TINY, 3)
    assert model.level_to_lm_head["phonemes"].out_features == NUM_STUDENT_CLASSES


def test_the_trace_of_a_44_class_head_maps_the_deployed_window_to_44_logits(traced_path):
    window = torch.zeros(1, ds.DEPLOYED_FEATURE_FRAMES, ds.FEATURE_INPUT_DIM)

    logits = torch.jit.load(str(traced_path))(window)

    assert tuple(logits.shape) == (1, ds.DEPLOYED_LOGIT_FRAMES, NUM_STUDENT_CLASSES)


def test_the_mlprogram_of_a_44_class_head_declares_44_logits(traced_path, tmp_path):
    pytest.importorskip("coremltools")

    package = export_student_coreml.convert_to_mlpackage(traced_path, tmp_path / "student.mlpackage")

    (output,) = package.get_spec().description.output
    assert output.name == "phoneme_logits"
    assert list(output.type.multiArrayType.shape) == [
        1, ds.DEPLOYED_LOGIT_FRAMES, NUM_STUDENT_CLASSES,
    ]
