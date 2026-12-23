"""The hub stage of a 44-class checkpoint carries its 44-class vocabulary and shape (#361).

``publish_hf`` probed every student against the 43-class shape contract and wrote the teacher's
43-entry vocabulary and class count into the stage, so an arm (class 43 = sukun) either failed the
probe or would have been published with a vocabulary one id short. Only the staging path is
widened here; re-staging the existing 43-class release is untouched (``test_publish_hf``).

The checkpoint is a tiny synthetic 44-class student and the extractor a stub: no arm, no hub.

Locked: later turns may add tests but never weaken or rewrite these.
"""

from __future__ import annotations

import json

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("tadabur.muaalem")

from tadabur.phoneme_vocab import (
    NUM_PHONEME_CLASSES,
    NUM_STUDENT_CLASSES,
    STUDENT_ID_TO_CHAR,
    SUKUN_CHAR,
)
from training import distill_student as ds
from training import publish_hf
from training.test_arm_checkpoints import SPEC, TINY, _checkpoint, _state
from training.test_publish_hf import TEACHER_REVISION, _StubExtractor


@pytest.fixture(scope="module")
def stage(tmp_path_factory):
    """The stage ``export_and_publish`` writes for a 44-class checkpoint, and its record."""
    directory = tmp_path_factory.mktemp("arm")
    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(ds.PRESETS, TINY, SPEC)
        patch.setattr(
            publish_hf.SeamlessM4TFeatureExtractor, "from_pretrained",
            staticmethod(lambda model_id, **kwargs: _StubExtractor()),
        )
        checkpoint = _checkpoint(directory, _state(NUM_STUDENT_CLASSES, seed=3))
        out = directory / "arm-stage"
        record = publish_hf.export_and_publish(
            checkpoint_path=checkpoint, out_dir=out, repo_id="owner/arm", profile="agpl",
            teacher_revision=TEACHER_REVISION,
        )
    return out, record


def test_the_shape_contract_record_names_the_44_class_head(stage):
    _, record = stage

    assert record["shape"] == [ds.DEPLOYED_LOGIT_FRAMES, NUM_STUDENT_CLASSES]


def test_the_stage_vocabulary_is_the_students_with_sukun_as_id_43(stage):
    out, _ = stage

    vocab = json.loads((out / "phoneme_vocab.json").read_text(encoding="utf-8"))

    assert vocab["id_to_char"] == list(STUDENT_ID_TO_CHAR)
    assert vocab["id_to_char"][NUM_PHONEME_CLASSES] == SUKUN_CHAR and vocab["pad_id"] == 0
    config = json.loads((out / "config.json").read_text(encoding="utf-8"))
    assert len(config["id2label"]) == NUM_STUDENT_CLASSES
    assert config["id2label"][str(NUM_PHONEME_CLASSES)] == SUKUN_CHAR
    assert config["label2id"][SUKUN_CHAR] == NUM_PHONEME_CLASSES


def test_the_card_states_44_classes_and_the_44_class_frame_contract(stage):
    out, _ = stage

    card = (out / "README.md").read_text(encoding="utf-8")

    assert f"**{NUM_STUDENT_CLASSES} CTC classes**" in card
    assert f"-> ({ds.DEPLOYED_LOGIT_FRAMES}, {NUM_STUDENT_CLASSES})" in card
    assert f"{NUM_PHONEME_CLASSES} CTC classes" not in card
