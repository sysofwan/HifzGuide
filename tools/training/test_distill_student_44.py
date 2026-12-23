"""The student shape contract knows both widths of the phoneme head (#361).

``verify_shape_contract`` asserted ``(1, 250, 160) -> (1, 125, 43)``, so every 44-class student
(class 43 = sukun) failed it -- and ``publish_hf`` runs it on the stage it writes. The frame lattice
is still exactly the deployed one; the class count may be the teacher's 43 or that plus sukun, and
nothing else. A 43-class student is unchanged (``test_distill_student``).

Locked: later turns may add tests but never weaken or rewrite these.
"""

from __future__ import annotations

import pytest

pytest.importorskip("torch")
pytest.importorskip("tadabur.muaalem")

from tadabur.phoneme_vocab import NUM_PHONEME_CLASSES, NUM_STUDENT_CLASSES
from training import distill_student as ds

SPEC = ds.StudentSpec("t44", hidden_size=32, intermediate_size=64, num_attention_heads=2,
                      num_hidden_layers=2)


@pytest.mark.parametrize("classes", [NUM_PHONEME_CLASSES, NUM_STUDENT_CLASSES])
def test_a_student_at_either_vocabulary_width_honours_the_deployed_frame_contract(classes):
    model = ds.build_student(SPEC, num_classes=classes)

    assert ds.verify_shape_contract(model) == (ds.DEPLOYED_LOGIT_FRAMES, classes)


def test_a_head_of_any_other_width_violates_the_contract():
    model = ds.build_student(SPEC, num_classes=NUM_STUDENT_CLASSES + 1)

    with pytest.raises(ValueError, match="shape contract"):
        ds.verify_shape_contract(model)
