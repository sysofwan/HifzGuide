"""The student folds reject a wrong class axis instead of decoding nonsense.

A batched ``[B, T, 44]`` input would otherwise fold to ``[B, 43, T]`` and argmax the
frames away, returning plausible-shaped garbage; ``[T, 43]``/``[T, 45]`` would drop or
add a class. Every student entry point must say what it expects.
"""

from __future__ import annotations

import numpy as np
import pytest

from tadabur.phoneme_vocab import (
    NUM_STUDENT_CLASSES,
    fold_for_grading,
    fold_to_teacher,
    student_frame_ids,
    two_step_decode,
)

ENTRY_POINTS = [
    pytest.param(fold_to_teacher, {}, id="fold_to_teacher"),
    pytest.param(fold_for_grading, {}, id="fold_for_grading"),
    pytest.param(student_frame_ids, {"tau_s": 0.5}, id="student_frame_ids"),
    pytest.param(two_step_decode, {"tau_s": 0.5}, id="two_step_decode"),
]

WRONG_SHAPES = [
    pytest.param((8, NUM_STUDENT_CLASSES - 1), id="teacher-width"),
    pytest.param((8, NUM_STUDENT_CLASSES + 1), id="too-wide"),
    pytest.param((2, 8, NUM_STUDENT_CLASSES), id="batched"),
]


@pytest.mark.parametrize("entry_point, kwargs", ENTRY_POINTS)
@pytest.mark.parametrize("shape", WRONG_SHAPES)
def test_a_wrong_class_axis_is_rejected_with_the_expected_shape(entry_point, kwargs, shape):
    with pytest.raises(ValueError, match=r"\[T, 44\], got"):
        entry_point(np.zeros(shape), **kwargs)


@pytest.mark.parametrize("entry_point, kwargs", ENTRY_POINTS)
def test_no_frames_is_a_valid_input(entry_point, kwargs):
    """An empty utterance passes the guard and yields an empty result."""
    result = entry_point(np.empty((0, NUM_STUDENT_CLASSES)), **kwargs)

    assert len(result) == 0
