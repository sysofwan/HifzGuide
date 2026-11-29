"""The confidence dial's margin on synthetic posteriors (torch-free, harness-free).

``m = log P(best free path) - log P(reference path)`` per word, from the grading fold of the
posteriors (sukun into blank, ں/۾ into ن/م) against the reference. A word the model is
confident of has ``m`` near zero; a word it contradicts has a large ``m``.
"""

from __future__ import annotations

import numpy as np
import pytest

from tadabur.phoneme_vocab import (
    NUM_PHONEME_CLASSES,
    NUM_STUDENT_CLASSES,
    PHONEME_CHAR_TO_ID,
    SUKUN_CHAR,
    SUKUN_ID,
)
from training.confidence_dial import word_margins

BLANK = "_"
CONFIDENT = 0.97
#: A margin that counts as confident, and one that counts as contradicted: the synthetic
#: frames below are either ~0.97 on the reference letter or ~7e-4 on it.
SMALL, LARGE = 0.1, 3.0


def _id(char: str) -> int:
    return 0 if char == BLANK else SUKUN_ID if char == SUKUN_CHAR else PHONEME_CHAR_TO_ID[char]


def _posteriors(chars: str, classes: int = NUM_PHONEME_CLASSES) -> np.ndarray:
    """One frame per character of ``chars``: 0.97 on it, the rest spread evenly (``_`` is blank)."""
    rows = np.full((len(chars), classes), (1 - CONFIDENT) / (classes - 1))
    for frame, char in enumerate(chars):
        rows[frame, _id(char)] = CONFIDENT
    return np.log(rows)


def test_a_word_the_frames_spell_has_a_margin_near_zero():
    margins = word_margins(_posteriors("بَ_نَ"), "بَنَ", (0, 2, 4))
    assert len(margins) == 2
    assert all(m < SMALL for m in margins)


def test_a_word_the_frames_contradict_has_a_large_margin_and_its_neighbour_does_not():
    margins = word_margins(_posteriors("بَ_لَ"), "بَنَ", (0, 2, 4))
    assert margins[0] < SMALL
    assert margins[1] > LARGE


def test_a_nun_ghunna_split_counts_as_confident_after_folding():
    # ن and ں alternate frame by frame: unfolded, no one path through the reference's ن holds
    # both, so the word would be contradicted. The grading fold makes every frame ن.
    split = word_margins(_posteriors("بَ_نںنںَ"), "بَنَ", (0, 2, 4))
    assert split[1] < SMALL


def test_the_same_alternation_between_two_different_letters_is_not_confident():
    # the control for the test above: it is the fold, not the frame count, that helps
    assert word_margins(_posteriors("بَ_نلنلَ"), "بَنَ", (0, 2, 4))[1] > LARGE


def test_a_reference_ghunna_letter_is_read_as_its_base_letter():
    # the reference holds ں (and ۾), the frames the plain letters
    assert word_margins(_posteriors("بَ_نَ"), "بَںَ", (0, 2, 4))[1] < SMALL
    assert word_margins(_posteriors("مَ"), "۾َ", (0, 2))[0] < SMALL


def test_sukun_mass_counts_as_blank():
    # a geminate needs a blank frame between its two letters; the student writes sukun there
    with_sukun = word_margins(_posteriors("ب" + SUKUN_CHAR + "بَ", NUM_STUDENT_CLASSES), "ببَ", (0, 3))
    with_blank = word_margins(_posteriors("ب_بَ"), "ببَ", (0, 3))
    assert with_sukun[0] < SMALL
    assert with_sukun[0] == pytest.approx(with_blank[0], abs=0.05)


def test_a_letter_in_the_gap_is_not_blank():
    # the control for the test above: sukun is blank only because the fold says so
    assert word_margins(_posteriors("بنبَ"), "ببَ", (0, 3))[0] > LARGE


def test_the_base_teachers_43_columns_and_the_students_44_agree_without_sukun_mass():
    chars = "بَ_نںنںَ"
    base = word_margins(_posteriors(chars), "بَنَ", (0, 2, 4))
    student = word_margins(_posteriors(chars, NUM_STUDENT_CLASSES), "بَنَ", (0, 2, 4))
    assert student == pytest.approx(base, abs=0.05)


def test_any_other_number_of_columns_is_refused():
    with pytest.raises(ValueError, match="44"):
        word_margins(np.zeros((4, 12)), "بَنَ", (0, 2, 4))


def test_offsets_that_do_not_partition_the_reference_are_refused():
    with pytest.raises(ValueError):
        word_margins(_posteriors("بَ_نَ"), "بَنَ", (0, 2, 3))
