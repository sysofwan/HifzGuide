"""The dial's word frame spans, exported for the labeller (#342).

``word_margins`` reads each word on the frames its Viterbi alignment owns; the labeller needs
those same frames to place its labels, so the spans are a public function of the same inputs
rather than a second alignment that could drift from the margin's.
"""

from __future__ import annotations

import numpy as np
import pytest

from tadabur.phoneme_vocab import NUM_PHONEME_CLASSES, PHONEME_CHAR_TO_ID
from training.confidence_dial import word_frame_spans, word_margins

CONFIDENT = 0.97


def _posteriors(chars: str) -> np.ndarray:
    """One frame per character of ``chars``: 0.97 on it, the rest spread evenly (``_`` is blank)."""
    rows = np.full((len(chars), NUM_PHONEME_CLASSES), (1 - CONFIDENT) / (NUM_PHONEME_CLASSES - 1))
    for frame, char in enumerate(chars):
        rows[frame, 0 if char == "_" else PHONEME_CHAR_TO_ID[char]] = CONFIDENT
    return np.log(rows)


def test_a_word_owns_the_frames_from_its_first_label_to_its_last():
    # frames:  0 1 2 3 4 5 6
    #          _ ب َ _ ن ُ _
    spans = word_frame_spans(_posteriors("_بَ_نُ_"), "بَنُ", (0, 2, 4))

    assert spans == [(1, 3), (4, 6)]


def test_the_spans_are_half_open_and_in_word_order_without_overlap():
    spans = word_frame_spans(_posteriors("_بَ__نُ_"), "بَنُ", (0, 2, 4))

    assert all(start < end for start, end in spans)
    assert all(first_end <= next_start for (_, first_end), (next_start, _) in zip(spans, spans[1:]))


def test_a_blank_inside_a_word_belongs_to_it_and_a_gap_between_words_to_neither():
    spans = word_frame_spans(_posteriors("_ب_َن___بُ_"), "بَنبُ", (0, 3, 5))

    assert spans == [(1, 5), (8, 10)]


def test_the_spans_describe_the_frames_the_margins_are_read_on():
    posteriors = _posteriors("_بَ_لُ_")
    spans = word_frame_spans(posteriors, "بَنُ", (0, 2, 4))
    margins = word_margins(posteriors, "بَنُ", (0, 2, 4))

    assert len(spans) == len(margins) == 2
    # the contradicted word is the second, and its span is the one that holds the letter heard
    assert margins[1] > 3.0 > margins[0]
    assert spans[1][0] <= 4 < spans[1][1]


@pytest.mark.parametrize("offsets", [(0, 2), (1, 2, 4), (0, 2, 3), (0, 2, 2, 4)])
def test_offsets_that_do_not_partition_the_reference_are_refused(offsets):
    with pytest.raises(ValueError):
        word_frame_spans(_posteriors("_بَ_نُ_"), "بَنُ", offsets)


def test_too_few_frames_for_the_reference_is_refused():
    with pytest.raises(ValueError):
        word_frame_spans(_posteriors("بَ"), "بَنُ", (0, 2, 4))
