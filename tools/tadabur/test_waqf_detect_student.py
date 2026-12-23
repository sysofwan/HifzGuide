"""``waqf_detect`` reads a 44-class head's frame ids (#361).

``Decoder.span_class_ids`` hands this module the two-step ids of a 44-class student, so id 43
(sukun) reaches ``collapse_with_times``; the teacher's 43-entry table raised ``IndexError`` there.
A sukun is a decoded phoneme like any other: it is emitted with the time of the frame it first
appears on, and a clip carrying one is still segmented.

Locked: later turns may add tests but never weaken or rewrite these.
"""

from __future__ import annotations

from .phoneme_vocab import PHONEME_ID_TO_CHAR, STUDENT_ID_TO_CHAR, SUKUN_CHAR, SUKUN_ID
from .test_waqf_detect import BOUNDARIES, REFERENCE, SPF, WORD0, WORD1, WORD2, _clip, _phonemes
from .waqf_detect import collapse_with_times, segment_clip


def test_collapse_with_times_emits_the_sukun_with_its_onset_time():
    query, times = collapse_with_times([2, 2, 0, SUKUN_ID, SUKUN_ID, 3], SPF)

    assert query == STUDENT_ID_TO_CHAR[2] + SUKUN_CHAR + STUDENT_ID_TO_CHAR[3]
    assert times == [0.0, 3 * SPF, 5 * SPF]


def test_a_43_class_collapse_is_unchanged():
    ids = [2, 2, 0, 2, 3, 0, 0, 5]

    query, times = collapse_with_times(ids, SPF)

    assert query == "".join(PHONEME_ID_TO_CHAR[i] for i in (2, 2, 3, 5))
    assert times == [0.0, 3 * SPF, 4 * SPF, 7 * SPF]


def test_a_clip_carrying_sukun_is_still_segmented_onto_its_words():
    plain_ids, _ = _clip(_phonemes(WORD0 + WORD1 + WORD2))
    spec = _phonemes(WORD0) + [(SUKUN_ID, 2)] + _phonemes(WORD1 + WORD2)
    ids, duration = _clip(spec)

    result = segment_clip(ids, duration, REFERENCE, BOUNDARIES, [])

    assert len(plain_ids) < len(ids)
    assert result.skip is None and len(result.spans) == 1
    assert (result.spans[0].word_start, result.spans[0].word_end) == (0, 3)
