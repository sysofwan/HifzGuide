"""The confidence dial (#338): how far a word's free decode outruns the reference, in nats.

PRD #333's S2 measures a decode-only confidence per word, from the same CTC posteriors the
shaddah probe reads (:mod:`training.ctc_paths`)::

    m = sum_t max_c log P(c | frame t)  -  log P(reference | frames)

The first term is the best **free** path through the word's frames -- every frame takes its most
probable class, whatever sequence that spells. The second is the CTC likelihood of the word's
**reference** labels over the same frames, summed over every alignment (:func:`ctc_log_likelihood`).
A word the model agrees with has both terms equal and ``m = 0``; a word it contradicts pays for
the frames the reference cannot use and ``m`` grows. ``m`` can also be negative: the reference
term sums over every alignment, so it can exceed the single best free path. Only words above a
threshold ``tau`` are flagged, so a flag says the model heard a different word there, not merely
a different class on one frame.

Both terms are computed on the **grading fold** of the posteriors
(:func:`tadabur.phoneme_vocab.fold_to_grading`): the student's sukun counts as the blank, and the
ghunna variants ``ں``/``۾`` as ``ن``/``م``. The reference is folded the same way and its sukun
characters -- which the phonetizer does not write -- are dropped defensively. A heard ``ن``/``ں``
split is therefore one confident ``ن``, not two labels the reference lacks.

Word spans come from the Viterbi alignment of the **whole** reference (:func:`ctc_best_path`):
a word owns the frames from its first label's first frame to its last label's last frame. The
two terms are then read on those frames alone, so neighbouring words cannot pay for this word's
frames.

The numbers are per item, on posteriors from one whole-item pass; the app's own flags come from
per-check passes (:meth:`training.decoding.Decoder.app_checks`), so a dial flag is not literally
one of the app's checks. The sweep (:mod:`training.confidence_dial_sweep`) intersects the two.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from tadabur.phoneme_vocab import (
    GRADING_EQUIVALENTS,
    PHONEME_CHAR_TO_ID,
    SUKUN_CHAR,
    fold_to_grading,
)
from training.ctc_paths import ctc_best_path, ctc_log_likelihood


def reference_ids(reference: str) -> list[int]:
    """The reference's phoneme ids: sukun dropped, the ghunna variants read as their base."""
    ids = []
    for char in reference:
        if char == SUKUN_CHAR:
            continue
        folded = GRADING_EQUIVALENTS.get(char, char)
        if folded not in PHONEME_CHAR_TO_ID:
            raise ValueError(f"{char!r} is not a phoneme class")
        ids.append(PHONEME_CHAR_TO_ID[folded])
    return ids


def _word_spans(reference: str, offsets: Sequence[int]) -> list[tuple[int, int]]:
    """Validate that ``offsets`` partition ``reference``; each word as a character slice."""
    if len(offsets) < 2 or offsets[0] != 0 or offsets[-1] != len(reference):
        raise ValueError(
            f"offsets must run from 0 to {len(reference)} over the reference, got {tuple(offsets)}"
        )
    if any(high <= low for low, high in zip(offsets, offsets[1:])):
        raise ValueError(f"offsets must strictly increase, got {tuple(offsets)}")
    return list(zip(offsets, offsets[1:]))


def word_margins(
    log_posteriors: np.ndarray, reference: str, offsets: Sequence[int]
) -> list[float]:
    """Each word's margin ``m`` (module docstring), in ``offsets`` order.

    ``log_posteriors`` is ``[T, 43]`` or ``[T, 44]``; ``offsets`` are the words' half-open
    character spans in ``reference``. Raises ``ValueError`` for another class axis, offsets that
    do not partition the reference, or a word with no reference label.
    """
    graded = fold_to_grading(log_posteriors)
    words = _word_spans(reference, offsets)
    labels = [reference_ids(reference[low:high]) for low, high in words]
    flat = [label for word in labels for label in word]
    if not flat:
        raise ValueError("the reference has no phoneme labels")
    path = ctc_best_path(graded, flat)
    spans: list[tuple[int, int]] = []
    first = 0
    for word in labels:
        if not word:
            raise ValueError("a word has no reference label")
        last = first + len(word) - 1
        spans.append((path[first][0], path[last][1] + 1))
        first = last + 1
    margins = []
    for (start, end), word in zip(spans, labels):
        free = float(graded[start:end].max(axis=-1).sum())
        margins.append(free - ctc_log_likelihood(graded[start:end], word))
    return margins
