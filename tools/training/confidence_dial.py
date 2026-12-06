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
    """The reference's phoneme ids: whitespace and sukun dropped, ghunna variants folded."""
    return [label_id for _, _, label_id in reference_label_positions(reference)]


def reference_label_positions(reference: str) -> list[tuple[int, str, int]]:
    """Every reference character that carries a phoneme label: ``(index, character, id)``.

    Whitespace is skipped because the realized reference keeps its word spaces, a sukun
    character carries no label (the phonetizer does not write them), and the ghunna variants
    read as their base letter's id. The character itself is kept unfolded: a label target is
    the class the reference spelled, and only harakat and soft-pair letters can be targets.
    """
    positions = []
    for index, char in enumerate(reference):
        if char.isspace() or char == SUKUN_CHAR:
            continue
        folded = GRADING_EQUIVALENTS.get(char, char)
        if folded not in PHONEME_CHAR_TO_ID:
            raise ValueError(f"{char!r} is not a phoneme class")
        positions.append((index, char, PHONEME_CHAR_TO_ID[folded]))
    return positions


def word_char_spans(reference: str, offsets: Sequence[int]) -> list[tuple[int, int]]:
    """Each word's half-open character slice; validates that ``offsets`` partition ``reference``."""
    if len(offsets) < 2 or offsets[0] != 0 or offsets[-1] != len(reference):
        raise ValueError(
            f"offsets must run from 0 to {len(reference)} over the reference, got {tuple(offsets)}"
        )
    if any(high <= low for low, high in zip(offsets, offsets[1:])):
        raise ValueError(f"offsets must strictly increase, got {tuple(offsets)}")
    return list(zip(offsets, offsets[1:]))


def viterbi_label_spans(
    graded: np.ndarray, labels: Sequence[int]
) -> list[tuple[int, int]]:
    """Each flat reference label's ``(first_frame, last_frame)`` in the whole-item Viterbi.

    ``graded`` is the grading fold of the posteriors; raises ``ValueError`` when the reference
    has no label, and :class:`training.ctc_paths.NoAlignment` (a ``ValueError``) when the frames
    cannot hold the transcript.
    """
    if not labels:
        raise ValueError("the reference has no phoneme labels")
    return ctc_best_path(graded, labels)


def word_spans(
    label_spans: Sequence[tuple[int, int]], word_labels: Sequence[Sequence[int]]
) -> list[tuple[int, int]]:
    """Each word's half-open frame span: its first label's first frame to its last label's last."""
    spans: list[tuple[int, int]] = []
    first = 0
    for word in word_labels:
        if not word:
            raise ValueError("a word has no reference label")
        last = first + len(word) - 1
        spans.append((label_spans[first][0], label_spans[last][1] + 1))
        first = last + 1
    return spans


def whole_item_alignment(
    graded: np.ndarray, reference: str, offsets: Sequence[int]
) -> tuple[list[list[int]], list[tuple[int, int]]]:
    """Each word's label ids and each flat label's ``(first, last)`` Viterbi frame.

    The one route from a reference and teacher posteriors to the alignment both
    :func:`word_margins` and the labeller (#342) read. Raises ``ValueError`` for a word with no
    label or a reference with no label, and :class:`training.ctc_paths.NoAlignment` for too few
    frames for the transcript.
    """
    words = word_char_spans(reference, offsets)
    labels = [reference_ids(reference[low:high]) for low, high in words]
    flat = [label for word in labels for label in word]
    return labels, viterbi_label_spans(graded, flat)


def word_frame_spans(
    log_posteriors: np.ndarray, reference: str, offsets: Sequence[int]
) -> list[tuple[int, int]]:
    """Each word's half-open frame span on the grading fold, in ``offsets`` order.

    The frames :func:`word_margins` reads each word on, from the same alignment and with the
    same formula. Raises ``ValueError`` for another class axis, offsets that do not partition
    the reference, a word with no reference label, or too few frames for the transcript.
    """
    graded = fold_to_grading(log_posteriors)
    labels, label_spans = whole_item_alignment(graded, reference, offsets)
    return word_spans(label_spans, labels)


def word_margins_from_spans(
    graded: np.ndarray,
    label_spans: Sequence[tuple[int, int]],
    word_labels: Sequence[Sequence[int]],
) -> list[float]:
    """Each word's margin ``m`` from an already-computed whole-reference Viterbi alignment.

    :func:`word_margins` folds, aligns and calls this; the labeller (#342) needs the same
    numbers beside the same alignment, so the formula has one definition.
    """
    spans = word_spans(label_spans, word_labels)
    margins = []
    for (start, end), word in zip(spans, word_labels):
        free = float(graded[start:end].max(axis=-1).sum())
        margins.append(free - ctc_log_likelihood(graded[start:end], word))
    return margins


def word_margins(
    log_posteriors: np.ndarray, reference: str, offsets: Sequence[int]
) -> list[float]:
    """Each word's margin ``m`` (module docstring), in ``offsets`` order.

    ``log_posteriors`` is ``[T, 43]`` or ``[T, 44]``; ``offsets`` are the words' half-open
    character spans in ``reference``. Raises ``ValueError`` for another class axis, offsets that
    do not partition the reference, or a word with no reference label.
    """
    graded = fold_to_grading(log_posteriors)
    labels, label_spans = whole_item_alignment(graded, reference, offsets)
    return word_margins_from_spans(graded, label_spans, labels)
