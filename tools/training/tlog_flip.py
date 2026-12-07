"""The clean-arm window passes behind the labeller's ``flipped`` and ``agreed_classes`` (#342).

The KL teacher reads each clip as 5.0 s windows from sample 0 at the arm hop
(:mod:`training.distill_stream`), so a label drawn from the whole-clip pass can disagree with
the window that supplies its KL target. This module turns the same window passes into the two
facts :func:`training.tlog_labeller.label_item` needs:

* :func:`agreed_classes` -- per clip frame, the grading-fold argmax every covering window
  agrees on, or :data:`UNAGREED`. A frame no window covers, or one where two windows differ,
  is ``UNAGREED``; the blank class is 0, so ``== 0`` means "every training window hears blank".
* :func:`flipped_words` -- per word, whether any window that fully contains the word's
  whole-item frame span decodes that span differently from the whole-item pass. A word cut by
  a window edge is not compared there: edge truncation is not a confidence signal.

The frame mapping is :func:`training.tlog_labels.window_labels`'s sample-centre rule: window
row ``k`` of a pass starting at sample ``s`` is clip frame ``(s + 640 k + 320) // 640``, so
``s`` must be a non-negative multiple of half a frame (320 samples). Rows past the clip's
``frames`` are padding and ignored.

Pure numpy; no model, no audio.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np

from tadabur.phoneme_sifat import soft_pair_contrast
from tadabur.phoneme_vocab import PHONEME_ID_TO_CHAR, fold_to_grading
from training import distill_data
from training.confidence_dial import whole_item_alignment, word_spans
from training.tashkeel_eval import SHORT_VOWELS
from training.tlog_labeller import collapse_ids
from training.tlog_labels import SAMPLES_PER_FRAME, window_base_frame

#: A frame no window covers, or one where covering windows disagree.
UNAGREED = -1


class BrokenWindowPass(ValueError):
    """A window pass that is numerically broken (NaN, +inf, or a row with no finite class).

    Distinct from an alignment failure so a caller can count it as a skipped item
    (``broken_window_pass``) rather than the labeller's ``too_few_frames``. Never swallowed:
    another window covering the same frames would otherwise carry agreement the teacher's own
    pass contradicts.
    """

_MIN_WINDOW_SAMPLES = int(distill_data.SAMPLE_RATE * distill_data.DEFAULT_MIN_WINDOW_SECONDS)

#: One window pass: its start sample and the teacher's ``[rows, 43|44]`` log-posteriors.
Window = tuple[int, np.ndarray]


def window_starts(num_samples: int, hop_samples: int) -> list[int]:
    """The trainer's own window starts for a clip of ``num_samples`` at ``hop_samples``.

    Exactly :func:`training.distill_data.window_starts` at a 5 s window and the trainer's
    minimum window, so the labeller's passes are the KL teacher's. The hop must be a positive
    whole number of 40 ms frames: any other stride cannot be reproduced on this lattice.
    """
    if hop_samples <= 0 or hop_samples % SAMPLES_PER_FRAME:
        raise ValueError(
            f"hop_samples must be a positive multiple of {SAMPLES_PER_FRAME}, got {hop_samples}"
        )
    return distill_data.window_starts(
        num_samples, distill_data.WINDOW_SAMPLES, hop_samples, _MIN_WINDOW_SAMPLES
    )


def agreed_classes(frames: int, windows: Iterable[Window]) -> np.ndarray:
    """The grading-fold class every covering window agrees on, one per clip frame.

    ``UNAGREED`` where no window covers the frame, where the covering windows' argmax classes
    differ, or where a later window contradicts an earlier one. A window row landing past the
    clip's ``frames`` is padding and is ignored. Raises ``ValueError`` for a start that is not
    a non-negative multiple of half a frame, and for a numerically broken pass (NaN, +inf, or
    a row with no finite class): discarding it would let another window's agreement hide the
    failure, so the caller must refuse or count the whole item.
    """
    return np.asarray(
        [next(iter(classes)) if len(classes) == 1 else UNAGREED
         for classes in window_class_sets(frames, windows)],
        dtype=np.int64,
    )


def window_class_sets(frames: int, windows: Iterable[Window]) -> list[frozenset[int]]:
    """Per clip frame, the grading-fold argmax class of every window covering it.

    The one-class view is :func:`agreed_classes`: a frame is agreed when its set is a
    singleton. An empty set means no window covers the frame. Rows past the clip's ``frames``
    are padding and ignored. Raises for a start off the half-frame lattice or a numerically
    broken pass, exactly as :func:`agreed_classes` does; the pass is never dropped.
    """
    sets: list[set[int]] = [set() for _ in range(frames)]
    for start_sample, log_posteriors in windows:
        base = window_base_frame(start_sample)
        classes = _pass_classes(log_posteriors, start_sample)
        first, last = base, min(base + len(classes), frames)
        for frame in range(first, last):
            sets[frame].add(int(classes[frame - base]))
    return [frozenset(classes) for classes in sets]


def flipped_words(
    log_posteriors: np.ndarray,
    windows: Iterable[Window],
    reference: str,
    offsets: Sequence[int],
) -> list[bool]:
    """One value per word: did a window that fully contains it decode it differently?

    The word span is :func:`training.confidence_dial.word_spans`'s whole-item frame span; a
    window compares a word only when the window's rows fully contain that span. Both sides
    are decoded with the labeller's grading-fold greedy decode, so a word whose classes match
    but whose spike sits on a different frame is not a flip. Raises ``ValueError`` for a
    reference the posteriors cannot align, a start off the half-frame lattice, or a
    numerically broken pass (naming its start sample), which must cost the item rather than
    read as an apparently valid no-flip result.
    """
    return [cause is not None
            for cause in flip_causes(log_posteriors, windows, reference, offsets)]


def flip_causes(
    log_posteriors: np.ndarray,
    windows: Iterable[Window],
    reference: str,
    offsets: Sequence[int],
) -> list[str | None]:
    """Per word, the cause of its flip or ``None``: ``length``, ``harakat_soft`` or ``other``.

    The first window (in the given, start-ordered pass) that flips a word names its cause,
    comparing that window's collapsed decode of the whole-item word span against the whole
    pass's:

    * equal after merging consecutive repeats of one class -> ``length`` (a madd/ghunna run);
    * else equal length with every differing position a haraka-for-haraka or soft-pair
      substitution -> ``harakat_soft``;
    * else (an omitted or inserted mark, any other substitution) -> ``other``.

    A word no window fully contains keeps ``None``. The same refusals as
    :func:`flipped_words` apply.
    """
    graded = fold_to_grading(log_posteriors)
    labels, label_spans = whole_item_alignment(graded, reference, offsets)
    spans = word_spans(label_spans, labels)
    whole = [collapse_ids(graded[start:end].argmax(axis=-1)) for start, end in spans]
    causes: list[str | None] = [None] * len(spans)
    for start_sample, pass_posteriors in windows:
        classes = _pass_classes(pass_posteriors, start_sample)
        base = window_base_frame(start_sample)
        rows = len(classes)
        for number, ((start, end), whole_ids) in enumerate(zip(spans, whole)):
            if causes[number] is not None or start < base or end > base + rows:
                continue
            window_ids = collapse_ids(classes[start - base:end - base])
            if window_ids != whole_ids:
                causes[number] = _flip_cause(whole_ids, window_ids)
    return causes


def _flip_cause(whole_ids: Sequence[int], window_ids: Sequence[int]) -> str:
    """Classify one word's differing decodes (the :func:`flip_causes` order)."""
    if _merged_repeats(whole_ids) == _merged_repeats(window_ids):
        return "length"
    if len(whole_ids) == len(window_ids) and all(
        left == right or _haraka_or_soft_pair(left, right)
        for left, right in zip(whole_ids, window_ids)
    ):
        return "harakat_soft"
    return "other"


def _merged_repeats(class_ids: Sequence[int]) -> list[int]:
    """``class_ids`` with each run of one class collapsed to one entry."""
    merged: list[int] = []
    for class_id in class_ids:
        if not merged or merged[-1] != class_id:
            merged.append(class_id)
    return merged


def _haraka_or_soft_pair(left: int, right: int) -> bool:
    """Whether two grading-fold classes are a haraka pair or a balanced soft pair."""
    left_char, right_char = PHONEME_ID_TO_CHAR[left], PHONEME_ID_TO_CHAR[right]
    return (
        (left_char in SHORT_VOWELS and right_char in SHORT_VOWELS)
        or soft_pair_contrast(left_char, right_char) is not None
    )


def _pass_classes(log_posteriors: np.ndarray, start_sample: int) -> np.ndarray:
    """One pass's grading-fold argmax per row, refused when the pass is numerically broken.

    The whole-clip guard's rule (:func:`training.tlog_labeller.label_item`): NaN, +inf and a
    row with no finite class are failures, while ``-inf`` is a legitimate log-probability. A
    broken pass is never dropped: another window covering the same frames would then carry
    agreement the teacher's own pass contradicts. The error names the start sample so the
    driver can attribute the refused item.
    """
    graded = fold_to_grading(log_posteriors)
    if (
        np.isnan(graded).any()
        or np.isposinf(graded).any()
        or not np.isfinite(graded).any(axis=-1).all()
    ):
        raise BrokenWindowPass(
            f"the window at sample {start_sample} is numerically broken"
        )
    return graded.argmax(axis=-1)
