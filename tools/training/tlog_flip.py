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

from tadabur.phoneme_vocab import fold_to_grading
from training import distill_data
from training.confidence_dial import whole_item_alignment, word_spans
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
    agreed = np.full(frames, UNAGREED, dtype=np.int64)
    covered = np.zeros(frames, dtype=bool)
    for start_sample, log_posteriors in windows:
        base = window_base_frame(start_sample)
        classes = _pass_classes(log_posteriors, start_sample)
        first, last = base, min(base + len(classes), frames)
        if first >= last:
            continue
        held = classes[first - base:last - base]
        prior = agreed[first:last]
        agreed[first:last] = np.where(
            covered[first:last], np.where(prior == held, prior, UNAGREED), held
        )
        covered[first:last] = True
    return agreed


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
    graded = fold_to_grading(log_posteriors)
    labels, label_spans = whole_item_alignment(graded, reference, offsets)
    spans = word_spans(label_spans, labels)
    whole = [collapse_ids(graded[start:end].argmax(axis=-1)) for start, end in spans]
    flipped = [False] * len(spans)
    for start_sample, pass_posteriors in windows:
        classes = _pass_classes(pass_posteriors, start_sample)
        base = window_base_frame(start_sample)
        rows = len(classes)
        for number, ((start, end), whole_ids) in enumerate(zip(spans, whole)):
            if flipped[number] or start < base or end > base + rows:
                continue
            if collapse_ids(classes[start - base:end - base]) != whole_ids:
                flipped[number] = True
    return flipped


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
