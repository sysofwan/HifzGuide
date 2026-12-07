"""The window-pass flip producer and agreement map (#342 labeller-run, PR a), on synthetic posteriors.

Committed before the code and **locked**: later turns may add tests but never weaken or rewrite
these. Pinned by architect r9 (R3) and principal r4 (amendment 3). The labeller's flip signal and
its sukun/blank/sub agreement come from the **clean-arm training windows**: 5.0 s windows from
sample 0 at the arm hop, the trainer's trailing-window rule, on clean audio. The KL teacher reads
exactly those windows, so a label may not fight them. ``training/tlog_flip.py`` is pure numpy:

* ``window_starts(num_samples, hop_samples) -> list[int]``: the trainer's own starts
  (:func:`training.distill_data.window_starts` at a 5 s window and a 1 s minimum), at a hop that
  is a positive whole number of 40 ms frames (a multiple of 640 samples; else ``ValueError``).
* a **window pass** is ``(start_sample, log_posteriors)``: the teacher's ``[rows, 43|44]``
  log-posteriors of one window. Row ``k`` is clip frame ``(start_sample + 640 k + 320) // 640``
  (the ``tlog_labels.window_labels`` sample-centre rule); ``start_sample`` must be a multiple of 320
  (else ``ValueError``). Rows that land past the clip's ``frames`` are padding and are ignored.
* ``agreed_classes(frames, windows) -> int64[frames]``: per clip frame, the **grading-fold** argmax
  class when every window pass covering the frame has that same argmax, else ``UNAGREED`` (-1): a
  disagreement, or a frame no window covers. The blank class is 0, so ``== 0`` is "every training
  window hears blank".
* ``flipped_words(log_posteriors, windows, reference, offsets) -> list[bool]``: one value per word,
  for the labeller's ``flipped``. The whole-item word span is the one
  :func:`training.confidence_dial.word_frame_spans` gives; the word is compared in a window pass
  only if the pass's frames **fully contain** that span (a word cut by a window edge is not
  compared: edge truncation is not a confidence signal); it flips when, in any such pass, the
  grading-fold greedy decode of the span's frames differs from the whole-item decode of the same
  frames. Alignment failures (too few frames, a word with no label) raise ``ValueError``.
"""

from __future__ import annotations

import numpy as np
import pytest

from tadabur.phoneme_vocab import PHONEME_CHAR_TO_ID
from training import distill_data
from training import tlog_flip as tf
from training.test_tlog_labeller import (
    B, DAMMA, FATHA, N, TWO_OFFSETS, TWO_WORDS, _id, _posteriors,
)

ID = {char: _id(char) for char in (B, DAMMA, FATHA, N, "_")}
#:   frames   0   1   2      3   4   5      6
WHOLE = ["_", B, FATHA, "_", N, DAMMA, "_"]
HOP = 40_960  # 2.56 s, the arm hop


def _whole():
    return _posteriors(*WHOLE)


# --- the trainer's window starts ---------------------------------------------------------------------


@pytest.mark.parametrize("samples", [15_999, 16_000, 80_000, 80_001, 200_000, 1_000_001])
def test_window_starts_are_the_trainers_own(samples):
    expected = distill_data.window_starts(samples, distill_data.WINDOW_SAMPLES, HOP, 16_000)

    assert tf.window_starts(samples, HOP) == expected


def test_window_starts_walk_the_hop_and_end_at_the_trailing_window():
    assert tf.window_starts(200_000, HOP) == [0, 40_960, 81_920, 122_880]
    assert tf.window_starts(80_000, HOP) == [0]
    assert tf.window_starts(15_999, HOP) == []


@pytest.mark.parametrize("hop", [0, -640, 40_000, 40_961, 320])
def test_a_hop_that_is_not_a_whole_number_of_frames_is_refused(hop):
    with pytest.raises(ValueError):
        tf.window_starts(200_000, hop)


# --- agreed_classes ----------------------------------------------------------------------------------


def test_one_window_over_the_whole_clip_agrees_with_its_own_argmax():
    agreed = tf.agreed_classes(7, [(0, _whole())])

    assert agreed.dtype == np.int64
    assert agreed.tolist() == [ID[char] for char in WHOLE]


def test_the_unagreed_marker_is_not_a_class():
    assert tf.UNAGREED == -1


def test_overlapping_windows_agree_where_they_say_the_same_and_not_elsewhere():
    first = _posteriors(*WHOLE[0:5])  # frames 0-4
    second = _posteriors("_", B, DAMMA, "_")  # frames 3-6: ن at 4 becomes ب

    agreed = tf.agreed_classes(7, [(0, first), (3 * 640, second)])

    assert agreed.tolist() == [0, ID[B], ID[FATHA], 0, tf.UNAGREED, ID[DAMMA], 0]


def test_a_frame_no_window_covers_is_unagreed():
    agreed = tf.agreed_classes(7, [(0, _posteriors(*WHOLE[0:3]))])

    assert agreed.tolist() == [0, ID[B], ID[FATHA]] + [tf.UNAGREED] * 4


def test_no_windows_leaves_every_frame_unagreed():
    assert tf.agreed_classes(7, []).tolist() == [tf.UNAGREED] * 7


def test_padding_rows_past_the_clip_are_ignored():
    # a trailing window of 5 rows starting at frame 4 reaches frame 8; the clip has 7 frames
    agreed = tf.agreed_classes(7, [(4 * 640, _posteriors(N, DAMMA, "_", B, B))])

    assert agreed.tolist() == [tf.UNAGREED] * 4 + [ID[N], ID[DAMMA], 0]


def test_a_start_between_frames_maps_rows_by_their_centre():
    # start 320: row k's centre is 640 (k + 1), so it holds clip frame k + 1
    agreed = tf.agreed_classes(7, [(320, _posteriors(B, FATHA, "_"))])

    assert agreed.tolist() == [tf.UNAGREED, ID[B], ID[FATHA], 0] + [tf.UNAGREED] * 3


@pytest.mark.parametrize("start", [1, 100, 639, 641])
def test_a_start_that_is_not_a_half_frame_multiple_is_refused(start):
    with pytest.raises(ValueError):
        tf.agreed_classes(7, [(start, _whole())])


def test_ghunna_variants_agree_with_their_base_letter():
    ghunna = PHONEME_CHAR_TO_ID["ں"]  # grading-folds to ن
    first = _posteriors({"ں": 0.97})
    second = _posteriors(N)

    agreed = tf.agreed_classes(1, [(0, first), (0, second)])

    assert ghunna != ID[N]
    assert agreed.tolist() == [ID[N]]


# --- flipped_words -----------------------------------------------------------------------------------


def _flipped(windows, frames=None):
    whole = _whole() if frames is None else _posteriors(*frames)
    return tf.flipped_words(whole, windows, TWO_WORDS, TWO_OFFSETS)


def test_windows_that_say_what_the_whole_pass_says_flip_nothing():
    assert _flipped([(0, _whole())]) == [False, False]


def test_no_windows_flip_nothing():
    assert _flipped([]) == [False, False]


def test_a_word_a_window_decodes_differently_flips():
    window = _posteriors("_", B, DAMMA, "_", N, DAMMA, "_")  # word 0: ب َ  ->  ب ُ

    assert _flipped([(0, window)]) == [True, False]


def test_a_word_cut_by_the_window_edge_is_not_compared():
    # the window starts at frame 2: word 0 (frames 1-2) is cut, word 1 (frames 4-5) is whole
    window = _posteriors(DAMMA, "_", N, DAMMA, "_")

    assert _flipped([(2 * 640, window)]) == [False, False]


def test_a_word_that_ends_after_the_windows_last_row_is_not_compared():
    window = _posteriors("_", B, FATHA, "_", B)  # frames 0-4: word 1 (4-5) is cut at the end

    assert _flipped([(0, window)]) == [False, False]


def test_any_covering_window_can_flip_a_word():
    agreeing = (0, _whole())
    late = (3 * 640, _posteriors("_", B, DAMMA, "_"))  # frames 3-6: word 1 becomes ب ُ

    assert _flipped([agreeing, late]) == [False, True]


def test_the_same_ids_with_the_spike_placed_differently_inside_the_word_is_not_a_flip():
    reference, offsets = "بَ", (0, 2)
    whole = _posteriors("_", B, B, FATHA, FATHA, "_")
    window = _posteriors("_", B, "_", FATHA, FATHA, "_")

    assert tf.flipped_words(whole, [(0, window)], reference, offsets) == [False]


def test_a_reference_the_posteriors_cannot_align_raises():
    with pytest.raises(ValueError):
        tf.flipped_words(_posteriors(B, FATHA), [(0, _posteriors(B, FATHA))], TWO_WORDS, TWO_OFFSETS)


def test_one_value_per_word():
    assert len(_flipped([(0, _whole())])) == len(TWO_OFFSETS) - 1
