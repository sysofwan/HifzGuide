"""Regressions for the window-agreement edge cases (#342 self-check r1 S1.1/S1.3, review r1 R1.1).

Two ``sub_*`` ops of one word can snap into overlapping candidate windows, and one frame
cannot carry two CE targets. A frame both ops claim goes to the op whose whole-clip anchor is
nearest (the earlier op on a tie), and an op that is left with no frame is counted
``sub_no_window_spike`` -- so the record never has two classes on one frame and
:func:`training.tlog_labels.validate_record` accepts it.

A window pass that is numerically broken (NaN, +inf, a row with no finite class) is not read
as blank agreement or silently dropped: dropping it would let another window's (possibly
contradictory) agreement stand in for evidence the teacher's own pass failed to produce, so
both producers raise a ``ValueError`` naming the pass's start sample and the item is refused.
"""

from __future__ import annotations

import numpy as np
import pytest

from tadabur.phoneme_vocab import NUM_PHONEME_CLASSES, PHONEME_CHAR_TO_ID, SUKUN_ID
from training import tlog_flip as tf
from training import tlog_labeller as tl
from training import tlog_labels
from training.test_tlog_labeller import (
    B, DAMMA, FATHA, SUKUN_FRAMES, SUKUN_OFFSETS, SUKUN_REFERENCE, _mix, _posteriors,
)

KASRA = "\u0650"
REFERENCE, OFFSETS = "بَبِ", (0, 4)  # one word: ب َ ب ِ
#: 9 lead-in blanks, then ب [ُ heard ب ] [ُ heard] and 12 trailing frames.
WHOLE = ["_"] * 9 + [B, _mix(DAMMA, FATHA), B, _mix(DAMMA, KASRA)] + ["_"] * 12
FRAMES = len(WHOLE)


def _label(agreed):
    return tl.label_item(
        _posteriors(*WHOLE), REFERENCE, OFFSETS, unsure_margin=1.0,
        flipped=[False], max_sukun_frames=2, agreed_classes=agreed,
    )


def _window(**frames):
    """The whole pass with selected clip frames overridden, as one full-clip window."""
    specs = list(WHOLE)
    for name, spec in frames.items():
        specs[int(name.lstrip("f"))] = spec
    return _posteriors(*specs)


def _record(body):
    return tlog_labels.make_record(
        {"split": "clean", "shard_file": "clean-00000-of-00411", "row": 0}, "ab" * 32, body,
        reference=REFERENCE, offsets=list(OFFSETS), pauses=[],
        span={"surah": 1, "from": "1:1", "to": "1:1"}, samples=FRAMES * 640,
    )


def test_two_ops_claiming_one_frame_write_one_class_and_the_loser_is_counted():
    # Frame 11 is the substituted class for both anchors (10 and 12), and each anchor's own
    # frame hears its reference haraka. Under the pair rule both ops keep a frame: frame 11
    # goes to the nearer -- here equally near, so earlier -- op, and each op keeps its anchor.
    agreed = tf.agreed_classes(FRAMES, [(0, _window(f10=FATHA, f11=DAMMA, f12=KASRA))])

    body = _label(agreed)

    assert body["words"][0]["ops"] == [
        ["sub_haraka", 1, FATHA, DAMMA], ["sub_haraka", 3, KASRA, DAMMA],
    ]
    assert body["words"][0]["sites"] == [
        [1, "sub", "labelled"], [3, "sub", "labelled"],
    ]
    assert body["terms"]["sub"] == [[10, 2, PHONEME_CHAR_TO_ID[FATHA]],
                                    [12, 1, PHONEME_CHAR_TO_ID[KASRA]]]
    tlog_labels.validate_record(_record(body))


def test_a_frame_both_ops_claim_goes_to_the_nearest_anchor_and_earlier_on_a_tie():
    # frames 10 and 12 both hear the substituted class, so op 0 claims 10 and 11 and op 1 11
    # and 12; frame 11 is equidistant, so the earlier op keeps it and both keep their own.
    agreed = tf.agreed_classes(FRAMES, [(0, _window(f11=DAMMA))])

    body = _label(agreed)

    assert body["words"][0]["sites"] == [[1, "sub", "labelled"], [3, "sub", "labelled"]]
    assert body["terms"]["sub"] == [[10, 2, PHONEME_CHAR_TO_ID[FATHA]],
                                    [12, 1, PHONEME_CHAR_TO_ID[KASRA]]]
    tlog_labels.validate_record(_record(body))


def test_a_broken_pass_is_refused_even_when_a_good_window_covers_the_frame():
    broken = np.full((FRAMES, NUM_PHONEME_CLASSES), np.nan)

    with pytest.raises(ValueError, match="sample 0"):
        tf.agreed_classes(FRAMES, [(0, broken), (0, _posteriors(*WHOLE))])


def test_a_row_with_no_finite_class_breaks_its_whole_pass():
    window = _posteriors(*WHOLE)
    window[3, :] = -np.inf

    with pytest.raises(ValueError, match="sample 0"):
        tf.agreed_classes(FRAMES, [(0, window)])


def test_a_broken_window_pass_does_not_read_as_a_no_flip():
    broken = np.full((FRAMES, NUM_PHONEME_CLASSES), np.nan)

    with pytest.raises(ValueError, match="sample 0"):
        tf.flipped_words(_posteriors(*WHOLE), [(0, broken)], REFERENCE, OFFSETS)


# --- the two-real-window fail-open case (#342 review r1, R1.1) --------------------------------------

#: 64 lead-in blanks, then SUKUN_FRAMES, then trailing blanks: 150 clip frames, so the real
#: training windows start at 0 and 40,960 (base frames 0 and 64) and overlap by 61 frames.
SUKUN_WHOLE = ["_"] * 64 + list(SUKUN_FRAMES) + ["_"] * 75


def _sukun_windows():
    """The two real windows of the 150-frame clip; window 1 hears a consonant at frame 69."""
    first = _posteriors(*SUKUN_WHOLE[:125])
    second = list(SUKUN_WHOLE[64:])
    second[5] = B  # clip frame 69, the first sukun candidate
    return [(0, first), (40_960, _posteriors(*second))]


def _sukun_body(agreed):
    return tl.label_item(
        _posteriors(*SUKUN_WHOLE), SUKUN_REFERENCE, SUKUN_OFFSETS, unsure_margin=1.0,
        flipped=[False, False], max_sukun_frames=2, agreed_classes=agreed,
    )


def test_a_finite_contradicting_window_makes_the_candidate_unagreed():
    windows = _sukun_windows()

    agreed = tf.agreed_classes(len(SUKUN_WHOLE), windows)

    assert agreed[69] == tf.UNAGREED
    assert _sukun_body(agreed)["terms"]["sukun"] == [[70, 1, SUKUN_ID]]
    assert tf.flipped_words(
        _posteriors(*SUKUN_WHOLE), windows, SUKUN_REFERENCE, SUKUN_OFFSETS
    ) == [False, False]


def test_a_broken_overlapping_window_is_refused_not_dropped():
    # with the NaN the old fail-open read used window 0 alone and labelled sukun on 69 and 70
    first, second = _sukun_windows()
    broken = second[1].copy()
    broken[50, :] = np.nan  # clip frame 114, far from the frame-69 spike

    with pytest.raises(ValueError, match="sample 40960"):
        tf.agreed_classes(len(SUKUN_WHOLE), [first, (second[0], broken)])
    with pytest.raises(ValueError, match="sample 40960"):
        tf.flipped_words(
            _posteriors(*SUKUN_WHOLE), [first, (second[0], broken)],
            SUKUN_REFERENCE, SUKUN_OFFSETS,
        )
