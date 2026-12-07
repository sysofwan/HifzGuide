"""Regressions for the window-agreement edge cases (#342 self-check r1, S1.1 and S1.3).

Two ``sub_*`` ops of one word can snap into overlapping candidate windows, and one frame
cannot carry two CE targets. A frame both ops claim goes to the op whose whole-clip anchor is
nearest (the earlier op on a tie), and an op that is left with no frame is counted
``sub_no_window_spike`` -- so the record never has two classes on one frame and
:func:`training.tlog_labels.validate_record` accepts it.

A window pass that is numerically broken (NaN, +inf, a row with no finite class) is not read
as blank agreement or as a flip: the pass is ignored, exactly as the whole-clip path skips a
non-finite item.
"""

from __future__ import annotations

import numpy as np

from tadabur.phoneme_vocab import NUM_PHONEME_CLASSES, PHONEME_CHAR_TO_ID
from training import tlog_flip as tf
from training import tlog_labeller as tl
from training import tlog_labels
from training.test_tlog_labeller import B, DAMMA, FATHA, _mix, _posteriors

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
    # both anchors (10 and 12) see only frame 11 as their heard class: one frame, two targets
    agreed = tf.agreed_classes(FRAMES, [(0, _window(f10=FATHA, f11=DAMMA, f12=KASRA))])

    body = _label(agreed)

    assert body["words"][0]["ops"] == [
        ["sub_haraka", 1, FATHA, DAMMA], ["sub_haraka", 3, KASRA, DAMMA],
    ]
    assert body["words"][0]["sites"] == [
        [1, "sub", "labelled"], [3, "sub", "sub_no_window_spike"],
    ]
    assert body["terms"]["sub"] == [[11, 1, PHONEME_CHAR_TO_ID[FATHA]]]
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


def test_a_broken_window_pass_agrees_nothing_and_does_not_hide_a_good_one():
    broken = np.full((FRAMES, NUM_PHONEME_CLASSES), np.nan)

    assert tf.agreed_classes(FRAMES, [(0, broken)]).tolist() == [tf.UNAGREED] * FRAMES

    good = _posteriors(*WHOLE)
    agreed = tf.agreed_classes(FRAMES, [(0, broken), (0, good)])

    assert agreed.tolist() == good.argmax(axis=-1).tolist()


def test_a_row_with_no_finite_class_breaks_its_whole_pass():
    window = _posteriors(*WHOLE)
    window[3, :] = -np.inf

    assert tf.agreed_classes(FRAMES, [(0, window)]).tolist() == [tf.UNAGREED] * FRAMES


def test_a_broken_window_pass_does_not_flip_a_word():
    broken = np.full((FRAMES, NUM_PHONEME_CLASSES), np.nan)

    flipped = tf.flipped_words(_posteriors(*WHOLE), [(0, broken)], REFERENCE, OFFSETS)

    assert flipped == [False]
