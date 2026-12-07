"""The labeller's window-agreement rule (#342 labeller-run, PR a): ``label_item(..., agreed_classes)``.

Committed before the code and **locked**: later turns may add tests but never weaken or rewrite
these. Architect r9 R3 as amended by principal r4 (amendments 1-2). ``label_item`` gains one
required keyword-only argument with no default, ``agreed_classes``: an ``int`` array with one entry
per clip frame, :func:`training.tlog_flip.agreed_classes` -- the grading-fold class every clean
training window covering the frame hears, or ``UNAGREED``. The rules of the landed labeller stand
(``test_tlog_labeller.py``: rules, margins, ops, a word's rule never depends on the agreement),
narrowed as follows:

* **sukun** -- filter, never slide: the candidates are the first ``max_sukun_frames`` blank-argmax
  frames of the gap (as landed); only those whose agreed class is blank (0) are labelled, the others
  are dropped and **not** replaced by later gap frames. **blank** -- a frame (the rest of the gap, the
  word's other blank frames) is labelled only if its agreed class is blank too, and still only when
  the word kept at least one sukun frame. A site whose candidates all fail the filter is reported
  ``no_window_agreement`` (``no_blank_frame`` stays the landed "no blank frame after the carrier").
* **sub** -- snap: each ``sub_*`` op's anchor is its reference label's whole-clip Viterbi frames; the
  candidates are the anchor frames and their immediate neighbours (+-1), inside the word's frame span;
  the CE (toward the reference character) goes on the candidates whose agreed class is the op's heard
  class. No such frame: the op gets no frame, the word keeps rule ``unsure`` and its ops.
* every ``sub_*`` op of an **unsure** word adds one entry to the word's ``sites``:
  ``[reference_index, "sub", "labelled"]`` or ``[reference_index, "sub", "sub_no_window_spike"]``, so
  ``tlog_labels.rule_counts`` reports ``sites["sub"]`` and the gate can read the share that lost its spike.
"""

from __future__ import annotations

import inspect

import numpy as np
import pytest

from tadabur.phoneme_vocab import PHONEME_CHAR_TO_ID, SUKUN_ID
from training import tlog_flip as tf
from training import tlog_labeller as tl
from training import tlog_labels
from training.test_tlog_labeller import (
    B, CAP, DAMMA, FATHA, K, N, NO_TERMS, Q, SUKUN_FRAMES, SUKUN_OFFSETS, SUKUN_REFERENCE, TAU,
    TWO_OFFSETS, _id, _mix, _posteriors, _rules,
)

UNAGREED = tf.UNAGREED
BLANK = 0
SUBSTITUTION = ["_", B, _mix(DAMMA, FATHA), "_", N, DAMMA, "_"]
SUBSTITUTION_REFERENCE, SUBSTITUTION_OFFSETS = "بَنُ", (0, 4)  # one word: ب َ ن ُ, the َ heard as ُ
#: the frames of the one-word substitution; the َ's anchor is frame 2, the word spans frames 1-5
SUBSTITUTED_CLASS = PHONEME_CHAR_TO_ID[FATHA]


def _agreed(frames):
    """One window over the whole clip: the clip's own argmax at every frame."""
    return tf.agreed_classes(len(frames), [(0, _posteriors(*frames))])


def _label(frames, reference, offsets, agreed=None, *, cap=CAP, flipped=None):
    agreed = _agreed(frames) if agreed is None else agreed
    flipped = [False] * (len(offsets) - 1) if flipped is None else flipped
    return tl.label_item(
        _posteriors(*frames), reference, offsets, unsure_margin=TAU, flipped=flipped,
        max_sukun_frames=cap, agreed_classes=agreed,
    )


def _sukun(agreed, cap=CAP):
    return _label(SUKUN_FRAMES, SUKUN_REFERENCE, SUKUN_OFFSETS, agreed, cap=cap)


#   frames   0 1 2 3 4 5 6 7 8 9 10:  word 0 owns 1-4 (inner blank 2), the gap is 5-7
SUKUN_AGREED = _agreed(SUKUN_FRAMES)


def _with(agreed, **frames):
    """``agreed`` with ``f<frame>=class`` overrides."""
    changed = agreed.copy()
    for name, class_id in frames.items():
        changed[int(name.lstrip("f"))] = class_id
    return changed


# --- the contract's shape ------------------------------------------------------------------------


def test_the_agreed_classes_are_a_required_keyword_only_argument():
    parameter = inspect.signature(tl.label_item).parameters["agreed_classes"]

    assert parameter.kind is inspect.Parameter.KEYWORD_ONLY
    assert parameter.default is inspect.Parameter.empty


def test_a_call_without_the_agreed_classes_is_refused():
    with pytest.raises(TypeError):
        tl.label_item(_posteriors(*SUKUN_FRAMES), SUKUN_REFERENCE, SUKUN_OFFSETS,
                      unsure_margin=TAU, flipped=[False, False], max_sukun_frames=CAP)


@pytest.mark.parametrize("length", [0, 10, 12])
def test_one_agreed_class_per_frame_is_required(length):
    with pytest.raises(ValueError):
        _label(SUKUN_FRAMES, SUKUN_REFERENCE, SUKUN_OFFSETS, np.zeros(length, dtype=np.int64))


def test_the_clip_frames_are_the_posteriors_frames_not_the_agreed_arrays():
    body = _label(SUKUN_FRAMES, SUKUN_REFERENCE, SUKUN_OFFSETS)

    assert body["frames"] == len(SUKUN_FRAMES)


def test_greedy_decode_is_the_graded_collapse_of_argmax_ids():
    graded = _posteriors("_", B, B, "_", B, FATHA)

    assert tl.greedy_decode(graded) == [_id(B), _id(B), _id(FATHA)]


# --- the rules do not read the agreement -------------------------------------------------------------


@pytest.mark.parametrize("frames, reference, offsets", [
    (SUKUN_FRAMES, SUKUN_REFERENCE, SUKUN_OFFSETS),
    (SUBSTITUTION, SUBSTITUTION_REFERENCE, SUBSTITUTION_OFFSETS),
], ids=["sukun", "substitution"])
def test_a_words_rule_margin_and_ops_never_depend_on_the_agreement(frames, reference, offsets):
    agreeing = _label(frames, reference, offsets)
    nowhere = _label(frames, reference, offsets, np.full(len(frames), UNAGREED, dtype=np.int64))

    assert _rules(nowhere) == _rules(agreeing)
    assert [w["ops"] for w in nowhere["words"]] == [w["ops"] for w in agreeing["words"]]
    assert [w["margin"] for w in nowhere["words"]] == [w["margin"] for w in agreeing["words"]]


def test_full_agreement_reproduces_the_landed_sukun_labels():
    body = _sukun(SUKUN_AGREED)

    assert body["terms"] == {"sub": [], "sukun": [[5, 2, SUKUN_ID]], "blank": [[2, 1, 0], [7, 1, 0]]}
    assert body["words"][0]["sites"] == [[2, "wasl_final", "labelled"]]


# --- sukun: filter, never slide ------------------------------------------------------------------------


def test_a_first_gap_frame_the_windows_do_not_call_blank_is_dropped_not_replaced():
    body = _sukun(_with(SUKUN_AGREED, f5=UNAGREED))

    assert body["terms"] == {"sub": [], "sukun": [[6, 1, SUKUN_ID]], "blank": [[2, 1, 0], [7, 1, 0]]}
    assert body["words"][0]["sites"] == [[2, "wasl_final", "labelled"]]


def test_a_second_candidate_frame_the_windows_reject_is_dropped_and_the_cap_does_not_slide_to_the_next():
    body = _sukun(_with(SUKUN_AGREED, f6=UNAGREED))

    assert body["terms"] == {"sub": [], "sukun": [[5, 1, SUKUN_ID]], "blank": [[2, 1, 0], [7, 1, 0]]}


@pytest.mark.parametrize("window_class", [UNAGREED, _id(B), _id(DAMMA)], ids=["split", "ب", "ُ"])
def test_any_agreed_class_but_blank_rejects_a_frame(window_class):
    body = _sukun(_with(SUKUN_AGREED, f5=window_class))

    assert body["terms"]["sukun"] == [[6, 1, SUKUN_ID]]


def test_a_blank_frame_beyond_the_cap_the_windows_reject_gets_no_blank_label():
    body = _sukun(_with(SUKUN_AGREED, f7=UNAGREED))

    assert body["terms"] == {"sub": [], "sukun": [[5, 2, SUKUN_ID]], "blank": [[2, 1, 0]]}


def test_a_word_internal_blank_frame_the_windows_reject_gets_no_blank_label():
    body = _sukun(_with(SUKUN_AGREED, f2=UNAGREED))

    assert body["terms"] == {"sub": [], "sukun": [[5, 2, SUKUN_ID]], "blank": [[7, 1, 0]]}


def test_a_site_whose_candidate_frames_are_all_rejected_is_unlabelled_and_so_is_its_blank():
    body = _sukun(_with(SUKUN_AGREED, f5=UNAGREED, f6=UNAGREED))

    assert _rules(body) == ["agree", "agree"]
    assert body["words"][0]["sites"] == [[2, "wasl_final", "no_window_agreement"]]
    assert body["terms"] == NO_TERMS


def test_a_gap_with_no_blank_frame_is_still_no_blank_frame_not_a_disagreement():
    frames = ["_", B, "_", FATHA, N, B, DAMMA, "_"]

    body = _label(frames, SUKUN_REFERENCE, SUKUN_OFFSETS)

    assert body["words"][0]["sites"] == [[2, "wasl_final", "no_blank_frame"]]


def test_agreement_on_a_flipped_word_never_brings_its_sukun_back():
    body = _label(SUKUN_FRAMES, SUKUN_REFERENCE, SUKUN_OFFSETS, flipped=[True, False])

    assert body["words"][0]["sites"] == [[2, "wasl_final", "flipped"]]
    assert body["terms"] == NO_TERMS


# --- sub: snap to the window spike ----------------------------------------------------------------------


def _substitution(agreed):
    return _label(SUBSTITUTION, SUBSTITUTION_REFERENCE, SUBSTITUTION_OFFSETS, agreed)


SUBSTITUTION_AGREED = _agreed(SUBSTITUTION)  # frame 2 is the whole clip's ُ


def test_the_heard_spike_where_the_windows_agree_takes_the_reference_haraka():
    body = _substitution(SUBSTITUTION_AGREED)

    assert SUBSTITUTION_AGREED[2] == _id(DAMMA)
    assert _rules(body) == ["unsure"]
    assert body["words"][0]["ops"] == [["sub_haraka", 1, FATHA, DAMMA]]
    assert body["terms"] == {"sub": [[2, 1, SUBSTITUTED_CLASS]], "sukun": [], "blank": []}
    assert body["words"][0]["sites"] == [[1, "sub", "labelled"]]


def test_a_spike_the_windows_put_one_frame_later_takes_the_label_there():
    agreed = _with(SUBSTITUTION_AGREED, f2=BLANK, f3=_id(DAMMA))

    body = _substitution(agreed)

    assert body["terms"]["sub"] == [[3, 1, SUBSTITUTED_CLASS]]
    assert body["words"][0]["sites"] == [[1, "sub", "labelled"]]


def test_a_spike_the_windows_put_one_frame_earlier_takes_the_label_there():
    agreed = _with(SUBSTITUTION_AGREED, f2=BLANK, f1=_id(DAMMA))

    assert _substitution(agreed)["terms"]["sub"] == [[1, 1, SUBSTITUTED_CLASS]]


def test_every_neighbouring_frame_the_windows_hear_the_spike_on_is_labelled():
    agreed = _with(SUBSTITUTION_AGREED, f3=_id(DAMMA))

    assert _substitution(agreed)["terms"]["sub"] == [[2, 2, SUBSTITUTED_CLASS]]


@pytest.mark.parametrize("moved", [
    {"f2": BLANK},
    {"f2": UNAGREED},
    {"f2": BLANK, "f4": _id(DAMMA)},
    {"f2": BLANK, "f0": _id(DAMMA)},
], ids=["blank", "split", "two-frames-away", "outside-the-word"])
def test_no_window_spike_within_a_frame_of_the_anchor_gives_the_op_no_frame(moved):
    body = _substitution(_with(SUBSTITUTION_AGREED, **moved))

    assert _rules(body) == ["unsure"]
    assert body["words"][0]["ops"] == [["sub_haraka", 1, FATHA, DAMMA]]
    assert body["terms"] == NO_TERMS
    assert body["words"][0]["sites"] == [[1, "sub", "sub_no_window_spike"]]


def test_a_window_that_hears_the_reference_haraka_keeps_the_op():
    # The window hears the reference class at the anchor: its KL target already equals the
    # CE target, so the pair rule keeps the frame (the frame is not a "no window spike").
    body = _substitution(_with(SUBSTITUTION_AGREED, f2=_id(FATHA)))

    assert body["terms"]["sub"] == [[2, 1, SUBSTITUTED_CLASS]]
    assert body["words"][0]["sites"] == [[1, "sub", "labelled"]]


def test_a_soft_pair_substitution_snaps_the_same_way():
    frames = ["_", _mix(K, Q), FATHA, "_", N, DAMMA, "_"]

    body = _label(frames, "قَنُ", TWO_OFFSETS)
    assert body["terms"]["sub"] == [[1, 1, PHONEME_CHAR_TO_ID[Q]]]
    assert body["words"][0]["sites"] == [[0, "sub", "labelled"]]

    rejected = _label(frames, "قَنُ", TWO_OFFSETS, _with(_agreed(frames), f1=BLANK))
    assert rejected["terms"] == NO_TERMS
    assert rejected["words"][0]["sites"] == [[0, "sub", "sub_no_window_spike"]]


def test_a_confident_substitution_has_no_sub_site():
    frames = ["_", B, {DAMMA: 0.97, FATHA: 0.001}, "_", N, DAMMA, "_"]

    body = _label(frames, SUBSTITUTION_REFERENCE, SUBSTITUTION_OFFSETS)

    assert _rules(body) == ["confident"]
    assert body["words"][0]["sites"] == []


def test_the_sub_term_is_not_filtered_by_blank_agreement():
    # the windows hear ُ at the anchor frame, which is not blank: the sub label is still written
    assert _substitution(SUBSTITUTION_AGREED)["terms"]["sub"]


# --- the statistics -----------------------------------------------------------------------------------


def _record(body, row, frames):
    return tlog_labels.make_record(
        {"split": "clean", "shard_file": "clean-00000-of-00411", "row": row}, "ab" * 32, body,
        reference=SUBSTITUTION_REFERENCE, offsets=list(SUBSTITUTION_OFFSETS), pauses=[],
        span={"surah": 1, "from": "1:1", "to": "1:2"}, samples=frames * 640)


def test_the_statistics_count_the_sub_sites_by_outcome_and_validate_as_records():
    kept = _substitution(SUBSTITUTION_AGREED)
    lost = _substitution(_with(SUBSTITUTION_AGREED, f2=BLANK))
    records = [_record(kept, 0, 7), _record(lost, 1, 7)]
    for record in records:
        tlog_labels.validate_record(record)

    assert tlog_labels.rule_counts(records)["sites"] == {
        "sub": {"labelled": 1, "sub_no_window_spike": 1}}
