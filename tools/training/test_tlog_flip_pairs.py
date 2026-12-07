"""The pair predicate for the ``sub`` term (#342 labeller-run, PR c; architect r10 R1, principal r5).

Committed before the code and **locked**: later turns may add tests but never weaken or rewrite
these. The gate's rail (h) tripped (11 of 24 sub ops lost their frame) because ``_sub_frames`` kept an
anchor +-1 frame only where *every* covering window heard the **substituted** class. Windows that split
between the heard class X and the reference class R are exactly the unsure cases the term exists for,
and a window that hears R already agrees with the CE target. The rule is now:

    keep a candidate frame (anchor +-1, inside the word's frame span) when it is covered by at least one
    window and **every covering window's grading-fold argmax is in {X, R}**, the op's own pair.

Blank, a third class and an uncovered frame stay refused: the CE never lands where a training window's KL
says something else. Pinned here:

* ``tlog_flip.window_class_sets(frames, windows) -> list[frozenset[int]]``: per clip frame, the set of
  grading-fold argmax classes of the windows covering it (empty when none does). Same window mapping,
  padding rule, start check and broken-pass refusal (:class:`tlog_flip.BrokenWindowPass`) as
  ``agreed_classes``, which is its one-class view: ``agreed[f]`` is the set's only member, else
  ``UNAGREED``.
* ``label_item(..., window_class_sets=None)``: the sets the ``sub`` term reads. ``None`` derives them from
  ``agreed_classes`` (``{c}`` for an agreed class, the empty set for ``UNAGREED``), so a caller that
  holds only the agreement gets the pair rule on what it knows and keeps every refusal. A wrong-length
  sequence is a ``ValueError``. The ``sukun`` and ``blank`` terms still read ``agreed_classes``.
  **Supersedes** two locked expectations, both of the shape "a frame the windows hear as the
  *reference* is refused": ``test_tlog_labeller_agreement.py`` case ``the-reference-haraka`` and
  ``test_tlog_labeller_window_rules.py::test_two_ops_claiming_one_frame_write_one_class_and_the_loser_is_counted``
  (there each op's anchor frame hears its own reference haraka, so under the pair rule both ops keep a
  frame and nothing is lost). The implementer updates those two, and only those, in the same commit.
"""

from __future__ import annotations

import inspect

import numpy as np
import pytest

from tadabur.phoneme_vocab import PHONEME_CHAR_TO_ID
from training import tlog_flip as tf
from training import tlog_labeller as tl
from training.test_tlog_labeller import (
    B, DAMMA, FATHA, K, N, NO_TERMS, Q, TAU, TWO_OFFSETS, _id, _mix, _posteriors,
)

KASRA = "ِ"
BLANK = 0
FATHA_ID = PHONEME_CHAR_TO_ID[FATHA]
#: one word ب َ ن ُ whose َ the whole pass half-hears as ُ: frame 2 is the anchor, the word spans 1-5
SUBSTITUTION = ["_", B, _mix(DAMMA, FATHA), "_", N, DAMMA, "_"]
REFERENCE, OFFSETS = "بَنُ", (0, 4)


def _window(*frames):
    return _posteriors(*frames)


def _edited(base, **rows):
    """``base`` frames with ``f<frame>=spec`` replaced."""
    frames = list(base)
    for name, spec in rows.items():
        frames[int(name.lstrip("f"))] = spec
    return frames


def _label(window_frames, *, reference=REFERENCE, offsets=OFFSETS, whole=SUBSTITUTION,
           starts=None):
    """``label_item`` on ``whole`` with the sub rule reading these window passes."""
    starts = starts or [0] * len(window_frames)
    passes = [(start, _window(*frames)) for start, frames in zip(starts, window_frames)]
    sets = tf.window_class_sets(len(whole), passes)
    return tl.label_item(
        _posteriors(*whole), reference, offsets, unsure_margin=TAU, flipped=[False] * (len(offsets) - 1),
        max_sukun_frames=2, agreed_classes=tf.agreed_classes(len(whole), passes),
        window_class_sets=sets)


# --- window_class_sets ---------------------------------------------------------------------------------


def test_one_window_gives_the_singleton_of_its_own_argmax():
    sets = tf.window_class_sets(7, [(0, _window(*SUBSTITUTION))])

    assert sets == [frozenset({_id(c)}) for c in ["_", B, DAMMA, "_", N, DAMMA, "_"]]


def test_overlapping_windows_hold_every_class_they_hear():
    first = _window(*SUBSTITUTION[0:5])  # frames 0-4
    second = _window("_", B, DAMMA, "_")  # frames 3-6: ن at 4 becomes ب

    sets = tf.window_class_sets(7, [(0, first), (3 * 640, second)])

    assert sets[3] == frozenset({BLANK}) and sets[4] == frozenset({_id(N), _id(B)})
    assert sets[0] == frozenset({BLANK}) and sets[6] == frozenset({BLANK})


def test_a_frame_no_window_covers_has_an_empty_set():
    sets = tf.window_class_sets(7, [(0, _window(*SUBSTITUTION[0:3]))])

    assert sets[3:] == [frozenset()] * 4


def test_padding_rows_past_the_clip_are_ignored():
    sets = tf.window_class_sets(7, [(4 * 640, _window(N, DAMMA, "_", B, B))])

    assert len(sets) == 7 and sets[:4] == [frozenset()] * 4
    assert sets[4] == frozenset({_id(N)})


def test_a_start_between_frames_maps_rows_by_their_centre():
    sets = tf.window_class_sets(7, [(320, _window(B, FATHA, "_"))])

    assert sets[1] == frozenset({_id(B)}) and sets[0] == frozenset()


@pytest.mark.parametrize("start", [1, 100, 641])
def test_a_start_off_the_half_frame_lattice_is_refused(start):
    with pytest.raises(ValueError):
        tf.window_class_sets(7, [(start, _window(*SUBSTITUTION))])


def test_a_numerically_broken_window_is_refused_not_dropped():
    broken = _window(*SUBSTITUTION)
    broken[3] = np.nan

    with pytest.raises(tf.BrokenWindowPass):
        tf.window_class_sets(7, [(0, _window(*SUBSTITUTION)), (0, broken)])


def test_ghunna_variants_are_one_class_in_the_set():
    sets = tf.window_class_sets(1, [(0, _window({"ں": 0.97})), (0, _window(N))])

    assert sets == [frozenset({_id(N)})]


def test_the_agreement_is_the_sets_one_class_view():
    passes = [(0, _window(*SUBSTITUTION[0:5])), (3 * 640, _window("_", B, DAMMA, "_"))]

    sets = tf.window_class_sets(9, passes)
    agreed = tf.agreed_classes(9, passes)

    assert agreed.tolist() == [next(iter(s)) if len(s) == 1 else tf.UNAGREED for s in sets]


# --- the keyword ----------------------------------------------------------------------------------------


def test_the_window_class_sets_are_an_optional_keyword_only_argument():
    parameter = inspect.signature(tl.label_item).parameters["window_class_sets"]

    assert parameter.kind is inspect.Parameter.KEYWORD_ONLY and parameter.default is None


@pytest.mark.parametrize("length", [0, 6, 8])
def test_one_set_per_frame_is_required(length):
    with pytest.raises(ValueError):
        tl.label_item(
            _posteriors(*SUBSTITUTION), REFERENCE, OFFSETS, unsure_margin=TAU, flipped=[False],
            max_sukun_frames=2, agreed_classes=np.zeros(7, dtype=np.int64),
            window_class_sets=[frozenset({BLANK})] * length)


def test_without_sets_a_frame_every_window_hears_as_the_reference_is_kept():
    agreed = tf.agreed_classes(7, [(0, _window(*_edited(SUBSTITUTION, f2=FATHA)))])

    body = tl.label_item(_posteriors(*SUBSTITUTION), REFERENCE, OFFSETS, unsure_margin=TAU,
                         flipped=[False], max_sukun_frames=2, agreed_classes=agreed)

    assert body["terms"]["sub"] == [[2, 1, FATHA_ID]]
    assert body["words"][0]["sites"] == [[1, "sub", "labelled"]]


def test_without_sets_an_unagreed_frame_is_still_refused():
    agreed = tf.agreed_classes(7, [(0, _window(*SUBSTITUTION)), (0, _window(*_edited(SUBSTITUTION, f2=FATHA)))])
    assert agreed[2] == tf.UNAGREED

    body = tl.label_item(_posteriors(*SUBSTITUTION), REFERENCE, OFFSETS, unsure_margin=TAU,
                         flipped=[False], max_sukun_frames=2, agreed_classes=agreed)

    assert body["terms"] == NO_TERMS
    assert body["words"][0]["sites"] == [[1, "sub", "sub_no_window_spike"]]


# --- the pair predicate ---------------------------------------------------------------------------------


def test_windows_split_between_the_heard_and_the_reference_class_keep_the_frame():
    body = _label([SUBSTITUTION, _edited(SUBSTITUTION, f2=FATHA)])

    assert body["words"][0]["ops"] == [["sub_haraka", 1, FATHA, DAMMA]]
    assert body["terms"]["sub"] == [[2, 1, FATHA_ID]]
    assert body["words"][0]["sites"] == [[1, "sub", "labelled"]]


def test_windows_that_all_hear_the_reference_keep_the_frame():
    body = _label([_edited(SUBSTITUTION, f2=FATHA), _edited(SUBSTITUTION, f2=FATHA)])

    assert body["terms"]["sub"] == [[2, 1, FATHA_ID]]


def test_windows_that_all_hear_the_heard_class_still_keep_it():
    body = _label([SUBSTITUTION, SUBSTITUTION])

    assert body["terms"]["sub"] == [[2, 1, FATHA_ID]]


@pytest.mark.parametrize("spec, why", [
    ("_", "one window hears blank"),
    (KASRA, "one window hears a third haraka"),
    (B, "one window hears a consonant"),
], ids=["blank", "third-haraka", "consonant"])
def test_a_window_that_hears_anything_outside_the_pair_refuses_the_frame(spec, why):
    body = _label([SUBSTITUTION, _edited(SUBSTITUTION, f2=spec)])

    assert body["terms"] == NO_TERMS, why
    assert body["words"][0]["sites"] == [[1, "sub", "sub_no_window_spike"]]


def test_a_third_class_refuses_even_when_the_other_windows_hear_the_reference():
    body = _label([_edited(SUBSTITUTION, f2=FATHA), _edited(SUBSTITUTION, f2=KASRA),
                   _edited(SUBSTITUTION, f2=DAMMA)])

    assert body["terms"] == NO_TERMS


def test_a_frame_no_window_covers_is_refused():
    # one window covers frames 3-6 only: the anchor and its neighbours 1, 2 have no window
    body = _label([SUBSTITUTION[3:]], starts=[3 * 640])

    assert body["terms"] == NO_TERMS
    assert body["words"][0]["sites"] == [[1, "sub", "sub_no_window_spike"]]


def test_a_split_pair_one_frame_later_takes_the_label_there():
    moved = _edited(SUBSTITUTION, f2="_", f3=DAMMA)
    moved_to_reference = _edited(SUBSTITUTION, f2="_", f3=FATHA)

    body = _label([moved, moved_to_reference])

    assert body["terms"]["sub"] == [[3, 1, FATHA_ID]]
    assert body["words"][0]["sites"] == [[1, "sub", "labelled"]]


def test_a_pair_two_frames_from_the_anchor_is_out_of_reach():
    both = _edited(SUBSTITUTION, f2="_", f4=DAMMA)

    assert _label([both, both])["terms"] == NO_TERMS


def test_a_pair_frame_outside_the_word_is_out_of_reach():
    both = _edited(SUBSTITUTION, f2="_", f0=DAMMA)

    assert _label([both, both])["terms"] == NO_TERMS


def test_a_soft_pair_op_uses_its_own_pair():
    whole = ["_", _mix(K, Q), FATHA, "_", N, DAMMA, "_"]

    kept = _label([whole, _edited(whole, f1=Q)], reference="قَنُ", offsets=TWO_OFFSETS, whole=whole)
    refused = _label([whole, _edited(whole, f1=FATHA)], reference="قَنُ", offsets=TWO_OFFSETS,
                     whole=whole)

    assert kept["terms"]["sub"] == [[1, 1, PHONEME_CHAR_TO_ID[Q]]]
    assert kept["words"][0]["sites"] == [[0, "sub", "labelled"]]
    assert refused["terms"] == NO_TERMS


def test_the_sets_not_the_agreement_decide_the_sub_term():
    """A frame the agreement array calls unagreed is kept when its sets are inside the pair."""
    passes = [(0, _window(*SUBSTITUTION)), (0, _window(*_edited(SUBSTITUTION, f2=FATHA)))]
    agreed = tf.agreed_classes(7, passes)
    assert agreed[2] == tf.UNAGREED

    body = tl.label_item(_posteriors(*SUBSTITUTION), REFERENCE, OFFSETS, unsure_margin=TAU,
                         flipped=[False], max_sukun_frames=2, agreed_classes=agreed,
                         window_class_sets=tf.window_class_sets(7, passes))

    assert body["terms"]["sub"] == [[2, 1, FATHA_ID]]
