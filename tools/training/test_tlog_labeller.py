"""The per-word tlog labeller's rule engine on synthetic posteriors (PRD #333 S3, issue #342).

``tlog_labeller.label_item(log_posteriors, reference, offsets, *, pauses=(), unsure_margin,
flipped, max_sukun_frames, agreed_classes)`` aligns the reference to the base teacher's
posteriors of one item (``[T, 43]``, or ``[T, 44]`` student posteriors, read through the grading
fold like the #338 dial), gives every word one rule, and returns the item's record body, a
``dict``. ``agreed_classes`` is one class per frame from
:func:`training.tlog_flip.agreed_classes`; this file feeds it an all-agree single window, and
``test_tlog_labeller_agreement.py`` pins the rule. The tests below assert:

* ``status`` ``"labelled"`` or ``"skipped"``, ``skip_reason`` (``None`` when labelled) and
  ``frames`` (T, the clip's 40 ms lattice length);
* ``words``: one dict per word with exactly ``rule``, ``margin`` (the #338 margin), ``flipped``,
  ``ops`` (``[op, reference_index, reference_char, heard_char]``, in reference order) and
  ``sites``: ``[reference_index, sukun_case, outcome]`` for each sukun site, and
  ``[reference_index, "sub", "labelled"|"sub_no_window_spike"]`` for each ``sub_*`` op of an
  ``unsure`` word; indexes are into ``reference`` as given, spaces included, because the
  phonetizer's realized references keep them;
* ``terms``: ``{"sub": runs, "sukun": runs, "blank": runs}``, each a sorted list of **maximal**
  ``[start_frame, n_frames, class_id]`` runs on the clip's lattice. There is no ``omit`` term
  anywhere: the owner's omission rule (ADR 0014 §5) is global.

Rules, per word, on the grading fold's free decode of the word's frames against its reference
ids (``unsure_margin`` is tau; the ops are ``sub_haraka``, ``sub_soft``, ``omit_haraka`` and
``other``):

* ``agree``: decode == reference. Nothing but the sukun term is labelled.
* ``ineligible``: any ``other`` op. Masked.
* ``omitted``: its only ops are ``omit_haraka``. Masked, counted apart.
* ``unsure``: ops among the eligible three, with at least one substitution, margin <= tau or
  flipped. ``sub`` runs on each ``sub_*`` reference label's Viterbi frames, never on omissions.
* ``confident``: the same ops, margin > tau, not flipped. Masked.

The sukun term (``tlog_labels.TERMS``) is written for each ``sukun_reference.sukun_sites`` site
of an ``agree``, unflipped word: ``sukun`` on the first ``max_sukun_frames`` blank-argmax frames
strictly between the carrier's last frame and the next reference label's first frame (the item's
end when none follows), ``blank`` on the word's other blank-argmax frames and the rest of those
gaps, the blank only if the word got a sukun frame. A site's outcome is ``labelled``,
``no_blank_frame``, ``word_not_agree``, ``flipped``, ``geminate`` or ``qalqala_by_teacher``.
"""

from __future__ import annotations

import inspect

import numpy as np
import pytest

from tadabur.phoneme_vocab import (
    NUM_PHONEME_CLASSES,
    NUM_STUDENT_CLASSES,
    PHONEME_CHAR_TO_ID,
    SUKUN_CHAR,
    SUKUN_ID,
)
from training import tlog_flip as tf
from training import tlog_labeller as tl
from training.confidence_dial import word_margins

CONFIDENT = 0.97
TAU = 1.0
CAP = 2

B, N, Q, K, L = "ب", "ن", "ق", "ك", "ل"
FATHA, DAMMA = "َ", "ُ"
TERMS = ("sub", "sukun", "blank")
NO_TERMS = {"sub": [], "sukun": [], "blank": []}


def _id(char):
    return 0 if char == "_" else PHONEME_CHAR_TO_ID[char]


def _frame(spec, classes):
    """A character is 0.97 on it (``_`` is blank); a dict gives named masses, the rest spread."""
    masses = {_id(char): p for char, p in ({spec: CONFIDENT} if isinstance(spec, str) else spec).items()}
    row = np.full(classes, (1 - sum(masses.values())) / (classes - len(masses)))
    for class_id, mass in masses.items():
        row[class_id] = mass
    return np.log(row)


def _posteriors(*frames, classes=NUM_PHONEME_CLASSES):
    return np.stack([_frame(frame, classes) for frame in frames])


def _mix(heard, reference, heard_mass=0.5, reference_mass=0.45):
    """A frame the teacher half hears as ``heard``, with ``reference`` close behind."""
    return {heard: heard_mass, reference: reference_mass}


def _firm(heard, reference):
    """A frame the teacher is sure is ``heard``: the reference letter has almost no mass."""
    return {heard: CONFIDENT, reference: 0.001}


def _label(frames, reference, offsets, *, flipped=None, tau=TAU, cap=CAP, pauses=(), classes=NUM_PHONEME_CLASSES):
    flipped = [False] * (len(offsets) - 1) if flipped is None else flipped
    posteriors = _posteriors(*frames, classes=classes)
    return tl.label_item(
        posteriors, reference, offsets,
        pauses=pauses, unsure_margin=tau, flipped=flipped, max_sukun_frames=cap,
        agreed_classes=tf.agreed_classes(len(frames), [(0, posteriors)]),
    )


def _rules(body):
    return [word["rule"] for word in body["words"]]


# A reference with two harakat words: frames  0 1 2 3 4 5 6   (ب at 1, َ at 2, ن at 4, ُ at 5)
TWO_WORDS, TWO_OFFSETS = "بَنُ", (0, 2, 4)
AGREEING = ["_", B, FATHA, "_", N, DAMMA, "_"]


def _first_word_heard(frame):
    return ["_", B, frame, "_", N, DAMMA, "_"]


# --- the contract's shape ------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["unsure_margin", "flipped", "max_sukun_frames"])
def test_the_unsure_threshold_the_flip_signal_and_the_sukun_cap_are_required_keywords(name):
    parameter = inspect.signature(tl.label_item).parameters[name]

    assert parameter.kind is inspect.Parameter.KEYWORD_ONLY
    assert parameter.default is inspect.Parameter.empty


def test_a_call_without_the_threshold_is_refused():
    with pytest.raises(TypeError):
        tl.label_item(_posteriors(*AGREEING), TWO_WORDS, TWO_OFFSETS,
                      flipped=[False, False], max_sukun_frames=CAP)


def test_one_flip_value_per_word_is_required():
    with pytest.raises(ValueError):
        _label(AGREEING, TWO_WORDS, TWO_OFFSETS, flipped=[False])


def test_a_labelled_body_has_the_documented_shape():
    body = _label(AGREEING, TWO_WORDS, TWO_OFFSETS)

    assert set(body) == {"status", "skip_reason", "frames", "words", "terms"}
    assert (body["status"], body["skip_reason"], body["frames"]) == ("labelled", None, 7)
    assert set(body["terms"]) == set(TERMS)
    assert all(set(word) == {"rule", "margin", "flipped", "ops", "sites"} for word in body["words"])


def test_a_word_margin_is_the_338_dial_margin():
    frames = _first_word_heard(_mix(DAMMA, FATHA))

    body = _label(frames, TWO_WORDS, TWO_OFFSETS)

    expected = word_margins(_posteriors(*frames), TWO_WORDS, TWO_OFFSETS)
    assert [word["margin"] for word in body["words"]] == pytest.approx(expected)


def test_labelling_is_deterministic():
    frames = _first_word_heard(_mix(DAMMA, FATHA))

    assert _label(frames, TWO_WORDS, TWO_OFFSETS) == _label(frames, TWO_WORDS, TWO_OFFSETS)


# --- agree: KL only ------------------------------------------------------------------------------


def test_words_the_teacher_spells_as_the_reference_agree_and_get_no_label():
    body = _label(AGREEING, TWO_WORDS, TWO_OFFSETS)

    assert _rules(body) == ["agree", "agree"]
    assert [word["ops"] for word in body["words"]] == [[], []]
    assert body["terms"] == NO_TERMS


def test_an_agreeing_word_with_a_large_margin_is_still_agree():
    # the free decode spells the reference, whatever the margin (it is only read on a deviation)
    body = _label(AGREEING, TWO_WORDS, TWO_OFFSETS, tau=-100.0)

    assert _rules(body) == ["agree", "agree"]


# --- unsure substitution: frame CE toward the reference --------------------------------------------


def test_an_unsure_haraka_substitution_trains_the_reference_haraka_on_its_frame():
    # ب َ heard ب ُ with the reference haraka at 0.45 against 0.5: a small margin
    body = _label(_first_word_heard(_mix(DAMMA, FATHA)), TWO_WORDS, TWO_OFFSETS)

    assert _rules(body) == ["unsure", "agree"]
    assert body["words"][0]["ops"] == [["sub_haraka", 1, FATHA, DAMMA]]
    assert body["terms"] == {"sub": [[2, 1, PHONEME_CHAR_TO_ID[FATHA]]], "sukun": [], "blank": []}


def test_an_unsure_soft_pair_substitution_trains_the_reference_letter():
    body = _label(["_", _mix(K, Q), FATHA, "_", N, DAMMA, "_"], "قَنُ", TWO_OFFSETS)

    assert _rules(body) == ["unsure", "agree"]
    assert body["words"][0]["ops"] == [["sub_soft", 0, Q, K]]
    assert body["terms"]["sub"] == [[1, 1, PHONEME_CHAR_TO_ID[Q]]]


def test_a_confident_substitution_is_masked():
    body = _label(_first_word_heard(_firm(DAMMA, FATHA)), TWO_WORDS, TWO_OFFSETS)

    assert _rules(body) == ["confident", "agree"]
    assert body["words"][0]["ops"] == [["sub_haraka", 1, FATHA, DAMMA]]
    assert body["terms"] == NO_TERMS


def test_the_margin_equal_to_the_threshold_is_unsure_and_just_above_it_is_confident():
    frames = _first_word_heard(_mix(DAMMA, FATHA))
    margin = word_margins(_posteriors(*frames), TWO_WORDS, TWO_OFFSETS)[0]

    assert _rules(_label(frames, TWO_WORDS, TWO_OFFSETS, tau=margin))[0] == "unsure"
    assert _rules(_label(frames, TWO_WORDS, TWO_OFFSETS, tau=margin - 1e-6))[0] == "confident"


def test_only_harakat_and_soft_pairs_are_memorised_other_substitutions_are_masked():
    # ب heard as ل: not a soft pair, so even at a small margin it is a mistake to keep catching
    body = _label(["_", _mix(L, B), FATHA, "_", N, DAMMA, "_"], TWO_WORDS, TWO_OFFSETS)

    assert _rules(body) == ["ineligible", "agree"]
    assert body["terms"] == NO_TERMS


def test_one_other_op_masks_the_whole_word_even_beside_an_eligible_substitution():
    # ب heard ل and َ heard ُ in one word, both at small margin
    body = _label([_mix(L, B), _mix(DAMMA, FATHA), N, DAMMA], TWO_WORDS, (0, 4))

    assert _rules(body) == ["ineligible"]
    assert body["terms"] == NO_TERMS


# --- the flip signal -------------------------------------------------------------------------------


def test_a_flipped_eligible_word_is_unsure_even_at_a_large_margin():
    body = _label(_first_word_heard(_firm(DAMMA, FATHA)), TWO_WORDS, TWO_OFFSETS, flipped=[True, False])

    assert _rules(body) == ["unsure", "agree"]
    assert [word["flipped"] for word in body["words"]] == [True, False]
    assert body["terms"]["sub"] == [[2, 1, PHONEME_CHAR_TO_ID[FATHA]]]


def test_a_flipped_word_with_an_other_op_stays_masked():
    body = _label(["_", _firm(L, B), FATHA, "_", N, DAMMA, "_"], TWO_WORDS, TWO_OFFSETS,
                  flipped=[True, False])

    assert _rules(body) == ["ineligible", "agree"]
    assert body["terms"] == NO_TERMS


def test_a_flipped_agreeing_word_gets_no_ce():
    body = _label(AGREEING, TWO_WORDS, TWO_OFFSETS, flipped=[True, True])

    assert _rules(body) == ["agree", "agree"]
    assert body["terms"] == NO_TERMS


# --- omissions: no label, ever ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "frame", [_mix("_", FATHA), _firm("_", FATHA)], ids=["small margin", "large margin"],
)
def test_a_haraka_the_teacher_does_not_hear_is_never_labelled(frame):
    body = _label(_first_word_heard(frame), TWO_WORDS, TWO_OFFSETS)

    assert _rules(body) == ["omitted", "agree"]
    assert body["words"][0]["ops"] == [["omit_haraka", 1, FATHA, ""]]
    assert body["terms"] == NO_TERMS


def test_a_flipped_omission_is_still_never_labelled():
    body = _label(_first_word_heard(_firm("_", FATHA)), TWO_WORDS, TWO_OFFSETS, flipped=[True, False])

    assert body["terms"] == NO_TERMS


def test_a_word_mixing_a_substitution_and_an_omission_trains_only_the_substitution():
    # ب َ ن ُ heard ب ُ ن and nothing: the َ frame is at 0.45 behind ُ, the last ُ behind blank
    body = _label([B, _mix(DAMMA, FATHA), N, _mix("_", DAMMA)], TWO_WORDS, (0, 4))

    assert _rules(body) == ["unsure"]
    assert body["words"][0]["ops"] == [["sub_haraka", 1, FATHA, DAMMA], ["omit_haraka", 3, DAMMA, ""]]
    assert body["terms"] == {"sub": [[1, 1, PHONEME_CHAR_TO_ID[FATHA]]], "sukun": [], "blank": []}


def test_there_is_no_omit_term_in_any_body():
    for frames in (AGREEING, _first_word_heard(_mix("_", FATHA)), _first_word_heard(_mix(DAMMA, FATHA))):
        assert "omit" not in _label(frames, TWO_WORDS, TWO_OFFSETS)["terms"]


# --- sukun: the carrier's gap -----------------------------------------------------------------------

# ب َ ن | ب ُ : the ن carries a sukun and the recitation continues into the next word.
#   frames  0 1 2 3 4 5 6 7 8 9 10
SUKUN_REFERENCE, SUKUN_OFFSETS = "بَنبُ", (0, 3, 5)
SUKUN_FRAMES = ["_", B, "_", FATHA, N, "_", "_", "_", B, DAMMA, "_"]
#   word 0 owns frames 1-4 (its inner blank is 2), the gap after ن is 5-7, ب starts at 8.
NOON_SITE = 2


def test_a_sukun_gets_its_cap_of_frames_after_the_carrier_and_blank_fills_the_rest():
    body = _label(SUKUN_FRAMES, SUKUN_REFERENCE, SUKUN_OFFSETS, cap=2)

    assert _rules(body) == ["agree", "agree"]
    assert body["terms"] == {
        "sub": [],
        "sukun": [[5, 2, SUKUN_ID]],
        "blank": [[2, 1, 0], [7, 1, 0]],
    }
    assert body["words"][0]["sites"] == [[NOON_SITE, "wasl_final", "labelled"]]
    assert body["words"][1]["sites"] == []


def test_a_cap_larger_than_the_gap_labels_the_whole_gap_sukun():
    body = _label(SUKUN_FRAMES, SUKUN_REFERENCE, SUKUN_OFFSETS, cap=5)

    assert body["terms"] == {"sub": [], "sukun": [[5, 3, SUKUN_ID]], "blank": [[2, 1, 0]]}


def test_a_smaller_cap_leaves_the_rest_of_the_gap_to_one_blank_run():
    body = _label(SUKUN_FRAMES, SUKUN_REFERENCE, SUKUN_OFFSETS, cap=1)

    assert body["terms"] == {"sub": [], "sukun": [[5, 1, SUKUN_ID]], "blank": [[2, 1, 0], [6, 2, 0]]}


def test_a_carrier_with_no_blank_frame_after_it_gets_no_label_at_all():
    # ن at 4 and ب at 5 touch: nothing to call sukun, so no blank label for the word either
    frames = ["_", B, "_", FATHA, N, B, DAMMA, "_"]

    body = _label(frames, SUKUN_REFERENCE, SUKUN_OFFSETS)

    assert body["words"][0]["sites"] == [[NOON_SITE, "wasl_final", "no_blank_frame"]]
    assert body["terms"] == NO_TERMS


def test_a_sukun_at_the_waqf_end_runs_its_gap_to_the_last_frame():
    #         0 1 2 3 4 5
    body = _label([B, FATHA, N, "_", "_", "_"], "بَن", (0, 3), cap=2)

    assert body["words"][0]["sites"] == [[2, "waqf_final", "labelled"]]
    assert body["terms"] == {"sub": [], "sukun": [[3, 2, SUKUN_ID]], "blank": [[5, 1, 0]]}


def test_a_geminate_first_half_is_a_site_that_is_never_labelled():
    body = _label([B, "_", B, FATHA], "ببَ", (0, 3))

    assert _rules(body) == ["agree"]
    assert body["words"][0]["sites"] == [[0, "geminate", "geminate"]]
    assert body["terms"] == NO_TERMS


def test_a_qalqala_carrier_is_left_to_the_teachers_qalqala_letter():
    body = _label([B, FATHA, "د", "ڇ", "_", "_", "_"], "بَدڇ", (0, 4))

    assert body["words"][0]["sites"] == [[2, "waqf_final", "qalqala_by_teacher"]]
    assert body["terms"] == NO_TERMS


def test_a_flipped_word_gets_no_sukun_labels():
    body = _label(SUKUN_FRAMES, SUKUN_REFERENCE, SUKUN_OFFSETS, flipped=[True, False])

    assert body["words"][0]["sites"] == [[NOON_SITE, "wasl_final", "flipped"]]
    assert body["terms"] == NO_TERMS


def test_a_word_that_does_not_agree_gets_no_sukun_labels_only_its_substitution():
    frames = ["_", B, "_", _mix(DAMMA, FATHA), N, "_", "_", "_", B, DAMMA, "_"]

    body = _label(frames, SUKUN_REFERENCE, SUKUN_OFFSETS)

    assert _rules(body) == ["unsure", "agree"]
    assert body["words"][0]["sites"] == [[NOON_SITE, "wasl_final", "word_not_agree"],
                                         [1, "sub", "labelled"]]
    assert body["terms"] == {"sub": [[3, 1, PHONEME_CHAR_TO_ID[FATHA]]], "sukun": [], "blank": []}


def test_a_haraka_heard_on_a_sukun_carrier_is_masked_not_trained():
    # the teacher hears ُ after the ن: a mushaf sukun heard as a vowel is the cell the PRD's
    # ceiling watches, so the labeller never writes it either way
    frames = [B, FATHA, N, {DAMMA: 0.9, N: 0.05}, "_", "_", B, DAMMA]

    body = _label(frames, SUKUN_REFERENCE, SUKUN_OFFSETS)

    assert _rules(body) == ["ineligible", "agree"]
    assert body["terms"] == NO_TERMS


def test_sukun_is_labelled_on_a_word_that_is_not_the_first_and_in_the_sukun_term_only():
    # the same ن site, now in the second word: indexes and frames follow the word
    frames = [B, FATHA, "_", B, FATHA, N, "_", "_", "_"]

    body = _label(frames, "بَبَن", (0, 2, 5), cap=2)

    assert _rules(body) == ["agree", "agree"]
    assert body["words"][1]["sites"] == [[4, "waqf_final", "labelled"]]
    assert body["terms"]["sukun"] == [[6, 2, SUKUN_ID]]
    assert body["terms"]["sub"] == []


def test_class_43_comes_only_from_the_sukun_rule():
    bodies = [
        _label(AGREEING, TWO_WORDS, TWO_OFFSETS),
        _label(_first_word_heard(_mix(DAMMA, FATHA)), TWO_WORDS, TWO_OFFSETS),
        _label(SUKUN_FRAMES, SUKUN_REFERENCE, SUKUN_OFFSETS),
    ]

    for body in bodies:
        for term, runs in body["terms"].items():
            assert all((class_id == SUKUN_ID) == (term == "sukun") for _, _, class_id in runs)


# --- the input conventions -----------------------------------------------------------------------


def test_a_realized_reference_with_spaces_is_labelled_and_its_indexes_count_the_spaces():
    # "بَ نُ": the space belongs to word 0's span, so ن is index 3 and ُ index 4
    frames = ["_", B, FATHA, "_", N, _mix(FATHA, DAMMA), "_"]

    body = _label(frames, "بَ نُ", (0, 3, 5))

    assert _rules(body) == ["agree", "unsure"]
    assert body["words"][1]["ops"] == [["sub_haraka", 4, DAMMA, FATHA]]
    assert body["terms"]["sub"] == [[5, 1, PHONEME_CHAR_TO_ID[DAMMA]]]


def test_student_posteriors_with_a_sukun_column_label_like_the_base_teachers():
    base = _label(SUKUN_FRAMES, SUKUN_REFERENCE, SUKUN_OFFSETS)

    student = _label(SUKUN_FRAMES, SUKUN_REFERENCE, SUKUN_OFFSETS, classes=NUM_STUDENT_CLASSES)

    assert student["terms"] == base["terms"]
    assert _rules(student) == _rules(base)


# --- skipped, never an abort ------------------------------------------------------------------------


def test_too_few_frames_for_the_reference_skips_the_item():
    body = _label([B, FATHA], TWO_WORDS, TWO_OFFSETS)

    assert (body["status"], body["skip_reason"]) == ("skipped", "too_few_frames")
    assert (body["frames"], body["words"], body["terms"]) == (2, [], NO_TERMS)


def test_a_word_with_no_reference_label_skips_the_item():
    # the middle "word" is a lone space
    body = _label(AGREEING, "بَ نُ", (0, 2, 3, 5))

    assert (body["status"], body["skip_reason"]) == ("skipped", "no_reference_label")
    assert body["terms"] == NO_TERMS


def test_a_sukun_character_in_the_reference_skips_the_item():
    body = _label(AGREEING, "بَن" + SUKUN_CHAR + "ُ", (0, 2, 5))

    assert (body["status"], body["skip_reason"]) == ("skipped", "sukun_char_in_reference")
    assert body["terms"] == NO_TERMS


def test_every_skip_reason_the_engine_gives_is_a_declared_one():
    from training import tlog_labels

    bodies = [
        _label([B, FATHA], TWO_WORDS, TWO_OFFSETS),
        _label(AGREEING, "بَ نُ", (0, 2, 3, 5)),
        _label(AGREEING, "بَن" + SUKUN_CHAR + "ُ", (0, 2, 5)),
    ]

    assert {body["skip_reason"] for body in bodies} <= set(tlog_labels.SKIP_REASONS)


# --- regressions: a sukun site belongs to its word's character span (selfcheck r1 S1.1) ------


def test_a_site_survives_leading_blank_frames():
    # three lead-in blanks push word 0's frame span to 3-7, past the site's character index
    body = _label(["_", "_", "_"] + SUKUN_FRAMES, SUKUN_REFERENCE, SUKUN_OFFSETS)

    assert body["words"][0]["sites"] == [[NOON_SITE, "wasl_final", "labelled"]]
    assert body["terms"] == {"sub": [], "sukun": [[8, 2, SUKUN_ID]],
                             "blank": [[5, 1, 0], [10, 1, 0]]}


def test_a_site_is_reported_under_the_word_that_owns_its_character():
    # word 0 sits at frames 3-4, so its frame span also holds the ن character index (3) that
    # belongs to word 1; the site must follow the character, not the frame
    body = _label(["_", "_", "_", Q, FATHA, N, "_", "_", "_"], "قَ ن", (0, 2, 4))

    assert body["words"][0]["sites"] == []
    assert body["words"][1]["sites"] == [[3, "waqf_final", "labelled"]]
    assert body["terms"] == {"sub": [], "sukun": [[6, 2, SUKUN_ID]], "blank": [[8, 1, 0]]}


def test_a_labelled_body_validates_as_a_record():
    from training import tlog_labels

    body = _label(["_", "_", "_", Q, FATHA, N, "_", "_", "_"], "قَ ن", (0, 2, 4))

    record = tlog_labels.make_record(
        {"split": "clean", "shard_file": "s", "row": 1}, "ab" * 32, body,
        reference="قَ ن", offsets=[0, 2, 4], pauses=[],
        span={"surah": 1, "from": "1:1", "to": "1:2"}, samples=9 * 640)
    tlog_labels.validate_record(record)


def test_a_zero_cap_labels_no_sukun_and_reports_the_site_unlabelled():
    body = _label(SUKUN_FRAMES, SUKUN_REFERENCE, SUKUN_OFFSETS, cap=0)

    assert body["words"][0]["sites"] == [[NOON_SITE, "wasl_final", "no_blank_frame"]]
    assert body["terms"] == NO_TERMS


# --- regressions: gap insertions and alignment boundaries (reviewer r1 R1.1, R1.4) ---------


def test_an_inserted_haraka_after_the_last_label_masks_the_word():
    # the teacher hears ُ inside the gap after ن, where word 0's Viterbi span ends; the sukun
    # rule must not read that gap as silence
    frames = [B, FATHA, N, _mix(DAMMA, "_", heard_mass=0.90, reference_mass=0.09),
              "_", "_", B, DAMMA]

    body = _label(frames, SUKUN_REFERENCE, SUKUN_OFFSETS)

    assert _rules(body) == ["ineligible", "agree"]
    assert body["words"][0]["ops"] == [["other", 3, "", DAMMA]]
    assert body["terms"] == NO_TERMS


def test_no_frames_at_all_skips_as_too_few_frames():
    posteriors = np.zeros((0, NUM_PHONEME_CLASSES))
    body = tl.label_item(posteriors, "بَ", (0, 2), unsure_margin=TAU, flipped=[False],
                         max_sukun_frames=CAP,
                         agreed_classes=tf.agreed_classes(0, [(0, posteriors)]))

    assert (body["status"], body["skip_reason"]) == ("skipped", "too_few_frames")
    assert (body["frames"], body["words"], body["terms"]) == (0, [], NO_TERMS)


def test_nonfinite_posteriors_skip_as_nonfinite_margin():
    # the whole-clip guard skips before any window agreement is read, so the shape is all it needs
    posteriors = np.full((4, NUM_PHONEME_CLASSES), np.nan)
    body = tl.label_item(posteriors, "بَ", (0, 2), unsure_margin=TAU, flipped=[False],
                         max_sukun_frames=CAP, agreed_classes=np.zeros(4, dtype=np.int64))

    assert (body["status"], body["skip_reason"]) == ("skipped", "nonfinite_margin")
    assert (body["frames"], body["words"], body["terms"]) == (4, [], NO_TERMS)


def test_sparse_posteriors_with_negative_infinity_are_labelled():
    # -inf is the correct log-probability of an impossible class, not a numerical failure
    posteriors = np.full((6, NUM_PHONEME_CLASSES), -np.inf)
    for frame, char in enumerate([B, FATHA, N, "_", "_", "_"]):
        posteriors[frame, _id(char)] = 0.0

    body = tl.label_item(posteriors, "بَن", (0, 3), unsure_margin=TAU,
                         flipped=[False], max_sukun_frames=CAP,
                         agreed_classes=tf.agreed_classes(6, [(0, posteriors)]))

    assert (body["status"], body["skip_reason"]) == ("labelled", None)
    assert _rules(body) == ["agree"]
    assert body["terms"] == {"sub": [], "sukun": [[3, 2, SUKUN_ID]], "blank": [[5, 1, 0]]}


def test_every_sub_class_the_engine_can_write_is_a_declared_sub_class():
    from tadabur.phoneme_sifat import soft_pair_contrasts
    from tadabur.phoneme_vocab import STUDENT_CHAR_TO_ID
    from training.tashkeel_eval import SHORT_VOWELS
    from training.tlog_labels import _SUB_IDS

    chars = set(SHORT_VOWELS) | {
        char for contrast in soft_pair_contrasts() for char in contrast.split("↔")
    }

    assert {STUDENT_CHAR_TO_ID[char] for char in chars} == _SUB_IDS
