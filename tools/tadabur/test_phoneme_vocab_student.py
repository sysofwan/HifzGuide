"""Tests for the student's 44-class vocabulary, the posterior folds and the two-step decode.

The student (``h448`` and its descendants) gains class 43 = sukun (U+0652); the teacher stays at 43
and Muraja's snapshot is the student's 44. Everything here is on synthetic logits ``[T, 44]``,
never a model.

The contract these tests pin (PRD #333, issue #336):

- The student vocabulary is Muraja's 44-class snapshot exactly; the sukun is class 43.
- ``fold_to_teacher`` is ``log_softmax`` over 44 classes, with sukun's mass added to blank.
- ``fold_for_grading`` additionally merges ں into ن and ۾ into م, keeping shape 43.
- The two-step decode takes the argmax on the *teacher fold*, so letters and haraka equal a
  43-class decode; only where blank wins does sukun appear, and only above ``tau_s``.

``test_phoneme_vocab.py`` keeps guarding the 43-class path and is not touched.
"""

from __future__ import annotations

import numpy as np
import pytest

from tadabur.muraja_phoneme_snapshot import load_muraja_phoneme_snapshot
from tadabur.phoneme_vocab import (
    NUM_PHONEME_CLASSES,
    NUM_STUDENT_CLASSES,
    PHONEME_CHAR_TO_ID,
    PHONEME_ID_TO_CHAR,
    PHONEME_PAD_ID,
    STUDENT_CHAR_TO_ID,
    STUDENT_ID_TO_CHAR,
    SUKUN_CHAR,
    SUKUN_ID,
    fold_for_grading,
    fold_to_teacher,
    greedy_ctc_decode,
    student_frame_ids,
    two_step_decode,
)

BLANK = PHONEME_PAD_ID
BAA = PHONEME_CHAR_TO_ID["ب"]          # ب
SEEN = PHONEME_CHAR_TO_ID["س"]         # س
MEEM = PHONEME_CHAR_TO_ID["م"]         # م
NOON = PHONEME_CHAR_TO_ID["ن"]         # ن
GHUNNA_NOON = PHONEME_CHAR_TO_ID["ں"]  # ں
GHUNNA_MEEM = PHONEME_CHAR_TO_ID["۾"]  # ۾
FATHA = PHONEME_CHAR_TO_ID["َ"]        # َ

# A logit low enough that a class never competes unless a test raises it.
FLOOR = -20.0


def _frames(*rows: dict[int, float]) -> np.ndarray:
    """Logits ``[T, 44]``: every class at ``FLOOR`` except the ones each row names."""
    logits = np.full((len(rows), NUM_STUDENT_CLASSES), FLOOR, dtype=np.float64)
    for frame, row in enumerate(rows):
        for class_id, value in row.items():
            logits[frame, class_id] = value
    return logits


def _log_softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=-1, keepdims=True)
    return shifted - np.log(np.exp(shifted).sum(axis=-1, keepdims=True))


def _random_logits(seed: int, frames: int = 400) -> np.ndarray:
    """Peaky random logits: most frames blank-ish, some letters, some sukun, some mush."""
    rng = np.random.default_rng(seed)
    logits = rng.normal(0.0, 2.0, size=(frames, NUM_STUDENT_CLASSES))
    logits[:, BLANK] += rng.choice([0.0, 4.0], size=frames)
    logits[:, SUKUN_ID] += rng.choice([0.0, 3.0], size=frames)
    return logits


def _matches_muraja(student_id_to_char: tuple[str, ...]) -> bool:
    """The whole student vocabulary equals Muraja's 44-class snapshot, blank and sukun included."""
    muraja = load_muraja_phoneme_snapshot()
    emittable = {char: idx for idx, char in enumerate(student_id_to_char) if idx}
    return (
        len(student_id_to_char) == muraja.vocab_size
        and student_id_to_char[muraja.blank_id] == PHONEME_ID_TO_CHAR[muraja.blank_id]
        and emittable == muraja.char_to_id
    )


# --- the vocabulary --------------------------------------------------------------------


def test_student_vocab_is_the_teacher_vocab_plus_sukun_at_43():
    assert SUKUN_CHAR == "ْ"
    assert SUKUN_ID == 43
    assert NUM_STUDENT_CLASSES == 44
    assert STUDENT_ID_TO_CHAR == PHONEME_ID_TO_CHAR + (SUKUN_CHAR,)


def test_student_vocab_is_contiguous_and_bijective():
    assert len(STUDENT_ID_TO_CHAR) == 44
    assert len(STUDENT_CHAR_TO_ID) == 44
    assert set(STUDENT_CHAR_TO_ID.values()) == set(range(44))
    for idx, char in enumerate(STUDENT_ID_TO_CHAR):
        assert STUDENT_CHAR_TO_ID[char] == idx


def test_teacher_vocab_stays_43_classes():
    """The 43-class names every existing caller reads must not widen."""
    assert NUM_PHONEME_CLASSES == 43
    assert len(PHONEME_ID_TO_CHAR) == 43
    assert SUKUN_CHAR not in PHONEME_CHAR_TO_ID


def test_student_classes_equal_the_muraja_snapshot():
    """Muraja's snapshot is the 44-class head: ids 0-42 as before, sukun at 43."""
    assert _matches_muraja(STUDENT_ID_TO_CHAR)


def test_snapshot_comparison_fails_when_a_student_class_drifts():
    """The guard above must bite: swap two ids below 43 and it has to report drift."""
    drifted = list(STUDENT_ID_TO_CHAR)
    drifted[BAA], drifted[SEEN] = drifted[SEEN], drifted[BAA]
    assert not _matches_muraja(tuple(drifted))


def test_snapshot_comparison_fails_when_the_sukun_class_is_missing_or_moved():
    assert not _matches_muraja(STUDENT_ID_TO_CHAR[:43])
    moved = list(STUDENT_ID_TO_CHAR)
    moved[SUKUN_ID], moved[BAA] = moved[BAA], moved[SUKUN_ID]
    assert not _matches_muraja(tuple(moved))


# --- the folds -------------------------------------------------------------------------


def test_fold_to_teacher_adds_sukun_mass_to_blank():
    logits = _random_logits(seed=1)
    probs = np.exp(_log_softmax(logits))

    folded = fold_to_teacher(logits)

    assert folded.shape == (len(logits), NUM_PHONEME_CLASSES)
    np.testing.assert_allclose(np.exp(folded[:, BLANK]), probs[:, BLANK] + probs[:, SUKUN_ID])
    np.testing.assert_allclose(
        np.exp(folded[:, 1:]), probs[:, 1:NUM_PHONEME_CLASSES], rtol=1e-9, atol=1e-12
    )


def test_fold_to_teacher_returns_normalised_log_probs():
    folded = fold_to_teacher(_random_logits(seed=2))
    np.testing.assert_allclose(np.exp(folded).sum(axis=-1), 1.0)


def test_fold_to_teacher_without_sukun_is_the_43_class_log_softmax():
    """A student that never says sukun folds to exactly what a 43-class head would give."""
    logits = _random_logits(seed=3)
    logits[:, SUKUN_ID] = -np.inf

    np.testing.assert_allclose(
        fold_to_teacher(logits), _log_softmax(logits[:, :NUM_PHONEME_CLASSES])
    )


def test_fold_to_teacher_leaves_its_input_alone():
    logits = _random_logits(seed=4)
    before = logits.copy()
    fold_to_teacher(logits)
    np.testing.assert_array_equal(logits, before)


def test_fold_for_grading_merges_ghunna_variants_into_their_base_letters():
    logits = _random_logits(seed=5)
    probs = np.exp(_log_softmax(logits))

    graded = fold_for_grading(logits)

    assert graded.shape == (len(logits), NUM_PHONEME_CLASSES)
    np.testing.assert_allclose(
        np.exp(graded[:, NOON]), probs[:, NOON] + probs[:, GHUNNA_NOON]
    )
    np.testing.assert_allclose(
        np.exp(graded[:, MEEM]), probs[:, MEEM] + probs[:, GHUNNA_MEEM]
    )
    # The ghunna columns stay in place (ids are stable) but carry no mass.
    assert np.all(graded[:, GHUNNA_NOON] == -np.inf)
    assert np.all(graded[:, GHUNNA_MEEM] == -np.inf)


def test_fold_for_grading_is_the_teacher_fold_everywhere_else():
    logits = _random_logits(seed=6)
    teacher = fold_to_teacher(logits)
    graded = fold_for_grading(logits)

    untouched = [
        c
        for c in range(NUM_PHONEME_CLASSES)
        if c not in (NOON, MEEM, GHUNNA_NOON, GHUNNA_MEEM)
    ]
    np.testing.assert_allclose(graded[:, untouched], teacher[:, untouched])
    np.testing.assert_allclose(np.exp(graded).sum(axis=-1), 1.0)


# --- the two-step decode ---------------------------------------------------------------


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("tau_s", [0.1, 0.5, 0.9])
def test_two_step_decode_equals_the_43_class_decode_for_letters_and_haraka(seed, tau_s):
    logits = _random_logits(seed)

    teacher_ids = fold_to_teacher(logits).argmax(axis=-1)
    two_step = two_step_decode(logits, tau_s=tau_s)

    assert two_step.replace(SUKUN_CHAR, "") == greedy_ctc_decode(teacher_ids)


@pytest.mark.parametrize("tau_s", [0.1, 0.5, 0.9])
def test_frame_ids_differ_from_the_teacher_argmax_only_by_sukun_on_blank_frames(tau_s):
    logits = _random_logits(seed=7)

    teacher_ids = fold_to_teacher(logits).argmax(axis=-1)
    ids = student_frame_ids(logits, tau_s=tau_s)

    assert ids.shape == teacher_ids.shape
    np.testing.assert_array_equal(np.where(ids == SUKUN_ID, BLANK, ids), teacher_ids)
    assert np.all(teacher_ids[ids == SUKUN_ID] == BLANK)


def test_a_lower_tau_s_only_ever_adds_sukun_frames():
    logits = _random_logits(seed=8)

    strict = student_frame_ids(logits, tau_s=0.9) == SUKUN_ID
    lenient = student_frame_ids(logits, tau_s=0.1) == SUKUN_ID

    assert strict.sum() < lenient.sum()
    assert np.all(lenient[strict])


def test_sukun_is_emitted_on_a_blank_frame_whose_gate_exceeds_tau_s():
    # gate = sigmoid(3 - 0) = 0.953
    logits = _frames({BLANK: 0.0, SUKUN_ID: 3.0})

    assert student_frame_ids(logits, tau_s=0.9).tolist() == [SUKUN_ID]
    assert student_frame_ids(logits, tau_s=0.96).tolist() == [BLANK]


def test_sukun_is_not_emitted_when_the_gate_equals_tau_s():
    # z_sukun == z_blank: the gate is exactly sigmoid(0) == 0.5, and the rule is strict.
    logits = _frames({BLANK: 1.0, SUKUN_ID: 1.0})

    assert student_frame_ids(logits, tau_s=0.5).tolist() == [BLANK]
    assert student_frame_ids(logits, tau_s=0.49).tolist() == [SUKUN_ID]


def test_sukun_is_never_emitted_where_a_letter_wins_the_folded_argmax():
    # Sukun is loud (gate sigmoid(9) ~ 1) but the letter still beats blank + sukun:
    # logaddexp(0, 9) = 9.0001 < 10.
    logits = _frames({BAA: 10.0, BLANK: 0.0, SUKUN_ID: 9.0})

    assert student_frame_ids(logits, tau_s=0.1).tolist() == [BAA]


def test_sukun_is_emitted_where_it_alone_carries_the_blank_side():
    # Sukun is the raw argmax, yet the folded argmax is blank, so the gate decides.
    logits = _frames({SUKUN_ID: 5.0, BLANK: 0.0, BAA: -3.0})

    assert student_frame_ids(logits, tau_s=0.9).tolist() == [SUKUN_ID]


def test_two_step_decode_writes_sukun_between_letters():
    logits = _frames(
        {BAA: 8.0},
        {BLANK: 0.0, SUKUN_ID: 4.0},
        {BLANK: 0.0, SUKUN_ID: 4.0},  # a sukun run collapses to one mark
        {SEEN: 8.0},
        {FATHA: 8.0},
    )

    assert two_step_decode(logits, tau_s=0.9) == "بْسَ"  # بْسَ


def test_two_step_decode_keeps_a_repeated_letter_split_by_a_sukun_frame():
    # ب, then a blank frame the gate promotes to sukun, then ب again: two letters.
    logits = _frames({BAA: 8.0}, {BLANK: 0.0, SUKUN_ID: 4.0}, {BAA: 8.0})

    assert two_step_decode(logits, tau_s=0.9) == "بْب"
    # Gate closed: the same blank frame separates the repeat, as in a 43-class decode.
    assert two_step_decode(logits, tau_s=0.99) == "بب"


def test_two_step_decode_collapses_a_repeated_letter_with_no_blank_between():
    logits = _frames({BAA: 8.0}, {BAA: 8.0}, {BLANK: 8.0})

    assert two_step_decode(logits, tau_s=0.5) == "ب"


def test_two_step_decode_of_no_frames_is_empty():
    assert two_step_decode(np.empty((0, NUM_STUDENT_CLASSES)), tau_s=0.5) == ""


def test_tau_s_is_a_required_keyword():
    logits = _frames({BLANK: 0.0})

    with pytest.raises(TypeError):
        two_step_decode(logits)  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        student_frame_ids(logits)  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        two_step_decode(logits, 0.5)  # type: ignore[misc]
