"""Canonical 43-class Muaalem teacher phoneme vocabulary and CTC greedy decode.

This is the teacher phoneme head's output vocabulary — the single source of truth
shared by three places that must agree exactly on ids 0-42:

1. The upstream model ``obadx/muaalem-model-v3_2`` (its ``vocab.json`` ``phonemes``
   level, and ``config.level_to_vocab_size["phonemes"] == 43``).
2. Muraja's on-device ``PhonemeVocabulary`` / ``phonemeMap`` (Swift), which mirrors
   the model's ids 0-42 and appends the student's sukun as class 43, so decoded ids
   map to the same characters the scorer expects.
3. This repo's Tadabur filter, which decodes the model's phoneme logits into the
   character strings the ported ``.balanced`` scorer (``tadabur.normalization`` /
   ``tadabur.scorer``) compares against the ``quran-transcript`` reference.

If any of these drift, the fine-tune labels or the on-device decode would be
silently corrupted. The authoritative reference is a committed Muraja snapshot
(``fixtures/muraja_phoneme_vocabulary.json``, exported from Muraja's Swift
``PhonemeVocabulary``, now its 44-class head); ``test_phoneme_vocab.py`` asserts *both*
this constant and the live model (1) equal the snapshot's ids 0-42, and
``test_phoneme_vocab_student.py`` asserts the whole student head equals it — so this
constant and the model can no longer silently agree while drifting from Muraja.

Index ``0`` (``[PAD]``) is the CTC blank (``config.pad_token_id == 0``); greedy
decode collapses repeats and drops it.

The teacher vocabulary above is 43 classes. The student (``h448`` and descendants)
has 44: the same ids 0-42 plus ``SUKUN_CHAR`` as class 43. Its logits are scored by
folding back into the teacher space (``fold_to_teacher``) and decoding in two steps
(``two_step_decode``) — argmax on the fold, so letters and haraka are exactly what a
43-class decode gives, with sukun emitted only on frames the fold calls blank and
only above a gate threshold.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np

from tadabur.normalization import TAJWEED_EQUIVALENTS

# CTC blank == pad token. Collapsed away during greedy decode; never emitted.
PHONEME_PAD_ID = 0
PAD_TOKEN = "[PAD]"

# The 43 phoneme classes ordered by class id (index == id). Kept in lockstep with
# Muraja's on-device ``PhonemeVocabulary`` (asserted by test against the committed
# ``fixtures/muraja_phoneme_vocabulary.json`` snapshot and the live model); do not
# reorder or edit — the ids are the model's output classes. Includes the 29 Arabic
# consonants (with ``ٲ``/``ا``), the three short-vowel tashkeel (``َ ُ ِ``), the
# madd/tajweed markers, and the ghunna variants (``۾``/``ں``) the normalizer folds.
PHONEME_ID_TO_CHAR: tuple[str, ...] = (
    PAD_TOKEN,  # 0  CTC blank
    "\u0621",   # 1  ء
    "\u0628",   # 2  ب
    "\u062A",   # 3  ت
    "\u062B",   # 4  ث
    "\u062C",   # 5  ج
    "\u062D",   # 6  ح
    "\u062E",   # 7  خ
    "\u062F",   # 8  د
    "\u0630",   # 9  ذ
    "\u0631",   # 10 ر
    "\u0632",   # 11 ز
    "\u0633",   # 12 س
    "\u0634",   # 13 ش
    "\u0635",   # 14 ص
    "\u0636",   # 15 ض
    "\u0637",   # 16 ط
    "\u0638",   # 17 ظ
    "\u0639",   # 18 ع
    "\u063A",   # 19 غ
    "\u0641",   # 20 ف
    "\u0642",   # 21 ق
    "\u0643",   # 22 ك
    "\u0644",   # 23 ل
    "\u0645",   # 24 م
    "\u0646",   # 25 ن
    "\u0647",   # 26 ه
    "\u0648",   # 27 و
    "\u064A",   # 28 ي
    "\u0627",   # 29 ا
    "\u06E6",   # 30 ۦ  small yaa
    "\u06E5",   # 31 ۥ  small waw
    "\u064E",   # 32 َ   fatha
    "\u064F",   # 33 ُ   damma
    "\u0650",   # 34 ِ   kasra
    "\u06EA",   # 35 ۪   empty centre low stop
    "\u0640",   # 36 ـ   tatweel
    "\u0672",   # 37 ٲ   alef with wavy hamza above
    "\u0687",   # 38 ڇ
    "\u06BA",   # 39 ں   ghunna noon
    "\u06FE",   # 40 ۾   ghunna meem
    "\u06DC",   # 41 ۜ   small high seen
    "\u0619",   # 42 ؙ   small damma
)

NUM_PHONEME_CLASSES = len(PHONEME_ID_TO_CHAR)

# char -> id, the exact mapping the model's ``vocab.json`` ``phonemes`` level holds.
PHONEME_CHAR_TO_ID: dict[str, int] = {
    char: idx for idx, char in enumerate(PHONEME_ID_TO_CHAR)
}

# The student's one extra class: sukun, appended so ids 0-42 stay identical.
SUKUN_CHAR = "\u0652"  # ْ
SUKUN_ID = len(PHONEME_ID_TO_CHAR)
STUDENT_ID_TO_CHAR: tuple[str, ...] = (*PHONEME_ID_TO_CHAR, SUKUN_CHAR)
NUM_STUDENT_CLASSES = len(STUDENT_ID_TO_CHAR)
STUDENT_CHAR_TO_ID: dict[str, int] = {
    char: idx for idx, char in enumerate(STUDENT_ID_TO_CHAR)
}

# The grading fold's merges, as (source, target) ids, derived from the one table the
# ``.balanced`` scorer folds with — so the fold cannot silently diverge from it.
_GRADING_EQUIVALENT_IDS: tuple[tuple[int, int], ...] = tuple(
    (PHONEME_CHAR_TO_ID[source], PHONEME_CHAR_TO_ID[target])
    for source, target in sorted(TAJWEED_EQUIVALENTS.items())
)

#: The same merges in text space (``ں→ن``, ``۾→م``), derived from the id pairs: a reference is
#: folded with this map and its posteriors with the pairs above, so the two cannot disagree.
GRADING_EQUIVALENTS: dict[str, str] = {
    PHONEME_ID_TO_CHAR[source]: PHONEME_ID_TO_CHAR[target]
    for source, target in _GRADING_EQUIVALENT_IDS
}


def _collapse_ctc(class_ids: Iterable[int], id_to_char: tuple[str, ...]) -> str:
    """Collapse consecutive identical ids, drop the blank, map the rest to characters."""
    decoded: list[str] = []
    previous: int | None = None
    for class_id in class_ids:
        if class_id != previous:
            previous = class_id
            if class_id != PHONEME_PAD_ID:
                decoded.append(id_to_char[class_id])
    return "".join(decoded)


def greedy_ctc_decode(class_ids: Sequence[int]) -> str:
    """Collapse a per-frame class-id sequence into a phoneme string.

    Standard CTC greedy decode: collapse consecutive identical ids, then drop the
    blank (``PHONEME_PAD_ID``), and map the survivors to their phoneme characters.
    Input is one frame-argmax id per timestep (already argmaxed over the 43 logits).
    """
    return _collapse_ctc(class_ids, PHONEME_ID_TO_CHAR)


def _log_softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=-1, keepdims=True)
    with np.errstate(divide="ignore"):
        return shifted - np.log(np.exp(shifted).sum(axis=-1, keepdims=True))


def _check_student_logits(logits: np.ndarray) -> None:
    """Reject anything but ``[T, 44]``; a batched layout would otherwise decode nonsense."""
    if logits.ndim != 2 or logits.shape[-1] != NUM_STUDENT_CLASSES:
        raise ValueError(
            f"student logits must be [T, {NUM_STUDENT_CLASSES}], got {logits.shape}"
        )


def fold_to_teacher(logits: np.ndarray) -> np.ndarray:
    """Fold student logits ``[T, 44]`` into the 43-class teacher space.

    Applies ``log_softmax`` over the 44 student classes and adds sukun's mass to the
    blank (log-sum-exp), so column 0 is "blank or sukun" and columns 1-42 are the
    teacher's letters and haraka unchanged. Returns log-probabilities ``[T, 43]``;
    the input is not modified.
    """
    _check_student_logits(logits)
    log_probs = _log_softmax(logits)
    blank = np.logaddexp(log_probs[:, PHONEME_PAD_ID], log_probs[:, SUKUN_ID])
    return np.concatenate(
        [blank[:, None], log_probs[:, 1:NUM_PHONEME_CLASSES]], axis=-1
    )


def fold_for_grading(logits: np.ndarray) -> np.ndarray:
    """Like ``fold_to_teacher``, but also merges the ghunna variants the scorer folds.

    ``ں`` mass joins ``ن`` and ``۾`` mass joins ``م``; the source columns stay in place
    (so ids remain stable) but hold no mass (``-inf``). Shape stays ``[T, 43]``.
    """
    _check_student_logits(logits)
    return fold_to_grading(logits)


def fold_to_grading(log_posteriors: np.ndarray) -> np.ndarray:
    """Fold base ``[T, 43]`` or student ``[T, 44]`` logits/log-posteriors into the grading space.

    The grading fold the dial and the scorers share: sukun's mass joins the blank (student
    only — the base has no sukun class) and the ghunna variants join their base letters. A
    43-class input is taken as the teacher's own output and merged without a student fold, so
    the same reference reads the same on either teacher. Returns log-probabilities ``[T, 43]``;
    the input is not modified.
    """
    log_posteriors = np.asarray(log_posteriors, dtype=np.float64)
    if log_posteriors.ndim != 2 or log_posteriors.shape[-1] not in (
        NUM_PHONEME_CLASSES, NUM_STUDENT_CLASSES
    ):
        raise ValueError(
            f"log-posteriors must be [T, {NUM_PHONEME_CLASSES}] or [T, {NUM_STUDENT_CLASSES}], "
            f"got {log_posteriors.shape}"
        )
    graded = (
        fold_to_teacher(log_posteriors)
        if log_posteriors.shape[-1] == NUM_STUDENT_CLASSES
        else _log_softmax(log_posteriors)
    )
    for source, target in _GRADING_EQUIVALENT_IDS:
        graded[:, target] = np.logaddexp(graded[:, target], graded[:, source])
        graded[:, source] = -np.inf
    return graded


def _sukun_gate(logits: np.ndarray) -> np.ndarray:
    """Per-frame ``sigmoid(z_sukun - z_blank)``, computed without overflow.

    Softmax-invariant, so raw logits, logits shifted by a constant, and log-probs all
    give the same gate.
    """
    difference = logits[:, SUKUN_ID] - logits[:, PHONEME_PAD_ID]
    shrink = np.exp(-np.abs(difference))
    return np.where(difference >= 0.0, 1.0, shrink) / (1.0 + shrink)


#: A sukun gate threshold that never promotes a frame: the gate is at most 1.0 and
#: promotion is strict (``> tau_s``), so this reads every frame as the fold's argmax does.
FOLD_ONLY_TAU_S = 1.0


def student_frame_ids(logits: np.ndarray, *, tau_s: float) -> np.ndarray:
    """Per-frame student class ids for ``[T, 44]`` logits.

    The argmax is taken on ``fold_to_teacher``, so a frame's id is the teacher's
    argmax everywhere. Where that argmax is blank and the sukun gate exceeds
    ``tau_s``, the frame becomes ``SUKUN_ID`` instead.
    """
    teacher_ids = fold_to_teacher(logits).argmax(axis=-1)
    frame_ids = teacher_ids.copy()
    promote = (teacher_ids == PHONEME_PAD_ID) & (_sukun_gate(logits) > tau_s)
    frame_ids[promote] = SUKUN_ID
    return frame_ids


def frame_id_streams(
    logits: np.ndarray, *, tau_s: float, reported: Sequence[float] = ()
) -> dict:
    """Every per-frame id stream one ``[T, 44]`` logits row is read at.

    Returns ``{"primary", "reported", "stripped"}``: the two-step decode at ``tau_s``,
    the decode at each threshold in ``reported`` (keyed by threshold), and the primary
    with every sukun frame read as blank -- the 43-class decode, derived from the primary
    rather than decoded again at ``FOLD_ONLY_TAU_S``.
    """
    _check_student_logits(logits)
    primary = student_frame_ids(logits, tau_s=tau_s)
    return {
        "primary": primary,
        "reported": {tau: student_frame_ids(logits, tau_s=tau) for tau in reported},
        "stripped": np.where(primary == SUKUN_ID, PHONEME_PAD_ID, primary),
    }


def student_ctc_decode(class_ids: Sequence[int]) -> str:
    """Collapse student-space frame ids (0-43) into a phoneme string."""
    return _collapse_ctc(class_ids, STUDENT_ID_TO_CHAR)


def two_step_decode(logits: np.ndarray, *, tau_s: float) -> str:
    """Decode ``[T, 44]`` student logits to a phoneme string.

    Letters and haraka are exactly a 43-class greedy decode of the teacher fold;
    sukun appears only where that fold calls the frame blank and the gate clears
    ``tau_s``. ``tau_s`` is required: each arm's sukun rate is an explicit choice.
    """
    return student_ctc_decode(student_frame_ids(logits, tau_s=tau_s))

