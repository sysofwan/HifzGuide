"""The per-word tlog labeller (#342): forced alignment of a clip's reference on teacher posteriors.

PRD #333's S3 aligns one identified clip's realized reference to the base teacher's
posteriors, gives every word one rule, and returns the ``tlog-labels/1`` record body
(:mod:`training.tlog_labels` stores it). The engine is pure numpy and synthetic-testable:
``log_posteriors`` is ``[T, 43]`` or ``[T, 44]`` and is read through the #338 grading fold,
exactly like :func:`training.confidence_dial.word_margins`, whose whole-item Viterbi alignment
and margin this module reuses so label placement cannot drift from the confidence signal.

Rules per word, from the grading fold's free decode of the word's frames against its reference
ids (``unsure_margin`` is tau, read only on a deviation):

* ``agree`` -- the decode spells the reference. KL only, plus the sukun term.
* ``ineligible`` -- any ``other`` op (a consonant substitution outside the soft pairs, a
  consonant deletion, an insertion). Masked out of the hard loss.
* ``omitted`` -- its only ops are ``omit_haraka``. Counted, never labelled: the owner's
  omission rule (ADR 0014 §5) is global.
* ``unsure`` -- eligible ops with a substitution, margin ``<= tau`` or flipped. The ``sub``
  term goes on each ``sub_*`` reference label's Viterbi frames, toward the reference character.
* ``confident`` -- the same eligible ops but margin ``> tau`` and not flipped. Masked.

The ``sukun`` term is written for each :func:`tadabur.sukun_reference.sukun_sites` site of an
``agree``, unflipped word: the first ``max_sukun_frames`` blank-argmax frames of the gap
strictly between the carrier's last Viterbi frame and the next reference label's first frame
(the clip's end when none follows). The word's other blank-argmax frames, and the rest of
those gaps, take the ``blank`` term -- but only if the word got at least one sukun frame.
Geminate sites and a carrier whose teacher letter is the qalqala ``ڇ`` are skipped and counted.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from tadabur.phoneme_sifat import soft_pair_contrast
from tadabur.phoneme_vocab import (
    PHONEME_ID_TO_CHAR,
    PHONEME_PAD_ID,
    STUDENT_CHAR_TO_ID,
    SUKUN_CHAR,
    SUKUN_ID,
    fold_to_grading,
)
from tadabur.sukun_reference import GEMINATE, QALQALA, SukunSite, sukun_sites
from training.confidence_dial import (
    reference_label_positions,
    viterbi_label_spans,
    word_char_spans,
    word_margins_from_spans,
    word_spans,
)
from training.tashkeel_eval import SHORT_VOWELS

AGREE = "agree"
INELIGIBLE = "ineligible"
OMITTED = "omitted"
UNSURE = "unsure"
CONFIDENT = "confident"
RULES = (AGREE, INELIGIBLE, OMITTED, UNSURE, CONFIDENT)

SUB_OPS = frozenset({"sub_haraka", "sub_soft"})
ELIGIBLE_OPS = SUB_OPS | {"omit_haraka"}

#: Reasons an item is written but not labelled (the label set stays total over its rows).
SKIP_REASONS = (
    "phonetizer_fallback",
    "no_reference_label",
    "too_few_frames",
    "nonfinite_margin",
    "not_identified",
    "sukun_char_in_reference",
)

#: The record body's term channels; ``omit`` is deliberately absent (ADR 0014 §5).
TERMS = ("sub", "sukun", "blank")


@dataclass(frozen=True)
class _Alignment:
    """The whole-clip Viterbi facts every per-word rule reads."""

    reference: str
    label_spans: Sequence[tuple[int, int]]
    ordinals: dict[int, int]
    blank_argmax: np.ndarray
    frames: int

    def gap(self, carrier_index: int) -> range:
        """The frames strictly between the carrier's label and the next reference label."""
        carrier = self.ordinals[carrier_index]
        following = carrier + 1
        next_first = (
            self.label_spans[following][0] if following < len(self.label_spans) else self.frames
        )
        return range(self.label_spans[carrier][1] + 1, next_first)


def label_item(
    log_posteriors: np.ndarray,
    reference: str,
    offsets: Sequence[int],
    *,
    pauses: Sequence[int] = (),
    unsure_margin: float,
    flipped: Sequence[bool],
    max_sukun_frames: int,
) -> dict:
    """One clip's label body: ``status``/``skip_reason``/``frames``, ``words`` and ``terms``.

    ``offsets`` are the words' half-open character spans in ``reference`` (spaces included, as
    the phonetizer writes them). ``flipped`` holds one value per word: the real run sets it when
    the word's graded free decode differs under an augmented or overlapping-window pass.
    ``unsure_margin`` and ``max_sukun_frames`` have no defaults on purpose -- both are tuned on
    the look slice, and a silent default would bake a guess into a persisted label set.
    """
    log_posteriors = np.asarray(log_posteriors, dtype=np.float64)
    if log_posteriors.ndim == 2 and (
        np.isnan(log_posteriors).any()
        or np.isposinf(log_posteriors).any()
        or not np.isfinite(log_posteriors).any(axis=-1).all()
    ):
        # -inf is a legitimate log-probability of an impossible class; NaN, +inf, and a frame
        # with no finite class at all are numerical failures, not duration ones.
        return _skipped(int(log_posteriors.shape[0]), "nonfinite_margin")
    graded = fold_to_grading(log_posteriors)
    frames = int(graded.shape[0])
    words = word_char_spans(reference, offsets)
    flipped = list(flipped)
    if len(flipped) != len(words):
        raise ValueError(f"flipped must hold one value per word ({len(words)}), got {len(flipped)}")
    if max_sukun_frames < 0:
        raise ValueError(f"max_sukun_frames must not be negative, got {max_sukun_frames}")

    if SUKUN_CHAR in reference:
        return _skipped(frames, "sukun_char_in_reference")
    positions = reference_label_positions(reference)
    word_positions = [
        [position for position in positions if low <= position[0] < high]
        for low, high in words
    ]
    if any(not word for word in word_positions):
        return _skipped(frames, "no_reference_label")
    labels = [[label_id for _, _, label_id in word] for word in word_positions]
    flat = [label for word in labels for label in word]
    if frames < _ctc_minimum_frames(flat):
        return _skipped(frames, "too_few_frames")
    try:
        label_spans = viterbi_label_spans(graded, flat)
    except ValueError:
        return _skipped(frames, "too_few_frames")
    spans = word_spans(label_spans, labels)
    margins = word_margins_from_spans(graded, label_spans, labels)
    if not all(np.isfinite(margin) for margin in margins):
        return _skipped(frames, "nonfinite_margin")

    alignment = _Alignment(
        reference=reference,
        label_spans=label_spans,
        ordinals={
            index: ordinal for ordinal, (index, _, _) in enumerate(positions)
        },
        blank_argmax=graded.argmax(axis=-1) == PHONEME_PAD_ID,
        frames=frames,
    )
    sites = sukun_sites(reference, offsets, pauses)
    term_frames: dict[str, list[tuple[int, int]]] = {term: [] for term in TERMS}
    word_records = []
    first_ordinals = []
    ordinal = 0
    for word in labels:
        first_ordinals.append(ordinal)
        ordinal += len(word)
    for number, (char_span, word_position, span) in enumerate(
        zip(words, word_positions, spans)
    ):
        start, end = span
        # The trailing gap belongs to this word: an inserted haraka there is evidence the
        # teacher heard, not silence the sukun rule may label. The gap ends where the next
        # word's first label starts (the clip's end for the last word).
        decode_end = (
            label_spans[first_ordinals[number + 1]][0]
            if number + 1 < len(labels) else frames
        )
        ops = _edit_ops(word_position, _decode(graded[start:decode_end]))
        rule = _rule(ops, margins[number], flipped[number], unsure_margin)
        word_sites, sukun_frames, blank_frames = _sukun_frames(
            char_span, span, rule, flipped[number], sites, alignment, max_sukun_frames
        )
        if rule == UNSURE:
            _sub_frames(ops, alignment, term_frames["sub"])
        term_frames["sukun"].extend((frame, SUKUN_ID) for frame in sukun_frames)
        term_frames["blank"].extend((frame, PHONEME_PAD_ID) for frame in blank_frames)
        word_records.append(
            {
                "rule": rule,
                "margin": margins[number],
                "flipped": flipped[number],
                "ops": ops,
                "sites": word_sites,
            }
        )

    return {
        "status": "labelled",
        "skip_reason": None,
        "frames": frames,
        "words": word_records,
        "terms": {term: _runs(term_frames[term]) for term in TERMS},
    }


def _skipped(frames: int, reason: str) -> dict:
    """A body for an item that could not be aligned; it still trains on KL alone."""
    return {
        "status": "skipped",
        "skip_reason": reason,
        "frames": frames,
        "words": [],
        "terms": {term: [] for term in TERMS},
    }


def _ctc_minimum_frames(labels: Sequence[int]) -> int:
    """The fewest frames an alignment needs: one per label, plus a blank between repeats."""
    return len(labels) + sum(first == second for first, second in zip(labels, labels[1:]))


def _decode(graded: np.ndarray) -> list[int]:
    """Greedy CTC decode of one word's frames: collapse repeats, then drop the blank."""
    decoded: list[int] = []
    previous = None
    for class_id in graded.argmax(axis=-1).tolist():
        if class_id != previous and class_id != PHONEME_PAD_ID:
            decoded.append(int(class_id))
        previous = class_id
    return decoded


def _rule(ops: Sequence[list], margin: float, is_flipped: bool, unsure_margin: float) -> str:
    """The one rule a word's aligned ops earn."""
    if not ops:
        return AGREE
    kinds = {op[0] for op in ops}
    if "other" in kinds:
        return INELIGIBLE
    if kinds == {"omit_haraka"}:
        return OMITTED
    assert kinds <= ELIGIBLE_OPS, kinds
    return UNSURE if margin <= unsure_margin or is_flipped else CONFIDENT


def _edit_ops(
    word_positions: Sequence[tuple[int, str, int]], heard: Sequence[int]
) -> list[list]:
    """Align the word's reference labels to the decoded ids by edit distance.

    Each op is ``[op, reference_index, reference_char, heard_char]`` in reference order; a
    deletion hears ``""`` and an insertion carries the index it splices in before.
    """
    reference = list(word_positions)
    rows, columns = len(reference), len(heard)
    cost = [[0] * (columns + 1) for _ in range(rows + 1)]
    for row in range(rows + 1):
        cost[row][0] = row
    for column in range(columns + 1):
        cost[0][column] = column
    for row in range(1, rows + 1):
        for column in range(1, columns + 1):
            same = reference[row - 1][2] == heard[column - 1]
            cost[row][column] = min(
                cost[row - 1][column - 1] + (0 if same else 1),
                cost[row - 1][column] + 1,
                cost[row][column - 1] + 1,
            )

    ops: list[list] = []
    row, column = rows, columns
    while row or column:
        if row and column:
            same = reference[row - 1][2] == heard[column - 1]
            if cost[row][column] == cost[row - 1][column - 1] + (0 if same else 1):
                if not same:
                    index, char, _ = reference[row - 1]
                    ops.append(_sub_op(index, char, heard[column - 1]))
                row, column = row - 1, column - 1
                continue
        if row and cost[row][column] == cost[row - 1][column] + 1:
            index, char, _ = reference[row - 1]
            ops.append(["omit_haraka" if char in SHORT_VOWELS else "other", index, char, ""])
            row -= 1
        else:
            anchor = reference[row][0] if row < rows else reference[-1][0] + 1
            ops.append(["other", anchor, "", PHONEME_ID_TO_CHAR[heard[column - 1]]])
            column -= 1
    ops.reverse()
    return ops


def _sub_op(index: int, reference_char: str, heard_id: int) -> list:
    """A substitution: a haraka, a soft pair, or an ineligible ``other``."""
    heard_char = PHONEME_ID_TO_CHAR[heard_id]
    if reference_char in SHORT_VOWELS and heard_char in SHORT_VOWELS:
        return ["sub_haraka", index, reference_char, heard_char]
    if soft_pair_contrast(reference_char, heard_char) is not None:
        return ["sub_soft", index, reference_char, heard_char]
    return ["other", index, reference_char, heard_char]


def _sub_frames(
    ops: Sequence[list], alignment: _Alignment, frames: list[tuple[int, int]]
) -> None:
    """The ``sub`` term on each substitution's Viterbi frames, toward the unfolded reference."""
    for kind, index, reference_char, _ in ops:
        if kind not in SUB_OPS:
            continue
        first, last = alignment.label_spans[alignment.ordinals[index]]
        class_id = STUDENT_CHAR_TO_ID[reference_char]
        frames.extend((frame, class_id) for frame in range(first, last + 1))


def _sukun_frames(
    char_span: tuple[int, int],
    frame_span: tuple[int, int],
    rule: str,
    is_flipped: bool,
    sites: Sequence[SukunSite],
    alignment: _Alignment,
    max_sukun_frames: int,
) -> tuple[list[list], set[int], set[int]]:
    """One word's sukun sites with their outcomes, and the frames its ``sukun``/``blank`` terms take.

    A site is the word's when its **character** index lies in ``char_span``; its frames come
    from the **frame** span, which the blank pass also covers.
    """
    char_start, char_end = char_span
    start, end = frame_span
    outcomes = []
    sukun: set[int] = set()
    blank: set[int] = set()
    for site in sites:
        if not char_start <= site.index < char_end:
            continue
        if site.case == GEMINATE:
            outcomes.append([site.index, site.case, "geminate"])
            continue
        if alignment.reference[site.index + 1:site.index + 2] == QALQALA:
            outcomes.append([site.index, site.case, "qalqala_by_teacher"])
            continue
        if rule != AGREE:
            outcomes.append([site.index, site.case, "word_not_agree"])
            continue
        if is_flipped:
            outcomes.append([site.index, site.case, "flipped"])
            continue
        gap = [frame for frame in alignment.gap(site.index) if alignment.blank_argmax[frame]]
        head = gap[:max_sukun_frames]
        if not head:
            outcomes.append([site.index, site.case, "no_blank_frame"])
            continue
        sukun.update(head)
        blank.update(gap[max_sukun_frames:])
        outcomes.append([site.index, site.case, "labelled"])
    if sukun:
        blank.update(
            frame for frame in range(start, end)
            if alignment.blank_argmax[frame] and frame not in sukun
        )
    return outcomes, sukun, blank


def _runs(frame_classes: Sequence[tuple[int, int]]) -> list[list[int]]:
    """Maximal ``[start_frame, n_frames, class_id]`` runs from ``(frame, class_id)`` pairs."""
    runs: list[list[int]] = []
    for frame, class_id in sorted(set(frame_classes)):
        if runs and runs[-1][0] + runs[-1][1] == frame and runs[-1][2] == class_id:
            runs[-1][1] += 1
        else:
            runs.append([frame, 1, class_id])
    return runs
