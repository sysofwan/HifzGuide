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
  term trains the reference character where the windows hear the op's heard class (the
  agreement paragraph below).
* ``confident`` -- the same eligible ops but margin ``> tau`` and not flipped. Masked.

The ``sukun`` term is written for each :func:`tadabur.sukun_reference.sukun_sites` site of an
``agree``, unflipped word: the first ``max_sukun_frames`` blank-argmax frames of the gap
strictly between the carrier's last Viterbi frame and the next reference label's first frame
(the clip's end when none follows). The word's other blank-argmax frames, and the rest of
those gaps, take the ``blank`` term -- but only if the word got at least one sukun frame.
Geminate sites and a carrier whose teacher letter is the qalqala ``ڇ`` are skipped and counted.

Every label must also agree with the clean training windows that carry the KL target
(:func:`training.tlog_flip.agreed_classes`, one grading-fold class per frame or
:data:`~training.tlog_flip.UNAGREED`):

* sukun filters, never slides -- the first ``max_sukun_frames`` gap frames are candidates,
  only those whose agreed class is blank are kept, and a rejected frame is not replaced by a
  later one. A site whose candidates are all rejected is ``no_window_agreement``;
* ``blank`` frames (the rest of the gap, the word's other blank frames) are kept only where
  the agreed class is blank;
* the ``sub`` term snaps to the window spike: per ``sub_*`` op, the candidates are its
  whole-clip Viterbi frames and their neighbours (+-1) inside the word's frame span, and the
  reference character is trained on those where every covering window hears either the op's
  heard class or its reference class (a window hearing the reference already agrees with the
  CE target; the per-frame sets come from :func:`training.tlog_flip.window_class_sets`). A
  frame two ops both claim goes to the op whose whole-clip anchor is nearest (the earlier op
  on a tie), so one frame never carries two classes. An op left with no frame is counted
  ``sub_no_window_spike``, with its cause (blank / third class / uncovered / neighbour).

A word's rule, margin and ops never read the agreement: only where a label lands does.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from tadabur.phoneme_sifat import soft_pair_contrast
from tadabur.phoneme_vocab import (
    GRADING_EQUIVALENTS,
    PHONEME_CHAR_TO_ID,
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
    whole_item_alignment,
    word_char_spans,
    word_margins_from_spans,
    word_spans,
)
from training.tashkeel_eval import SHORT_VOWELS
from training.tlog_labels import RULES, SKIP_REASONS, TERMS

AGREE = "agree"
INELIGIBLE = "ineligible"
OMITTED = "omitted"
UNSURE = "unsure"
CONFIDENT = "confident"

SUB_OPS = frozenset({"sub_haraka", "sub_soft"})
ELIGIBLE_OPS = SUB_OPS | {"omit_haraka"}


@dataclass(frozen=True)
class _Alignment:
    """The whole-clip alignment facts, and the windows' agreement, every per-word rule reads."""

    reference: str
    label_spans: Sequence[tuple[int, int]]
    ordinals: dict[int, int]
    blank_argmax: np.ndarray
    agreed: np.ndarray
    frames: int
    window_sets: Sequence[frozenset[int]]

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
    agreed_classes: np.ndarray,
    window_class_sets: Sequence[frozenset[int]] | None = None,
) -> dict:
    """One clip's label body: ``status``/``skip_reason``/``frames``, ``words`` and ``terms``.

    ``offsets`` are the words' half-open character spans in ``reference`` (spaces included, as
    the phonetizer writes them). ``flipped`` holds one value per word: the real run sets it when
    the word's graded free decode differs under an overlapping-window pass
    (:func:`training.tlog_flip.flipped_words`). ``agreed_classes`` holds one entry per frame:
    the grading-fold class every covering clean training window hears, or
    :data:`training.tlog_flip.UNAGREED` (:func:`training.tlog_flip.agreed_classes`).
    ``window_class_sets`` is the per-frame set of every covering window's class
    (:func:`training.tlog_flip.window_class_sets`); the ``sub`` term reads it so a frame whose
    windows split between the op's heard and reference class is kept. ``None`` derives it from
    ``agreed_classes`` -- a singleton for an agreed class, empty for ``UNAGREED`` -- so a
    caller holding only the agreement gets the pair rule on what it knows and keeps every
    refusal. ``unsure_margin``, ``max_sukun_frames`` and ``agreed_classes`` have no defaults on
    purpose -- the first two are tuned on the look slice, and a silent default would bake a
    guess into a persisted label set.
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
    agreed = np.asarray(agreed_classes, dtype=np.int64)
    if agreed.ndim != 1 or agreed.shape[0] != frames:
        raise ValueError(
            f"agreed_classes must hold one class per frame ({frames}), got shape {agreed.shape}"
        )
    if window_class_sets is None:
        # ``UNAGREED`` is negative in this module's terms (tlog_flip owns the constant, and
        # importing it here would close an import cycle).
        window_sets = [frozenset() if int(cls) < 0 else frozenset({int(cls)}) for cls in agreed]
    else:
        window_sets = [frozenset(classes) for classes in window_class_sets]
        if len(window_sets) != frames:
            raise ValueError(
                f"window_class_sets must hold one set per frame ({frames}), "
                f"got {len(window_sets)}"
            )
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
    flat = [label_id for _, _, label_id in positions]
    if frames < _ctc_minimum_frames(flat):
        return _skipped(frames, "too_few_frames")
    try:
        labels, label_spans = whole_item_alignment(graded, reference, offsets)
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
        agreed=agreed,
        frames=frames,
        window_sets=window_sets,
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
        ops = _edit_ops(
            word_position, collapse_ids(graded[start:decode_end].argmax(axis=-1))
        )
        rule = _rule(ops, margins[number], flipped[number], unsure_margin)
        word_sites, sukun_frames, blank_frames = _sukun_frames(
            char_span, span, rule, flipped[number], sites, alignment, max_sukun_frames
        )
        if rule == UNSURE:
            _sub_frames(ops, alignment, span, term_frames["sub"], word_sites)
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


def greedy_decode(log_posteriors: np.ndarray) -> list[int]:
    """The grading fold's greedy CTC decode of a clip's frames: collapse repeats, drop the blank."""
    return collapse_ids(fold_to_grading(log_posteriors).argmax(axis=-1))


def collapse_ids(class_ids: Sequence[int]) -> list[int]:
    """Greedy CTC collapse of per-frame class ids: consecutive repeats, then the blank."""
    decoded: list[int] = []
    previous = None
    for class_id in class_ids:
        class_id = int(class_id)
        if class_id != previous and class_id != PHONEME_PAD_ID:
            decoded.append(class_id)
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


@dataclass(frozen=True)
class SubOpOutcome:
    """One ``sub_*`` op's frames (after ownership), or why it lost them (``cause``)."""

    kind: str
    index: int
    reference_class: int
    frames: tuple[int, ...]
    cause: str | None


def sub_op_outcomes(
    ops: Sequence[Sequence],
    word_span: tuple[int, int],
    label_spans: Sequence[tuple[int, int]],
    ordinals: Mapping[int, int],
    window_sets: Sequence[frozenset[int]],
) -> list[SubOpOutcome]:
    """Every ``sub_*`` op's kept frames and, if none, the counted cause of its loss.

    Each op's anchor is its reference label's whole-clip Viterbi frames; the candidates are
    the anchor frames and their immediate neighbours (inside the word's frame span). A
    candidate frame is kept when at least one window covers it and every covering window's
    grading-fold argmax is in the op's pair ``{heard, reference}``: a window hearing the
    reference already agrees with the CE target, and a window hearing the heard class is the
    override the term intends. Blank, a third class and an uncovered frame stay refused, so
    the CE never lands where a training window's KL says something else. One frame cannot
    carry two CE targets: it goes to the op whose anchor is nearest (the earlier op on a tie).
    A lost op's ``cause`` is ``third_class`` (an anchor frame's windows hear a class outside
    the pair; wins), else ``blank`` (they hear blank), else ``uncovered`` (no window covers an
    anchor frame), else ``neighbour`` (a nearer op owns every candidate it matched).
    """
    start, end = word_span
    claims: list[tuple[str, int, int, int, int, frozenset[int], list[int]]] = []
    for kind, index, reference_char, heard_char in ops:
        if kind not in SUB_OPS:
            continue
        first, last = label_spans[ordinals[index]]
        reference_class = STUDENT_CHAR_TO_ID[reference_char]
        pair = frozenset({
            PHONEME_CHAR_TO_ID[GRADING_EQUIVALENTS.get(heard_char, heard_char)],
            reference_class,
        })
        matched = [
            frame
            for frame in range(max(start, first - 1), min(end, last + 2))
            if window_sets[frame] and window_sets[frame] <= pair
        ]
        claims.append((kind, index, reference_class, first, last, pair, matched))

    owner: dict[int, int] = {}
    for number, (_, _, _, first, last, _, matched) in enumerate(claims):
        for frame in matched:
            held = owner.get(frame)
            if held is None or _anchor_distance(frame, first, last) < _anchor_distance(
                frame, claims[held][3], claims[held][4]
            ):
                owner[frame] = number

    outcomes = []
    for number, (kind, index, reference_class, first, last, pair, matched) in enumerate(claims):
        kept = tuple(frame for frame in matched if owner[frame] == number)
        outcomes.append(SubOpOutcome(
            kind=kind, index=index, reference_class=reference_class, frames=kept,
            cause=None if kept else _lost_cause(first, last, pair, window_sets),
        ))
    return outcomes


def _lost_cause(first: int, last: int, pair: set[int],
                window_sets: Sequence[frozenset[int]]) -> str:
    """Why a ``sub`` op with no frame lost it (the :func:`sub_op_outcomes` order)."""
    heard: set[int] = set()
    for frame in range(first, last + 1):
        heard |= window_sets[frame]
    if any(class_id not in pair and class_id != PHONEME_PAD_ID for class_id in heard):
        return "third_class"
    if PHONEME_PAD_ID in heard:
        return "blank"
    if not heard:
        return "uncovered"
    return "neighbour"


def _sub_frames(
    ops: Sequence[list],
    alignment: _Alignment,
    word_span: tuple[int, int],
    frames: list[tuple[int, int]],
    sites: list[list],
) -> None:
    """The ``sub`` term snapped to the windows' spike (:func:`sub_op_outcomes`)."""
    for outcome in sub_op_outcomes(
        ops, word_span, alignment.label_spans, alignment.ordinals, alignment.window_sets
    ):
        frames.extend((frame, outcome.reference_class) for frame in outcome.frames)
        sites.append([outcome.index, "sub",
                      "labelled" if outcome.frames else "sub_no_window_spike"])


def _anchor_distance(frame: int, first: int, last: int) -> int:
    """How far ``frame`` lies from a label's whole-clip anchor span, in frames."""
    return max(first - frame, frame - last, 0)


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
        # Filter, never slide: the head is fixed by the cap, and a frame the windows do not
        # call blank is dropped rather than replaced by a later gap frame.
        kept = [frame for frame in head if alignment.agreed[frame] == PHONEME_PAD_ID]
        if not kept:
            outcomes.append([site.index, site.case, "no_window_agreement"])
            continue
        sukun.update(kept)
        blank.update(
            frame for frame in gap[max_sukun_frames:]
            if alignment.agreed[frame] == PHONEME_PAD_ID
        )
        outcomes.append([site.index, site.case, "labelled"])
    if sukun:
        blank.update(
            frame for frame in range(start, end)
            if alignment.blank_argmax[frame] and frame not in sukun
            and alignment.agreed[frame] == PHONEME_PAD_ID
        )
    return outcomes, sukun, blank


def _runs(frame_classes: Sequence[tuple[int, int]]) -> list[list[int]]:
    """Maximal ``[start_frame, n_frames, class_id]`` runs from ``(frame, class_id)`` pairs."""
    runs: list[list[int]] = []
    for frame, class_id in sorted(set(frame_classes)):
        if runs and frame < runs[-1][0] + runs[-1][1]:
            raise ValueError(f"frame {frame} was labelled with more than one class")
        if runs and runs[-1][0] + runs[-1][1] == frame and runs[-1][2] == class_id:
            runs[-1][1] += 1
        else:
            runs.append([frame, 1, class_id])
    return runs
