"""Tashkeel-sensitive phoneme eval — the gate ADR-0003 needs and the repo never had (#10).

ADR-0003's whole purpose is to raise the model's **short-vowel** (fatha/damma/kasra)
reliability, and the fine-tune trains on the tashkeel-bearing ``raw_reference_phonemes`` to
that end. Yet **no other gate in this repo can see a short vowel.**
:func:`tadabur.normalization.normalize_phonemes` strips ``U+064E``/``U+064F``/``U+0650``
unconditionally — there is only one normalization and the ``.strict`` scorer uses it too — so
a decode with full tashkeel and the same decode with every vowel deleted score *identically*
against the same reference. That blindness is not hypothetical: a fine-tune that emitted
**zero** short vowels (the ADR-0003 label defect) passed every #10 gate.

This module is the missing measurement. It runs the **real checkpoint on real audio** and
compares the decode against the raw reference **without normalizing either side**, so a
vowel is a first-class outcome:

* **matched** — the reference vowel is aligned to the same vowel in the decode.
* **swapped** — aligned to a *different* short vowel **on a carrier the decode also got
  right** (confident-wrong i'raab, the dangerous error: it asserts the wrong case ending
  rather than declining to guess).
* **omitted** — aligned to a gap or a non-vowel (the model declined to mark the vowel).
* **spurious** — a decode vowel with no reference vowel behind it.
* **unanchored** / **unanchored_wrong** — the right or the wrong colour sitting on a carrier
  the decode did *not* reproduce. Neither is evidence about i'raab: if the model misheard the
  consonant, the vowel it hung there says nothing about the vowel the reciter said.

Both unanchored buckets exist because the carrier is what makes this metric mean anything.
Smith-Waterman is local and will happily gap over every consonant, so without the anchor a
"decode" consisting of nothing but the reference's vowel sequence scores a perfect 1.000.

Alignment is :func:`tadabur.smith_waterman.smith_waterman` over the *un-normalized* strings,
using its full column sequence so decode-side insertions stay visible (the reference-indexed
views hide them, which would make ``spurious`` unobservable).

**The gate is a no-regression gate, not an absolute-quality one.** The base Muaalem checkpoint
already emits tashkeel; the risk this must catch is a fine-tune *destroying* that capability,
which is exactly what happened. So a candidate is judged against the **base model scored on
the same windows** (:data:`DEFAULT_REGRESSION_TOLERANCE`), and an absolute floor guards the
degenerate case where both are bad.

Windows come from the **validation split** of the windowed labels — reciter-disjoint from
train by construction (:func:`training.windowed_labels.split_by_reciter`), and carrying the
exact ``[start_sample, num_samples)`` training geometry, so the gate measures the model on the
unit it was actually trained on.

Each window is decoded whole through :class:`training.decoding.Decoder`, so ``--model`` and
``--baseline`` take any model reference -- the base teacher's hub id, a merged model
directory, or a distilled student's checkpoint -- and are decoded at one precision
(``--weights-dtype``).

Runs on Linux + CUDA (see ``tools/README.md``).

Usage:
  python -m training.tashkeel_eval \\
      --labels audit_run/seg_v21/windowed_labels_v2.jsonl \\
      --audio-dir audit_run/clips_v2 \\
      --model runs/h448_stream/checkpoint.pt \\
      --out audit_run/seg_v21/tashkeel_eval.json
"""

from __future__ import annotations

import argparse
import json
import os
import random
from dataclasses import asdict, dataclass
from pathlib import Path

from tadabur.phoneme_vocab import SUKUN_CHAR as SUKUN_MARK
from tadabur.smith_waterman import smith_waterman

#: The Muaalem phoneme head's three short-vowel output classes (ids 32/33/34).
FATHA, DAMMA, KASRA = "\u064e", "\u064f", "\u0650"
SHORT_VOWELS = frozenset({FATHA, DAMMA, KASRA})

#: The six outcomes a vowel position can take. Named because the audit worklist (#60) and
#: the fixture schema both key off them, and a typo'd literal would silently drop a bucket.
MATCHED = "matched"
SWAPPED = "swapped"
OMITTED = "omitted"
SPURIOUS = "spurious"
UNANCHORED = "unanchored"
UNANCHORED_WRONG = "unanchored_wrong"
VOWEL_OUTCOMES = (MATCHED, SWAPPED, OMITTED, SPURIOUS, UNANCHORED, UNANCHORED_WRONG)

#: Outcomes in which the decode failed to reproduce the reference vowel. These are the
#: candidate rows for the acceptance audit: each is *either* the model being over-strict or
#: the reciter genuinely saying something else, and only a human ear can tell which.
FAILED_OUTCOMES = frozenset({SWAPPED, OMITTED, UNANCHORED, UNANCHORED_WRONG})

#: Absolute floor on vowel recall. Deliberately low: this catches collapse (a head that has
#: stopped emitting vowels at all), not marginal quality, which the regression check owns.
DEFAULT_MIN_RECALL = 0.50

#: How far below the base model's recall a candidate may fall before it counts as a
#: regression. The fine-tune is allowed to trade a little tashkeel for waqf/phoneme gains,
#: but not to lose the capability.
DEFAULT_REGRESSION_TOLERANCE = 0.05


@dataclass(frozen=True)
class VowelCounts:
    """Reference-vowel outcomes plus decode-side spurious vowels, over some window set."""

    matched: int = 0
    swapped: int = 0
    omitted: int = 0
    spurious: int = 0
    unanchored: int = 0
    unanchored_wrong: int = 0

    def __add__(self, other: "VowelCounts") -> "VowelCounts":
        return VowelCounts(
            self.matched + other.matched,
            self.swapped + other.swapped,
            self.omitted + other.omitted,
            self.spurious + other.spurious,
            self.unanchored + other.unanchored,
            self.unanchored_wrong + other.unanchored_wrong,
        )

    @property
    def reference_total(self) -> int:
        return (
            self.matched + self.swapped + self.omitted + self.unanchored + self.unanchored_wrong
        )

    @property
    def recall(self) -> float:
        """Share of reference vowels the decode reproduced with the right colour."""
        return self.matched / self.reference_total if self.reference_total else 0.0

    @property
    def precision(self) -> float:
        """Share of decoded vowels that were correct."""
        emitted = self.matched + self.swapped + self.spurious
        return self.matched / emitted if emitted else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if p + r else 0.0

    @property
    def swap_rate(self) -> float:
        """Share of reference vowels given a *confidently wrong* colour on the right carrier.

        Tracked separately from omission because the two are not equally harmful: an omitted
        vowel leaves the scorer no signal, while a swapped one asserts the wrong i'raab.
        Excludes ``unanchored_wrong`` — a wrong vowel on a *misheard* consonant is a decode
        failure, not an i'raab assertion, and counting it here would let consonant errors
        inflate a rate the reciter filter reads as evidence of a different qira'ah.
        """
        return self.swapped / self.reference_total if self.reference_total else 0.0


@dataclass(frozen=True)
class VowelSite:
    """One vowel position and what the decode did with it.

    The per-position record behind :class:`VowelCounts`. A count says *how many* vowels the
    model dropped; a site says *which* — which clip position, which colour, on which carrier
    — which is what makes the failure auditable by ear. ``reference_index`` indexes the raw
    reference string and ``decode_index`` the raw decode; either is ``None`` when that side
    has nothing there (a spurious vowel has no reference, an omitted one no decode).
    """

    outcome: str
    reference_index: int | None
    decode_index: int | None
    reference_vowel: str | None
    decoded_vowel: str | None
    carrier: str | None
    carrier_matched: bool


def vowel_sites(decode: str, reference: str) -> list[VowelSite]:
    """Every reference vowel and every spurious decode vowel, classified in place.

    The single source of truth for vowel outcomes: :func:`score_vowels` is a fold of this
    list, so the aggregate gate and the audit worklist can never disagree about what
    happened at a position. See :func:`score_vowels` for why a match requires its carrier.

    Sites are returned in reference order, with edge sites (outside the local alignment
    span) last: a locally-aligned decode leaves unmatched material at both ends, and those
    reference vowels were still expected and not delivered.
    """
    if not reference:
        return []
    alignment = smith_waterman(decode, reference)

    sites: list[VowelSite] = []
    aligned_reference_indices: set[int] = set()
    ref_index, decode_index = alignment.ref_start, alignment.query_start
    carrier, carrier_matched = None, False
    for column in alignment.columns:
        ref_char, query_char = column.ref_char, column.query_char
        if ref_char is not None and ref_char not in SHORT_VOWELS:
            # The consonant (or long vowel) this harakah will sit on.
            carrier, carrier_matched = ref_char, query_char == ref_char
        if ref_char in SHORT_VOWELS:
            aligned_reference_indices.add(ref_index)
            if query_char == ref_char:
                outcome = MATCHED if carrier_matched else UNANCHORED
            elif query_char in SHORT_VOWELS:
                outcome = SWAPPED if carrier_matched else UNANCHORED_WRONG
            else:
                outcome = OMITTED
            sites.append(
                VowelSite(
                    outcome=outcome,
                    reference_index=ref_index,
                    decode_index=decode_index if query_char is not None else None,
                    reference_vowel=ref_char,
                    decoded_vowel=query_char if query_char in SHORT_VOWELS else None,
                    carrier=carrier,
                    carrier_matched=carrier_matched,
                )
            )
        elif query_char in SHORT_VOWELS:
            # ref_char is None (an insertion) or a non-vowel the model voweled anyway.
            # Both are vowels emitted with no reference vowel behind them.
            sites.append(
                VowelSite(
                    outcome=SPURIOUS,
                    reference_index=ref_index if ref_char is not None else None,
                    decode_index=decode_index,
                    reference_vowel=None,
                    decoded_vowel=query_char,
                    carrier=carrier,
                    carrier_matched=carrier_matched,
                )
            )
        if ref_char is not None:
            ref_index += 1
        if query_char is not None:
            decode_index += 1

    # Smith-Waterman is *local*, so both strings have unaligned ends that produced no column
    # at all. Each side needs charging, or the metric flatters the model twice over.
    #
    # Reference side: those vowels were expected and not delivered, so counting only the
    # aligned span would let a decode matching a short fragment score a perfect recall.
    sites.extend(
        VowelSite(OMITTED, i, None, char, None, _carrier_before(reference, i), False)
        for i, char in enumerate(reference)
        if char in SHORT_VOWELS and i not in aligned_reference_indices
    )
    # Decode side: symmetrically, a vowel the model invented outside the aligned span is
    # still an emitted vowel with no reference behind it. Ignoring it inflates precision --
    # the trimmed ends are exactly where a hallucinated vowel is most likely to appear.
    sites.extend(
        VowelSite(SPURIOUS, None, i, None, char, None, False)
        for i, char in enumerate(decode)
        if char in SHORT_VOWELS and not alignment.query_start <= i < alignment.query_end
    )
    return sites


#: The explicit sukun mark (U+0652), the vocabulary's own ``SUKUN_CHAR``. Today's 43-class
#: head has no sukun class, so no decode carries it and an empty slot is the only way it can
#: "say" sukun; #93 adds the class (ADR-0011 §2). A decode that does carry it commits sukun
#: at that carrier.
#: Every mark a decode can commit at a carrier: the three harakat and the explicit sukun.
EXPLICIT_MARKS = SHORT_VOWELS | {SUKUN_MARK}


@dataclass(frozen=True)
class CarrierReading:
    """What a decode put on one reference character, read off the carrier-anchored alignment.

    ``decoded`` is the decode character aligned to the reference character (``None`` for a
    gap), so the carrier is reproduced exactly when ``decoded`` equals the reference
    character. ``marks`` are the explicit marks (:data:`EXPLICIT_MARKS`) the alignment places
    after it, in decode order: a mark aligned to the reference's own mark, a mark the decode
    inserted, or both, up to the next column that holds anything but a mark on either side.
    """

    decoded: str | None
    marks: tuple[str, ...]


def carrier_readings(decode: str, reference: str) -> dict[int, CarrierReading]:
    """Each non-mark reference index inside the local alignment, and what the decode put there.

    The same alignment :func:`vowel_sites` reads (raw strings, Smith-Waterman, full column
    sequence), extended from "the reference's vowel" to "every explicit mark on the carrier".
    That extension is what sukun needs: a sukun site has no reference vowel for
    :func:`vowel_sites` to classify, so whether the decode left the slot empty or hung a
    haraka on it is visible only as marks attached to the carrier. A reference index outside
    the local alignment span is absent, which a caller reads as unaligned; marks the decode
    emits right after the last aligned carrier belong to it even where the local alignment
    trimmed them.
    """
    alignment = smith_waterman(decode, reference)
    decoded: dict[int, str | None] = {}
    marks: dict[int, list[str]] = {}
    ref_index, carrier = alignment.ref_start, None
    for column in alignment.columns:
        ref_char, query_char = column.ref_char, column.query_char
        if ref_char is not None and ref_char not in EXPLICIT_MARKS:
            carrier = ref_index
            decoded[carrier], marks[carrier] = query_char, []
        elif query_char is not None and query_char not in EXPLICIT_MARKS:
            carrier = None  # a decode-only character: the marks after it are its own
        elif query_char is not None and carrier is not None:
            marks[carrier].append(query_char)
        if ref_char is not None:
            ref_index += 1
    # The local alignment trims a final mismatching mark (``كَتَبِ`` against ``كَتَبَ`` ends at
    # the ب). Marks the decode emits right after the last aligned carrier are still on it.
    if carrier is not None:
        for char in decode[alignment.query_end :]:
            if char not in EXPLICIT_MARKS:
                break
            marks[carrier].append(char)
    return {index: CarrierReading(decoded[index], tuple(marks[index])) for index in decoded}


def _carrier_before(reference: str, index: int) -> str | None:
    """The nearest non-vowel reference character before ``index`` — the vowel's carrier."""
    for char in reversed(reference[:index]):
        if char not in SHORT_VOWELS:
            return char
    return None


def score_vowels(decode: str, reference: str) -> VowelCounts:
    """Classify every short vowel in ``reference`` (and every spurious one in ``decode``).

    Both strings are the **raw, un-normalized** phoneme forms — normalizing either side
    would delete the very characters being measured. Uses the aligner's complete column
    sequence so a decode-only column (an insertion) is visible as ``spurious``.

    A vowel only counts as ``matched`` when its **carrier consonant also matched**. Without
    that anchor the metric is trivially gameable: Smith-Waterman is local and will happily
    gap over every consonant, so a "decode" consisting of nothing but the reference's vowel
    sequence scored a perfect 1.000 recall *and* 1.000 precision. Requiring the carrier
    makes the metric mean "the right vowel on the right consonant", which is the capability
    ADR-0003 actually cares about. Correct-colour vowels on an unheard carrier are counted
    as ``unanchored`` rather than credited.

    A pure fold of :func:`vowel_sites`, so the number this gate reports and the positions
    the audit worklist offers a human are the same classification, not two of them.
    """
    return count_sites(vowel_sites(decode, reference))


def count_sites(sites: list[VowelSite]) -> VowelCounts:
    """Tally :class:`VowelSite` outcomes into a :class:`VowelCounts`."""
    total = VowelCounts()
    for site in sites:
        total += VowelCounts(**{site.outcome: 1})
    return total


@dataclass(frozen=True)
class TashkeelReport:
    """One checkpoint's vowel behaviour over the scored windows."""

    model: str
    windows: int
    counts: VowelCounts
    per_vowel: dict[str, VowelCounts]

    def to_dict(self) -> dict:
        return {
            "model": self.model,
            "windows": self.windows,
            "recall": round(self.counts.recall, 4),
            "precision": round(self.counts.precision, 4),
            "f1": round(self.counts.f1, 4),
            "swap_rate": round(self.counts.swap_rate, 4),
            "counts": asdict(self.counts),
            "per_vowel": {
                name: {
                    "recall": round(c.recall, 4),
                    "swap_rate": round(c.swap_rate, 4),
                    **asdict(c),
                }
                for name, c in self.per_vowel.items()
            },
        }


def score_windows(decodes: list[str], references: list[str], model: str) -> TashkeelReport:
    """Aggregate :func:`score_vowels` over paired decode/reference windows.

    ``per_vowel`` re-scores restricted to one vowel at a time so a model that reproduces
    fatha well but never marks kasra cannot hide behind the pooled number.
    """
    if len(decodes) != len(references):
        raise ValueError(f"{len(decodes)} decodes vs {len(references)} references")

    total = VowelCounts()
    for decode, reference in zip(decodes, references):
        total += score_vowels(decode, reference)

    per_vowel = {
        name: _score_single_vowel(decodes, references, vowel)
        for name, vowel in (("fatha", FATHA), ("damma", DAMMA), ("kasra", KASRA))
    }
    return TashkeelReport(model, len(decodes), total, per_vowel)


def _score_single_vowel(decodes: list[str], references: list[str], vowel: str) -> VowelCounts:
    """:func:`score_vowels` restricted to reference positions holding ``vowel``.

    Alignment still runs on the full strings — dropping the other vowels first would change
    the alignment and measure a different model.

    Carrier-anchored on the same rule as :func:`score_vowels`, and for the same reason.
    This path feeds :func:`gate`'s per-colour collapse check, so leaving it unanchored made
    exactly the check ADR-0003 relies on the weakest one in the report: a vowels-only decode
    scored 0.0 pooled recall but 1.0 on every individual colour, so a model could have
    collapsed a colour onto misheard carriers and still shown a healthy per-colour recall.
    """
    total = VowelCounts()
    for decode, reference in zip(decodes, references):
        if vowel not in reference:
            continue
        alignment = smith_waterman(decode, reference)
        aligned = 0
        counts = VowelCounts()
        carrier_matched = False
        for column in alignment.columns:
            if column.ref_char is not None and column.ref_char not in SHORT_VOWELS:
                carrier_matched = column.query_char == column.ref_char
            if column.ref_char != vowel:
                continue
            aligned += 1
            if column.query_char == vowel:
                counts += VowelCounts(matched=1) if carrier_matched else VowelCounts(unanchored=1)
            elif column.query_char in SHORT_VOWELS:
                counts += (
                    VowelCounts(swapped=1) if carrier_matched else VowelCounts(unanchored_wrong=1)
                )
            else:
                counts += VowelCounts(omitted=1)
        unaligned = reference.count(vowel) - aligned
        total += counts + VowelCounts(omitted=max(0, unaligned))
    return total


def gate(
    candidate: TashkeelReport,
    baseline: TashkeelReport | None,
    min_recall: float = DEFAULT_MIN_RECALL,
    tolerance: float = DEFAULT_REGRESSION_TOLERANCE,
) -> dict:
    """Pass/fail verdict: an absolute floor plus no-regression against ``baseline``.

    ``baseline`` is the *base* checkpoint scored on the same windows. Without it only the
    floor can be applied, and the verdict records that the regression check was skipped —
    the check that actually catches a destroyed capability, so a missing baseline is a
    weaker verdict, never a silent pass.

    Pooled recall alone is not sufficient. ADR-0003 requires this eval to catch "aggregate
    vowel accuracy improving while that discrimination collapses", so three further
    regressions fail the gate independently of the pooled number:

    * **swap rate rising** — a confidently *wrong* i'raab is the poisonous failure; a model
      may trade omissions for swaps and leave recall flattered.
    * **precision falling** — recall is trivially maxed by voweling everything.
    * **a single colour collapsing** — kasra is the weakest class, so it can be sacrificed
      while fatha's larger count holds the pooled recall up.
    """
    meets_floor = candidate.counts.recall >= min_recall
    regressed_recall = (
        baseline is not None
        and candidate.counts.recall < baseline.counts.recall - tolerance
    )
    regressed_swap = (
        baseline is not None
        and candidate.counts.swap_rate > baseline.counts.swap_rate + tolerance
    )
    regressed_precision = (
        baseline is not None
        and candidate.counts.precision < baseline.counts.precision - tolerance
    )
    collapsed = sorted(
        name for name, base in (baseline.per_vowel.items() if baseline else ())
        if base.reference_total
        and candidate.per_vowel.get(name, VowelCounts()).recall < base.recall - tolerance
    )
    regressed = bool(
        regressed_recall or regressed_swap or regressed_precision or collapsed
    )
    return {
        "passed": bool(meets_floor and not regressed),
        "meets_floor": bool(meets_floor),
        "min_recall": min_recall,
        "regressed_vs_baseline": regressed,
        "regressed_recall": bool(regressed_recall),
        "regressed_swap_rate": bool(regressed_swap),
        "regressed_precision": bool(regressed_precision),
        "collapsed_vowels": collapsed,
        "regression_tolerance": tolerance,
        "baseline_compared": baseline is not None,
        "candidate_recall": round(candidate.counts.recall, 4),
        "baseline_recall": round(baseline.counts.recall, 4) if baseline else None,
        "candidate_swap_rate": round(candidate.counts.swap_rate, 4),
        "baseline_swap_rate": round(baseline.counts.swap_rate, 4) if baseline else None,
        "candidate_precision": round(candidate.counts.precision, 4),
        "baseline_precision": round(baseline.counts.precision, 4) if baseline else None,
        "recall_delta": (
            round(candidate.counts.recall - baseline.counts.recall, 4) if baseline else None
        ),
    }


def _load_windows(labels_path: Path, split: str, limit: int | None):
    """The split's window labels (clip, span, raw phoneme label), in file order."""
    from training.windowed_labels import read_labels

    by_split = read_labels(labels_path)
    labels = by_split.get(split, [])
    if not labels:
        raise ValueError(
            f"{labels_path} has no '{split}' windows (splits: {sorted(by_split)})."
        )
    if not limit or limit >= len(labels):
        return labels
    # Labels are written in filename order, so labels[:limit] is a *contiguous* slice --
    # 400 of 5,227 val windows turned out to cover only 2 of 45 reciters, and the report
    # said nothing about it. Sample deterministically across the whole split instead.
    sampled = random.Random(0).sample(labels, limit)
    return sorted(sampled, key=lambda w: (w.clip_audio_filename, w.window_index))


def coverage_of(labels) -> dict:
    """What the scored sample actually spans, so a partial eval can never look total."""
    return {
        "windows": len(labels),
        "reciters": len({w.reciter_id for w in labels}),
        "clips": len({w.clip_audio_filename for w in labels}),
        "ayahs": len({w.surah_ayah for w in labels}),
    }


def write_text_atomically(path: Path, text: str) -> None:
    """Write ``text`` to a sibling temporary file, then move it over ``path`` in one step.

    A tool that fails part-way, or is killed, must leave the previous output intact rather
    than a truncated one that a later comparison would read as complete.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _decode_windows(
    model_ref: str, labels, audio_dir: Path, batch_size: int, device: str, weights_dtype: str
):
    """Decode each window's exact training audio span, whole, with ``model_ref``.

    ``model_ref`` is anything :meth:`training.decoding.Decoder.load` resolves -- the base
    teacher's hub id or a distilled student's checkpoint -- so every model is scored through
    one loader and one numeric policy. Returns the decodes with the
    :class:`training.decoding.DecodeFingerprint` that identifies them, which every output
    built on them records. The model is released on return, so a candidate and its baseline
    are never resident together.
    """
    from training.decoding import SPANS, Decoder
    from training.windowed_batch import ClipAudioCache

    cache = ClipAudioCache(audio_dir)
    decoder = Decoder.load(
        model_ref, device, weights_dtype=weights_dtype, batch_size=batch_size
    )
    decodes = decoder.decode_spans(
        cache.waveform(label.clip_audio_filename)[
            label.start_sample : label.start_sample + label.num_samples
        ]
        for label in labels
    )
    return decodes, decoder.fingerprint(SPANS)


def main() -> None:
    from training.decoding import MODEL_REF_HELP, add_weights_dtype_argument

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, required=True,
                        help="windowed CTC labels JSONL (training.windowed_labels).")
    parser.add_argument("--audio-dir", type=Path, required=True,
                        help="staged 16 kHz clip directory.")
    parser.add_argument("--model", required=True,
                        help=f"candidate model: {MODEL_REF_HELP}.")
    parser.add_argument("--baseline", default="obadx/muaalem-model-v3_2",
                        help=f"baseline model scored on the same windows ({MODEL_REF_HELP}); "
                             "'none' to skip the no-regression check.")
    parser.add_argument("--split", default="val",
                        help="label split to score (default: the held-out val split).")
    parser.add_argument("--limit", type=int, default=0,
                        help="score at most this many windows, sampled deterministically "
                             "across the whole split (default 0 = all of it).")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default="cuda")
    add_weights_dtype_argument(parser)
    parser.add_argument("--min-recall", type=float, default=DEFAULT_MIN_RECALL)
    parser.add_argument("--tolerance", type=float, default=DEFAULT_REGRESSION_TOLERANCE)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    labels = _load_windows(args.labels, args.split, args.limit or None)
    references = [label.phoneme_label for label in labels]
    if not any(c in SHORT_VOWELS for ref in references for c in ref):
        raise ValueError(
            f"{args.labels} '{args.split}' labels contain no short vowels — they were built "
            "from the normalized reference (ADR-0003). Rebuild from raw_reference_phonemes; "
            "scoring tashkeel against a vowel-free reference would report a vacuous pass."
        )
    coverage = coverage_of(labels)
    print(
        f"Scoring {coverage['windows']} '{args.split}' windows — "
        f"{coverage['reciters']} reciters, {coverage['clips']} clips, "
        f"{coverage['ayahs']} ayahs.",
        flush=True,
    )

    def decode(model_ref: str):
        return _decode_windows(
            model_ref, labels, args.audio_dir, args.batch_size, args.device, args.weights_dtype
        )

    candidate_decodes, candidate_fingerprint = decode(args.model)
    candidate = score_windows(candidate_decodes, references, args.model)
    baseline, baseline_fingerprint = None, None
    if args.baseline.lower() != "none":
        baseline_decodes, baseline_fingerprint = decode(args.baseline)
        baseline = score_windows(baseline_decodes, references, args.baseline)

    verdict = gate(candidate, baseline, args.min_recall, args.tolerance)
    report = {
        "coverage": coverage,
        "decode": {
            "candidate": candidate_fingerprint.as_dict(),
            "baseline": baseline_fingerprint.as_dict() if baseline_fingerprint else None,
        },
        "candidate": candidate.to_dict(),
        "baseline": baseline.to_dict() if baseline else None,
        "gate": verdict,
    }
    write_text_atomically(args.out, json.dumps(report, indent=2, ensure_ascii=False))

    print(json.dumps(verdict, indent=2))
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
