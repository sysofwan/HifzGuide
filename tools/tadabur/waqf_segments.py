"""Stage passing Tadabur clips locally, and the realized-reference label vocabulary.

The Tadabur filter (``tadabur.filter``) admits a clip on a *single* full-ayah
reference — one canonical guess at what was recited. But a reciter who **stops**
(makes waqf) partway through an ayah realizes the words differently from one who
recites it continuously (wasl): the word before the stop drops its final haraka and
loses the cross-word gemination/idgham it would carry in continuation. Labelling
every clip with the full-ayah wasl reference therefore injects *phantom* pre-waqf
gemination mismatches into the fine-tune data. Splitting each clip at its intra-ayah
pauses and phonetizing each segment on its own removes them — the segment's terminal
word lands in waqf form (``quran_phonetizer``'s CleanEnd op) and the interior words
in wasl, which is exactly the realized reference.

*Where* those pauses are is decided by the model, not by timestamps: the forced
alignment Tadabur ships absorbs waqf silence into adjacent word spans, so the
inter-word gap is ~0 even at a real stop (see :mod:`tadabur.waqf_detect`). The
segmentation + scoring therefore lives in :mod:`tadabur.segment_score`, which needs a
GPU. This module is the torch-free half: it **stages** each passing clip as a whole
16 kHz mono WAV on local disk (the full Tadabur source is streamed, never landed) so
the model pass can decode it, and it owns the shared realized-reference label
vocabulary — :class:`SegmentRecord`, :func:`hafs_phonetizer`, :func:`uthmani_words`.

A full build must locate every passing clip in the stream: one it cannot find raises
rather than stage a partial clip set (see :func:`_require_all_streamed`), while a
``--limit`` smoke run — which may legitimately stop early — records the shortfall as
the ``missing_due_to_limit`` tally instead.

Usage:
  python -m tadabur.waqf_segments --passing passing_subset.jsonl \
      --audio-dir clips/ [--config-name preview] [--limit N]

  For a full-config run, stage from the parquet shards the filter admitted from
  (see :mod:`tadabur.shard_reader`) instead of the 300-row preview stream:
  python -m tadabur.waqf_segments --passing passing_subset_full.jsonl \
      --audio-dir clips/ --shards 0-19 [--delete-shards]
"""

from __future__ import annotations

import argparse
import functools
import sys
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf

_TOOLS_DIR = Path(__file__).resolve().parent.parent
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

from hafs_phonetizer import phonetize  # noqa: E402  (tools/ sibling module)

from .audio import TARGET_SAMPLE_RATE, decode_to_mono_16k
from .dataset_source import AUDIO_COLUMN, DATASET_ID, resolve_audio_filename, stream_rows
from .manifest import ManifestRecord, read_records
from .normalization import map_char_offsets, normalize_phonemes

# A callable that turns Uthmani text into its phoneme string (a seam so the
# segmentation logic in tadabur.segment_score is testable without quran-transcript).
Phonetizer = Callable[[str], str]
# A callable giving an ayah's spaceless phoneme reference + per-word phoneme offsets
# (len == n_words + 1) — the alignment reference tadabur.waqf_detect.segment_clip uses.
WordReference = Callable[[list[str]], "tuple[str, list[int]]"]
# The same shape, but in the *normalized* alphabet the scorer gate aligns in rather than
# the phonetizer's raw one — what tadabur.scenario maps an alignment's reference span
# through to reach words (Muraja ADR-0016 decision 1).
NormalizedWordReference = Callable[[list[str]], "tuple[str, list[int]]"]
# A callable giving one waqf segment's realized reference (the phonetizer's own
# space-bearing output, terminal word in waqf form) plus the per-word character offsets
# into it (len == n_words_in_segment + 1) — what lets a training window end inside a
# segment without re-phonetizing (and so without inventing a waqf there).
SegmentReference = Callable[[list[str]], "tuple[str, list[int]]"]


@dataclass(frozen=True)
class SegmentRecord:
    """One waqf segment: a realized-reference view into a whole passing clip.

    ``audio_filename`` names the whole 16 kHz-mono clip kept on local disk;
    ``(start_s, end_s)`` is the segment's span within it (sliced at collate time,
    never re-materialized). ``segment_index`` orders the segments within the clip
    and, with ``audio_filename``, is the manifest's stable key. ``word_start`` /
    ``word_end`` are the half-open Uthmani word range the segment covers.
    ``realized_reference_phonemes`` is ``quran_phonetizer`` over the segment's
    Uthmani words — terminal word in waqf form, interior words in wasl.
    ``word_offsets`` are the per-word character offsets into that string
    (``len == word_end - word_start + 1``), so a training window whose edge falls inside
    this segment can slice out exactly the words it fully contains. Empty when the
    producer did not compute them.
    """

    audio_filename: str
    surah_ayah: str
    reciter_id: int
    segment_index: int
    word_start: int
    word_end: int
    start_s: float
    end_s: float
    realized_reference_phonemes: str
    word_offsets: tuple[int, ...] = ()


def hafs_phonetizer() -> Phonetizer:
    """A :data:`Phonetizer` that phonetizes Uthmani text with the Hafs moshaf.

    Goes through ``phonetize`` from ``tools/hafs_phonetizer.py`` — the entry point the
    full-ayah reference cache is built with too — so a segment's realized reference
    differs from the full-ayah reference only where waqf vs wasl actually differs.
    """
    return lambda text: phonetize(text).phonemes


def _spaced_word_offsets(
    phonemes: str, mappings: list, uthmani_words: list[str]
) -> list[int]:
    """Per-word character offsets into the phonetizer's own (space-bearing) output.

    The same ``mappings[i].pos[0]`` trick :func:`spaceless_word_offsets` uses — robust
    to the wasl word-merges that leave no separating space — but *without* the spaceless
    remap, so the offsets index the exact string :data:`Phonetizer` returns and a
    segment's realized reference can be sliced per word. ``len == len(uthmani_words) + 1``
    (word ``j`` spans ``[offsets[j], offsets[j + 1])``).
    """
    input_starts: list[int] = []
    cursor = 0
    for word in uthmani_words:
        input_starts.append(cursor)
        cursor += len(word) + 1  # + the joining space
    return [mappings[s].pos[0] for s in input_starts] + [len(phonemes)]


def spaceless_word_offsets(
    phonemes: str, mappings: list, uthmani_words: list[str]
) -> tuple[str, list[int]]:
    """Spaceless phoneme reference + per-word phoneme offsets from a phonetizer run.

    ``mappings[i].pos[0]`` is the offset in ``phonemes`` the i-th input character maps
    to; using the input-char offset of each Uthmani word start recovers each word's
    phoneme boundary even where the phonetizer **merges words at a wasl** (so there is
    no separating space to split on). The spaces the phonetizer keeps at un-merged
    boundaries are then stripped, and the offsets remapped, to the spaceless string
    the (space-free) model decode is aligned against. ``boundaries`` has
    ``len(uthmani_words) + 1`` entries (word ``j`` starts at ``boundaries[j]``).
    """
    input_starts: list[int] = []
    cursor = 0
    for word in uthmani_words:
        input_starts.append(cursor)
        cursor += len(word) + 1  # + the joining space
    spaced_offsets = [mappings[s].pos[0] for s in input_starts] + [len(phonemes)]

    spaceless: list[str] = []
    remap: list[int] = []
    kept = 0
    for char in phonemes:
        remap.append(kept)
        if not char.isspace():
            spaceless.append(char)
            kept += 1
    remap.append(kept)  # sentinel for the len(phonemes) end offset
    return "".join(spaceless), [remap[offset] for offset in spaced_offsets]


#: Realized references phonetized so far, keyed by the segment's words. The phonetizer is a pure
#: function of the pinned quran-transcript version, and Tarteel's whole-ayah clips cover only
#: 4,491 distinct ayat, so one text is phonetized once per process. The key keeps the word
#: boundaries because the returned offsets depend on them. Offsets are stored as a tuple and
#: copied out, so a caller mutating its list cannot poison the memo.
_REALIZED_REFERENCES: dict[tuple[str, ...], tuple[str, tuple[int, ...]]] = {}


def hafs_segment_reference() -> SegmentReference:
    """A :data:`SegmentReference` over a waqf segment's Uthmani words.

    Returns exactly what :func:`hafs_phonetizer` would for the same space-joined words —
    the realized reference, terminal word in waqf form — **plus** the per-word character
    offsets into it (:func:`_spaced_word_offsets`). The offsets are what lets a training
    window end inside a segment: a window edge that falls mid-segment is *not* a waqf, so
    its last word must keep the wasl form the segment phonetization gave it, which means
    slicing that phonetization rather than re-phonetizing the window's words (which would
    inject a phantom CleanEnd). Raises the same ``KeyError`` / ``IndexError`` as
    :func:`hafs_word_reference` on the ayat quran_phonetizer cannot handle.
    """
    def compute(uthmani_words: list[str]) -> tuple[str, list[int]]:
        key = tuple(uthmani_words)
        cached = _REALIZED_REFERENCES.get(key)
        if cached is None:
            out = phonetize(" ".join(uthmani_words))
            cached = (out.phonemes,
                      tuple(_spaced_word_offsets(out.phonemes, out.mappings, uthmani_words)))
            _REALIZED_REFERENCES[key] = cached
        phonemes, offsets = cached
        return phonemes, list(offsets)

    return compute


def hafs_paused_reference(words: list[str], cuts: Iterable[int]) -> tuple[str, list[int]]:
    """One segment realized with a waqf at each of ``cuts``: a heard pause inside a segment.

    ``cuts`` are word indices into ``words`` (the segment's Uthmani words); the word before
    each cut therefore ends a run and takes the pausal form the phonetizer gives a segment's
    last word, and the word after it starts a new run. Each run is phonetized on its own with
    :func:`hafs_segment_reference` — the rule lives in ``tools/hafs_phonetizer.py``, so a
    mid-segment pause gets exactly the waqf form a segment end does — and the runs are joined
    with one space. The offsets are the per-word character offsets into the joined string
    (``len(words) + 1`` entries, word ``j`` spanning ``[offsets[j], offsets[j + 1])``, the
    space after a word in its span); the cut boundary carries the separating space, as the
    phonetizer's own per-word offsets carry the space that follows a word. A cut at either
    end of the segment, a duplicate or an out-of-range index is ignored, so no cuts gives
    :func:`hafs_segment_reference` exactly.
    """
    count = len(words)
    boundaries = sorted({cut for cut in cuts if 0 < cut < count})
    starts = [0, *boundaries]
    ends = [*boundaries, count]
    reference = hafs_segment_reference()
    pieces: list[str] = []
    offsets: list[int] = []
    base = 0
    for start, end in zip(starts, ends):
        run = reference(words[start:end])
        pieces.append(run[0])
        offsets.extend(base + offset for offset in run[1][:-1])
        base += len(run[0]) + 1  # the space joining this run to the next
    return " ".join(pieces), [*offsets, base - 1]


def hafs_word_reference() -> WordReference:
    """A callable giving an ayah's spaceless phoneme reference + per-word offsets.

    Phonetizes the whole ayah once with the Hafs moshaf (single words fail the
    phonetizer standalone) and derives per-word phoneme boundaries from the
    phonetizer's char-level ``mappings`` (:func:`spaceless_word_offsets`) — robust to
    wasl word-merges, unlike splitting the phonetic output on spaces. Injected into
    :func:`tadabur.waqf_detect.segment_clip` as its alignment ``reference`` /
    ``boundaries``. Raises ``KeyError`` / ``IndexError`` on the ayat quran_phonetizer
    cannot handle (leen madd on a final sukoon), which the caller tallies as
    ``phonetizer_unsupported``.
    """
    def compute(uthmani_words: list[str]) -> tuple[str, list[int]]:
        out = phonetize(" ".join(uthmani_words))
        return spaceless_word_offsets(out.phonemes, out.mappings, uthmani_words)

    return compute


def hafs_normalized_word_reference() -> NormalizedWordReference:
    """An ayah's **normalized** phoneme reference plus per-word offsets into it.

    :func:`hafs_word_reference` speaks the phonetizer's raw, spaceless alphabet. That is
    the right alphabet for :func:`tadabur.waqf_detect.segment_clip`, which aligns against
    it directly — but it is *not* the alphabet the scorer gate aligns in. The gate
    compares a normalized decode against ``normalize_phonemes`` of the phonetizer's
    **space-bearing** output (:mod:`tadabur.reference_phonemes`), so a reference position
    the gate reports is an index into that string and cannot be looked up in this one.

    The route between them is fixed and short: phonetize the ayah once, take the per-word
    character offsets from the phonetizer's own char ``mappings``
    (:func:`_spaced_word_offsets` — robust to the wasl merges that leave no separating
    space), normalize the spaced string, and carry the offsets across with
    :func:`~tadabur.normalization.map_char_offsets`. Normalizing the *spaceless* string
    instead would be wrong in exactly the case the mappings exist for: a run of the same
    core consonant straddling a word boundary would collapse across it, and the boundary
    would move.

    The returned reference is the same string :func:`load_reference_phonemes` caches for
    this ayah — callers assert that rather than assume it, since a mismatch means the two
    phonetizer calls disagree and any word range read off the offsets would be fiction.
    Raises the same ``KeyError`` / ``IndexError`` as :func:`hafs_word_reference` on the
    eight ayat quran_phonetizer cannot handle.
    """
    def compute(uthmani_words: list[str]) -> tuple[str, list[int]]:
        out = phonetize(" ".join(uthmani_words))
        normalization = normalize_phonemes(out.phonemes)
        offsets = _spaced_word_offsets(out.phonemes, out.mappings, uthmani_words)
        return normalization.normalized, map_char_offsets(
            out.phonemes, normalization, offsets
        )

    return compute


@functools.lru_cache(maxsize=None)
def _uthmani_words_cached(surah: int, ayah: int) -> tuple[str, ...]:
    from quran_transcript import Aya

    return tuple(Aya(surah, ayah).get().uthmani_words)


def uthmani_words(surah_ayah: str) -> list[str]:
    """The Uthmani words of ``"surah:ayah"`` (1-indexed), via quran-transcript.

    The audit draw's worklist words come from here, not from ``quran.db``: the phonetizer's
    spelling is the one the drawing pipeline (and the listening page) quotes. The ayah's
    text is read once per process; each call returns a fresh list.
    """
    surah, ayah = (int(part) for part in surah_ayah.split(":"))
    return list(_uthmani_words_cached(surah, ayah))


#: The module's pre-#311 name, kept for the callers and tests that still spell it so.
_uthmani_words = uthmani_words


def _save_local_clip(audio_dir: Path, audio_filename: str, waveform: np.ndarray) -> None:
    """Write an already-decoded 16 kHz mono clip under ``audio_dir`` as PCM_16 WAV."""
    sf.write(
        audio_dir / audio_filename, waveform, TARGET_SAMPLE_RATE, subtype="PCM_16"
    )


def _stream_passing_rows(
    passing: dict[str, ManifestRecord],
    dataset_id: str,
    config_name: str | None,
    split: str,
    limit: int | None,
    row_source: Iterator[dict] | None = None,
) -> Iterator[tuple[dict, ManifestRecord]]:
    """Stream Tadabur, yielding only rows whose clip is in the passing subset.

    Reads audio undecoded (raw WAV bytes, no ``torchcodec``) like the filter, pairs
    each kept row with its passing :class:`ManifestRecord`, and stops as soon as
    every passing clip has been seen so the whole corpus need not be streamed.
    ``row_source`` overrides the ``datasets`` stream with a caller-supplied row iterator
    (the full-config parquet-shard reader; see :func:`stage_clips`), for the corpus the
    300-row ``preview`` config is too small to cover.
    """
    if row_source is None:
        row_source = stream_rows(dataset_id, config_name, split)
    remaining = set(passing)
    consumed = 0
    for row in row_source:
        if limit is not None and consumed >= limit:
            break
        consumed += 1
        audio_filename = resolve_audio_filename(row)
        record = passing.get(audio_filename)
        if record is None:
            continue
        yield row, record
        remaining.discard(audio_filename)
        if not remaining:
            break


def _require_all_streamed(
    requested: set[str], found: set[str], dataset_id: str, config_name: str | None, split: str
) -> None:
    """Raise if any passing clip never turned up in a full (unlimited) stream.

    A silently-partial clip set is a data-integrity failure for the label source: a
    stale passing subset or the wrong ``--config-name``/``--split`` would drop clips
    (and their labels) with no error. Listing the misses points the operator at the
    cause. Only called for full builds; ``--limit`` runs surface their shortfall as
    ``missing_due_to_limit`` instead (see :func:`stage_clips`).
    """
    missing = sorted(requested - found)
    if missing:
        preview = ", ".join(missing[:10])
        more = f" (+{len(missing) - 10} more)" if len(missing) > 10 else ""
        raise ValueError(
            f"{len(missing)} passing clip(s) were not found in dataset "
            f"{dataset_id!r} config {config_name!r} split {split!r}; the staged clip "
            f"set would be partial: {preview}{more}. Check "
            f"--dataset/--config-name/--split match the passing subset, or that the "
            f"passing manifest is not stale."
        )


def stage_clips(
    passing_records: list[ManifestRecord],
    audio_dir: Path,
    dataset_id: str = DATASET_ID,
    config_name: str | None = None,
    split: str = "train",
    limit: int | None = None,
    shards: str | None = None,
    shard_cache: Path | None = None,
    delete_shards: bool = False,
) -> Counter:
    """Stream the passing subset and save each clip's whole 16 kHz-mono waveform.

    For each passing clip found in the stream, decodes its audio to 16 kHz mono and
    writes it under ``audio_dir`` as a PCM_16 WAV — the input the model pass
    (:mod:`tadabur.segment_score`) reads. Returns a :class:`~collections.Counter` of
    any clips missed; a full build (``limit`` is ``None``) that cannot find every
    passing clip raises rather than stage a partial set (see
    :func:`_require_all_streamed`), while a ``--limit`` smoke run records its
    shortfall as ``missing_due_to_limit``.

    With ``shards`` the audio is read from the full-config parquet shards (see
    :mod:`tadabur.shard_reader`) rather than the 300-row ``preview`` stream. A shard scan
    is deliberately partial — it stages only clips that live in the given shards — so any
    passing clip outside them is recorded as ``missing_outside_shards`` (never raised),
    matching the shard subset the filter admitted from.
    """
    audio_dir.mkdir(parents=True, exist_ok=True)
    passing = {record.audio_filename: record for record in passing_records}

    row_source: Iterator[dict] | None = None
    if shards is not None:
        from .shard_reader import iter_shard_rows, parse_shard_spec

        row_source = iter_shard_rows(
            parse_shard_spec(shards),
            dataset_id=dataset_id,
            cache_dir=shard_cache,
            delete_after=delete_shards,
        )

    skips: Counter = Counter()
    found: set[str] = set()
    for row, record in _stream_passing_rows(
        passing, dataset_id, config_name, split, limit, row_source
    ):
        found.add(record.audio_filename)
        waveform = decode_to_mono_16k(row[AUDIO_COLUMN]["bytes"])
        _save_local_clip(audio_dir, record.audio_filename, waveform)

    missing = set(passing) - found
    if missing:
        if shards is not None:
            skips["missing_outside_shards"] = len(missing)
        elif limit is None:
            _require_all_streamed(set(passing), found, dataset_id, config_name, split)
        else:
            skips["missing_due_to_limit"] = len(missing)
    return skips


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--passing",
        type=Path,
        required=True,
        help="Passing-subset manifest from tadabur.filter (JSONL).",
    )
    parser.add_argument(
        "--audio-dir",
        type=Path,
        required=True,
        help="Directory to write whole passing clips as 16 kHz mono WAV.",
    )
    parser.add_argument("--dataset", default=DATASET_ID, help="HF dataset id.")
    parser.add_argument(
        "--config-name",
        default=None,
        help="Dataset config name (e.g. 'preview' for fast small-row-group streaming).",
    )
    parser.add_argument("--split", default="train", help="Dataset split.")
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Scan at most this many streamed rows (before the passing-subset filter).",
    )
    parser.add_argument(
        "--shards",
        default=None,
        help="Stage audio from the full 'default' config parquet shards instead of the "
             "300-row 'preview' stream. A spec like '0-19' (see tadabur.shard_reader); "
             "must match the shards the filter admitted the passing subset from.",
    )
    parser.add_argument(
        "--shard-cache",
        type=Path,
        default=None,
        help="Directory for downloaded shards (default: the shared HF cache).",
    )
    parser.add_argument(
        "--delete-shards",
        action="store_true",
        help="Delete each 2.4 GB shard after staging from it, to bound disk.",
    )
    args = parser.parse_args()

    passing_records = read_records(args.passing)
    print(f"Loaded {len(passing_records)} passing clips from {args.passing}.")

    skips = stage_clips(
        passing_records,
        audio_dir=args.audio_dir,
        dataset_id=args.dataset,
        config_name=args.config_name,
        split=args.split,
        limit=args.limit,
        shards=args.shards,
        shard_cache=args.shard_cache,
        delete_shards=args.delete_shards,
    )
    staged = len(passing_records) - sum(skips.values())
    print(f"Staged {staged} clips to {args.audio_dir}. Missed: {dict(skips)}")


if __name__ == "__main__":
    main()
