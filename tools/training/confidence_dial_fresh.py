"""The fresh.look carve for the confidence dial (#338 phase 1): the panel's frame, its manifest.

:mod:`training.confidence_dial_produce` turns decoded audio into the manifest the sweep grades
and says the fresh-look carve "does not exist yet; :func:`produce` is what it calls". This is
that caller, under the architect's phase-1 rulings for #338:

* **The population is the panel's frame** (:func:`carve_frame`), not the gating rows: every
  ``fresh/look.jsonl`` row the owner panel can phrase -- single-ayah identified span, not
  straddling, decoded within D_max. A row's reference is built with the panel's own provider
  (:func:`tadabur.truth_panel._look_inputs`'s ``reference_of``), imported rather than copied,
  so a panel verdict joins these margins by row key and word index. The gating subset is
  reported beside the frame by the sweep (:mod:`training.confidence_dial_sweep`).
* **Skips are the panel's own reasons**, in its precedence (``straddles``, ``no_ayah``,
  ``not_confirmed``, ``not_decoded``, ``unphraseable``), plus the two the carve and the producer
  add: ``word_parity``
  (an item whose realized reference word count is not Muraja's phoneme word count for that
  placement would number its margins on the wrong words) and ``frames_short`` (the reference has
  no CTC alignment in the frames its audio decodes to, so it has no margins at all). More than
  :data:`MAX_PARITY_SHARE` of the frame refusing either raises :class:`ParityStop` -- a
  systematic misalignment must be fixed, not reported.
* **The manifest is committed** as deterministic ``.json.gz`` (:func:`write_manifest`): sorted
  keys, gzip ``mtime=0``, no file name, Arabic kept as UTF-8. Phase 2 and S6's later re-grade
  are then CPU-only on the committed file, with no second GPU decode.
* **Only ``fresh/look.jsonl`` is opened** (:func:`read_look_rows`): the sealed ``confirm.*``
  manifests are refused before they are read. The provenance records the look digest
  (:func:`write_run_provenance`).

The carve never loads a model and never phonetizes: the decode tree, the ident tree and the
reference provider are arguments (the CLI wires them to the real ones), and audio is streamed
shard by shard by :func:`produce_manifests`, which decodes every baseline over one download
pass so the models share a byte-identical frame and writes each shard's items before reading
the next, so a killed run resumes rather than restarts.

Usage (from ``tools/``; ``produce`` on cuda-dev, ``frame`` is CPU-only)::

  python -m training.confidence_dial_fresh frame --ident-dir /scratch/ident \\
      --decodes-dir /scratch/decode
  python -m training.confidence_dial_fresh produce --ident-dir /scratch/ident \\
      --decodes-dir /scratch/decode --cache-dir /scratch/cache --out-dir out \\
      --groups-dir /scratch/groups
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import os
import re
from collections import Counter, defaultdict
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from tadabur import tlog_fresh, tlog_ident, tlog_pool, truth_panel
from tadabur.tlog_index import read_jsonl, repo_relative, sha256_file
from training import lineage
from training import muraja_policy as mp
from training.confidence_dial_produce import (
    AudioItem,
    produce,
    produced_item,
    producer_record,
)
from training.confidence_dial_sweep import BASELINE_MODELS, require_baseline_model
from training.ctc_paths import NoAlignment

#: The checkout this module lives in: the manifest's and provenance's paths are relative to it.
REPO_ROOT = Path(__file__).resolve().parents[2]
#: The one fresh slice this readout reads. Nothing else under ``tlog/fresh`` is opened.
LOOK_PATH = REPO_ROOT / "tools" / "tadabur" / "tlog" / "fresh" / "look.jsonl"
#: The committed Muraja reference the placement is read from (the harness's own ``quran.db``).
QURAN_DB = REPO_ROOT / "data" / "quran.db"
#: The committed manifest's name inside each model's directory.
MANIFEST_NAME = "manifest.json.gz"

#: The refusal a produced item can still earn: its reference has no CTC alignment in the frames
#: its audio decodes to (:class:`training.ctc_paths.NoAlignment`), so it has no margins to read.
FRAMES_SHORT = "frames_short"
#: Why a look row yields no item: the panel's own reasons in its precedence, the carve's
#: word-parity refusal, then the producer's short-frame refusal.
SKIP_REASONS = ("straddles", "no_ayah", "not_confirmed", "not_decoded", "unphraseable",
                "word_parity", FRAMES_SHORT)
#: The largest share of the frame that may be refused on a placement or alignment check. Above
#: it the run stops: a systematic misalignment would bias every τ, so it is fixed, not reported.
MAX_PARITY_SHARE = 0.02
#: One decoded shard's items, kept beside the manifests (or in ``--groups-dir``) so a killed run
#: resumes the shards it has not decoded instead of restarting the sweep's audio pass.
GROUPS_DIR = "groups"

#: A directory name that seals a fresh slice this run may not read.
_CONFIRM = re.compile(r"(?:^|\.)confirm(?:\.|$)")


#: What a reference provider refuses a row with: :class:`tadabur.truth_panel.UnphraseableRow`
#: (a ``ValueError``) and the phonetizer's own documented failures (``ValueError``,
#: ``KeyError``, ``IndexError`` -- ``hafs_phonetizer.phonetize`` raises them on the ayat it
#: cannot handle). The panel's provider reaches the phonetizer before it can wrap it, so one
#: unhandleable window would otherwise abort the whole frame instead of counting as skipped.
_REFUSALS = (KeyError, IndexError, ValueError)


class ParityStop(ValueError):
    """More than :data:`MAX_PARITY_SHARE` of the frame refused a placement or alignment check."""


def _stop_over_budget(refused: int, frame_rows: int, reason: str) -> None:
    """Stop the run when ``refused`` exceeds :data:`MAX_PARITY_SHARE` of ``frame_rows``.

    A refusal rate that high is a systematic misalignment between the frame's references and
    what was decoded, and it biases every τ, so it is fixed rather than reported.
    """
    if refused > MAX_PARITY_SHARE * frame_rows:
        raise ParityStop(
            f"{refused} of {frame_rows} frame rows refuse {reason}, above the "
            f"{MAX_PARITY_SHARE:.0%} stop: the frame's references do not line up with what was "
            "decoded, so a sweep over them would be misaligned"
        )


@dataclass(frozen=True)
class FrameRow:
    """One phraseable look row: where its realized reference sits on Muraja's phonemes."""

    row: Mapping
    surah: int
    ayah: int
    start_word: int
    reference: str
    offsets: tuple[int, ...]
    gating: bool


@dataclass(frozen=True)
class LeftOut:
    """One manifest row the carve or producer left out, and why."""

    row: Mapping
    reason: str


@dataclass(frozen=True)
class Frame:
    """The carved population: its items in row-key order and its skip counts per reason."""

    rows: tuple[FrameRow, ...]
    skipped: Mapping[str, int] = field(default_factory=dict)
    look_rows: int = 0
    left_out: tuple[LeftOut, ...] = ()

    def summary(self) -> dict:
        """The look-row accounting the report and the manifest keep beside the items."""
        return {
            "look_rows": self.look_rows,
            "items": len(self.rows),
            "gating_items": sum(1 for row in self.rows if row.gating),
            "skipped": dict(self.skipped),
        }

    def without(self, keys: Collection[str], *, reason: str,
                stop_over_budget: bool = True) -> "Frame":
        """This frame without the rows ``keys`` name, refused and counted under ``reason``.

        The producer applies the refusals only its own decode can find (``frames_short``)
        through here, so the manifest's frame summary accounts for them exactly as the carve's
        own skips, and the same budget stops a systematic misalignment. A caller with its own
        budget (fresh.confirm.1's signed gating budget) passes ``stop_over_budget=False``.
        """
        refused = set(keys)
        known = {item_key(row.row) for row in self.rows}
        unknown = refused - known
        if unknown:
            raise ValueError(f"{min(unknown)} is in no frame row, so refusing it would miscount")
        if stop_over_budget:
            _stop_over_budget(len(refused), len(self.rows), reason)
        removed = tuple(LeftOut(row=row.row, reason=reason) for row in self.rows
                        if item_key(row.row) in refused)
        return Frame(
            rows=tuple(row for row in self.rows if item_key(row.row) not in refused),
            skipped={**self.skipped, reason: len(refused)}, look_rows=self.look_rows,
            left_out=(*self.left_out, *removed))


def item_key(row: Mapping) -> str:
    """A row's manifest key: its row key as text, the one a phase-2 verdict joins on."""
    return ":".join(str(part) for part in tlog_pool.row_key(row))


def _surah_ayah(row: Mapping) -> tuple[int, int]:
    """The row's assigned ayah from its ``surah:ayah`` label."""
    label = row["assigned_label"]
    try:
        surah, ayah = (int(part) for part in str(label).split(":"))
    except ValueError:
        raise ValueError(
            f"{tlog_pool.row_key(row)}: assigned_label {label!r} is not surah:ayah") from None
    return surah, ayah


def carve_frame(
    look_rows: Sequence[Mapping], *,
    decodes: Mapping[tuple, str],
    reference_of: Callable[[Mapping], tuple],
    muraja_placement: Callable[[int, int, str], tuple[int, int]],
    parity_stop: bool = True,
) -> Frame:
    """The panel's frame from ``look_rows`` in row-key order, with per-reason skip counts.

    ``decodes`` is the panel's row-key → teacher-text mapping; a row missing from it is above
    D_max (``not_decoded``). ``reference_of(row)`` is the panel's provider, returning
    ``(reference, offsets, tanween)`` or raising
    :class:`tadabur.truth_panel.UnphraseableRow`. ``muraja_placement(surah, ayah, reference)``
    returns ``(start_word, muraja_word_count)`` for the realized reference on Muraja's phonemes.
    A caller with its own stop policy (fresh.confirm.1's signed gating budget) passes
    ``parity_stop=False``; fresh.look keeps the frame-wide parity stop.
    """
    skipped: Counter[str] = Counter()
    rows: list[FrameRow] = []
    left_out: list[LeftOut] = []
    phraseable = 0
    for row in sorted(look_rows, key=tlog_pool.row_key):
        reason = truth_panel._skip_reason(row, decodes)
        if reason is None:
            try:
                reference, offsets, _tanween = reference_of(row)
            except _REFUSALS:
                reason = "unphraseable"
        if reason is not None:
            skipped[reason] += 1
            left_out.append(LeftOut(row=row, reason=reason))
            continue
        phraseable += 1
        surah, ayah = _surah_ayah(row)
        start_word, muraja_words = muraja_placement(surah, ayah, reference)
        if muraja_words != len(offsets) - 1:
            skipped["word_parity"] += 1
            left_out.append(LeftOut(row=row, reason="word_parity"))
            continue
        rows.append(FrameRow(
            row=row, surah=surah, ayah=ayah, start_word=start_word, reference=reference,
            offsets=tuple(offsets), gating=row.get("stratum") == "gating"))
    if parity_stop:
        _stop_over_budget(skipped.get("word_parity", 0), phraseable, "word_parity")
    return Frame(rows=tuple(rows), skipped=dict(sorted(skipped.items())),
                 look_rows=len(look_rows), left_out=tuple(left_out))


def audio_items(frame: Frame, *, audio_of: Callable[[Mapping], np.ndarray]) -> list[AudioItem]:
    """The frame's audio items, in the frame's order, ``audio_of`` supplying each row's samples."""
    return [
        AudioItem(key=item_key(record.row), surah=record.surah, ayah=record.ayah,
                  start_word=record.start_word, samples=audio_of(record.row),
                  reference=record.reference, offsets=record.offsets, gating=record.gating)
        for record in frame.rows
    ]


def manifest_of(frame: Frame, *, model: str, decoder, audio_of: Callable[[Mapping], np.ndarray]
                ) -> dict:
    """The processed manifest of ``frame`` at ``model``, with the frame's own summary."""
    manifest = produce(audio_items(frame, audio_of=audio_of), model=model, decoder=decoder)
    manifest["frame"] = frame.summary()
    return manifest


def write_manifest(manifest: Mapping, path: Path) -> Path:
    """Write ``manifest`` as deterministic ``.json.gz``; returns the path.

    Sorted keys, UTF-8 Arabic, gzip ``mtime=0``, no file name and the canonical "unknown" OS
    byte, so equal manifests are equal bytes whatever they are called, where they are written
    and whichever supported Python compresses them. :func:`gzip.compress` keeps zlib's
    per-platform OS byte and only normalizes it from 3.13 on, so the stream is written with
    :class:`gzip.GzipFile`, whose header is the same on 3.11 and 3.13.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(manifest, ensure_ascii=False, sort_keys=True, allow_nan=False)
    buffer = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=buffer, mtime=0, compresslevel=9) as out:
        out.write(payload.encode("utf-8"))
    path.write_bytes(buffer.getvalue())
    return path


def read_manifest(path: Path) -> dict:
    """A manifest as :func:`write_manifest` writes it (gzip), or as plain JSON."""
    data = Path(path).read_bytes()
    text = gzip.decompress(data) if Path(path).suffix == ".gz" else data
    return json.loads(text.decode("utf-8"))


def _look_manifest(path: Path) -> Path:
    """``path`` if it is the approved look manifest; ``ValueError`` before it is read otherwise."""
    path = Path(path)
    if path.name != "look.jsonl":
        raise ValueError(
            f"{path.name} is not the look manifest: only fresh/look.jsonl is read")
    if any(_CONFIRM.search(part) for part in path.parent.parts):
        raise ValueError(f"{path} is under a sealed confirm directory, which is never opened")
    return path


def read_look_rows(path: Path) -> list[dict]:
    """``fresh/look.jsonl``'s rows; a confirm manifest or any other file is refused unread."""
    return read_jsonl(_look_manifest(path))


def write_run_provenance(out_dir: Path, *, model: str, producer: Mapping, look_path: Path,
                         manifest_path: Path, repo: Path = REPO_ROOT) -> Path:
    """``out_dir/provenance.json``: this eval's parents, the look slice and its manifest.

    ``kind`` is ``eval`` and ``source`` ``tlog``. The base eval's parent is the pinned teacher
    at the amendment's revision; an ``h448`` eval's parent is the producer's own checkpoint
    identity, so the record names the weights that decoded. Nothing is written unless the look
    manifest is the approved one.
    """
    require_baseline_model(model)
    rows = read_look_rows(look_path)
    identity = producer.get("identity") if isinstance(producer, Mapping) else None
    if not isinstance(identity, Mapping):
        raise ValueError(f"the {model} producer records no weights identity")
    if model == "base":
        revision = identity.get("hub_revision")
        if revision != tlog_ident.BASE_REVISION:
            raise ValueError(
                f"the base producer resolved to revision {revision!r}, not the amendment's "
                f"pinned {tlog_ident.BASE_REVISION}; this is not the pinned teacher's eval")
        parents = [lineage.base_parent(tlog_ident.BASE_REVISION)]
    else:
        parents = lineage.identity_parents({model: {"identity": dict(identity)}})
    return lineage.write_provenance(
        Path(out_dir), kind="eval", source="tlog", parents=parents,
        data_slices=[
            {"role": "fresh.look", "rows": len(rows)},
            {"path": repo_relative(Path(look_path), repo),
             "sha256": sha256_file(Path(look_path))},
        ],
        label_files=[Path(manifest_path)], repo=repo)


def _muraja_span(text: mp.MurajaText, surah: int, ayah: int, word_from: int,
                 word_to: int) -> tuple[int, int]:
    """The phoneme words Muraja recites for printed words ``word_from..word_to``.

    The identification tree's span is 1-based and inclusive (``tlog_ident._word_at``), as is
    ``word_map``'s ``text_word``. ``word_map`` maps each printed word to the phoneme word it is
    recited in; a printed word with no phoneme word is the ayah number marker and is skipped. A
    span of one phoneme word per printed word is the ``start_word`` a margin set needs; anything
    else is refused by the carve's parity check.
    """
    words = []
    for printed in range(word_from, word_to + 1):
        try:
            words.append(text.phoneme_word(surah, ayah, printed))
        except KeyError:
            continue  # the ayah's number marker is no recited word
    if not words:
        return 1, 0
    return min(words), max(words) - min(words) + 1


def window_placement(text: mp.MurajaText, ident_rows: Sequence[Mapping],
                     reference_of: Callable[[Mapping], tuple]
                     ) -> Callable[[int, int, str], tuple[int, int]]:
    """The carve's placement provider: each identified window's span on Muraja's phonemes.

    A row's realized reference is the phonetizer's text for the 1-based printed-word window the
    identifier recorded (``word_from``..``word_to``), and Muraja's reference maps each printed
    word to its phoneme word (:func:`_muraja_span`). The provider is therefore a lookup from
    the window's realized reference back to that exact span -- no string alignment, which
    would read the phonetizer's segment-start prothetic hamza as another word. A reference two
    windows share with two different spans cannot be placed, and a provider asked for a
    reference it never built reports no words, so the carve refuses it on parity.
    """
    spans: dict[tuple[int, int, str], tuple[int, int]] = {}
    conflicting: set[tuple[int, int, str]] = set()
    for facts in ident_rows:
        label, word_from, word_to = (facts.get("assigned_label"), facts.get("word_from"),
                                     facts.get("word_to"))
        if label is None or word_from is None or word_to is None or facts.get("straddles"):
            continue
        try:
            reference, _offsets, _tanween = reference_of(facts)
        except _REFUSALS:
            continue
        surah, ayah = (int(part) for part in str(label).split(":"))
        key = (surah, ayah, reference)
        span = _muraja_span(text, surah, ayah, int(word_from), int(word_to))
        if spans.setdefault(key, span) != span:
            conflicting.add(key)

    def place(surah: int, ayah: int, reference: str) -> tuple[int, int]:
        key = (surah, ayah, reference)
        return (1, 0) if key in conflicting else spans.get(key, (1, 0))

    return place


def _by_shard(frame: Frame) -> dict[tuple[str, str], list[FrameRow]]:
    """The frame's rows grouped by the shard their audio is streamed from."""
    groups: dict[tuple[str, str], list[FrameRow]] = defaultdict(list)
    for record in frame.rows:
        groups[(record.row["split"], record.row["shard_file"])].append(record)
    return groups


def _group_path(groups_dir: Path, split: str, shard_file: str) -> Path:
    """Where one shard's decoded items live: its split's directory, its shard's name."""
    return Path(groups_dir) / split / f"{shard_file}.json.gz"


def _group_inputs(records: Sequence[FrameRow]) -> str:
    """A digest of the exact rows a group decodes: their keys, audio and reference placement.

    A frame that changes without changing a shard's item count -- another reference, another
    span, another clip -- would otherwise be indistinguishable from the cached one.
    """
    payload = json.dumps(
        [[item_key(record.row), record.row["audio_sha256"], record.reference,
          list(record.offsets), record.start_word, record.surah, record.ayah, record.gating]
         for record in records], ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _read_group(path: Path, models: Sequence[str], producers: Mapping[str, Mapping],
                inputs: str) -> dict | None:
    """The group at ``path`` if it is this run's, or None if it was never written.

    A group is reusable only when exactly these producers decoded exactly these rows. Any
    other group is refused rather than resumed: reusing its measurements would publish them
    under weights, a decode protocol or references that did not make them.
    """
    if not path.is_file():
        return None
    group = read_manifest(path)
    if group.get("models") != list(models):
        raise ValueError(
            f"{path} was decoded for models {group.get('models')}, not {list(models)}: resume "
            "into a fresh groups directory when the model set changes")
    if group.get("producers") != {model: dict(producer) for model, producer in producers.items()}:
        raise ValueError(
            f"{path} was decoded by other weights or another decode protocol than the ones "
            "loaded now: resume into a fresh groups directory")
    if group.get("inputs") != inputs:
        raise ValueError(
            f"{path} was decoded for other rows than this frame selects: resume into a fresh "
            "groups directory")
    return group


def _write_group(path: Path, group: Mapping) -> None:
    """Write ``group`` atomically, so a killed run leaves no half-written group to resume."""
    temporary = path.with_name(path.name + ".tmp")
    write_manifest(group, temporary)
    os.replace(temporary, path)


def _produce_group(decoders: Mapping[str, object], records: Sequence[FrameRow], *,
                   producers: Mapping[str, Mapping], inputs: str, resource: str, cache_dir: Path,
                   stream: Callable[[str, Path], Iterator[dict]]) -> dict:
    """One shard's selected rows decoded with every decoder: their items and their refusals.

    A row whose reference has no alignment in its decode (:class:`NoAlignment`) is refused for
    every model -- its margins do not exist, and the baselines must grade the same items -- and
    counted under :data:`FRAMES_SHORT`. The group records the producers and the input digest it
    was decoded under, so a later run can prove before reuse that it is resuming its own work.
    """
    from tadabur.nonpro_sources import audio_sha256

    by_index = {record.row["row"]: record for record in records}
    items: dict[str, list[dict]] = {model: [] for model in decoders}
    refused: list[str] = []
    for index, entry in enumerate(stream(resource, Path(cache_dir))):
        record = by_index.pop(index, None)
        if record is None:
            continue
        data = entry["audio"]["bytes"]
        digest = audio_sha256(data)
        if digest != record.row["audio_sha256"]:
            raise ValueError(
                f"{item_key(record.row)} is {digest}, not the recorded "
                f"{record.row['audio_sha256']}")
        source = AudioItem(
            key=item_key(record.row), surah=record.surah, ayah=record.ayah,
            start_word=record.start_word, samples=tlog_pool.default_audio(data),
            reference=record.reference, offsets=record.offsets, gating=record.gating)
        try:
            produced = {model: produced_item(decoder, source)
                        for model, decoder in decoders.items()}
        except NoAlignment:
            refused.append(source.key)
            continue
        for model in decoders:
            items[model].append(produced[model])
    if by_index:
        raise ValueError(
            f"{resource}: {len(by_index)} selected rows were not in the streamed shard, "
            f"e.g. row {min(by_index)}")
    return {"models": list(decoders),
            "producers": {model: dict(producer) for model, producer in producers.items()},
            "inputs": inputs, FRAMES_SHORT: refused, "items": items}


def produce_manifests(frame: Frame, *, decoders: Mapping[str, object], cache_dir: Path,
                      out_dir: Path, groups_dir: Path | None = None,
                      stream: Callable[[str, Path], Iterator[dict]] | None = None,
                      stop_over_budget: bool = True) -> dict:
    """Decode the frame with every decoder over one shard pass; the manifests, one per model.

    Each shard is streamed once and every clip is checked against the digest its look row
    recorded before it is decoded, so the baselines share an identical frame and audio -- and
    one download pass, which is the run's dominant cost. A shard's items are written to
    ``groups_dir`` (default ``out_dir/groups``) before the next shard is read, and a group is
    read back instead of decoded again -- but only when its recorded producers and input digest
    are this run's, so a killed run resumes its own work and never another's. Items with no
    alignment in their own decode are refused for every model and counted under
    :data:`FRAMES_SHORT`. ``stream`` is :func:`tadabur.tlog_pool.shard_rows` unless a test
    injects a fake.
    """
    stream = tlog_pool.shard_rows if stream is None else stream
    groups_dir = Path(out_dir) / GROUPS_DIR if groups_dir is None else Path(groups_dir)
    models = tuple(decoders)
    producers = {model: producer_record(model, decoder) for model, decoder in decoders.items()}
    groups = sorted(_by_shard(frame).items())
    produced: list[dict] = []
    refused: list[str] = []
    for position, ((split, shard_file), records) in enumerate(groups, start=1):
        path = _group_path(groups_dir, split, shard_file)
        inputs = _group_inputs(records)
        group = _read_group(path, models, producers, inputs)
        if group is None:
            group = _produce_group(decoders, records, producers=producers, inputs=inputs,
                                   resource=f"data/{shard_file}.parquet",
                                   cache_dir=Path(cache_dir), stream=stream)
            _write_group(path, group)
            note = ""
        else:
            note = " (resumed)"
        produced.append(group)
        refused.extend(group[FRAMES_SHORT])
        print(f"[{position}/{len(groups)}] {split}/{shard_file}: {len(records)} items{note}",
              flush=True)
    if refused:
        frame = frame.without(refused, reason=FRAMES_SHORT, stop_over_budget=stop_over_budget)
    items = {model: [item for group in produced for item in group["items"][model]]
             for model in models}
    for model in models:
        if len(items[model]) != len(frame.rows):
            raise ValueError(
                f"{model} produced {len(items[model])} items, not the frame's {len(frame.rows)}")
    return {
        model: {"producer": producers[model], "frame": frame.summary(), "items": items[model]}
        for model in models
    }


def _load_decoders(models: Sequence[str]) -> dict[str, object]:
    """The baselines loaded at the readout's one protocol (bf16 weights, batch 1, CUDA)."""
    from training import truth_baseline
    from training.decoding import Decoder

    decoders = {}
    for model in models:
        ref = truth_baseline.DEFAULT_MODELS[require_baseline_model(model)]
        pinned = {"revision": tlog_ident.BASE_REVISION} if model == "base" else {}
        decoders[model] = Decoder.load(ref, "cuda", weights_dtype="bf16",
                                       batch_size=truth_baseline.BATCH_SIZE,
                                       evaluation_set="fresh.look", **pinned)
    return decoders


def _frame_from(args) -> Frame:
    look = Path(args.look)
    fresh_dir = Path(args.fresh_dir) if args.fresh_dir is not None else look.parent
    rows = read_look_rows(look)
    decodes, reference_of, _citations = truth_panel._look_inputs(
        Path(args.decodes_dir), Path(args.ident_dir), rows,
        truth_panel._bound_label_files(fresh_dir, REPO_ROOT), repo=REPO_ROOT)
    ident = tlog_pool.read_ident_tree(tlog_fresh.FRESH_ROLES[0],
                                      ident_dir=Path(args.ident_dir))
    return carve_frame(
        rows, decodes=decodes, reference_of=reference_of,
        muraja_placement=window_placement(mp.MurajaText(QURAN_DB), ident, reference_of))


def _frame_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--look", type=Path, default=LOOK_PATH,
                        help="the fresh look manifest (only look.jsonl is ever read)")
    parser.add_argument("--fresh-dir", type=Path, default=None,
                        help="the slice directory whose provenance binds the trees "
                             "(default: --look's directory)")
    parser.add_argument("--ident-dir", type=Path, required=True,
                        help="the fresh identification tree (tlog_fresh.identify)")
    parser.add_argument("--decodes-dir", type=Path, required=True,
                        help="the fresh decode tree (tlog_fresh.decode)")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="confidence_dial_fresh", description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    frame_command = commands.add_parser(
        "frame", help="carve the panel's frame and print its summary (no GPU)")
    _frame_arguments(frame_command)
    produce_command = commands.add_parser(
        "produce", help="carve, then decode every baseline and write its manifest")
    _frame_arguments(produce_command)
    produce_command.add_argument("--cache-dir", type=Path, required=True,
                                 help="the tlog shard cache the audio is streamed from")
    produce_command.add_argument("--out-dir", type=Path, required=True,
                                 help="one subdirectory per model receives its manifest")
    produce_command.add_argument("--groups-dir", type=Path, default=None,
                                 help="where each shard's decoded items are kept, so a killed "
                                      "run resumes (default: --out-dir's groups directory)")
    produce_command.add_argument("--models", default=",".join(BASELINE_MODELS))
    args = parser.parse_args(argv)

    frame = _frame_from(args)
    print(f"frame: {json.dumps(frame.summary(), sort_keys=True)}", flush=True)
    if args.command == "frame":
        return
    models = tuple(name.strip() for name in args.models.split(",") if name.strip())
    manifests = produce_manifests(frame, decoders=_load_decoders(models),
                                  cache_dir=Path(args.cache_dir), out_dir=Path(args.out_dir),
                                  groups_dir=args.groups_dir)
    for model in models:
        directory = Path(args.out_dir) / model
        path = write_manifest(manifests[model], directory / MANIFEST_NAME)
        write_run_provenance(directory, model=model, producer=manifests[model]["producer"],
                             look_path=Path(args.look), manifest_path=path, repo=REPO_ROOT)
        print(f"{model}: {len(manifests[model]['items'])} items -> {path}", flush=True)


if __name__ == "__main__":
    main()
