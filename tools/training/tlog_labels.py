"""The ``tlog-labels/1`` format (#342): per-clip label records, shards, windows and the set.

:mod:`training.tlog_labeller` produces one record body per clip; this module stores it. It
replaces #355's provisional ``labels[T]`` + ``mask[T]`` fixture pair, which is now only the
in-memory view :func:`window_labels` returns for the trainer.

* A **record** is one clip on the clip's 40 ms lattice (frame ``f`` holds samples
  ``[640f, 640f + 640)``): the tlog ``key``, the audio digest, ``status``/``skip_reason``,
  ``frames``, the realized ``reference`` with its ``offsets`` and ``pauses``, the identified
  ``span``, one dict per ``word`` and the ``terms`` channels. ``terms`` holds only ``sub``,
  ``sukun`` and ``blank`` -- the owner's omission rule (ADR 0014 §5) is global, so there is no
  ``omit`` channel. Runs are maximal ``[start_frame, n_frames, class_id]``, sorted and
  non-overlapping across all three terms.
* A **shard** is gzipped JSON lines, one record per clip in strictly increasing ``row``.
* A **window** is cut by sample, not by frame index: the training hop is 2.5 s (62.5 frames),
  so an odd window sits half a frame off the clip lattice. Window frame ``k`` takes the clip
  frame holding its centre ``start_sample + 640k + 320``, and the ``IGNORE_INDEX`` under a
  False mask bit otherwise.
* A **label set** is the shard directory plus ``labels.manifest.json`` and
  ``provenance.json`` (:func:`training.lineage.write_provenance`). The labeller's only legal
  parent is the base teacher, and only ``tlog`` audio may be labelled.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator, Mapping, Sequence
from pathlib import Path

import numpy as np

from tadabur.phoneme_sifat import soft_pair_partner
from tadabur.phoneme_vocab import (
    GRADING_EQUIVALENTS,
    NUM_STUDENT_CLASSES,
    PHONEME_PAD_ID,
    STUDENT_CHAR_TO_ID,
    STUDENT_ID_TO_CHAR,
    SUKUN_ID,
)
from tadabur.tlog_index import sha256_file, write_bytes, write_json, write_shard
from training import lineage
from training.tashkeel_eval import SHORT_VOWELS
from training.windowing import feature_frames_for_samples, muaalem_lattice_length

FORMAT = "tlog-labels/1"
TERMS = ("sub", "sukun", "blank")

#: What each arm trains: one constant #346 imports instead of restating the term sets.
ARM_TERMS = {
    "control": (),
    "labels": ("sub",),
    "labels_sukun": ("sub", "sukun", "blank"),
}

SKIP_REASONS = frozenset({
    "phonetizer_fallback", "no_reference_label", "too_few_frames",
    "nonfinite_margin", "not_identified", "sukun_char_in_reference",
    "broken_window_pass",
})

RULES = ("agree", "ineligible", "omitted", "unsure", "confident")
WORD_FIELDS = frozenset({"rule", "margin", "flipped", "ops", "sites"})
RECORD_FIELDS = frozenset({
    "key", "audio_sha256", "status", "skip_reason", "frames", "samples", "reference",
    "offsets", "pauses", "span", "words", "terms",
})

#: Matches :data:`training.distill_loss.IGNORE_INDEX`; kept here because reading a label set
#: must not import torch.
IGNORE_INDEX = -100

#: The lattice the labels live on: 16 kHz audio, one frame per 640 samples (40 ms).
SAMPLE_RATE = 16_000
SAMPLES_PER_FRAME = 640
_HALF_FRAME = SAMPLES_PER_FRAME // 2

#: The student classes a ``sub`` run may carry: the harakat and both letters of every soft pair.
_SUB_IDS = frozenset(
    STUDENT_CHAR_TO_ID[char]
    for char in SHORT_VOWELS
    | {char for char in STUDENT_ID_TO_CHAR if soft_pair_partner(char) is not None}
)

MANIFEST_NAME = "labels.manifest.json"
PROVENANCE_SLICE = "tlog.training.v2"
REQUIRED_PARAMETERS = ("unsure_margin", "max_sukun_frames", "flip_recipe")
LABEL_SOURCE = "tlog"

#: What a set must record about its inputs: the row set and both digests, the phonetizer, and
#: the decode protocol whose margins `unsure_margin` was tuned on.
REQUIRED_INPUTS = (
    "row_set", "rows_sha256", "identification_sha256", "phonetizer_version", "posteriors",
)
_POSTERIORS_PROTOCOL = "whole-item"
_DIGEST = re.compile(r"[0-9a-f]{64}")


def lattice_frames(samples: int) -> int:
    """A clip's 40 ms lattice length from its sample count, on the teacher's own geometry.

    The extractor drops a fixed sample offset before stacking, so this is not
    ``ceil(samples / 640)``; :mod:`training.windowing` owns the relation the decoder uses.
    """
    return muaalem_lattice_length(feature_frames_for_samples(samples))

# A label shard's one location, mirroring the tlog audio walk (#337): the trainer opens
# ``(split, shard_file)`` and the label shard is beside it by this rule.
def label_shard_path(split: str, shard_file: str) -> str:
    """The shard's path relative to the label set's root."""
    return f"labels/{split}/{shard_file}.jsonl.gz"


def _validate_inputs(inputs: Mapping, parent: Mapping) -> None:
    """Refuse a set whose declared inputs cannot tie its labels to the run that made them.

    The posteriors block names the whole-item protocol, binds its producer to the sole base
    parent, and carries a :class:`training.decoding.DecodeFingerprint`-shaped record (policy
    included) so ``unsure_margin`` cannot be read under a different dtype, device or batching.
    """
    from training.decoding import INFERENCE_POLICY, SPANS, WEIGHTS_DTYPES

    missing = [name for name in REQUIRED_INPUTS if name not in inputs]
    if missing:
        raise ValueError(f"the manifest must record its inputs; missing {missing}")
    for name in ("rows_sha256", "identification_sha256"):
        if not _DIGEST.fullmatch(str(inputs[name])):
            raise ValueError(f"inputs.{name} must be a 64-hex SHA-256, got {inputs[name]!r}")
    for name in ("row_set", "phonetizer_version"):
        if not str(inputs[name]).strip():
            raise ValueError(f"inputs.{name} must not be empty")

    posteriors = inputs["posteriors"]
    if not isinstance(posteriors, Mapping):
        raise ValueError("inputs.posteriors must record the labeller's decode protocol")
    if posteriors.get("protocol") != _POSTERIORS_PROTOCOL:
        raise ValueError(f"the labeller reads {_POSTERIORS_PROTOCOL} posteriors, "
                         f"not {posteriors.get('protocol')!r}")
    declared = posteriors.get("model_ref")
    if declared != parent.get("path"):
        raise ValueError(f"inputs.posteriors.model_ref names {declared!r}, not the base "
                         f"teacher at {parent.get('path')!r}: h448 is a warm start, not a "
                         "labeller")

    fingerprint = posteriors.get("fingerprint")
    if not isinstance(fingerprint, Mapping):
        raise ValueError("inputs.posteriors must carry the producer's decode fingerprint")
    expected = {"model", "mode", "weights_dtype", "batch_size", "device_type", "autocast",
                "policy"}
    # `tau_s` arrived with the 44-class arms (#346); the labeller is the 43-class base
    # teacher, so a legacy record without it and one with it null are both the same download.
    if set(fingerprint) - expected - {"tau_s"} or expected - set(fingerprint):
        raise ValueError(f"the posteriors fingerprint needs {sorted(expected)} and may add "
                         f"tau_s, got {sorted(fingerprint)}")
    tau_s = fingerprint.get("tau_s")
    if tau_s is not None and (isinstance(tau_s, bool) or not isinstance(tau_s, (int, float))):
        raise ValueError("the posteriors fingerprint's tau_s must be a number or null")
    if tau_s is not None:
        raise ValueError(
            "the labeller is the 43-class base teacher, which has no sukun gate: the "
            "fingerprint's tau_s must be absent or null"
        )
    model, mode, policy = fingerprint["model"], fingerprint["mode"], fingerprint["policy"]
    if not isinstance(model, str) or not model.strip():
        raise ValueError("the posteriors fingerprint must name its model")
    if mode != SPANS:
        raise ValueError(f"the labeller reads {SPANS} posteriors, not {mode!r}")
    if policy != INFERENCE_POLICY:
        raise ValueError(f"the posteriors fingerprint records policy {policy!r}, "
                         f"not {INFERENCE_POLICY!r}")
    if fingerprint["weights_dtype"] not in WEIGHTS_DTYPES:
        raise ValueError(f"the posteriors fingerprint records weights dtype "
                         f"{fingerprint['weights_dtype']!r}, not one of {sorted(WEIGHTS_DTYPES)}")
    if not isinstance(fingerprint["device_type"], str) or not fingerprint["device_type"].strip():
        raise ValueError("the posteriors fingerprint must name a device type")
    if not isinstance(fingerprint["autocast"], bool):
        raise ValueError("the posteriors fingerprint must record autocast as a bool")
    batch_size = fingerprint["batch_size"]
    if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size <= 0:
        raise ValueError(f"the posteriors fingerprint must record a positive batch size, "
                         f"got {batch_size!r}")

#: The one legal parent's identity: its name and hub path. A weights digest may ride along.
_BASE_TEACHER = lineage.base_parent()
_BASE_PARENT_FIELDS = ("name", "path")


def _is_base_teacher(parent: Mapping) -> bool:
    """Whether ``parent`` names the base teacher; extra fields (a pin digest) are allowed."""
    return all(parent.get(field) == _BASE_TEACHER[field] for field in _BASE_PARENT_FIELDS)


def make_record(
    key: Mapping,
    audio_sha256: str,
    body: Mapping,
    *,
    reference: str,
    offsets: Sequence[int],
    pauses: Sequence[int],
    span: Mapping | None,
    samples: int,
) -> dict:
    """One clip's record from the labeller's body (:func:`training.tlog_labeller.label_item`)."""
    return {
        "key": dict(key),
        "audio_sha256": audio_sha256,
        "status": body["status"],
        "skip_reason": body["skip_reason"],
        "frames": body["frames"],
        "samples": samples,
        "reference": reference,
        "offsets": list(offsets),
        "pauses": list(pauses),
        "span": span,
        "words": list(body["words"]),
        "terms": {term: [list(run) for run in body["terms"][term]] for term in TERMS},
    }


def skipped_record(
    key: Mapping, audio_sha256: str, *, frames: int, samples: int, reason: str
) -> dict:
    """A record for an item the engine never saw (``phonetizer_fallback``, ``not_identified``)."""
    if reason not in SKIP_REASONS:
        raise ValueError(f"{reason!r} is not a declared skip reason")
    return {
        "key": dict(key),
        "audio_sha256": audio_sha256,
        "status": "skipped",
        "skip_reason": reason,
        "frames": frames,
        "samples": samples,
        "reference": "",
        "offsets": [],
        "pauses": [],
        "span": None,
        "words": [],
        "terms": {term: [] for term in TERMS},
    }


def validate_record(record: Mapping) -> None:
    """Refuse a record that breaks the format: raises ``ValueError`` naming the field."""
    if set(record) != RECORD_FIELDS:
        missing = sorted(RECORD_FIELDS - set(record))
        raise ValueError(f"a record needs exactly {sorted(RECORD_FIELDS)}"
                         + (f"; missing {missing}" if missing else ""))
    if set(record["key"]) != {"split", "shard_file", "row"}:
        raise ValueError(f"a record key needs split, shard_file and row, got {set(record['key'])}")
    frames = record["frames"]
    if not isinstance(frames, int) or frames < 0:
        raise ValueError(f"frames must be a non-negative int, got {frames!r}")
    samples = record["samples"]
    if not isinstance(samples, int) or samples < 0:
        raise ValueError(f"samples must be a non-negative int, got {samples!r}")
    if frames != lattice_frames(samples):
        raise ValueError(f"{frames} frames do not match the {lattice_frames(samples)}-frame "
                         f"lattice of {samples} samples")
    terms = record["terms"]
    if set(terms) != set(TERMS):
        raise ValueError(f"terms must be exactly {list(TERMS)}, got {sorted(terms)}")

    status = record["status"]
    if status == "labelled":
        if record["skip_reason"] is not None:
            raise ValueError("a labelled record cannot carry a skip reason")
        _validate_words(record["words"])
    elif status == "skipped":
        if record["skip_reason"] not in SKIP_REASONS:
            raise ValueError(f"{record['skip_reason']!r} is not a declared skip reason")
        if record["words"] or any(terms[term] for term in TERMS):
            raise ValueError("a skipped record carries no words and no terms")
    else:
        raise ValueError(f"status must be 'labelled' or 'skipped', got {status!r}")

    occupied: list[tuple[int, int]] = []
    for term in TERMS:
        previous_end = 0
        for run in terms[term]:
            start, length, class_id = _validated_run(run, frames)
            if start < previous_end:
                raise ValueError(f"{term} runs must be sorted and not overlap: {run}")
            previous_end = start + length
            _validate_class(term, class_id)
            occupied.append((start, start + length))
    occupied.sort()
    for (_, first_end), (second_start, _) in zip(occupied, occupied[1:]):
        if second_start < first_end:
            raise ValueError("term runs overlap across terms")


def _validated_run(run: Sequence[int], frames: int) -> tuple[int, int, int]:
    """``(start, length, class_id)``, refused unless it lies inside ``[0, frames)``."""
    if not isinstance(run, (list, tuple)) or len(run) != 3:
        raise ValueError(f"a term run is [start_frame, n_frames, class_id], got {run!r}")
    if not all(isinstance(value, int) and not isinstance(value, bool) for value in run):
        raise ValueError(f"a term run holds integers, got {run!r}")
    start, length, class_id = run
    if start < 0 or length <= 0 or start + length > frames:
        raise ValueError(f"a term run must lie inside the clip's {frames} frames, got {run!r}")
    return start, length, class_id


def _validate_class(term: str, class_id: int) -> None:
    """The term's own class: sukun is 43, blank 0, and ``sub`` only a haraka or soft letter."""
    if not 0 <= class_id < NUM_STUDENT_CLASSES:
        raise ValueError(f"class {class_id} is outside the student vocabulary")
    if term == "sukun" and class_id != SUKUN_ID:
        raise ValueError(f"a sukun run must carry class {SUKUN_ID}, got {class_id}")
    if term == "blank" and class_id != PHONEME_PAD_ID:
        raise ValueError(f"a blank run must carry class {PHONEME_PAD_ID}, got {class_id}")
    if term == "sub" and class_id not in _SUB_IDS:
        raise ValueError(f"a sub run must carry a haraka or soft-pair letter, got class {class_id}")


def _validate_words(words: Sequence[Mapping]) -> None:
    for word in words:
        if not isinstance(word, Mapping) or set(word) != WORD_FIELDS:
            raise ValueError(f"a word needs exactly {sorted(WORD_FIELDS)}, got {word!r}")
        if word["rule"] not in RULES:
            raise ValueError(f"{word['rule']!r} is not a word rule")


def write_label_shard(records: Iterable[Mapping], path: Path) -> None:
    """Write one shard as sorted-key, timestamp-free gzipped JSON lines in row order.

    The shard is written only after every record validates, so a refused batch leaves no file.
    """
    write_shard(list(_validated(records)), Path(path))


def _require_shard_identity(relative: str, records: Sequence[Mapping]) -> None:
    """Refuse a shard whose records are keyed to another tlog shard (the join would lie)."""
    for record in records:
        key = record["key"]
        expected = label_shard_path(key["split"], key["shard_file"])
        if relative != expected:
            raise ValueError(f"{relative} holds a record keyed to {expected}")


def _validated(records: Iterable[Mapping]) -> Iterator[Mapping]:
    """Each record after validation, refused unless ``row`` strictly increases."""
    previous_row = None
    for record in records:
        validate_record(record)
        row = record["key"]["row"]
        if previous_row is not None and row <= previous_row:
            raise ValueError(f"shard rows must strictly increase, got {previous_row} then {row}")
        previous_row = row
        yield record


def read_label_shard(path: Path) -> Iterator[dict]:
    """Stream one shard's records, validating each; a corrupt record is an error."""
    with gzip.open(Path(path), "rt", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                record = json.loads(line)
                validate_record(record)
                yield record


def window_base_frame(start_sample: int) -> int:
    """The clip frame holding a window's first row's centre.

    Window row ``k`` is centred at ``start_sample + 640k + 320`` and takes the clip frame that
    holds the centre, so a start must be a non-negative multiple of half a frame. The one
    definition both :func:`window_labels` and the #342 labeller's window passes use.
    """
    if start_sample < 0 or start_sample % _HALF_FRAME:
        raise ValueError(
            f"start_sample must be a non-negative multiple of {_HALF_FRAME}, got {start_sample}"
        )
    return (start_sample + _HALF_FRAME) // SAMPLES_PER_FRAME


def window_labels(
    record: Mapping,
    start_sample: int,
    n_frames: int,
    terms: Sequence[str],
) -> tuple[np.ndarray, np.ndarray]:
    """Cut one training window's ``(labels int64[n], mask bool[n])`` by sample.

    Window frame ``k`` is centred at ``start_sample + 640k + 320`` and takes the clip frame
    that holds the centre. A frame of a term not in ``terms``, an unlabelled frame and the
    padding past the clip are ``IGNORE_INDEX`` under a False mask bit.
    """
    unknown = [term for term in terms if term not in TERMS]
    if unknown:
        raise ValueError(f"{unknown} are not label terms; the terms are {list(TERMS)}")

    # Window frame k covers clip frame base + k; slice each run (not each frame) into the
    # window so a record costs one vector assignment per run, not one Python step per frame.
    base = window_base_frame(start_sample)
    labels = np.full(n_frames, IGNORE_INDEX, dtype=np.int64)
    mask = np.zeros(n_frames, dtype=bool)
    for term, runs in record["terms"].items():
        if term not in terms:
            continue
        for start, length, class_id in runs:
            first = max(start - base, 0)
            last = min(start + length - base, n_frames)
            if first < last:
                labels[first:last] = class_id
                mask[first:last] = True
    return labels, mask


class _RuleCounts:
    """The per-rule statistics accumulator: words, frames, sukun sites and skipped items."""

    def __init__(self) -> None:
        self.words: Counter[str] = Counter()
        self.frames: Counter[str] = Counter()
        self.sites: defaultdict[str, Counter[str]] = defaultdict(Counter)
        self.skipped: Counter[str] = Counter()

    def add(self, record: Mapping) -> None:
        if record["status"] == "skipped":
            self.skipped[record["skip_reason"]] += 1
            return
        for word in record["words"]:
            self.words[word["rule"]] += 1
            for _, case, outcome in word["sites"]:
                self.sites[case][outcome] += 1
        for term, runs in record["terms"].items():
            self.frames[term] += sum(length for _, length, _ in runs)

    def as_dict(self) -> dict:
        return {
            "words": dict(self.words),
            "frames": dict(self.frames),
            "sites": {case: dict(outcomes) for case, outcomes in self.sites.items()},
            "skipped": dict(self.skipped),
        }


def rule_counts(records: Iterable[Mapping]) -> dict:
    """What the real run reports: words per rule, frames per term, sukun sites, skipped items."""
    counts = _RuleCounts()
    for record in records:
        counts.add(record)
    return counts.as_dict()


def write_label_set(
    out_dir: Path,
    shards: Mapping[str, Iterable[Mapping]],
    *,
    parents: Iterable[Mapping],
    parameters: Mapping,
    inputs: Mapping,
    code_commit: str,
    source: str = LABEL_SOURCE,
    extra_files: Mapping[str, bytes] | None = None,
) -> Path:
    """Write a label set (shards, manifest, provenance); returns the manifest's path.

    ``shards`` maps each shard's path relative to ``out_dir`` to its records; each iterable is
    consumed once, in sorted path order, so the set streams shard by shard. ``extra_files``
    are generation artifacts published with the set (the driver's identification rows), keyed
    by path relative to ``out_dir``: they are written inside this call and removed with the
    shards when it fails, so a failed generation leaves no published directory. The run's
    parents must be the base teacher alone, ``source`` must be ``tlog``, and the three run
    parameters are required: a persisted label set must say how it was made. The declared
    inputs and parameters are checked by :func:`training.lineage.require_clean` before
    anything is written, and an output directory that already holds a published set is
    refused rather than overwritten.
    """
    if source != LABEL_SOURCE:
        raise ValueError(f"only {LABEL_SOURCE!r} audio may be labelled, got {source!r}")
    parents = [dict(parent) for parent in parents]
    if len(parents) != 1 or not _is_base_teacher(parents[0]):
        raise ValueError("a label set descends from the base teacher alone "
                         f"({_BASE_TEACHER['name']} at {_BASE_TEACHER['path']}); h448 is a "
                         "warm start, not a labeller")
    missing = [name for name in REQUIRED_PARAMETERS if name not in parameters]
    if missing:
        raise ValueError(f"the manifest must record every run parameter; missing {missing}")
    flip_recipe = parameters["flip_recipe"]
    lineage.require_clean({
        "kind": "label",
        "source": source,
        "parents": parents,
        "data_slices": [PROVENANCE_SLICE],
        "parameters": dict(parameters),
        "inputs": dict(inputs),
        "code_commit": code_commit,
    })
    _validate_inputs(inputs, parents[0])
    if inputs["row_set"] != PROVENANCE_SLICE:
        raise ValueError(f"a label set labels {PROVENANCE_SLICE}, "
                         f"not {inputs['row_set']!r}")

    root = Path(out_dir)
    if (root / MANIFEST_NAME).exists() or (root / lineage.FILENAME).exists():
        raise ValueError(f"{root} already holds a published label set; write a new generation "
                         "rather than overwriting one")
    counts = _RuleCounts()
    any_flipped = False
    shard_entries = []
    written: list[Path] = []
    manifest_path = root / MANIFEST_NAME
    complete = False
    try:
        for relative in sorted(shards):
            records = list(_validated(shards[relative]))
            _require_shard_identity(relative, records)
            write_shard(records, root / relative)
            written.append(root / relative)
            for record in records:
                counts.add(record)
                any_flipped = any_flipped or any(word["flipped"] for word in record["words"])
            labelled = sum(record["status"] == "labelled" for record in records)
            shard_entries.append({
                "path": relative,
                "sha256": sha256_file(root / relative),
                "records": len(records),
                "labelled": labelled,
                "skipped": len(records) - labelled,
            })
        if flip_recipe == "none" and any_flipped:
            raise ValueError("a run that recorded flip_recipe 'none' cannot have flipped words")
        if flip_recipe != "none" and not any_flipped:
            raise ValueError("a flip recipe that flipped nothing in the whole set cannot have run")

        for relative, data in sorted((extra_files or {}).items()):
            write_bytes(root / relative, data)
            written.append(root / relative)

        shard_paths = [root / entry["path"] for entry in shard_entries]
        lineage.write_provenance(
            root,
            kind="label",
            parents=parents,
            data_slices=[inputs["row_set"]],
            label_files=shard_paths,
            source=source,
            repo=root.resolve(),
        )
        write_json({
            "format": FORMAT,
            "lattice": {"sample_rate": SAMPLE_RATE, "samples_per_frame": SAMPLES_PER_FRAME},
            "ignore_index": IGNORE_INDEX,
            "vocabulary": list(STUDENT_ID_TO_CHAR),
            "terms": list(TERMS),
            "arm_terms": {arm: list(terms) for arm, terms in ARM_TERMS.items()},
            "grading_fold": dict(GRADING_EQUIVALENTS),
            "parameters": dict(parameters),
            "inputs": dict(inputs),
            "code_commit": code_commit,
            "parents": parents,
            "shards": shard_entries,
            "statistics": counts.as_dict(),
        }, manifest_path)
        complete = True
    finally:
        # Nothing here existed before this call (the guard above refused a published set), so
        # a failed call removes only what it wrote -- no orphan shards, no half-written set.
        if not complete:
            for path in [*written, root / lineage.FILENAME, manifest_path]:
                path.unlink(missing_ok=True)
    return manifest_path


def load_label_shard(manifest_path: Path, split: str, shard_file: str) -> dict[int, dict]:
    """One tlog shard's labels keyed by row; the digest must match the manifest's."""
    manifest_path = Path(manifest_path)
    manifest = read_label_manifest(manifest_path)
    relative = label_shard_path(split, shard_file)
    entry = next((shard for shard in manifest["shards"] if shard["path"] == relative), None)
    if entry is None:
        raise ValueError(f"{manifest_path} names no shard {relative}")
    path = manifest_path.parent / relative
    if sha256_file(path) != entry["sha256"]:
        raise ValueError(f"{path} no longer matches the manifest's digest")
    return {record["key"]["row"]: record for record in read_label_shard(path)}


def shard_listing_digest(manifest_path: Path) -> str:
    """SHA-256 of a label set's shard listing: every shard's path and digest, order-free.

    The manifest's digest already pins the set, but it also covers the statistics and the code
    commit; this digest names only the shards a run trained on, so a provenance slice can say
    which label files the run read without depending on how the manifest happens to list them.
    """
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    listing = sorted((str(shard["path"]), str(shard["sha256"]))
                     for shard in manifest["shards"])
    canonical = json.dumps(listing, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def read_label_manifest(manifest_path: Path) -> dict:
    """A parsed manifest, refused unless its format and term channels are the ones we know."""
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    if manifest.get("format") != FORMAT:
        raise ValueError(f"expected a {FORMAT} manifest, got {manifest.get('format')!r}")
    if set(manifest.get("terms", ())) != set(TERMS):
        raise ValueError(f"the manifest's terms must be {list(TERMS)}, "
                         f"got {manifest.get('terms')}")
    return manifest


def read_label_set(manifest_path: Path) -> Iterator[dict]:
    """Stream every record of the shards the manifest names, refusing a changed shard.

    The manifest's format and term channels are checked first: a persisted label set whose
    version the reader does not know must be refused, not streamed into the trainer.
    """
    manifest_path = Path(manifest_path)
    manifest = read_label_manifest(manifest_path)
    for shard in manifest["shards"]:
        path = manifest_path.parent / shard["path"]
        if sha256_file(path) != shard["sha256"]:
            raise ValueError(f"{path} no longer matches the manifest's digest")
        yield from read_label_shard(path)
