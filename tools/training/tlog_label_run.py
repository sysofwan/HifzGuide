"""The #342 real-run driver: tlog rows → the per-word labeller → a label set, and its gate.

Two commands, from ``tools/`` on the GPU box::

    python -m training.tlog_label_run gate --look <fresh/look.jsonl> --cache-dir <scratch> \
        --unsure-margin T --max-sukun-frames C --out <report.json>

    python -m training.tlog_label_run run --rows N --unsure-margin T --max-sukun-frames C \
        --out-dir <scratch/labels> --groups-dir <scratch/groups> --cache-dir <scratch/cache> \
        --subops-report <scratch/subops.json>

``run`` labels exactly the first ``N`` rows of the frozen walk (architect r9 R1: an exact
prefix, never whole shards, and never a fresh-slice row), one shard at a time. Each shard's
records, identification facts and (h2) sub-op counts are kept in ``groups_dir`` before the
next shard is read; a rerun reuses a finished group only when its recorded inputs -- the
config, the row digests, the audio digests, the phonetizer version and the teacher's decode
fingerprint -- are this run's. The label set is one all-or-nothing
:func:`training.tlog_labels.write_label_set` at the end, from the group files, with the
identification facts it hashes written inside the same transaction as ``ident.jsonl.gz``
(prefix order), so the manifest's ``identification_sha256`` recomputes and a failed
publication leaves nothing behind. After the set is written, the run sums its shards' sub-op
counts into ``--subops-report`` and exits 2 when the mapping loss (``uncovered`` +
``neighbour`` lost ops) is non-zero -- the owner-approved stop, checked once at the end, never
mid-run. The counts are diagnostics: they are not in the label records or the manifest.

``label_clip`` turns one clip into a ``tlog-labels/1`` record, labelled or skipped, never
raising for a bad clip. The window passes are the trainer's own in both directions: the same
:func:`training.tlog_flip.window_starts` at the config hop, each cut with
:func:`training.distill_stream.cut_window`, and the teacher read through the trainer's own
feature padding and mask-free forward (:class:`_TrainerTeacher`), not the decoder's
variable-length span pass. A numerically broken pass -- whole or window -- is refused as
``broken_window_pass``; a reference the posteriors cannot align is the labeller's own
``too_few_frames``. A fresh-look row carries no ``duration_s``; the identifier is handed the
duration the loaded audio gives.

``gate`` labels a salted sample of ``fresh.look`` twice -- the real window agreement and an
all-agree one (``agreed_classes(T, [(0, whole)])``, the same real ``flipped``) -- and reports
what the agreement rule cost, then exits non-zero when a rail trips, so the launcher's ``check``
sees the refusal. No label set is written. The report records the run's parameters, the sample
and its look-file digest, and the producer's identity, so a committed report ties to the run
that made it. Measure (i) folds the trainer's logits before the argmax, the labeller's own
class space. Measure (d) joins the #339 panel's clips to their owner verdicts and reports the
measured word margins split teacher-right / teacher-wrong / unclear / unanswered, with the
panel's digests, a per-item table (id, strata, rule, ops, margin) and the margins split
eligible-differing vs agree; the sample's own words-with-ops distribution stays beside it.
Measure (h1) is the substitution sites of the unsure words the run labelled; (h2), the rail, is
every eligible word's sub ops whatever its margin, split by op kind and by lost cause (blank /
third class / uncovered / neighbour). ``flip_causes`` splits the flipped words by the first
flipping window's decode (length / harakat-soft / other), report only. Measure (g)
(identification parity) compares against #337's look ident tree, word span included, and is
reported, not a rail -- it is informational. ``cost`` times only the per-clip analysis and is
union-wide over every decoded clip (the sample plus the panel's own), with ``decoded_clips``
spelling out its denominator; the sample streams most of the clean shards for a few hundred
rows, while the full run streams each shard once, so the run's I/O per clip is far smaller.
"""

from __future__ import annotations

import argparse
import bisect
import dataclasses
import gzip
import hashlib
import json
import subprocess
import sys
import time
from collections import Counter
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from itertools import islice
from pathlib import Path

import numpy as np

from tadabur import panel_rules, tlog_fresh, tlog_ident, tlog_pool, tlog_schedule
from tadabur.phoneme_vocab import fold_to_grading
from tadabur.tlog_index import read_jsonl, sha256_file, write_json, write_jsonl
from training import distill_data, lineage, tlog_flip, tlog_labeller, tlog_labels
from training.confidence_dial import (
    reference_label_positions, whole_item_alignment, word_spans,
)
from training.decoding import SPANS
from training.distill_stream import cut_window
from training.tlog_labeller import label_item

ROOT = Path(__file__).resolve().parents[2]
#: The one fresh slice the gate reads; :func:`confidence_dial_fresh.read_look_rows` refuses
#: any other file, and no confirm manifest is opened.
LOOK_PATH = ROOT / "tools" / "tadabur" / "tlog" / "fresh" / "look.jsonl"
#: The frozen walk's consumed head (architect r9 R1): no prefix may exceed it.
MAX_WALK_ROWS = tlog_fresh.WALK_CONSUMED_ROWS
#: The trainer's window: 5 s at the arm's 2.56 s hop (40,960 samples).
WINDOW_SECONDS = distill_data.WINDOW_SECONDS
DEFAULT_HOP = 40_960
#: The gate's sample size and its salt, as the architect's ruling names them.
GATE_SIZE = 500
GATE_SALT = "tlog-fresh-2026-11:labeller-gate"
#: The gate's sanity rails: a share strictly above one of these stops the run.
STOP_SHARE = 0.20
STOP_FLIP_RATE = 0.30
#: Gate measure (i) covers this many labelled clips that have windows.
PARITY_CLIPS = 8
#: Gate measure (h2)'s lost-op causes: the classes an op's anchor windows hear outside its
#: pair, or the ownership the op lost to (`sub_op_outcomes`).
SUB_CAUSES = ("blank", "third_class", "uncovered", "neighbour")
#: Measure (h)'s report-only flip causes (never a rail); ``flipped_words`` is the total.
FLIP_CAUSES = ("harakat_soft", "length", "other")
#: The item-clustered bootstrap behind each lost-share interval: seeded, so a report repeats.
BOOTSTRAP_DRAWS = 1000
BOOTSTRAP_SEED = 20_261_206
#: One finished shard's resume unit: a head line (stamp, ident facts), then one record per line.
GROUP_SUFFIX = ".group.jsonl"
#: The identification facts the manifest's ``identification_sha256`` hashes, beside the set.
IDENT_NAME = "ident.jsonl.gz"


@dataclass(frozen=True)
class RunConfig:
    """The run's tuned parameters; every one is required (owner-approved after the gate)."""

    unsure_margin: float
    max_sukun_frames: int
    hop_samples: int
    d_max_seconds: float


# --- the walk prefix and the sealed-row guard ---------------------------------------------------


def walk_prefix(rows: Sequence[Mapping], schedule: tlog_schedule.Schedule, n: int) -> list[dict]:
    """The first ``n`` rows of the frozen walk, as :func:`tlog_schedule.interleave_order` orders them."""
    if n < 1:
        raise ValueError(f"the walk prefix must be at least one row, got {n}")
    if n > len(rows):
        raise ValueError(f"the walk has {len(rows)} rows, not the {n} the prefix asks for")
    if n > MAX_WALK_ROWS:
        raise ValueError(f"the frozen walk's consumed head is {MAX_WALK_ROWS} rows; {n} would "
                         "need the fit's skip logic, which this run refuses")
    return [dict(row) for row in islice(tlog_schedule.interleave_order(rows, schedule), n)]


def require_label_rows(
    rows: Iterable[Mapping],
    *,
    v2_rows: Iterable[Mapping],
    sealed_keys: Iterable[tuple[str, str, int]],
) -> None:
    """Refuse a row the label set may not hold: not v2, or a sealed fresh-slice key."""
    v2 = {tlog_pool.row_key(row) for row in v2_rows}
    sealed = set(sealed_keys)
    for row in rows:
        key = tlog_pool.row_key(row)
        if key not in v2:
            raise ValueError(f"{key} is not a {tlog_labels.PROVENANCE_SLICE} row")
        if key in sealed:
            raise ValueError(f"{key} is a sealed fresh-slice row: never a label source")


# --- one clip ------------------------------------------------------------------------------------


@dataclass(frozen=True)
class _Analysis:
    """One clip's records plus what the gate measures on the same single decode pass."""

    record: dict
    comparison: dict | None
    facts: Mapping | None
    windows: tuple[np.ndarray, ...]
    window_classes: tuple[np.ndarray, ...]
    starts: tuple[int, ...]
    whole: np.ndarray | None
    reference: str | None
    offsets: tuple[int, ...]
    flipped: tuple[bool, ...]
    all_agree: np.ndarray | None
    frame_count: int
    #: Every eligible word's ``sub_*`` outcomes (architect r10 R1's (h2) population).
    sub_ops: tuple = ()
    #: Per word, its first flipping window's cause or ``None`` (measure (h)'s report split).
    flip_causes: tuple = ()


def label_clip(
    row: Mapping,
    samples: np.ndarray,
    *,
    decoder,
    identify: Callable[[Mapping, str], Mapping],
    reference_of: Callable[[Mapping], tuple],
    config: RunConfig,
    window_posteriors: Callable[[Sequence[np.ndarray]], Sequence[np.ndarray]] | None = None,
) -> dict:
    """One clip's ``tlog-labels/1`` record; a bad clip is a counted skip, never a raise.

    ``window_posteriors`` is the producer of the training windows' log-posteriors. The real
    run and gate pass the trainer's own teacher path (:class:`_TrainerTeacher`); without it,
    the decoder's masked span pass is used, which is the synthetic test seam and not the
    trainer's input path.
    """
    return _analyse(row, samples, decoder=decoder, identify=identify,
                    reference_of=reference_of, config=config,
                    window_posteriors=window_posteriors).record


def _analyse(
    row: Mapping,
    samples: np.ndarray,
    *,
    decoder,
    identify: Callable[[Mapping, str], Mapping],
    reference_of: Callable[[Mapping], tuple],
    config: RunConfig,
    window_posteriors: Callable[[Sequence[np.ndarray]], Sequence[np.ndarray]] | None = None,
    collect_sub_ops: bool = False,
) -> _Analysis:
    key = {name: row[name] for name in ("split", "shard_file", "row")}
    audio_sha256 = row["audio_sha256"]
    total = int(np.asarray(samples).size)
    frames = tlog_labels.lattice_frames(total)
    duration = float(row["duration_s"]) if row.get("duration_s") is not None \
        else total / distill_data.SAMPLE_RATE
    # The identifier's record is keyed to the row's audio facts; a fresh-look manifest row
    # carries no duration, so it is supplied from the audio the driver just read.
    audio_row = {**dict(row), "duration_s": duration}

    def skipped(reason: str, facts: Mapping | None = None) -> _Analysis:
        record = tlog_labels.skipped_record(
            key, audio_sha256, frames=frames, samples=total, reason=reason)
        return _Analysis(record, None, facts, (), (), (), None, None, (), (), None, frames)

    if duration > config.d_max_seconds:
        return skipped("not_identified")
    text = decoder.decode_spans([samples])[0]
    try:
        facts = identify(audio_row, text)
    except ValueError:
        return skipped("not_identified")
    if not _placeable(facts):
        return skipped("not_identified", facts)
    try:
        reference, offsets, _ = reference_of(facts)
    except (ValueError, KeyError, IndexError):
        return skipped("phonetizer_fallback", facts)

    whole = np.asarray(decoder.span_log_posteriors([samples])[0])
    starts = tuple(tlog_flip.window_starts(total, config.hop_samples))
    windows = tuple(cut_window(samples, start) for start in starts)
    window_pass = window_posteriors or decoder.span_log_posteriors
    passes = tuple(zip(starts, window_pass(list(windows)))) if windows else ()
    window_classes = tuple(fold_to_grading(posteriors).argmax(axis=-1)
                           for _, posteriors in passes)
    words = len(offsets) - 1
    span = {"assigned_label": facts["assigned_label"], "word_from": facts["word_from"],
            "word_to": facts["word_to"]}

    def body(agreed: np.ndarray, flipped: Sequence[bool],
             sets: Sequence[frozenset[int]] | None = None) -> dict:
        return label_item(
            whole, reference, offsets, unsure_margin=config.unsure_margin,
            flipped=list(flipped), max_sukun_frames=config.max_sukun_frames,
            agreed_classes=agreed, window_class_sets=sets,
        )

    try:
        # The whole pass is read through the window agreement first: a numerically broken
        # whole pass is the same counted skip as a broken window, never a raise.
        all_agree = tlog_flip.agreed_classes(frames, [(0, whole)])
        agreed = tlog_flip.agreed_classes(frames, passes)
        # The per-frame window class sets the sub term reads: a window hearing the reference
        # class agrees with the CE target, so a split pair still places the label.
        window_sets = tlog_flip.window_class_sets(frames, passes) if passes else None
        causes = tlog_flip.flip_causes(whole, passes, reference, offsets)
    except tlog_flip.BrokenWindowPass:
        return skipped("broken_window_pass", facts)
    except ValueError:
        # The reference has no alignment on the whole pass: the labeller's own skip reason,
        # read through the all-agree agreement (the real windows add nothing there).
        unaligned = (False,) * words
        unaligned_body = body(all_agree, unaligned)
        record = _record(key, audio_sha256, unaligned_body, reference, offsets, span, total)
        return _Analysis(record, record, facts, windows, window_classes, starts, whole,
                         reference, tuple(offsets), unaligned, all_agree, frames)

    flipped = tuple(cause is not None for cause in causes)
    record = _record(key, audio_sha256, body(agreed, flipped, window_sets), reference, offsets,
                     span, total)
    comparison = _record(key, audio_sha256, body(all_agree, flipped), reference, offsets,
                         span, total)
    if record["status"] != "labelled":
        # A skipped record has no words: causes measured on its alignment would not sum to the
        # report's flip count, so the item contributes none.
        causes = ()
    sub_ops = _sub_ops_of(whole, reference, offsets, window_sets, record["words"]) \
        if collect_sub_ops and window_sets is not None and record["status"] == "labelled" else ()
    return _Analysis(record, comparison, facts, windows, window_classes, starts, whole,
                     reference, tuple(offsets), flipped, all_agree, frames,
                     sub_ops=sub_ops, flip_causes=tuple(causes))


def _sub_ops_of(
    whole: np.ndarray,
    reference: str,
    offsets: Sequence[int],
    window_sets: Sequence[frozenset[int]],
    words: Sequence[Mapping],
) -> tuple:
    """Every eligible word's ``sub_*`` outcomes, whatever the word's margin (measure h2).

    The word's ops are the record's own (the labeller's edit alignment); the anchors come from
    the same whole-item Viterbi alignment the record used. Eligibility is the labeller's own
    rule -- an ``unsure`` or ``confident`` word, which may mix a substitution with an omission,
    exactly as :func:`training.tlog_labeller._rule` classifies it; ``sub_op_outcomes`` then
    keeps only the word's ``sub_*`` ops, so an ``agree``, ``omitted`` or ``ineligible`` word
    contributes nothing.
    """
    labels, label_spans = whole_item_alignment(
        fold_to_grading(whole), reference, offsets)
    spans = word_spans(label_spans, labels)
    ordinals = {index: ordinal
                for ordinal, (index, _, _) in enumerate(reference_label_positions(reference))}
    outcomes = []
    for number, word in enumerate(words):
        if word["rule"] not in (tlog_labeller.UNSURE, tlog_labeller.CONFIDENT):
            continue
        outcomes.extend(tlog_labeller.sub_op_outcomes(
            word["ops"], spans[number], label_spans, ordinals, window_sets))
    return tuple(outcomes)


def _placeable(facts: Mapping) -> bool:
    """Whether an identification places the clip in one confirmed ayah span."""
    return (
        facts.get("assigned_label") is not None
        and facts.get("word_from") is not None
        and facts.get("word_to") is not None
        and facts.get("straddles") is not True
        and facts.get("id_floor_ok") is True
        and facts.get("label_source") != tlog_ident.FILENAME
    )


def _record(key: Mapping, audio_sha256: str, body: Mapping, reference: str,
            offsets: Sequence[int], span: Mapping, samples: int) -> dict:
    return tlog_labels.make_record(
        key, audio_sha256, body, reference=reference, offsets=offsets, pauses=[],
        span=dict(span), samples=samples,
    )


# --- the label run -------------------------------------------------------------------------------


def run_labels(
    *,
    v2_rows: Sequence[Mapping],
    sealed_keys: Iterable[tuple[str, str, int]],
    schedule: tlog_schedule.Schedule,
    n: int,
    config: RunConfig,
    decoder,
    identify: Callable[[Mapping, str], Mapping],
    reference_of: Callable[[Mapping], tuple],
    stream: Callable[[str, Path], Iterator[dict]],
    load_audio: Callable[[bytes], np.ndarray],
    cache_dir: Path,
    groups_dir: Path,
    out_dir: Path,
    phonetizer_version: str,
    code_commit: str,
    window_posteriors: Callable[[Sequence[np.ndarray]], Sequence[np.ndarray]] | None = None,
    subops_report: Path | None = None,
) -> Path:
    """Label the walk prefix shard by shard and write the label set; returns its manifest path.

    ``window_posteriors`` is the trainer's teacher path for the clips' training windows (the
    real CLI passes :meth:`_TrainerTeacher.log_posteriors`). Without it the decoder's masked
    span pass is used, which is the synthetic test seam and not the trainer's input path.
    ``subops_report`` is where the run's (h2) sub-op counts -- each shard's own counts, summed
    -- and its mapping loss are written; the label set never reads them.
    """
    prefix = walk_prefix(v2_rows, schedule, n)
    require_label_rows(prefix, v2_rows=v2_rows, sealed_keys=sealed_keys)

    fingerprint = decoder.fingerprint(SPANS).as_dict()
    inputs = {
        "row_set": tlog_labels.PROVENANCE_SLICE,
        "rows_sha256": tlog_pool.rows_digest(v2_rows),
        "labelled_rows_sha256": tlog_pool.rows_digest(prefix),
        "walk_rows": n,
        "schedule_sha256": _schedule_sha256(schedule),
        "phonetizer_version": phonetizer_version,
        "window": {"seconds": WINDOW_SECONDS, "hop_samples": config.hop_samples},
        "posteriors": {
            "protocol": "whole-item",
            "model_ref": lineage.base_parent()["path"],
            "fingerprint": fingerprint,
        },
    }
    stamp = {
        "config": dataclasses.asdict(config),
        "rows_sha256": inputs["rows_sha256"],
        "labelled_rows_sha256": inputs["labelled_rows_sha256"],
        "audio_rows_sha256": _audio_digest(prefix),
        "phonetizer_version": phonetizer_version,
        "posteriors_fingerprint": fingerprint,
        "code_commit": code_commit,
    }

    groups_dir = Path(groups_dir)
    if groups_dir.is_dir():
        for path in sorted(groups_dir.glob(f"*{GROUP_SUFFIX}")):
            _validated_group(path, stamp)
    by_shard: dict[tuple[str, str], list[Mapping]] = {}
    for row in prefix:
        by_shard.setdefault(tlog_schedule.shard_of(row), []).append(row)

    idents: dict[tuple[str, str, int], Mapping] = {}
    groups: dict[str, Path] = {}
    sub_ops = _sub_op_counts(())
    for shard, rows in by_shard.items():
        path = _group_path(groups_dir, shard)
        if not path.is_file():
            group = _produce_shard(
                shard, rows, stamp=stamp, config=config, decoder=decoder, identify=identify,
                reference_of=reference_of, stream=stream, load_audio=load_audio,
                cache_dir=Path(cache_dir), window_posteriors=window_posteriors,
            )
            _write_group(group, path)
        else:
            group = _validated_group(path, stamp)
        _collect_idents(idents, group)
        # A resumed shard carries its counts in the group head, so they are never recomputed.
        sub_ops = _merge_sub_op_counts(sub_ops, group["sub_ops"])
        groups[tlog_labels.label_shard_path(*shard)] = path

    lines = "".join(
        json.dumps(idents[key], sort_keys=True, ensure_ascii=False) + "\n"
        for row in prefix
        if (key := tlog_pool.row_key(row)) in idents
    )
    inputs["identification_sha256"] = hashlib.sha256(lines.encode("utf-8")).hexdigest()
    ident_bytes = _ident_bytes(prefix, idents)
    inputs["identification_path"] = IDENT_NAME
    inputs["identification_file_sha256"] = hashlib.sha256(ident_bytes).hexdigest()
    parameters = {
        "unsure_margin": config.unsure_margin,
        "max_sukun_frames": config.max_sukun_frames,
        "flip_recipe": f"windows:{WINDOW_SECONDS}s/hop{config.hop_samples}/clean/"
                       "edge-words-excluded",
        "window_agreement": {"seconds": WINDOW_SECONDS, "hop_samples": config.hop_samples},
    }
    if subops_report is not None:
        # Written from the finished groups before publication: a kill or ENOSPC between the
        # two would otherwise leave a valid set whose stop evidence a rerun can never rebuild
        # (the published set refuses a second write). A stale summary from a failed publish is
        # harmless -- the launcher clears it on the next launch.
        write_json(_subops_summary(sub_ops), Path(subops_report))
    return tlog_labels.write_label_set(
        Path(out_dir),
        {relative: _group_records(path) for relative, path in groups.items()},
        parents=[lineage.base_parent(tlog_ident.BASE_REVISION)],
        parameters=parameters,
        inputs=inputs,
        code_commit=code_commit,
        # The facts ``identification_sha256`` hashes, published inside the set's own
        # transaction, so a failed write cannot leave a manifest without its evidence.
        extra_files={IDENT_NAME: ident_bytes},
    )


def _subops_summary(counts: Mapping) -> dict:
    """The run's finished statistics for the (h2) stop: the counts plus their mapping loss."""
    return {**counts, "mapping_loss": _mapping_loss(counts)}


def _ident_bytes(prefix: Sequence[Mapping],
                 idents: Mapping[tuple[str, str, int], Mapping]) -> bytes:
    """The prefix's identification rows (key and facts, prefix order) as deterministic gzip."""
    text = "".join(
        json.dumps({"key": list(key), "facts": idents[key]}, ensure_ascii=False) + "\n"
        for row in prefix
        if (key := tlog_pool.row_key(row)) in idents
    )
    return gzip.compress(text.encode("utf-8"), mtime=0)


def _produce_shard(
    shard: tuple[str, str],
    rows: Sequence[Mapping],
    *,
    stamp: Mapping,
    config: RunConfig,
    decoder,
    identify: Callable[[Mapping, str], Mapping],
    reference_of: Callable[[Mapping], tuple],
    stream: Callable[[str, Path], Iterator[dict]],
    load_audio: Callable[[bytes], np.ndarray],
    cache_dir: Path,
    window_posteriors: Callable[[Sequence[np.ndarray]], Sequence[np.ndarray]] | None = None,
) -> dict:
    """One shard's prefix rows labelled, with the ident facts and the (h2) sub-op counts.

    ``collect_sub_ops`` is on here (the gate reports it too): the run must carry the
    mapping-loss evidence its own stop condition reads, and the label records are built before
    it, so neither the records nor the published label set changes.
    """
    _, shard_file = shard
    records: list[dict] = []
    idents: list[dict] = []
    outcomes: list = []
    for row, samples in tlog_pool.training_shard_rows(
        f"data/{shard_file}.parquet", rows,
        open_shard=lambda resource: stream(resource, cache_dir), load=load_audio,
    ):
        key = tlog_pool.row_key(row)
        analysis = _analyse(row, samples, decoder=decoder, identify=identify,
                            reference_of=reference_of, config=config,
                            window_posteriors=window_posteriors, collect_sub_ops=True)
        records.append(analysis.record)
        outcomes.extend(analysis.sub_ops)
        if analysis.facts is not None:
            idents.append({"key": list(key), "facts": dict(analysis.facts)})
    return {"stamp": dict(stamp), "records": records, "idents": idents,
            "sub_ops": _sub_op_counts(outcomes)}


def _group_path(groups_dir: Path, shard: tuple[str, str]) -> Path:
    return Path(groups_dir) / f"{shard[0]}.{shard[1]}{GROUP_SUFFIX}"


def _write_group(group: Mapping, path: Path) -> None:
    """Write one finished shard: a head line (stamp, ident facts, sub-op counts), then records.

    Splitting the head off lets a resume validate a group and reuse its sub-op counts by
    reading one line, while the records are parsed once, streaming into the label set.
    """
    write_jsonl([{"stamp": group["stamp"], "idents": group["idents"],
                  "sub_ops": group["sub_ops"]}, *group["records"]], path)


def _validated_group(path: Path, stamp: Mapping) -> dict:
    """The group's head, refused unless its stamp is this run's; the records are not read."""
    with Path(path).open(encoding="utf-8") as handle:
        head = json.loads(handle.readline())
    if head.get("stamp") != dict(stamp):
        raise ValueError(f"{path} was written for other inputs (config, rows, audio digests, "
                         "phonetizer version or teacher fingerprint): resume into a fresh "
                         "groups directory")
    return head


def _group_records(path: Path) -> Iterator[dict]:
    with Path(path).open(encoding="utf-8") as handle:
        next(handle)  # the head line: stamped and validated before this read
        for line in handle:
            yield json.loads(line)


def _collect_idents(idents: dict, group: Mapping) -> None:
    for entry in group.get("idents", ()):
        split, shard_file, row = entry["key"]
        idents[(split, shard_file, row)] = entry["facts"]


def _audio_digest(rows: Iterable[Mapping]) -> str:
    """A digest over ``(key, recorded audio SHA-256)`` pairs: the group's audio evidence."""
    entries = sorted((tlog_pool.row_key(row), row["audio_sha256"]) for row in rows)
    text = "".join(f"{split}:{shard}:{row}:{digest}\n"
                   for (split, shard, row), digest in entries)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _schedule_sha256(schedule: tlog_schedule.Schedule) -> str:
    payload = json.dumps(dataclasses.asdict(schedule), sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


# --- the #339 panel: owner verdicts against the measured word margins ---------------------------


PANEL_DIR = ROOT / "tools" / "tadabur" / "truth_panel"
PANEL_DRAW = PANEL_DIR / "draw.json"
PANEL_WORKLIST = PANEL_DIR / "worklist.jsonl"
PANEL_VERDICTS = PANEL_DIR / "verdicts.jsonl"
#: The verdict-conditioned groups measure (d) reports; a place the owner could not judge and
#: one never answered are separated from the teacher-right/wrong comparison.
PANEL_GROUPS = ("teacher_right", "teacher_wrong", "unclear", "unanswered")


@dataclass(frozen=True)
class PanelItem:
    """One drawn panel item joined to its verdict and to the label word it questions."""

    key: tuple[str, str, int]
    target_word: int
    reference: str
    verdict_group: str
    #: The draw's item id and strata, for the committed per-item table.
    item_id: str = ""
    strata: tuple[str, ...] = ()


@dataclass(frozen=True)
class Panel:
    """The look slice's owner-verdict panel: its items and the digests measure (d) cites."""

    items: tuple[PanelItem, ...]
    inputs: Mapping


def read_panel(
    look_sha256: str,
    *,
    draw: Path = PANEL_DRAW,
    worklist: Path = PANEL_WORKLIST,
    verdicts: Path = PANEL_VERDICTS,
) -> Panel:
    """The #339 panel read for the gate: refused unless it was drawn from this look manifest.

    The draw is never served (it is the key); the blind worklist supplies the reference and
    the word offsets, and the committed verdicts (keyed by the item's id) the owner's answer.
    Each item's group is the teacher's reading at the questioned place against the owner's
    answer (``panel_rules.teacher_reading``): an ``unclear`` answer or a missing verdict is
    kept apart from teacher-right and teacher-wrong.
    """
    draw_record = json.loads(Path(draw).read_text(encoding="utf-8"))
    if draw_record.get("synthetic"):
        raise ValueError(f"{draw} is a synthetic draw: the gate compares the real panel only")
    if draw_record.get("look_manifest_sha256") != look_sha256:
        raise ValueError(f"{draw} was drawn from another look manifest, not this gate's slice")
    worklist_rows = {row["id"]: row for row in read_jsonl(Path(worklist))}
    verdicts_by_id = {row["site_id"]: row["heard"] for row in read_jsonl(Path(verdicts))}

    items = []
    for item in draw_record["items"]:
        item_id = item["item_id"]
        row = worklist_rows.get(item_id)
        if row is None:
            raise ValueError(f"{worklist} has no row for drawn item {item_id}")
        index_field = "reference_index" if item["kind"] == "site" else "word_index"
        if row["kind"] != item["kind"] or row.get(index_field) != item[index_field]:
            raise ValueError(f"{worklist} row {item_id} does not ask the drawn place")
        frame = {**item, "reference": row["reference"], "word_offsets": row["word_offsets"]}
        offsets = row["word_offsets"]
        target = (item["word_index"] if item["kind"] == "word"
                  else bisect.bisect_right(offsets, item["reference_index"]) - 1)
        if not 0 <= target < len(offsets) - 1:
            raise ValueError(f"{item_id}'s questioned place is outside the reference's words")
        items.append(PanelItem(
            key=(item["split"], item["shard_file"], item["row"]),
            target_word=target,
            reference=row["reference"],
            verdict_group=_verdict_group(frame, verdicts_by_id.get(item_id)),
            item_id=item_id,
            strata=tuple(item.get("strata") or ()),
        ))
    return Panel(
        items=tuple(items),
        inputs={
            "draw_sha256": sha256_file(Path(draw)),
            "worklist_sha256": sha256_file(Path(worklist)),
            "verdicts_sha256": sha256_file(Path(verdicts)),
            "items": len(items),
        },
    )


def _verdict_group(frame: Mapping, heard: str | None) -> str:
    """Where the teacher's reading of the item stands against the owner's answer."""
    if heard is None:
        return "unanswered"
    if heard == "unclear":
        return "unclear"
    return "teacher_right" if panel_rules.teacher_reading(frame) == heard else "teacher_wrong"


def panel_margins(
    measured: Iterable[tuple[PanelItem, "_Analysis | None"]], *, inputs: Mapping
) -> dict:
    """Measure (d): the measured word margins grouped by the panel's verdict comparison.

    An item whose clip was not decoded, not labelled or whose realized reference differs from
    the panel's is counted, never measured: the target word would be numbered on another
    reference. Otherwise its margin is the label word's whole-item margin.

    ``items`` is one row per panel item, in panel order, carrying its id, strata, target word,
    verdict group and outcome, plus the measured word's rule, ops and margin (``None`` unless
    measured). The margins are also split into ``eligible_differing`` (rule ``unsure`` or
    ``confident``) and ``agree`` so the two populations are never pooled; a word of another
    rule is in neither split. ``margins`` still holds every measured word.
    """
    groups: dict[str, list[float]] = {name: [] for name in PANEL_GROUPS}
    splits = {
        "eligible_differing": {name: [] for name in PANEL_GROUPS},
        "agree": {name: [] for name in PANEL_GROUPS},
    }
    counts: Counter[str] = Counter()
    rows = []
    for item, analysis in measured:
        outcome, word = _panel_outcome(item, analysis)
        counts[outcome] += 1
        row = {
            "item_id": item.item_id,
            "strata": list(item.strata),
            "target_word": item.target_word,
            "verdict_group": item.verdict_group,
            "outcome": outcome,
            "rule": None,
            "ops": None,
            "margin": None,
        }
        rows.append(row)
        if word is None:
            continue
        margin = float(word["margin"])
        groups[item.verdict_group].append(margin)
        rule = word.get("rule")
        row["rule"], row["ops"], row["margin"] = rule, word.get("ops"), margin
        if rule in ("unsure", "confident"):
            splits["eligible_differing"][item.verdict_group].append(margin)
        elif rule == "agree":
            splits["agree"][item.verdict_group].append(margin)
    return {
        "inputs": dict(inputs),
        "clips": dict(counts),
        "items": rows,
        "margins": {name: _panel_group(values) for name, values in groups.items()},
        **{name: {group: _panel_group(values) for group, values in split.items()}
           for name, split in splits.items()},
    }


def _panel_outcome(item: PanelItem, analysis: "_Analysis | None") -> tuple[str, Mapping | None]:
    """One panel item's outcome and, when measured, its target word."""
    if analysis is None:
        return "missing", None
    if analysis.record["status"] != "labelled":
        return "not_labelled", None
    if analysis.reference != item.reference:
        return "reference_mismatch", None
    words = analysis.record["words"]
    if not 0 <= item.target_word < len(words):
        return "word_out_of_range", None
    word = words[item.target_word]
    if not np.isfinite(float(word["margin"])):
        return "nonfinite_margin", None
    return "measured", word


def _panel_group(values: Sequence[float]) -> dict:
    """One verdict group's measured words: its count and margin quantiles."""
    return {"words": len(values), "quantiles": _quantiles(values)}


def _analysis_of(analyses: Sequence[_Analysis], item: PanelItem) -> _Analysis | None:
    for analysis in analyses:
        key = analysis.record["key"]
        if (key["split"], key["shard_file"], key["row"]) == item.key:
            return analysis
    return None


# --- the gate ------------------------------------------------------------------------------------


def gate_sample(rows: Sequence[Mapping], *, size: int = GATE_SIZE) -> list[dict]:
    """The fresh-look rows the run could label, salted-ranked and cut to ``size``."""
    eligible = [
        row for row in rows
        if row.get("split") == "clean"
        and row.get("assigned_label") is not None
        and row.get("straddles") is not True
        and row.get("label_source") in (tlog_ident.BOTH, tlog_ident.IDENTIFIED)
        and row.get("id_floor_ok") is True
    ]
    return tlog_pool.sample_rows(eligible, count=size, salt=GATE_SALT)


def gate_report(
    clips: Iterable[tuple[Mapping, np.ndarray]],
    *,
    decoder,
    identify: Callable[[Mapping, str], Mapping],
    reference_of: Callable[[Mapping], tuple],
    config: RunConfig,
    trainer_pass: Callable[[np.ndarray], np.ndarray],
    window_posteriors: Callable[[Sequence[np.ndarray]], Sequence[np.ndarray]] | None = None,
    panel: "Panel | None" = None,
    sample_keys: Collection[tuple[str, str, int]] | None = None,
) -> dict:
    """The gate measures as a JSON-serialisable report (module docstring; architect r9 R3).

    ``window_posteriors`` is the trainer's own teacher path for the clips' training windows
    (measure (i) is then a like-for-like check of that path); without it the decoder's masked
    span pass is the synthetic seam. ``panel`` adds the #339 owner-verdict comparison of the
    measured word margins (measure (d)).

    ``clips`` is decoded once for both populations. ``sample_keys`` are the seeded sample's
    row keys: every measure and stop rail is computed over those analyses only, so the panel's
    deliberately stratified clips -- which may be unclean -- can move ``panel_margins`` and the
    union-wide ``cost``, never the sample's statistics or the stop decision. Without it every
    decoded clip is the sample, which is how a report with no panel is read.
    """
    _reset_peak_vram()
    began = time.monotonic()
    analyses: list[_Analysis] = []
    analyse_seconds = 0.0
    for row, samples in clips:  # the iterable's own pull (download, load) is outside the clock
        before = time.monotonic()
        analyses.append(_analyse(row, samples, decoder=decoder, identify=identify,
                                 reference_of=reference_of, config=config,
                                 window_posteriors=window_posteriors,
                                 collect_sub_ops=True))
        analyse_seconds += time.monotonic() - before
    wall_seconds = time.monotonic() - began
    sample = [analysis for analysis in analyses
              if sample_keys is None or tlog_pool.row_key(analysis.record["key"]) in sample_keys]
    per_clip = round(analyse_seconds / len(analyses), 3) if analyses else None
    return {
        **_sample_measures(sample, config=config, trainer_pass=trainer_pass),
        "cost": {
            # Union-wide over every decoded clip (the sample plus the panel's own), so the
            # denominator is spelled out. Per-clip work only: the sample's shard downloads
            # are reported apart, and the full run streams each shard once for far more rows.
            "analyse_seconds": round(analyse_seconds, 3),
            "decoded_clips": len(analyses),
            "analyse_seconds_per_clip": per_clip,
            "wall_seconds": round(wall_seconds, 3),
            "io_seconds": round(wall_seconds - analyse_seconds, 3),
            "window_passes": sum(len(a.windows) for a in analyses),
            "record_json_bytes": sum(len(json.dumps(analysis.record, ensure_ascii=False).encode())
                                     for analysis in analyses),
            "peak_vram_bytes": _peak_vram_bytes(),
        },
        **({"panel_margins": panel_margins(
            ((item, _analysis_of(analyses, item)) for item in panel.items),
            inputs=panel.inputs)} if panel is not None else {}),
    }


def _sample_measures(
    analyses: Sequence[_Analysis],
    *,
    config: RunConfig,
    trainer_pass: Callable[[np.ndarray], np.ndarray],
) -> dict:
    """The gate's sample measures and stop rails: one population, the seeded sample's clips."""
    records = [analysis.record for analysis in analyses]
    with_windows = [analysis for analysis in analyses if analysis.windows]
    # A clip under one second reached the labeller with no window at all. One skipped before
    # identification (no label, no reference) has no windows either and is not a short clip.
    short = [analysis for analysis in analyses
             if analysis.whole is not None and not analysis.windows]

    sukun_candidates = sum(_term_frames(a.comparison, "sukun") for a in with_windows)
    sukun_kept = sum(_term_frames(a.record, "sukun") for a in with_windows)
    blank_candidates = sum(_term_frames(a.comparison, "blank") for a in with_windows)
    blank_kept = sum(_term_frames(a.record, "blank") for a in with_windows)
    sukun_lost = sukun_candidates - sukun_kept
    blank_lost = blank_candidates - blank_kept
    pairs = [(_term_frames(a.comparison, "sukun"), _term_frames(a.record, "sukun"))
             for a in with_windows]

    words = sum(len(a.record["words"]) for a in with_windows)
    flipped = sum(sum(bool(word["flipped"]) for word in a.record["words"])
                  for a in with_windows)
    sub_ops = sub_lost = 0
    for analysis in with_windows:
        for word in analysis.record["words"]:
            for _, case, outcome in word["sites"]:
                if case != "sub":
                    continue
                sub_ops += 1
                sub_lost += outcome == "sub_no_window_spike"

    # (h2): every eligible sub op, whatever the word's margin -- the snap is a mapping
    # property, so the rail must not grow and shrink with the dial.
    sub_all = _sub_op_counts(
        outcome for analysis in with_windows for outcome in analysis.sub_ops)

    flip_causes = {cause: 0 for cause in FLIP_CAUSES}
    flip_causes["flipped_words"] = 0
    for analysis in with_windows:
        for cause in analysis.flip_causes:
            if cause is None:
                continue
            flip_causes["flipped_words"] += 1
            flip_causes[cause] += 1

    parity = _parity(with_windows, trainer_pass)
    stop_reasons = rails_tripped(
        sukun_lost=sukun_lost, sukun_candidates=sukun_candidates,
        blank_lost=blank_lost, blank_candidates=blank_candidates,
        sub_lost=sub_all["no_window_spike"], sub_ops=sub_all["ops"],
        flipped=flipped, words=words, mismatched=parity["mismatched_frames"],
    )
    return {
        "clips": {"labelled": sum(record["status"] == "labelled" for record in records)},
        "rule_counts": tlog_labels.rule_counts(records),
        "short_clips": {
            "clips": len(short),
            "sukun_candidate_frames": sum(_term_frames(a.comparison, "sukun") for a in short),
            "sukun_kept_frames": sum(_term_frames(a.record, "sukun") for a in short),
        },
        "sukun": {
            "candidate_frames": sukun_candidates,
            "kept_frames": sukun_kept,
            "lost_share": _share(sukun_lost, sukun_candidates),
            "ci": _bootstrap(pairs),
        },
        "blank": {
            "candidate_frames": blank_candidates,
            "kept_frames": blank_kept,
            "lost_share": _share(blank_lost, blank_candidates),
            "ci": _bootstrap([(_term_frames(a.comparison, "blank"), _term_frames(a.record, "blank"))
                              for a in with_windows]),
        },
        "flip": {"words": words, "flipped": flipped,
                 "rate": _share(flipped, words)},
        "flip_causes": flip_causes,
        "sub": {"ops": sub_ops, "no_window_spike": sub_lost,
                "share": _share(sub_lost, sub_ops)},
        "sub_all": {**sub_all,
                    "share": _share(sub_all["no_window_spike"], sub_all["ops"])},
        "parity": parity,
        "gap_lengths": _gap_lengths(analyses, config),
        "margins": _margins(records),
        "stop_reasons": stop_reasons,
    }


def rails_tripped(
    *,
    sukun_lost: int,
    sukun_candidates: int,
    blank_lost: int,
    blank_candidates: int,
    sub_lost: int,
    sub_ops: int,
    flipped: int,
    words: int,
    mismatched: int,
) -> list[str]:
    """The sanity rails: a share strictly above :data:`STOP_SHARE`, flip above its rate, any mismatch."""
    reasons = [
        name
        for name, lost, total in (
            ("sukun_lost_share", sukun_lost, sukun_candidates),
            ("blank_lost_share", blank_lost, blank_candidates),
            ("sub_lost_share", sub_lost, sub_ops),
        )
        if total and lost / total > STOP_SHARE
    ]
    if words and flipped / words > STOP_FLIP_RATE:
        reasons.append("flip_rate")
    if mismatched:
        reasons.append("window_parity")
    return sorted(reasons)


def _sub_op_counts(outcomes: Iterable) -> dict:
    """The (h2) population's counts: every sub op, and the lost ones by kind and cause.

    One definition for the gate's rail and the run's per-shard diagnostics, so the run's
    mapping-loss stop reads exactly what the gate measured.
    """
    by_kind: dict[str, dict[str, int]] = {}
    by_cause = {cause: 0 for cause in SUB_CAUSES}
    ops = lost = 0
    for outcome in outcomes:
        ops += 1
        kind = by_kind.setdefault(outcome.kind, {"ops": 0, "no_window_spike": 0})
        kind["ops"] += 1
        if outcome.frames:
            continue
        lost += 1
        kind["no_window_spike"] += 1
        by_cause[outcome.cause] += 1
    return {"ops": ops, "no_window_spike": lost, "by_kind": by_kind, "by_cause": by_cause}


def _merge_sub_op_counts(total: Mapping, shard: Mapping) -> dict:
    """Add one shard's counts to the run's, keeping the gate's shape."""
    by_kind = {kind: dict(counts) for kind, counts in total["by_kind"].items()}
    for kind, counts in shard["by_kind"].items():
        held = by_kind.setdefault(kind, {"ops": 0, "no_window_spike": 0})
        held["ops"] += counts["ops"]
        held["no_window_spike"] += counts["no_window_spike"]
    return {
        "ops": total["ops"] + shard["ops"],
        "no_window_spike": total["no_window_spike"] + shard["no_window_spike"],
        "by_kind": by_kind,
        "by_cause": {cause: total["by_cause"][cause] + shard["by_cause"][cause]
                     for cause in SUB_CAUSES},
    }


def _mapping_loss(counts: Mapping) -> int:
    """The owner-approved stop: mapping loss is an ``uncovered`` or ``neighbour`` lost op."""
    return counts["by_cause"]["uncovered"] + counts["by_cause"]["neighbour"]


def _term_frames(record: Mapping | None, term: str) -> int:
    if record is None:
        return 0
    return sum(length for _, length, _ in record["terms"][term])


def _share(part: int, total: int) -> float | None:
    return part / total if total else None


def _bootstrap(pairs: Sequence[tuple[int, int]]) -> list[float]:
    """The item-clustered bootstrap interval of the lost share, seeded and repeatable."""
    usable = [(candidate, kept) for candidate, kept in pairs if candidate]
    if not usable:
        return [0.0, 0.0]
    candidates = np.array([candidate for candidate, _ in usable])
    kept = np.array([kept for _, kept in usable])
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    picks = rng.integers(0, len(usable), size=(BOOTSTRAP_DRAWS, len(usable)))
    totals = candidates[picks].sum(axis=1)
    lost = (candidates - kept)[picks].sum(axis=1)
    shares = np.divide(lost, totals, out=np.zeros_like(lost, dtype=float), where=totals > 0)
    low, high = np.percentile(shares, [2.5, 97.5])
    return [float(low), float(high)]


def _parity(
    with_windows: Sequence[_Analysis], trainer_pass: Callable[[np.ndarray], np.ndarray]
) -> dict:
    """Measure (i): the trainer's teacher argmax vs the labeller's, rows inside the clip only."""
    covered = [a for a in with_windows if a.record["status"] == "labelled"][:PARITY_CLIPS]
    frames = mismatched = 0
    for analysis in covered:
        for start, window, classes in zip(analysis.starts, analysis.windows,
                                          analysis.window_classes):
            trainer = np.asarray(trainer_pass(window))
            base = tlog_labels.window_base_frame(start)
            limit = min(len(trainer), max(0, analysis.frame_count - base))
            if limit <= 0:
                continue
            frames += limit
            mismatched += int((trainer[:limit] != classes[:limit]).sum())
    return {"clips": len(covered), "frames": frames, "mismatched_frames": mismatched}


def _gap_lengths(analyses: Sequence[_Analysis], config: RunConfig) -> dict[str, int]:
    """Measure (c): the blank gap frames after each sukun carrier, an all-agree pass uncapped."""
    histogram: Counter[int] = Counter()
    for analysis in analyses:
        if analysis.whole is None or analysis.reference is None or analysis.all_agree is None:
            continue
        body = label_item(
            analysis.whole, analysis.reference, list(analysis.offsets),
            unsure_margin=config.unsure_margin, flipped=list(analysis.flipped),
            max_sukun_frames=analysis.frame_count, agreed_classes=analysis.all_agree,
        )
        if body["status"] != "labelled":
            continue
        for _, length, _ in body["terms"]["sukun"]:
            histogram[length] += 1
    return {str(length): count for length, count in sorted(histogram.items())}


def _margins(records: Sequence[Mapping]) -> dict:
    """Measure (d): the margin distribution of words the teacher heard differently."""
    values = [float(word["margin"]) for record in records for word in record["words"]
              if word["ops"] and np.isfinite(word["margin"])]
    return {"words": len(values), "quantiles": _quantiles(values)}


def _quantiles(values: Sequence[float]) -> dict | None:
    """``min``/``p10``/``median``/``p90``/``max`` of the margins, or ``None`` when empty."""
    if not values:
        return None
    array = np.asarray(values)
    return {
        name: float(value)
        for name, value in zip(
            ("min", "p10", "median", "p90", "max"),
            (array.min(), *np.percentile(array, [10, 50, 90]), array.max()),
        )
    }


def _reset_peak_vram() -> None:
    """Measure (f): start the high-water mark at the gate's per-clip work, not its model load."""
    try:
        import torch
    except ImportError:
        return
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def _peak_vram_bytes() -> int | None:
    """Measure (f): this process's CUDA high-water mark, when torch and a device exist."""
    try:
        import torch
    except ImportError:
        return None
    return int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else None


# --- the command line ----------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    """The ``gate`` and ``run`` commands (module docstring)."""
    parser = argparse.ArgumentParser(prog="python -m training.tlog_label_run",
                                     description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    gate = commands.add_parser("gate", help="measure the agreement rule on a fresh.look sample")
    gate.add_argument("--look", type=Path, default=LOOK_PATH,
                      help="the look manifest (never a confirm file)")
    gate.add_argument("--cache-dir", type=Path, required=True)
    gate.add_argument("--out", type=Path, required=True, help="where the report JSON is written")
    gate.add_argument("--size", type=int, default=GATE_SIZE)
    gate.add_argument("--unsure-margin", type=float, default=1.0)
    gate.add_argument("--max-sukun-frames", type=int, default=2)
    gate.add_argument("--hop-samples", type=int, default=DEFAULT_HOP)
    gate.add_argument("--d-max-seconds", type=float, default=None)
    gate.add_argument("--ident-dir", type=Path, default=None,
                      help="#337's fresh.look ident tree (default: the committed record's path)")

    run = commands.add_parser("run", help="label the walk prefix and write the label set")
    run.add_argument("--rows", type=int, required=True,
                     help="the walk prefix N (owner-approved after the gate)")
    run.add_argument("--unsure-margin", type=float, required=True)
    run.add_argument("--max-sukun-frames", type=int, required=True)
    run.add_argument("--out-dir", type=Path, required=True)
    run.add_argument("--groups-dir", type=Path, required=True)
    run.add_argument("--cache-dir", type=Path, required=True)
    run.add_argument("--subops-report", type=Path, default=None,
                     help="where the run's sub-op counts and mapping loss are written; the "
                          "launcher passes it, and the finished check fails on mapping loss")
    run.add_argument("--hop-samples", type=int, default=DEFAULT_HOP)
    run.add_argument("--d-max-seconds", type=float, default=None)
    run.add_argument("--phonetizer-version", default=None)
    run.add_argument("--code-commit", default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the gate or the label run on the GPU box; the process exit code."""
    args = build_parser().parse_args(argv)
    if args.command == "gate":
        return _run_gate(args)
    return _run_labels_cli(args)


def _run_gate(args: argparse.Namespace) -> int:
    from tadabur.tlog_pass1 import shard_rows
    from tadabur.truth_panel import reference_from_ident
    from training import confidence_dial_fresh

    rows = confidence_dial_fresh.read_look_rows(args.look)
    look_sha256 = sha256_file(Path(args.look))
    sample = gate_sample(rows, size=args.size)
    panel = read_panel(look_sha256)
    config = RunConfig(args.unsure_margin, args.max_sukun_frames, args.hop_samples,
                       _d_max(args.d_max_seconds))
    decoder, _, _ = tlog_pool.decoder()
    teacher = _trainer_teacher()
    identify = _identifier()
    answers: dict[tuple[str, str, int], Mapping] = {}

    def recording_identify(row: Mapping, text: str) -> Mapping:
        facts = identify(row, text)
        answers[tlog_pool.row_key(row)] = facts
        return facts

    sample_keys = {tlog_pool.row_key(row) for row in sample}
    clips = _iter_streamed_clips(_gate_rows(rows, sample, panel),
                                 cache_dir=Path(args.cache_dir), stream=shard_rows,
                                 load_audio=tlog_pool.default_audio)
    report = {
        # What produced the numbers, so the committed report ties to its run: the parameters
        # the owner reads it to approve, the sample it measured, and the teacher identity.
        "parameters": dataclasses.asdict(config),
        "sample": {
            "requested": args.size,
            "clips": len(sample),
            "salt": GATE_SALT,
            "look": str(Path(args.look)),
            "look_sha256": look_sha256,
        },
        "inputs": {
            "phonetizer_version": _phonetizer_version(),
            "posteriors": decoder.fingerprint(SPANS).as_dict(),
            "trainer": {"teacher": lineage.base_parent()["path"],
                        "features": "StreamingWindowDataset.extract (250 padded rows, no mask)",
                        "autocast": "bf16"},
        },
        **gate_report(clips, decoder=decoder, identify=recording_identify,
                      reference_of=reference_from_ident, config=config,
                      trainer_pass=teacher.argmax,
                      window_posteriors=teacher.log_posteriors, panel=panel,
                      sample_keys=sample_keys),
    }
    # Measure (g) is reported, not a rail: a mismatch is visible beside the rails, but the
    # brief keeps its gate reported rather than locking it.
    report["identify_parity"] = {**_identify_parity(answers, _look_ident_facts(args.ident_dir)),
                                 "informational": True}
    write_json(report, Path(args.out))
    stop_reasons = report["stop_reasons"]
    print(f"[gate] {json.dumps(stop_reasons)} -> {args.out}", flush=True)
    return 2 if stop_reasons else 0


def _gate_rows(rows: Sequence[Mapping], sample: Sequence[Mapping],
               panel: Panel) -> list[dict]:
    """The sample's rows plus the panel's, each once: measure (d) decodes every panel clip.

    A panel clip outside the sample is streamed with it, so the verdict comparison reads the
    same label record the sample's measures do, not a second decode.
    """
    wanted = {item.key for item in panel.items}
    by_key = {tlog_pool.row_key(row): row for row in rows}
    picked = [dict(row) for row in sample]
    seen = {tlog_pool.row_key(row) for row in sample}
    for key in sorted(wanted - seen):
        row = by_key.get(key)
        if row is None:
            raise ValueError(f"panel item {key} is not in this look manifest")
        picked.append(dict(row))
    return picked


def _run_labels_cli(args: argparse.Namespace) -> int:
    from tadabur.tlog_pass1 import shard_rows
    from tadabur.truth_panel import reference_from_ident

    rows = tlog_fresh.load_training_v2_rows()
    config = RunConfig(args.unsure_margin, args.max_sukun_frames, args.hop_samples,
                       _d_max(args.d_max_seconds))
    decoder, _, _ = tlog_pool.decoder()
    teacher = _trainer_teacher()
    manifest = run_labels(
        v2_rows=rows,
        sealed_keys=tlog_fresh.sealed_row_keys(),
        schedule=tlog_schedule.read_schedule(),
        n=args.rows,
        config=config,
        decoder=decoder,
        identify=_identifier(),
        reference_of=reference_from_ident,
        stream=shard_rows,
        load_audio=tlog_pool.default_audio,
        cache_dir=Path(args.cache_dir),
        groups_dir=Path(args.groups_dir),
        out_dir=Path(args.out_dir),
        phonetizer_version=args.phonetizer_version or _phonetizer_version(),
        code_commit=args.code_commit or _head_commit(),
        window_posteriors=teacher.log_posteriors,
        subops_report=Path(args.subops_report) if args.subops_report else None,
    )
    print(f"[labels] manifest {manifest}", flush=True)
    if args.subops_report is None:
        # No diagnostics requested: nothing to judge. The launcher always asks for them.
        return 0
    summary = json.loads(Path(args.subops_report).read_text(encoding="utf-8"))
    print(f"[labels] sub ops {summary['ops']} lost {summary['no_window_spike']} "
          f"by_kind {json.dumps(summary['by_kind'], sort_keys=True)} "
          f"by_cause {json.dumps(summary['by_cause'], sort_keys=True)}", flush=True)
    if summary["mapping_loss"]:
        # The owner-approved stop: mapping loss is an `uncovered`/`neighbour` lost op. The set
        # is written first (the labels are valid); the exit code is what makes the run fail.
        print(f"[labels] FAIL mapping loss {summary['mapping_loss']} "
              "(uncovered + neighbour) -- the owner-approved stop", flush=True)
        return 2
    return 0


def _identifier() -> Callable[[Mapping, str], Mapping]:
    """The #337 base-teacher identify call, as ``label_clip`` takes it.

    The filename ayah is passed through so a model-confirmed ``both`` row is usable; the
    labeller refuses ``label_source == "filename"``, so an unconfirmed filename is never a
    fallback.
    """
    database, bars, k = tlog_ident.load_identifier()

    def identify(row: Mapping, text: str) -> Mapping:
        return tlog_pool.identified_row(
            database, bars, k,
            {**dict(row), "spans": text, "decode_mode": tlog_pool.WHOLE_CLIP},
        )

    return identify


def _iter_streamed_clips(
    rows: Sequence[Mapping],
    *,
    cache_dir: Path,
    stream: Callable[[str, Path], Iterator[dict]],
    load_audio: Callable[[bytes], np.ndarray],
) -> Iterator[tuple[Mapping, np.ndarray]]:
    """``(row, samples)`` for ``rows``, one shard streamed at a time, digests checked."""
    by_shard: dict[tuple[str, str], list[Mapping]] = {}
    for row in rows:
        by_shard.setdefault(tlog_schedule.shard_of(row), []).append(row)
    for (_, shard_file), wanted in by_shard.items():
        yield from tlog_pool.training_shard_rows(
            f"data/{shard_file}.parquet", wanted,
            open_shard=lambda resource: stream(resource, Path(cache_dir)), load=load_audio,
        )


class _TrainerTeacher:
    """The trainer's own teacher path over the training windows (architect r9, principal r4.3).

    A window's features are the trainer's -- :meth:`StreamingWindowDataset.extract` pads them to
    the static ANE shape -- and the forward passes no attention mask, exactly the trainer's
    training step. The labeller's window agreement is therefore read on the same input the KL
    teacher sees, not on the decoder's variable-length masked span pass, and gate measure (i)
    compares this same forward against the classes the labeller drew from it.
    """

    def __init__(self, teacher, extractor, device) -> None:
        self.teacher = teacher
        self.extractor = extractor
        self.device = device

    def log_posteriors(self, windows: Sequence[np.ndarray]) -> list[np.ndarray]:
        """Each window's per-row log-posteriors, from the trainer's features and forward."""
        import torch

        rows = []
        for window in windows:
            # The trainer hands the teacher float32 features under bf16 autocast; casting here
            # or passing a mask would be a different input path, which this path must not be.
            features = self.extractor.extract(np.asarray(window)).unsqueeze(0).to(self.device)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                logits = self.teacher(features, return_dict=True)["logits"]["phonemes"]
            rows.append(logits[0].float().log_softmax(dim=-1).cpu().numpy())
        return rows

    def argmax(self, window: np.ndarray) -> np.ndarray:
        """One window's per-row class in the labeller's space (gate measure (i))."""
        return _folded_argmax(self.log_posteriors([window])[0])


def _trainer_teacher() -> _TrainerTeacher:
    """The pinned base teacher and the trainer's window extractor, on the run's device."""
    import torch
    from tadabur.tlog_ident_decode import BASE_REVISION, DEVICE_TYPE
    from training.distill_stream import StreamingWindowDataset
    from training.distill_train import load_teacher

    device = torch.device(DEVICE_TYPE)
    return _TrainerTeacher(
        teacher=load_teacher(device, revision=BASE_REVISION),
        extractor=StreamingWindowDataset([], hop_seconds=WINDOW_SECONDS),
        device=device,
    )


def _folded_argmax(logits: np.ndarray) -> np.ndarray:
    """One window's per-row class in the labeller's own space: the grading fold's argmax.

    The labeller's ``window_classes`` fold the teacher's ghunna variants onto their base
    letters before the argmax; comparing the raw ids would call valid output a disagreement.
    """
    return fold_to_grading(np.asarray(logits)).argmax(axis=-1)


FRESH_IDENT_PROVENANCE = tlog_fresh.FRESH_DIR / "ident" / "provenance.json"


def _look_ident_facts(ident_dir: Path | None = None) -> list[dict]:
    """#337's fresh.look identification facts, verified against the identification run.

    The tree's producer record must be the pinned base teacher's alone and every tree file's
    digest must be the one that record committed; only then are its rows (with the placement
    ``word_from``/``word_to`` the look manifest drops) returned. ``ident_dir`` defaults to the
    directory the committed provenance record's ``fresh.look`` label files name.
    """
    ident_dir = Path(ident_dir) if ident_dir is not None else _fresh_ident_dir()
    _, digests = tlog_fresh.ident_producer(ident_dir)
    for path in sorted((ident_dir / "fresh.look").glob("*.jsonl.gz")):
        if digests.get(str(path.resolve())) != sha256_file(path):
            raise ValueError(f"{path} is not the digest the identification run committed")
    return tlog_pool.read_ident_tree("fresh.look", ident_dir=ident_dir)


def _fresh_ident_dir() -> Path:
    """The directory the committed identification provenance places its trees in."""
    record = json.loads(FRESH_IDENT_PROVENANCE.read_text(encoding="utf-8"))
    dirs = {Path(entry["path"]).parent.parent for entry in record["label_files"]
            if "fresh.look" in Path(entry["path"]).parts}
    if len(dirs) != 1:
        raise ValueError(f"{FRESH_IDENT_PROVENANCE} names no single fresh.look ident directory")
    return dirs.pop()


def _identify_parity(
    answers: Mapping[tuple[str, str, int], Mapping], ident_rows: Sequence[Mapping]
) -> dict:
    """Gate measure (g): this run's identification against #337's committed ident facts.

    Every answered row must be in the tree, and every compared field present in it; the word
    span is compared, because a moved placement changes the reference the labels are drawn
    from. A mismatch is reported (informational), never silently skipped.
    """
    committed = {tlog_pool.row_key(row): row for row in ident_rows}
    fields = ("assigned_label", "word_from", "word_to", "straddles", "id_floor_ok",
              "label_source")
    compared = mismatched = 0
    for key, facts in answers.items():
        source = committed.get(key)
        if source is None:
            raise ValueError(f"{key} is identified here but absent from #337's look tree")
        missing = [field for field in fields if field not in source]
        if missing:
            raise ValueError(f"#337's look row {key} lacks {missing}: identity parity cannot "
                             "compare the placement")
        for field in fields:
            compared += 1
            mismatched += facts.get(field) != source[field]
    return {"fields": compared, "mismatched_fields": mismatched}


def _d_max(value: float | None) -> float:
    if value is not None:
        return float(value)
    return float(tlog_pool.decode_limit()["d_max_seconds"])


def _phonetizer_version() -> str:
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version("quran-transcript")
    except PackageNotFoundError:
        return "unknown"


def _head_commit() -> str:
    result = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                            capture_output=True, text=True)
    return result.stdout.strip() if result.returncode == 0 else "unknown"


if __name__ == "__main__":
    sys.exit(main())
