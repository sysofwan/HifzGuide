"""The #342 real-run driver: tlog rows → the per-word labeller → a label set, and its gate.

Two commands, from ``tools/`` on the GPU box::

    python -m training.tlog_label_run gate --look <fresh/look.jsonl> --cache-dir <scratch> \
        --unsure-margin T --max-sukun-frames C --out <report.json>

    python -m training.tlog_label_run run --rows N --unsure-margin T --max-sukun-frames C \
        --out-dir <scratch/labels> --groups-dir <scratch/groups> --cache-dir <scratch/cache>

``run`` labels exactly the first ``N`` rows of the frozen walk (architect r9 R1: an exact
prefix, never whole shards, and never a fresh-slice row), one shard at a time. Each shard's
records and identification facts are kept in ``groups_dir`` before the next shard is read; a
rerun reuses a finished group only when its recorded inputs -- the config, the row digests,
the audio digests, the phonetizer version and the teacher's decode fingerprint -- are this
run's. The label set is one all-or-nothing :func:`training.tlog_labels.write_label_set` at the
end, from the group files; the identification facts it hashes are written beside the set as
``ident.jsonl.gz`` (prefix order), so the manifest's ``identification_sha256`` recomputes.

``label_clip`` turns one clip into a ``tlog-labels/1`` record, labelled or skipped, never
raising for a bad clip. The window passes are the trainer's own: the same
:func:`training.tlog_flip.window_starts` at the config hop, each cut with
:func:`training.distill_stream.cut_window`, so the labeller's agreement is read on exactly the
frames the KL teacher trains on. A numerically broken pass -- whole or window -- is refused as
``broken_window_pass``; a reference the posteriors cannot align is the labeller's own
``too_few_frames``.

``gate`` labels a salted sample of ``fresh.look`` twice -- the real window agreement and an
all-agree one (``agreed_classes(T, [(0, whole)])``, the same real ``flipped``) -- and reports
what the agreement rule cost, then exits non-zero when a rail trips, so the launcher's ``check``
sees the refusal. No label set is written. The report records the run's parameters, the sample
and its look-file digest, and the producer's identity, so a committed report ties to the run
that made it. Measure (i) folds the trainer's logits before the argmax, the labeller's own
class space. Measure (g) (identification parity) is reported, not a rail -- it is
informational. ``cost`` times only the per-clip analysis: the sample streams most of the clean
shards for a few hundred rows, while the full run streams each shard once, so the run's I/O per
clip is far smaller.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import subprocess
import sys
import time
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from itertools import islice
from pathlib import Path

import numpy as np

from tadabur import tlog_fresh, tlog_ident, tlog_pool, tlog_schedule
from tadabur.phoneme_vocab import fold_to_grading
from tadabur.tlog_index import sha256_file, write_json, write_jsonl, write_shard
from training import distill_data, lineage, tlog_flip, tlog_labels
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


def label_clip(
    row: Mapping,
    samples: np.ndarray,
    *,
    decoder,
    identify: Callable[[Mapping, str], Mapping],
    reference_of: Callable[[Mapping], tuple],
    config: RunConfig,
) -> dict:
    """One clip's ``tlog-labels/1`` record; a bad clip is a counted skip, never a raise."""
    return _analyse(row, samples, decoder=decoder, identify=identify,
                    reference_of=reference_of, config=config).record


def _analyse(
    row: Mapping,
    samples: np.ndarray,
    *,
    decoder,
    identify: Callable[[Mapping, str], Mapping],
    reference_of: Callable[[Mapping], tuple],
    config: RunConfig,
) -> _Analysis:
    key = {name: row[name] for name in ("split", "shard_file", "row")}
    audio_sha256 = row["audio_sha256"]
    total = int(np.asarray(samples).size)
    frames = tlog_labels.lattice_frames(total)
    duration = float(row.get("duration_s", total / distill_data.SAMPLE_RATE))

    def skipped(reason: str, facts: Mapping | None = None) -> _Analysis:
        record = tlog_labels.skipped_record(
            key, audio_sha256, frames=frames, samples=total, reason=reason)
        return _Analysis(record, None, facts, (), (), (), None, None, (), (), None, frames)

    if duration > config.d_max_seconds:
        return skipped("not_identified")
    text = decoder.decode_spans([samples])[0]
    try:
        facts = identify(row, text)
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
    passes = (tuple(zip(starts, decoder.span_log_posteriors(list(windows))))
              if windows else ())
    window_classes = tuple(fold_to_grading(posteriors).argmax(axis=-1)
                           for _, posteriors in passes)
    words = len(offsets) - 1
    span = {"assigned_label": facts["assigned_label"], "word_from": facts["word_from"],
            "word_to": facts["word_to"]}

    def body(agreed: np.ndarray, flipped: Sequence[bool]) -> dict:
        return label_item(
            whole, reference, offsets, unsure_margin=config.unsure_margin,
            flipped=list(flipped), max_sukun_frames=config.max_sukun_frames,
            agreed_classes=agreed,
        )

    try:
        # The whole pass is read through the window agreement first: a numerically broken
        # whole pass is the same counted skip as a broken window, never a raise.
        all_agree = tlog_flip.agreed_classes(frames, [(0, whole)])
        agreed = tlog_flip.agreed_classes(frames, passes)
        flipped = tuple(tlog_flip.flipped_words(whole, passes, reference, offsets))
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

    record = _record(key, audio_sha256, body(agreed, flipped), reference, offsets, span, total)
    comparison = _record(key, audio_sha256, body(all_agree, flipped), reference, offsets,
                         span, total)
    return _Analysis(record, comparison, facts, windows, window_classes, starts, whole,
                     reference, tuple(offsets), flipped, all_agree, frames)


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
) -> Path:
    """Label the walk prefix shard by shard and write the label set; returns its manifest path."""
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
    for shard, rows in by_shard.items():
        path = _group_path(groups_dir, shard)
        if not path.is_file():
            group = _produce_shard(
                shard, rows, stamp=stamp, config=config, decoder=decoder, identify=identify,
                reference_of=reference_of, stream=stream, load_audio=load_audio,
                cache_dir=Path(cache_dir),
            )
            _write_group(group, path)
        else:
            group = _validated_group(path, stamp)
        _collect_idents(idents, group)
        groups[tlog_labels.label_shard_path(*shard)] = path

    lines = "".join(
        json.dumps(idents[key], sort_keys=True, ensure_ascii=False) + "\n"
        for row in prefix
        if (key := tlog_pool.row_key(row)) in idents
    )
    inputs["identification_sha256"] = hashlib.sha256(lines.encode("utf-8")).hexdigest()
    inputs["identification_path"] = IDENT_NAME
    parameters = {
        "unsure_margin": config.unsure_margin,
        "max_sukun_frames": config.max_sukun_frames,
        "flip_recipe": f"windows:{WINDOW_SECONDS}s/hop{config.hop_samples}/clean/"
                       "edge-words-excluded",
        "window_agreement": {"seconds": WINDOW_SECONDS, "hop_samples": config.hop_samples},
    }
    manifest = tlog_labels.write_label_set(
        Path(out_dir),
        {relative: _group_records(path) for relative, path in groups.items()},
        parents=[lineage.base_parent(tlog_ident.BASE_REVISION)],
        parameters=parameters,
        inputs=inputs,
        code_commit=code_commit,
    )
    # The facts ``identification_sha256`` hashes, beside the set (prefix order), so the
    # commitment is verifiable from the published artifact and not only from scratch groups.
    write_shard(
        [{"key": list(key), "facts": idents[key]}
         for row in prefix
         if (key := tlog_pool.row_key(row)) in idents],
        manifest.parent / IDENT_NAME,
    )
    return manifest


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
) -> dict:
    """One shard's prefix rows labelled, with the identification facts the manifest hashes."""
    _, shard_file = shard
    records: list[dict] = []
    idents: list[dict] = []
    for row, samples in tlog_pool.training_shard_rows(
        f"data/{shard_file}.parquet", rows,
        open_shard=lambda resource: stream(resource, cache_dir), load=load_audio,
    ):
        key = tlog_pool.row_key(row)
        analysis = _analyse(row, samples, decoder=decoder, identify=identify,
                            reference_of=reference_of, config=config)
        records.append(analysis.record)
        if analysis.facts is not None:
            idents.append({"key": list(key), "facts": dict(analysis.facts)})
    return {"stamp": dict(stamp), "records": records, "idents": idents}


def _group_path(groups_dir: Path, shard: tuple[str, str]) -> Path:
    return Path(groups_dir) / f"{shard[0]}.{shard[1]}{GROUP_SUFFIX}"


def _write_group(group: Mapping, path: Path) -> None:
    """Write one finished shard: a head line (stamp and ident facts), then one record per line.

    Splitting the head off lets a resume validate a group by reading one line, while the
    records are parsed once, streaming into the label set.
    """
    write_jsonl([{"stamp": group["stamp"], "idents": group["idents"]}, *group["records"]], path)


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
) -> dict:
    """The gate measures as a JSON-serialisable report (module docstring; architect r9 R3)."""
    _reset_peak_vram()
    began = time.monotonic()
    analyses: list[_Analysis] = []
    analyse_seconds = 0.0
    for row, samples in clips:  # the iterable's own pull (download, load) is outside the clock
        before = time.monotonic()
        analyses.append(_analyse(row, samples, decoder=decoder, identify=identify,
                                 reference_of=reference_of, config=config))
        analyse_seconds += time.monotonic() - before
    wall_seconds = time.monotonic() - began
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
    for analysis in analyses:
        for word in analysis.record["words"]:
            for _, case, outcome in word["sites"]:
                if case != "sub":
                    continue
                sub_ops += 1
                sub_lost += outcome == "sub_no_window_spike"

    parity = _parity(with_windows, trainer_pass)
    stop_reasons = rails_tripped(
        sukun_lost=sukun_lost, sukun_candidates=sukun_candidates,
        blank_lost=blank_lost, blank_candidates=blank_candidates,
        sub_lost=sub_lost, sub_ops=sub_ops, flipped=flipped, words=words,
        mismatched=parity["mismatched_frames"],
    )
    per_clip = round(analyse_seconds / len(analyses), 3) if analyses else None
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
        "sub": {"ops": sub_ops, "no_window_spike": sub_lost,
                "share": _share(sub_lost, sub_ops)},
        "parity": parity,
        "gap_lengths": _gap_lengths(analyses, config),
        "margins": _margins(records),
        "cost": {
            # Per-clip work only: the sample's shard downloads are reported apart, and the
            # full run streams each shard once for many more rows.
            "analyse_seconds": round(analyse_seconds, 3),
            "analyse_seconds_per_clip": per_clip,
            "wall_seconds": round(wall_seconds, 3),
            "io_seconds": round(wall_seconds - analyse_seconds, 3),
            "window_passes": sum(len(a.windows) for a in analyses),
            "record_json_bytes": sum(len(json.dumps(r, ensure_ascii=False).encode())
                                     for r in records),
            "peak_vram_bytes": _peak_vram_bytes(),
        },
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
    if not values:
        return {"words": 0, "quantiles": None}
    array = np.asarray(values)
    return {
        "words": len(values),
        "quantiles": {
            name: float(value)
            for name, value in zip(
                ("min", "p10", "median", "p90", "max"),
                (array.min(), *np.percentile(array, [10, 50, 90]), array.max()),
            )
        },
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

    run = commands.add_parser("run", help="label the walk prefix and write the label set")
    run.add_argument("--rows", type=int, required=True,
                     help="the walk prefix N (owner-approved after the gate)")
    run.add_argument("--unsure-margin", type=float, required=True)
    run.add_argument("--max-sukun-frames", type=int, required=True)
    run.add_argument("--out-dir", type=Path, required=True)
    run.add_argument("--groups-dir", type=Path, required=True)
    run.add_argument("--cache-dir", type=Path, required=True)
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
    _run_labels_cli(args)
    return 0


def _run_gate(args: argparse.Namespace) -> int:
    from tadabur.tlog_pass1 import shard_rows
    from tadabur.truth_panel import reference_from_ident
    from training import confidence_dial_fresh

    rows = confidence_dial_fresh.read_look_rows(args.look)
    sample = gate_sample(rows, size=args.size)
    config = RunConfig(args.unsure_margin, args.max_sukun_frames, args.hop_samples,
                       _d_max(args.d_max_seconds))
    decoder, _, _ = tlog_pool.decoder()
    identify = _identifier()
    answers: dict[tuple[str, str, int], Mapping] = {}

    def recording_identify(row: Mapping, text: str) -> Mapping:
        facts = identify(row, text)
        answers[tlog_pool.row_key(row)] = facts
        return facts

    clips = _iter_streamed_clips(sample, cache_dir=Path(args.cache_dir), stream=shard_rows,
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
            "look_sha256": sha256_file(Path(args.look)),
        },
        "inputs": {
            "phonetizer_version": _phonetizer_version(),
            "posteriors": decoder.fingerprint(SPANS).as_dict(),
        },
        **gate_report(clips, decoder=decoder, identify=recording_identify,
                      reference_of=reference_from_ident, config=config,
                      trainer_pass=_trainer_pass()),
    }
    # Measure (g) is reported, not a rail: a mismatch is visible beside the rails, but the
    # brief keeps its gate reported rather than locking it.
    report["identify_parity"] = {**_identify_parity(answers, rows), "informational": True}
    write_json(report, Path(args.out))
    stop_reasons = report["stop_reasons"]
    print(f"[gate] {json.dumps(stop_reasons)} -> {args.out}", flush=True)
    return 2 if stop_reasons else 0


def _run_labels_cli(args: argparse.Namespace) -> None:
    from tadabur.tlog_pass1 import shard_rows
    from tadabur.truth_panel import reference_from_ident

    rows = tlog_fresh.load_training_v2_rows()
    config = RunConfig(args.unsure_margin, args.max_sukun_frames, args.hop_samples,
                       _d_max(args.d_max_seconds))
    decoder, _, _ = tlog_pool.decoder()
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
    )
    print(f"[labels] manifest {manifest}", flush=True)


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


def _trainer_pass() -> Callable[[np.ndarray], np.ndarray]:
    """The trainer's own teacher forward per window (gate measure (i)).

    Reuses the stream dataset's feature extraction -- its own extractor load, as the trainer
    performs it -- and the pinned base teacher's weights, not the decoder path, so a mismatch
    is a real disagreement between what the trainer reads and what the labeller's agreement
    was built from.
    """
    import torch
    from tadabur.tlog_ident_decode import BASE_REVISION, DEVICE_TYPE
    from training.distill_stream import StreamingWindowDataset
    from training.distill_train import load_teacher

    device = torch.device(DEVICE_TYPE)
    teacher = load_teacher(device, revision=BASE_REVISION)
    extractor = StreamingWindowDataset([], hop_seconds=WINDOW_SECONDS)

    def trainer_pass(window: np.ndarray) -> np.ndarray:
        # The trainer hands the teacher float32 features under bf16 autocast; casting here
        # would be a different input path, which is what this measure must rule out.
        features = extractor.extract(np.asarray(window)).unsqueeze(0).to(device)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            logits = teacher(features, return_dict=True)["logits"]["phonemes"]
        return _folded_argmax(logits[0].float().cpu().numpy())

    return trainer_pass


def _folded_argmax(logits: np.ndarray) -> np.ndarray:
    """One window's per-row class in the labeller's own space: the grading fold's argmax.

    The labeller's ``window_classes`` fold the teacher's ghunna variants onto their base
    letters before the argmax; comparing the raw ids would call valid output a disagreement.
    """
    return fold_to_grading(np.asarray(logits)).argmax(axis=-1)


def _identify_parity(
    answers: Mapping[tuple[str, str, int], Mapping], look_rows: Sequence[Mapping]
) -> dict:
    """Gate measure (g): this run's identification against the committed look facts."""
    committed = {tlog_pool.row_key(row): row for row in look_rows}
    fields = ("assigned_label", "word_from", "word_to", "straddles", "id_floor_ok",
              "label_source")
    compared = mismatched = 0
    for key, facts in answers.items():
        source = committed.get(key)
        if source is None:
            continue
        for field in fields:
            if field not in source:
                continue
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
