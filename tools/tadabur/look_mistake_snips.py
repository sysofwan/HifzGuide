"""The look-mistake snips (#380): aligning a clip's window, and the two word indexes.

A fresh.look clip is a **window** of its ayah (the printed words ``word_from..word_to``), not the
whole ayah, so #263's whole-ayah word times cannot place its words. This module aligns the
window's own realized reference (:func:`tadabur.waqf_segments.hafs_segment_reference` over the
window's Uthmani words) with the base teacher, through #263's record builder, and hands the
result to :mod:`tadabur.word_snips`.

Two coordinates differ and must never be swapped:

* ``word_snips`` reads ``word_index`` as the word's place in the **record's** words — for a
  window clip, the word's place in its window (the key's ``window_index``);
* the listening page's worklist ``word_index`` is the printed word's 0-based place in the
  **whole ayah**. :func:`snip_inputs` maps the latter to the former by ``id``.

A clip whose window cannot be aligned plays whole (``word_snips``' fallback), and the build
reports the fallback rate.

On cuda-dev, under the GPU lock, from ``tools/``::

  python -m tadabur.look_mistake_snips cache --worklist tadabur/look_mistake/worklist.jsonl \\
      --clip-cache /root/scratch/tlog/fresh-clips --shard-cache /root/scratch/tlog/fresh-shards
  flock /root/scratch/gpu.lock python -m tadabur.look_mistake_snips align \\
      --key tadabur/look_mistake/key.jsonl --worklist tadabur/look_mistake/worklist.jsonl \\
      --ident-dir /root/scratch/issue-337-fresh/ident \\
      --clip-cache /root/scratch/tlog/fresh-clips --out runs/word_times.jsonl.gz
  python -m tadabur.look_mistake_snips build --key ... --worklist ... \\
      --word-times runs/word_times.jsonl.gz --out tadabur/look_mistake/snips.jsonl \\
      --report tadabur/look_mistake/snips.report.json
  python -m tadabur.look_mistake_snips stage --worklist ... \\
      --clip-cache /root/scratch/tlog/fresh-clips --wav-dir runs/wav \\
      --manifest runs/audio_manifest.jsonl.gz
"""

from __future__ import annotations

import argparse
import gzip
import json
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

from tadabur.audio import TARGET_SAMPLE_RATE
from tadabur.tlog_index import sha256_file
from tadabur.tlog_mining.word_times import build_record
from tadabur.tlog_pool import default_audio
from tadabur.word_snips import (
    SnipPlacement, placements, read_snips, report as snips_report, write_snips,
)

#: The ident tree's role for the fresh.look slice.
ROLE = "fresh.look"


def spaceless(reference: str, offsets: Sequence[int]) -> tuple[str, list[int]]:
    """The window reference without spaces, and the word offsets moved into it.

    ``offsets`` are each word's start in the spaced reference, then its end; the result
    partitions the labels: ``0 = offsets[0] < ... < offsets[-1] = len(spaceless)``.
    """
    text = reference.replace(" ", "")
    moved = [sum(1 for char in reference[:offset] if char != " ") for offset in offsets]
    return text, moved


def window_record(row: Mapping, *, reference: str, offsets: Sequence[int],
                  log_posteriors: np.ndarray, duration_s: float) -> dict:
    """The clip's word-time record, aligned on the **window's** spaceless reference.

    ``row`` is a ``fresh/look.jsonl`` row (its ``assigned_label`` is the ayah recorded and its
    ``audio_sha256`` the file digest). A clip too short to hold the reference is an
    ``aligned: False`` record with its reason, as :func:`build_record` writes for any refusal.
    """
    def reference_for(_label: str) -> tuple[str, list[int]]:
        return spaceless(reference, offsets)

    return build_record(row, reference_for=reference_for, log_posteriors=log_posteriors,
                        duration_s=duration_s, label_field="assigned_label")


def _by_id(rows: Sequence[Mapping], what: str) -> dict[str, Mapping]:
    by_id: dict[str, Mapping] = {}
    for row in rows:
        if row["id"] in by_id:
            raise ValueError(f"two {what} rows share the id {row['id']}")
        by_id[row["id"]] = row
    return by_id


def snip_inputs(worklist: Sequence[Mapping], key: Sequence[Mapping]) -> list[dict]:
    """The worklist rows with ``word_index`` replaced by the key row's ``window_index``.

    The rows are returned in worklist order and the inputs are not mutated. A worklist row
    with no key row, a key row with no worklist row, or a repeated id is refused: the two files
    describe one draw, and a one-sided row would silently play another word.
    """
    worklist = list(worklist)
    by_id = _by_id(worklist, "worklist")
    keyed = _by_id(key, "key")
    if set(by_id) != set(keyed):
        only_worklist = sorted(set(by_id) - set(keyed))[:3]
        only_key = sorted(set(keyed) - set(by_id))[:3]
        raise ValueError(f"the worklist and the key do not pair up: worklist-only "
                         f"{only_worklist}, key-only {only_key}")
    return [{**row, "word_index": int(keyed[row["id"]]["window_index"])} for row in worklist]


# --- the cuda-dev alignment ---------------------------------------------------------------------

def clip_samples(path: Path, digest: str) -> np.ndarray:
    """The clip's mono 16 kHz samples, its bytes' sha256 checked against the worklist's.

    The decoder is :func:`tadabur.tlog_pool.default_audio`, the one the #378 manifests were
    decoded with: tlog's unclean split ships MP4/AAC behind ``.wav`` paths, which soundfile
    alone refuses.
    """
    if sha256_file(path) != digest:
        raise ValueError(f"{path}: its sha256 is not the worklist's audio_sha256")
    return default_audio(path.read_bytes())


def _read_jsonl(path: Path) -> list[dict]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def bound_ident_files(ident_dir: Path, *, fresh_dir: Path | None = None) -> list[dict]:
    """The ident tree's cited files, refused unless the committed fresh slice binds them.

    The tree is scratch and its word windows decide which word every snip highlights, so its
    files must be the ones the fresh producer recorded (:func:`truth_panel._checked_ident`).
    ``fresh_dir`` is the slice directory whose ``provenance.json`` holds the bindings; the
    committed ``fresh.look`` directory by default.
    """
    from tadabur import truth_panel
    from training.confidence_dial_fresh import LOOK_PATH

    fresh_dir = Path(fresh_dir) if fresh_dir is not None else LOOK_PATH.parent
    bound = truth_panel._bound_label_files(fresh_dir, truth_panel.ROOT)
    if not bound:
        raise ValueError(f"{fresh_dir} binds no label files: the ident tree cannot be checked")
    return truth_panel._checked_ident(Path(ident_dir), ROLE, bound)


def cache(*, worklist: Path, clip_cache: Path, shard_cache: Path) -> dict:
    """Fetch the drawn clips into the clip cache, one pass over the shards they come from.

    The stored bytes are the source clip's own, each verified against the worklist's digest,
    and each shard is deleted once read (:func:`tadabur.tlog_eval_decode.cache_selection`), so
    a later ``align`` or ``stage`` needs no shard. A clip already cached is not fetched again.
    """
    from tadabur import tlog_eval_decode as ted

    # The worklist is one row per drawn word, and two words can share a clip; the shard reader
    # takes one row per clip.
    by_clip = {(row["split"], row["shard_file"], row["row"]): row
               for row in _read_jsonl(Path(worklist))}
    rows = [row for _, row in sorted(by_clip.items())
            if not ted.clip_path(clip_cache, row["audio_sha256"]).is_file()]
    summary = ted.cache_selection(Path(clip_cache), Path(shard_cache), rows=rows)
    print(f"{summary['written']} clips from {summary['shards']} shards -> {clip_cache}",
          flush=True)
    return summary


def _write_jsonl_gz(rows: Sequence[Mapping], path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    body = "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows)
    with path.open("wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0,
                                               compresslevel=9) as sink:
        sink.write(body.encode("utf-8"))


def _window_windows(worklist: Sequence[Mapping], keyed: Mapping[str, Mapping],
                    ident: Sequence[Mapping],
                    uthmani_words) -> dict[str, tuple[list[str], str]]:
    """Each drawn clip's window words and its ayah, from the identification tree.

    The window's position is checked against the draw, not only its size: the key's window index
    must land on the worklist's printed word, and that word must be the one the draw names. A
    same-size window shifted by one passes a length check alone and would align the wrong word.
    """
    by_key = {(row["split"], row["shard_file"], row["row"]): row for row in ident}
    windows: dict[str, tuple[list[str], str]] = {}
    for row in worklist:
        where = (row["split"], row["shard_file"], row["row"])
        facts = by_key.get(where)
        if facts is None:
            raise ValueError(f"{row['id']}: {where} is not in the identification tree")
        label = facts.get("assigned_label")
        word_from, word_to = facts.get("word_from"), facts.get("word_to")
        words = uthmani_words(label) if label else []
        if facts.get("straddles") or not words or word_from is None or word_to is None \
                or not 1 <= word_from <= word_to <= len(words):
            raise ValueError(f"{row['id']}: {label!r} words {word_from}..{word_to} do not form "
                             "one window")
        if label != row["surah_ayah"]:
            raise ValueError(f"{row['id']}: the ident tree says {label}, the worklist "
                             f"{row['surah_ayah']}")
        window_index, printed_index = int(keyed[row["id"]]["window_index"]), int(row["word_index"])
        if word_from - 1 + window_index != printed_index:
            raise ValueError(f"{row['id']}: the draw's printed word {printed_index} is window "
                             f"word {window_index}, but the ident window {label} "
                             f"{word_from}..{word_to} starts elsewhere")
        if words[printed_index] != row["word"]:
            raise ValueError(f"{row['id']}: printed word {printed_index} is "
                             f"{words[printed_index]!r}, not the draw's {row['word']!r}")
        windows[row["id"]] = (words[word_from - 1:word_to], label)
    return windows


def _rows_to_align(rows: Sequence[Mapping], known_ids: set[str],
                   previous_worklist: Path | None) -> list[Mapping]:
    """Drop the ids an earlier worklist already aligned; refuse an id the draw lacks."""
    if previous_worklist is None:
        return list(rows)
    previous = {row["id"] for row in _read_jsonl(Path(previous_worklist))}
    unknown = sorted(previous - known_ids)
    if unknown:
        raise ValueError(f"{previous_worklist} names ids the worklist lacks: {unknown[:3]}")
    return [row for row in rows if row["id"] not in previous]


def align(*, worklist: Path, key: Path, ident_dir: Path, clip_cache: Path, out: Path,
          fresh_dir: Path | None = None, previous_worklist: Path | None = None) -> Path:
    """Align every drawn clip's window with the base teacher and write its word-time records.

    The identification tree must be the fresh producer's binding and each window must land on
    the draw's printed word (:func:`bound_ident_files`, :func:`_window_windows`); both checks
    run before the teacher is loaded, so a stale or shifted tree costs no GPU time.
    ``previous_worklist`` skips the ids an earlier draw's worklist already aligned: an
    extension aligns only its new rows.
    """
    from tadabur import tlog_eval_decode as ted
    from tadabur.tlog_pool import read_ident_tree
    from tadabur.waqf_segments import hafs_segment_reference, uthmani_words

    rows = _read_jsonl(Path(worklist))
    keyed = _by_id(_read_jsonl(Path(key)), "key")
    if set(keyed) != {row["id"] for row in rows}:
        raise ValueError("the worklist and the key do not pair up: the draw is not one")
    rows = _rows_to_align(rows, set(keyed), previous_worklist)
    bound_ident_files(Path(ident_dir), fresh_dir=fresh_dir)
    ident = read_ident_tree(ROLE, ident_dir=Path(ident_dir))
    windows = _window_windows(rows, keyed, ident, uthmani_words)
    reference_of = hafs_segment_reference()
    from tadabur.tlog_ident_decode import load_decoder

    decoder, _, _ = load_decoder()
    records = []
    for row in rows:
        split, shard, number = keyed[row["id"]]["key"].split(":")
        if (split, shard, int(number)) != (row["split"], row["shard_file"], row["row"]):
            raise ValueError(f"{row['id']}: the key names another clip")
        window, label = windows[row["id"]]
        if not 0 <= int(keyed[row["id"]]["window_index"]) < len(window):
            raise ValueError(f"{row['id']}: its window index is outside the window's "
                             f"{len(window)} words")
        path = ted.clip_path(Path(clip_cache), row["audio_sha256"])
        if not path.is_file():
            raise ValueError(f"{row['id']}: the clip cache has no {path.name}")
        reference, offsets = reference_of(window)
        samples = clip_samples(path, row["audio_sha256"])
        (log_posteriors,) = decoder.span_log_posteriors([samples])
        look_row = {**row, "assigned_label": label, "audio_path": row["audio_filename"]}
        records.append(window_record(look_row, reference=reference, offsets=offsets,
                                     log_posteriors=log_posteriors,
                                     duration_s=len(samples) / TARGET_SAMPLE_RATE))
    _write_jsonl_gz(records, Path(out))
    aligned = sum(record["aligned"] for record in records)
    print(f"{len(records)} records, {aligned} aligned -> {out}", flush=True)
    return Path(out)


def _merge_with_previous(*, rows: Sequence[Mapping], records: Sequence[Mapping],
                         previous: Path, out: Path,
                         min_ll_per_frame: float | None) -> list[SnipPlacement]:
    """Place only the ids ``previous`` lacks and merge them with its rows, old bytes kept."""
    existing = read_snips(Path(previous))
    worklist_ids = {row["id"] for row in rows}
    extra = sorted(set(existing) - worklist_ids)
    if extra:
        raise ValueError(f"{previous} holds snips outside the worklist: {extra[:3]}")
    new_rows = [row for row in rows if row["id"] not in existing]
    record_keys = {(record["audio_sha256"], record["surah_ayah"]) for record in records}
    uncovered = sorted({row["id"] for row in new_rows
                        if (row["audio_sha256"], row["surah_ayah"]) not in record_keys})
    if uncovered:
        raise ValueError(f"the word-time records do not cover {len(uncovered)} new rows")
    kwargs = {} if min_ll_per_frame is None else {"min_ll_per_frame": min_ll_per_frame}
    placed = placements(new_rows, records, **kwargs)
    new_snips = {placement.snip.site_id: placement.snip for placement in placed}
    missing = sorted(worklist_ids - set(existing) - set(new_snips))
    if missing:
        raise ValueError(f"the merged snips miss {len(missing)} worklist ids")
    raw = {}
    for line in Path(previous).read_text(encoding="utf-8").splitlines():
        if line.strip():
            raw[json.loads(line)["id"]] = line + "\n"
    for ident, snip in new_snips.items():
        raw[ident] = json.dumps(snip.as_json(), ensure_ascii=False, sort_keys=True) + "\n"
    if set(raw) != worklist_ids or len(raw) != len(rows):
        raise ValueError("the merged snips do not cover exactly the worklist")
    from training.tashkeel_eval import write_text_atomically

    write_text_atomically(Path(out), "".join(raw[ident] for ident in sorted(raw)))
    return placed


def build(*, worklist: Path, key: Path, word_times: Sequence[Path], out: Path,
          report: Path, min_ll_per_frame: float | None = None,
          previous_snips: Path | None = None) -> dict:
    """Build the snip sidecar and its fallback report from the worklist's window indexes.

    With ``previous_snips``, only the rows the earlier sidecar lacks are placed and the two are
    merged, leaving the earlier rows' bytes unchanged (an extension block).
    """
    rows = snip_inputs(_read_jsonl(Path(worklist)), _read_jsonl(Path(key)))
    records = [record for path in word_times for record in _read_jsonl(Path(path))]
    if previous_snips is None:
        kwargs = {} if min_ll_per_frame is None else {"min_ll_per_frame": min_ll_per_frame}
        placed = placements(rows, records, **kwargs)
        write_snips([placement.snip for placement in placed], Path(out))
    else:
        placed = _merge_with_previous(rows=rows, records=records, previous=previous_snips,
                                      out=out, min_ll_per_frame=min_ll_per_frame)
    summary = snips_report(placed)
    Path(report).parent.mkdir(parents=True, exist_ok=True)
    Path(report).write_text(json.dumps(summary, ensure_ascii=False, indent=1, sort_keys=True)
                            + "\n", encoding="utf-8")
    print(f"{summary['rows']} rows: {summary['alignment']} alignment, "
          f"{summary['whole_clip']} whole ({summary['fallback_rate']:.1%} fallback)", flush=True)
    return summary


# --- the page's WAVs ----------------------------------------------------------------------------

def stage(*, worklist: Path, clip_cache: Path, wav_dir: Path, manifest: Path) -> Path:
    """Decode each drawn clip to a 16 kHz mono WAV and write the digest manifest beside it."""
    import soundfile as sf

    wav_dir = Path(wav_dir)
    wav_dir.mkdir(parents=True, exist_ok=True)
    rows = _read_jsonl(Path(worklist))
    entries = []
    for digest in sorted({row["audio_sha256"] for row in rows}):
        source = Path(clip_cache) / f"{digest}.audio"
        if not source.is_file():
            raise ValueError(f"the clip cache has no {source.name}")
        samples = clip_samples(source, digest)
        target = wav_dir / f"{digest}.wav"
        sf.write(str(target), samples, TARGET_SAMPLE_RATE, subtype="PCM_16")
        entries.append({"audio_sha256": digest, "wav_sha256": sha256_file(target),
                        "samples": int(len(samples))})
    _write_jsonl_gz(entries, Path(manifest))
    print(f"{len(entries)} WAVs -> {wav_dir}; manifest {manifest}", flush=True)
    return Path(manifest)


# --- the command line ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m tadabur.look_mistake_snips",
                                     description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    cache_parser = commands.add_parser("cache", help="fetch the drawn clips from their shards")
    cache_parser.add_argument("--worklist", type=Path, required=True)
    cache_parser.add_argument("--clip-cache", type=Path, required=True)
    cache_parser.add_argument("--shard-cache", type=Path, required=True)
    cache_parser.set_defaults(handler=cache)

    align_parser = commands.add_parser("align", help="teacher-align each drawn clip's window")
    align_parser.add_argument("--worklist", type=Path, required=True)
    align_parser.add_argument("--key", type=Path, required=True)
    align_parser.add_argument("--ident-dir", type=Path, required=True)
    align_parser.add_argument("--fresh-dir", type=Path, default=None,
                              help="the fresh slice whose provenance binds the ident tree "
                                   "(default: the committed fresh.look directory)")
    align_parser.add_argument("--clip-cache", type=Path, required=True)
    align_parser.add_argument("--previous-worklist", type=Path, default=None,
                              help="skip the ids this earlier worklist already aligned")
    align_parser.add_argument("--out", type=Path, required=True)
    align_parser.set_defaults(handler=align)

    build_parser_ = commands.add_parser("build", help="write the snip sidecar and its report")
    build_parser_.add_argument("--worklist", type=Path, required=True)
    build_parser_.add_argument("--key", type=Path, required=True)
    build_parser_.add_argument("--word-times", type=Path, nargs="+", required=True)
    build_parser_.add_argument("--out", type=Path, required=True)
    build_parser_.add_argument("--report", type=Path, required=True)
    build_parser_.add_argument("--previous-snips", type=Path, default=None,
                               help="merge the new rows with this sidecar's rows, kept as-is")
    build_parser_.add_argument("--min-ll-per-frame", type=float, default=None)
    build_parser_.set_defaults(handler=build)

    stage_parser = commands.add_parser("stage", help="decode the drawn clips to verified WAVs")
    stage_parser.add_argument("--worklist", type=Path, required=True)
    stage_parser.add_argument("--clip-cache", type=Path, required=True)
    stage_parser.add_argument("--wav-dir", type=Path, required=True)
    stage_parser.add_argument("--manifest", type=Path, required=True)
    stage_parser.set_defaults(handler=stage)
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.handler(**{name: value for name, value in vars(args).items()
                    if name not in {"command", "handler"}})


if __name__ == "__main__":
    main()
