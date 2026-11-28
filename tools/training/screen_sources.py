"""The FastConformer screen's own recording sources: Ship A's sites, the edits and qdat.

#267 decodes three sets, each from the source that set already has: Ship A's verified sites as
the staged clips (each verified against the registry before it is read), the 300 rendered
synthetic edits (each verified against its manifest SHA-256), and qdat streamed from the
canonical dataset shard by shard, never staged.

:func:`recordings` is the screen's one entry point; the decode loop walks its answer through
:func:`pending_items`, which loads only the recordings that still hold an unfinished item, so a
resume never downloads a shard it has already decoded.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from pathlib import Path

import numpy as np

from tadabur.audio import decode_to_mono_16k, read_audio_bytes
from training.external_decode import Recording


def ship_a_recordings(audio_dir: Path) -> Iterator[Recording]:
    """Ship A's verified sites, grouped into their distinct items, from the staged clips.

    One item is a clip and a sample span; two sites on one span (a mark read as two directions)
    are one item, as :func:`training.truth_baseline.items_of` takes them. Every clip is
    verified against the registry before it is read.
    """
    from tadabur.staged_audio import load_staged_clips, verify_staged
    from tadabur.truth_sites import TRUTH_SITES_DIR, load_truth_sites
    from training.decode_evalset import read_clip_audio
    from training.truth_baseline import items_of
    from training.truth_scorer import item_key

    path = TRUTH_SITES_DIR / "ship_a_verified.jsonl"
    sites = load_truth_sites(path)
    registry = load_staged_clips()
    items = items_of(sites, registry)
    site_ids: dict[str, list[str]] = {}
    for site in sites:
        site_ids.setdefault(item_key(site), []).append(site.site_id)
    by_clip: dict[str, list[tuple[str, object]]] = {}
    for key, site in sorted(items.items()):
        by_clip.setdefault(site.audio_filename, []).append((key, site))
    for clip, clip_items in sorted(by_clip.items()):
        keys = tuple(key for key, _ in clip_items)

        def load(clip=clip, clip_items=clip_items):
            verify_staged(registry[clip], audio_dir)
            samples = read_clip_audio(audio_dir, clip)
            return samples, [{
                "key": key, "audio_filename": clip, "audio_sha256": site.audio_sha256,
                "start_sample": site.start_sample, "end_sample": site.end_sample,
                "site_ids": site_ids[key],
            } for key, site in clip_items]

        yield Recording(keys, load)


def edit_recordings(audio_dir: Path) -> Iterator[Recording]:
    """The 300 rendered edit items, each checked against the manifest before it is decoded."""
    from tadabur.synthetic_edits import read_items
    from tadabur.truth_sites import audio_sha256

    for item in read_items():
        path = Path(audio_dir) / item["output"]["audio_filename"]
        expected = item["output"]["audio_sha256"]
        if not path.is_file():
            raise ValueError(f"{item['item_id']}: the edit audio {path} is not there")
        if (found := audio_sha256(path)) != expected:
            raise ValueError(f"{path} is {found}, not the manifest's {expected}")

        def load(item=item, path=path, expected=expected):
            samples = decode_to_mono_16k(read_audio_bytes(path))
            return samples, [{
                "key": item["item_id"], "audio_filename": item["output"]["audio_filename"],
                "audio_sha256": expected, "operation": item["operation"],
                "mark": item["mark"], "role": item["role"], "label": item["label"],
                "start_sample": 0, "end_sample": len(samples),
            }]

        yield Recording((item["item_id"],), load)


def qdat_recordings(cache_dir: Path) -> Iterator[Recording]:
    """Every qdat clip of every shard, as the clip's own #156 decode reads it.

    qdat is streamed from the canonical source (:func:`training.nonpro_decode.recordings`)
    shard by shard, so the screen reads the same clips, provenance and sample spans the
    students' committed decodes do; a shard is downloaded, read and deleted once, never
    staged.
    """
    from tadabur.nonpro_sources import QDAT as QDAT_DATASET
    from training.nonpro_decode import recordings as dataset_recordings

    for shard in QDAT_DATASET.shards:
        yield from dataset_recordings(QDAT_DATASET, shard, cache_dir)


#: The sets #267 decodes, and the source each one's items come from.
SOURCES = {"ship-a": ship_a_recordings, "edits": edit_recordings, "qdat": qdat_recordings}


def recordings(set_name: str, directory: Path) -> Iterator[Recording]:
    """The set's items, from its own source directory."""
    return SOURCES[set_name](Path(directory))


def pending_items(source: Iterable[Recording], done: set[str],
                  keep: set[str] | None = None) -> Iterator[tuple[dict, np.ndarray]]:
    """Each item still to decode, as its provenance record and its sample span.

    A recording with no pending item is never loaded (its shard is never downloaded). ``keep``
    selects the items of a source that holds more than the set, and is applied before the
    recording is loaded: a source whose every item is already decoded or outside ``keep`` is
    skipped whole, never downloaded and filtered afterwards.
    """
    try:
        for recording in source:
            wanted = set(recording.keys) if keep is None else set(recording.keys) & keep
            if not wanted - done:
                continue
            samples, records = recording.load()
            for record in records:
                key = record["key"]
                if key in done or (keep is not None and key not in keep):
                    continue
                yield record, samples[record["start_sample"]:record["end_sample"]]
    finally:
        close = getattr(source, "close", None)
        if close is not None:
            close()  # a stopped stream deletes the shard it was reading
