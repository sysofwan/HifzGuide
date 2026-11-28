"""Tests for the FastConformer screen's recording sources and its resume walk.

:func:`training.screen_sources.pending_items` loads only a recording that still holds an
unfinished item, so a resume never reads a shard it has already decoded; qdat's set is read from
the canonical dataset, shard by shard.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from training import screen_sources
from training.external_decode import Recording


def test_a_recording_whose_keys_are_all_done_is_never_loaded():
    loaded = []
    source = [Recording(("a", "b"), lambda: loaded.append(True) or (None, []))]
    assert list(screen_sources.pending_items(iter(source), {"a", "b"})) == []
    assert loaded == []


def test_keep_is_applied_before_a_recording_is_loaded():
    loaded = []
    # the source holds its ayah's read and unread segments; only the unread half is the set
    source = [Recording(("ayah#0", "ayah#1"),
                        lambda: loaded.append(True) or (None, []))]
    assert list(screen_sources.pending_items(iter(source), {"ayah#1"}, keep={"ayah#1"})) == []
    assert loaded == []


def test_a_recording_with_one_pending_key_loads_and_yields_only_that_key():
    record = {"key": "ayah#1", "start_sample": 0, "end_sample": 2}
    samples = np.arange(2)
    source = [Recording(("ayah#0", "ayah#1"),
                        lambda: (samples, [dict(record)]))]
    pending = list(screen_sources.pending_items(iter(source), {"ayah#0"},
                                                keep={"ayah#0", "ayah#1"}))
    assert [item["key"] for item, _ in pending] == ["ayah#1"]


def test_an_edit_booked_at_another_checksum_is_refused_before_it_is_decoded(tmp_path):
    from tadabur.synthetic_edits import read_items

    item = read_items()[0]
    (tmp_path / item["output"]["audio_filename"]).write_bytes(b"not the manifest's audio")
    with pytest.raises(ValueError, match="not the manifest's"):
        next(screen_sources.edit_recordings(tmp_path))


def test_a_missing_edit_audio_is_refused(tmp_path):
    with pytest.raises(ValueError, match="is not there"):
        next(screen_sources.edit_recordings(tmp_path))


def test_qdat_is_read_from_the_dataset_source_shard_by_shard(monkeypatch):
    import training.nonpro_decode as nonpro
    from tadabur.nonpro_sources import QDAT

    calls = []

    def fake_recordings(dataset, shard, cache_dir):
        calls.append((dataset, shard, cache_dir))
        yield Recording((f"{shard}#0",), lambda: (np.arange(2), []))

    # only the leaf dataset reader is replaced: the set's own adapter and its dispatch run
    monkeypatch.setattr(nonpro, "recordings", fake_recordings)
    source = screen_sources.recordings("qdat", Path("/cache"))
    keys = [list(recording.keys) for recording in source]
    assert calls == [(QDAT, shard, Path("/cache")) for shard in QDAT.shards]
    assert keys == [[f"{shard}#0"] for shard in QDAT.shards]
