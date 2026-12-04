"""The dial's shard producer (#338 phase 1): the refusal that is not an abort, and resumption.

``produce_manifests`` decodes every baseline over one shard pass and writes each shard's items
before reading the next. Two properties keep a 485-shard GPU run recoverable and its manifests
honest: an item whose reference has no CTC alignment in its own decode is refused, counted and
dropped from *every* model's manifest instead of aborting the run (it has no margins, and the
baselines must grade the same items), a broken number aborts instead, and a shard is read back
only when its recorded producers and input rows are the ones being resumed. Nothing here loads weights or reads audio: a fake decoder and fake clips stand in, and
``tlog_pool.default_audio`` is replaced by the bytes' float samples.
"""

from __future__ import annotations

import numpy as np
import pytest

from tadabur import tlog_pool
from tadabur.nonpro_sources import audio_sha256
from tadabur.phoneme_vocab import NUM_PHONEME_CLASSES
from training import truth_baseline
from training.confidence_dial_fresh import (
    FRAMES_SHORT,
    Frame,
    FrameRow,
    ParityStop,
    produce_manifests,
    write_manifest,
)
from training.decoding import DecodeFingerprint

REFERENCE = "بَنَ"
OFFSETS = (0, 2, 4)
REVISION = "0123456789abcdef0123456789abcdef01234567"
FITS = 8  # frames: the four labels with room for the blanks between them
SHORT = 1  # frames: no alignment exists for the reference


class _Config:
    def __init__(self, revision: str) -> None:
        self._commit_hash = revision


class _Model:
    def __init__(self, revision: str) -> None:
        self.config = _Config(revision)


class FakeDecoder:
    """A baseline decoding to ``FITS`` uniform rows, ``SHORT`` where refused, NaN where poisoned."""

    def __init__(self, model: str, revision: str = REVISION) -> None:
        self.model_ref = truth_baseline.DEFAULT_MODELS[model]
        self.model = _Model(revision)
        self.frames: dict[float, int] = {}
        self.poison: set[float] = set()

    def refuse(self, row: int) -> None:
        """Decode row ``row``'s clip to too few frames for its reference."""
        self.frames[float(row)] = SHORT

    def poison_row(self, row: int) -> None:
        """Decode row ``row`` with a NaN posterior: ample frames, a broken number."""
        self.poison.add(float(row))

    def app_checks(self, samples):
        return []

    def span_log_posteriors(self, spans):
        posteriors = []
        for samples in spans:
            row = float(samples[0])
            values = np.log(np.full((self.frames.get(row, FITS), NUM_PHONEME_CLASSES),
                                    1 / NUM_PHONEME_CLASSES))
            if row in self.poison:
                values[0, 0] = np.nan
            posteriors.append(values)
        return posteriors

    def fingerprint(self, mode):
        return DecodeFingerprint(self.model_ref, mode, "bf16", 1, "cuda", True)


def _h448_checkpoint(tmp_path, monkeypatch) -> None:
    """Bind ``h448`` to a staged checkpoint, as the baseline's canonical reference for the test."""
    checkpoint = tmp_path / "checkpoint.pt"
    checkpoint.write_bytes(b"h448 weights")
    monkeypatch.setitem(truth_baseline.DEFAULT_MODELS, "h448", str(checkpoint))


def _decoders(tmp_path, monkeypatch, revision: str = REVISION) -> dict[str, FakeDecoder]:
    _h448_checkpoint(tmp_path, monkeypatch)
    return {"base": FakeDecoder("base", revision), "h448": FakeDecoder("h448")}


def _clips(count: int) -> list[bytes]:
    """``count`` clips whose first sample is their row index, so a decoder can refuse one."""
    return [np.full(8, index, dtype=np.float32).tobytes() for index in range(count)]


def _frame(shards: dict[str, int], *, offsets: tuple[int, ...] = OFFSETS) -> Frame:
    """A frame of ``shards``' first rows, in shard order; only each shard's row 0 is gating."""
    rows = []
    for shard, count in shards.items():
        for index, audio in enumerate(_clips(count)):
            rows.append(FrameRow(
                row={"split": "clean", "shard_file": shard, "row": index,
                     "audio_sha256": audio_sha256(audio)},
                surah=1, ayah=1, start_word=1, reference=REFERENCE, offsets=offsets,
                gating=index == 0))
    return Frame(rows=tuple(rows), skipped={}, look_rows=len(rows))


def _stream(clips: dict[str, list[bytes]], calls: list[str] | None = None):
    """A shard stream over ``clips``; a resource missing from it fails the test."""
    def stream(resource, cache_dir):
        if calls is not None:
            calls.append(resource)
        return iter([{"audio": {"bytes": data}} for data in clips[resource]])

    return stream


@pytest.fixture(autouse=True)
def fake_audio(monkeypatch):
    """The clip bytes are already float32 samples; no pinned audio decoder is involved."""
    monkeypatch.setattr(tlog_pool, "default_audio",
                        lambda data: np.frombuffer(data, dtype=np.float32))


def _produce(frame, decoders, tmp_path, stream):
    return produce_manifests(frame, decoders=decoders, cache_dir=tmp_path / "cache",
                             out_dir=tmp_path / "dial", stream=stream)


def test_an_item_with_no_alignment_is_refused_for_both_models_and_counted(tmp_path, monkeypatch):
    frame = _frame({"s1": 60})
    decoders = _decoders(tmp_path, monkeypatch)
    decoders["h448"].refuse(7)  # 1 of 60 rows: within the 2% budget

    manifests = _produce(frame, decoders, tmp_path,
                         _stream({"data/s1.parquet": _clips(60)}))

    keys = [item["key"] for item in manifests["base"]["items"]]
    assert [item["key"] for item in manifests["h448"]["items"]] == keys
    assert "clean:s1:7" not in keys
    assert len(keys) == 59
    assert manifests["base"]["frame"] == manifests["h448"]["frame"] == {
        "look_rows": 60, "items": 59, "gating_items": 1, "skipped": {FRAMES_SHORT: 1}}


def test_a_refusal_rate_above_the_budget_stops_the_run(tmp_path, monkeypatch):
    frame = _frame({"s1": 60})
    decoders = _decoders(tmp_path, monkeypatch)
    for row in (7, 8):
        decoders["base"].refuse(row)  # 2 of 60: above the 2% stop

    with pytest.raises(ParityStop, match=r"2 of 60"):
        _produce(frame, decoders, tmp_path, _stream({"data/s1.parquet": _clips(60)}))


def test_a_complete_shard_is_read_back_not_decoded_again(tmp_path, monkeypatch):
    frame = _frame({"s1": 3, "s2": 2})
    decoders = _decoders(tmp_path, monkeypatch)
    clips = {"data/s1.parquet": _clips(3), "data/s2.parquet": _clips(2)}

    calls: list[str] = []
    first = _produce(frame, decoders, tmp_path, _stream(clips, calls))
    assert calls == ["data/s1.parquet", "data/s2.parquet"]

    second = _produce(frame, decoders, tmp_path, _stream({}))  # a stream nothing may touch
    assert second == first

    (tmp_path / "dial" / "groups" / "clean" / "s2.json.gz").unlink()
    calls.clear()
    resumed = _produce(frame, decoders, tmp_path, _stream(clips, calls))
    assert calls == ["data/s2.parquet"]  # only the shard whose group was missing
    assert resumed == first


def test_a_group_decoded_for_another_model_set_is_refused(tmp_path, monkeypatch):
    frame = _frame({"s1": 2})
    decoders = _decoders(tmp_path, monkeypatch)
    clips = {"data/s1.parquet": _clips(2)}
    _produce(frame, {"base": decoders["base"]}, tmp_path, _stream(clips))

    with pytest.raises(ValueError, match="fresh groups directory"):
        _produce(frame, decoders, tmp_path, _stream(clips))


def test_nan_posteriors_abort_the_run_instead_of_becoming_a_refusal(tmp_path, monkeypatch):
    frame = _frame({"s1": 60})
    decoders = _decoders(tmp_path, monkeypatch)
    decoders["base"].poison_row(7)  # ample frames: a broken number, not a short frame

    with pytest.raises(ValueError, match="NaN"):
        _produce(frame, decoders, tmp_path, _stream({"data/s1.parquet": _clips(60)}))
    assert not (tmp_path / "dial" / "groups" / "clean" / "s1.json.gz").exists()


def test_a_group_decoded_by_other_weights_is_refused(tmp_path, monkeypatch):
    frame = _frame({"s1": 2})
    _produce(frame, _decoders(tmp_path, monkeypatch), tmp_path,
             _stream({"data/s1.parquet": _clips(2)}))

    other = _decoders(tmp_path, monkeypatch, revision="b" * 40)  # same reference, other weights
    with pytest.raises(ValueError, match="other weights"):
        _produce(frame, other, tmp_path, _stream({}))  # the cache is refused before any decode


def test_a_group_decoded_for_other_input_rows_is_refused(tmp_path, monkeypatch):
    decoders = _decoders(tmp_path, monkeypatch)
    _produce(_frame({"s1": 2}), decoders, tmp_path, _stream({"data/s1.parquet": _clips(2)}))

    changed = _frame({"s1": 2}, offsets=(0, 1, 4))  # same size, other word placement
    with pytest.raises(ValueError, match="other rows"):
        _produce(changed, decoders, tmp_path, _stream({}))


def test_the_manifest_gz_header_is_canonical_on_every_supported_python(tmp_path):
    header = write_manifest({"a": "ب"}, tmp_path / "m.json.gz").read_bytes()[:10]
    assert header[:4] == b"\x1f\x8b\x08\x00"  # gzip, deflate, no flags
    assert header[4:8] == b"\0\0\0\0"  # mtime 0
    assert header[8] == 2  # XFL: maximum compression
    assert header[9] == 255  # OS unknown, not zlib's per-platform byte
