"""Acceptance tests for the planted edits' evaluation selector (#343).

The eval half of the planted edits is drawn from the 40 ``h448``-unseen Tadabur shards, and
nothing in the repo named which clips: ``planted_edits select`` does, and ``stage`` stages
exactly those names. Contract these tests pin (architect r8):

* ``planted_edits.select_eval_clips(rows, count=None)`` takes the unseen shards' index rows
  (:class:`tadabur.staged_audio.IndexRow`) and returns the selected rows in selection order.
  It reads the staging registry and the exposure registry through the module's own
  ``load_staged_clips`` / ``load_registry``, like :func:`check_unused_eval_sources`.
* Candidates last 1.5-50 s (both ends inclusive) and have a phonetizable ayah.
* Everything :func:`check_unused_eval_sources` would refuse is left out up front: a row that
  is, or is tied by a checksum alias or a probable copy to, a recording of another use; a row
  on a shard ``h448`` trained on or tied to one of its rows; a clip staged for another use,
  and any row tied to it. A clip staged only for ``planted_edit`` stays a candidate, so
  re-selecting after ``stage`` gives the same list.
* Reciters of #88's frame (the clips staged for ``synthetic_edit``) are left out whole, so
  the two halves share no reciter.
* Order is the salted rank of ``audio_filename`` under the module's ``SALT``; at most three
  clips per reciter, taken in that order. ``count`` cuts a prefix, so a longer selection
  only adds tail clips.
* ``planted_edits select --index <shard index> --out <jsonl> --count N`` writes the rows in
  selection order, each naming ``audio_filename``, ``shard``, ``row_index``, ``reciter_id``
  and ``surah_ayah``; ``requested_clips`` reads that file back for ``stage``.

Nothing here touches audio or the network.
"""

from __future__ import annotations

import json
from collections import Counter

import pytest

from generate_phonemes import FALLBACK_PHONEMES
from tadabur import planted_edits
from tadabur.exposure import (
    EVALSET_TEST,
    H448_TRAINING,
    Exposure,
    ShardExposure,
    load_registry,
    write_empty,
    write_probable_copies,
    write_recording_aliases,
    write_shard_use,
    write_use,
)
from tadabur.planted_fixtures import TRAINED_SHARD, UNSEEN_SHARD, hexdigest
from tadabur.staged_audio import IndexRow, StagedClip
from tadabur.synthetic_edit_plan import rank

#: Two of the 40 unseen shards (``tadabur.mining_pool.HELD_OUT_BLOCK`` is 0-20).
OTHER_UNSEEN_SHARD = 6
TARGET = "target.wav"
TARGET_RECITER = 9
SAFE = ("safe-a.wav", "safe-b.wav")
FRAME_RECITER = 41


def _row(name: str, reciter: int, shard: int = OTHER_UNSEEN_SHARD, row: int | None = None,
         seconds: float = 10.0, ayah: str = "2:2") -> IndexRow:
    return IndexRow(name, shard, row if row is not None else int(hexdigest(name)[:6], 16) % 10_000,
                    reciter, ayah, seconds)


def _registry(tmp_path, evalset=(), shard_use=None, aliases=(), copies=()):
    """A complete exposure registry with the given evidence."""
    if shard_use is not None:
        write_shard_use(H448_TRAINING, ShardExposure(
            shards=shard_use, rows_per_reciter={3: 1}, index_sha256=hexdigest("index"),
            membership="exact", shared_baseline=True, note="this test's h448 frame"), tmp_path)
    if aliases:
        write_recording_aliases(list(aliases), tmp_path)
    if copies:
        write_probable_copies(list(copies), hexdigest("index"), tmp_path)
    write_use(EVALSET_TEST, list(evalset), tmp_path)
    for use in load_registry(tmp_path).missing():
        write_empty(use, tmp_path)
    return load_registry(tmp_path)


def _environment(monkeypatch, tmp_path, staged=(), **evidence) -> None:
    registry = _registry(tmp_path, **evidence)
    clips = {clip.audio_filename: clip for clip in staged}
    monkeypatch.setattr(planted_edits, "load_registry", lambda: registry)
    monkeypatch.setattr(planted_edits, "load_staged_clips", lambda: clips)


def _barred(name: str, shard: int, row: int, checksum: str) -> Exposure:
    return Exposure(name, shard, row, 3, None, None, checksum)


def _staged(name: str, shard: int, row: int, reciter: int, uses: tuple[str, ...]) -> StagedClip:
    return StagedClip(name, shard, row, reciter, "2:2", 100, hexdigest(name), uses)


def _selected(rows, **kwargs) -> list[str]:
    return [row.audio_filename for row in planted_edits.select_eval_clips(rows, **kwargs)]


def _target_and_safe_rows() -> list[IndexRow]:
    return [_row(TARGET, TARGET_RECITER, UNSEEN_SHARD, 1),
            *(_row(name, 20 + i) for i, name in enumerate(SAFE))]


# --- what is left out ------------------------------------------------------------------------


def _recording_row(tmp_path):
    return dict(evalset=[_barred("e.wav", UNSEEN_SHARD, 1, hexdigest("e.wav"))])


def _alias_of_recording(tmp_path):
    same = hexdigest("same")
    return dict(
        evalset=[_barred("e.wav", UNSEEN_SHARD, 50, same)],
        aliases=[Exposure("e.wav", UNSEEN_SHARD, 50, 3, None, None, same),
                 Exposure(TARGET, UNSEEN_SHARD, 1, TARGET_RECITER, None, None, same)])


def _copy_of_recording(tmp_path):
    return dict(evalset=[_barred("e.wav", UNSEEN_SHARD, 50, hexdigest("e.wav"))],
                copies=[((UNSEEN_SHARD, 1), (UNSEEN_SHARD, 50))])


def _on_a_trained_shard(tmp_path):
    return dict(shard_use=(UNSEEN_SHARD,))


def _alias_of_a_trained_row(tmp_path):
    tied = hexdigest("tied")
    return dict(
        shard_use=(TRAINED_SHARD,),
        aliases=[Exposure("trained.wav", TRAINED_SHARD, 99, 3, None, None, tied),
                 Exposure(TARGET, UNSEEN_SHARD, 1, TARGET_RECITER, None, None, tied)])


@pytest.mark.parametrize("evidence", [
    _recording_row, _alias_of_recording, _copy_of_recording, _on_a_trained_shard,
    _alias_of_a_trained_row,
], ids=["the row is a recording of another use", "its audio is one under another row",
        "it is a probable copy of another use's recording", "its shard is one h448 trained on",
        "a checksum alias ties it to a row of a shard h448 trained on"])
def test_a_row_the_exposure_registry_bars_is_left_out(tmp_path, monkeypatch, evidence):
    _environment(monkeypatch, tmp_path, **evidence(tmp_path))
    chosen = _selected(_target_and_safe_rows())
    assert TARGET not in chosen
    assert set(SAFE) <= set(chosen)


def test_a_clip_staged_for_another_use_is_left_out(tmp_path, monkeypatch):
    _environment(monkeypatch, tmp_path,
                 staged=[_staged(TARGET, UNSEEN_SHARD, 1, TARGET_RECITER, ("mining_pool",))])
    chosen = _selected(_target_and_safe_rows())
    assert TARGET not in chosen and set(SAFE) <= set(chosen)


def test_a_probable_copy_of_a_clip_staged_for_another_use_is_left_out(tmp_path, monkeypatch):
    _environment(monkeypatch, tmp_path,
                 staged=[_staged("other.wav", UNSEEN_SHARD, 50, 3, ("mining_pool",))],
                 copies=[((UNSEEN_SHARD, 1), (UNSEEN_SHARD, 50))])
    chosen = _selected(_target_and_safe_rows())
    assert TARGET not in chosen and set(SAFE) <= set(chosen)


def test_a_clip_staged_only_for_this_work_stays_a_candidate(tmp_path, monkeypatch):
    _environment(monkeypatch, tmp_path,
                 staged=[_staged(TARGET, UNSEEN_SHARD, 1, TARGET_RECITER, ("planted_edit",))])
    assert TARGET in _selected(_target_and_safe_rows())


def test_a_staged_clip_whose_audio_is_another_uses_is_left_out(tmp_path, monkeypatch):
    """A staged row's checksum is known, so a byte-identical copy of another use's audio is
    refused on the re-selection, not only when ``generate`` reads the staged WAV."""
    _environment(monkeypatch, tmp_path,
                 evalset=[_barred("e.wav", UNSEEN_SHARD, 50, hexdigest("e.wav"))],
                 staged=[StagedClip(TARGET, UNSEEN_SHARD, 1, TARGET_RECITER, "2:2", 100,
                                    hexdigest("e.wav"), ("planted_edit",))])
    chosen = _selected(_target_and_safe_rows())
    assert TARGET not in chosen and set(SAFE) <= set(chosen)


def test_every_reciter_of_the_train_frame_is_left_out(tmp_path, monkeypatch):
    """The two halves share no reciter (``check_split``): the frame's reciters are skipped
    whole, not just the frame's own clips."""
    _environment(monkeypatch, tmp_path, staged=[
        _staged("frame.wav", TRAINED_SHARD, 3, FRAME_RECITER, ("synthetic_edit",))])
    rows = [_row("same-reciter-a.wav", FRAME_RECITER), _row("same-reciter-b.wav", FRAME_RECITER),
            *(_row(name, 20 + i) for i, name in enumerate(SAFE))]
    assert sorted(_selected(rows)) == sorted(SAFE)


@pytest.mark.parametrize("seconds, kept", [
    (1.49, False), (1.5, True), (50.0, True), (50.01, False)],
    ids=["just under 1.5 s", "1.5 s", "50 s", "just over 50 s"])
def test_a_clip_outside_one_and_a_half_to_fifty_seconds_is_left_out(
        tmp_path, monkeypatch, seconds, kept):
    _environment(monkeypatch, tmp_path)
    rows = [_row(TARGET, TARGET_RECITER, seconds=seconds), _row(SAFE[0], 20)]
    assert (TARGET in _selected(rows)) is kept


def test_a_clip_of_an_ayah_the_phonetizer_cannot_do_is_left_out(tmp_path, monkeypatch):
    _environment(monkeypatch, tmp_path)
    rows = [_row(TARGET, TARGET_RECITER, ayah=next(iter(FALLBACK_PHONEMES))),
            _row(SAFE[0], 20)]
    assert _selected(rows) == [SAFE[0]]


def test_a_row_of_a_shard_h448_trained_on_is_left_out_before_the_registry_says_so(
        tmp_path, monkeypatch):
    """The index may name trained shards too: membership alone drops them (an empty registry
    lists no trained shard or row), so the selection never leans on ``check_split`` at
    generate to keep the eval half unseen."""
    _environment(monkeypatch, tmp_path)
    rows = [_row(TARGET, TARGET_RECITER, TRAINED_SHARD), _row(SAFE[0], 20)]
    assert _selected(rows) == [SAFE[0]]


# --- the order, the cap and the prefix ------------------------------------------------------


def _pool() -> list[IndexRow]:
    """Seven reciters with five clips each, over two unseen shards."""
    return [_row(f"r{reciter}-c{clip}.wav", reciter, 5 + clip % 2, clip * 10 + reciter)
            for reciter in range(1, 8) for clip in range(5)]


def _expected_order(rows: list[IndexRow]) -> list[str]:
    """The spec, restated: salted rank of the file name, first three per reciter."""
    taken: Counter = Counter()
    order = []
    for row in sorted(rows, key=lambda r: rank(r.audio_filename, planted_edits.SALT)):
        if taken[row.reciter_id] < 3:
            taken[row.reciter_id] += 1
            order.append(row.audio_filename)
    return order


def test_clips_come_in_salted_rank_order_with_at_most_three_per_reciter(tmp_path, monkeypatch):
    _environment(monkeypatch, tmp_path)
    rows = _pool()
    chosen = _selected(rows)
    assert chosen == _expected_order(rows)
    assert len(chosen) == 21
    by_reciter = Counter(row.reciter_id for row in rows if row.audio_filename in set(chosen))
    assert set(by_reciter.values()) == {3}


def test_the_selection_does_not_depend_on_the_order_rows_arrive_in(tmp_path, monkeypatch):
    _environment(monkeypatch, tmp_path)
    rows = _pool()
    assert _selected(rows) == _selected(list(reversed(rows))) == _selected(rows)


def test_a_longer_selection_only_adds_tail_clips(tmp_path, monkeypatch):
    _environment(monkeypatch, tmp_path)
    rows = _pool()
    full = _selected(rows)
    for count in (1, 5, 10, 20):
        assert _selected(rows, count=count) == full[:count]
    assert _selected(rows, count=5) == _selected(rows, count=10)[:5]


# --- the command -----------------------------------------------------------------------------


def _write_index(path, rows: list[IndexRow]) -> None:
    """A shard index as ``tadabur.staged_audio index`` writes it (0-indexed ``surah_id``)."""
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            surah, ayah = row.surah_ayah.split(":")
            f.write(json.dumps({
                "audio_filename": row.audio_filename, "shard": row.shard,
                "row_index": row.row_index, "reciter_id": row.reciter_id,
                "surah_id": int(surah) - 1, "ayah_id": int(ayah),
                "ayah_duration_s": row.duration_s}) + "\n")


def _run_select(monkeypatch, index, out, count: int) -> list[dict]:
    monkeypatch.setattr("sys.argv", ["planted_edits", "select", "--index", str(index),
                                     "--out", str(out), "--count", str(count)])
    planted_edits.main()
    with open(out, encoding="utf-8") as f:
        return [json.loads(raw) for raw in f if raw.strip()]


def test_select_writes_the_chosen_clips_in_order_and_stage_reads_them_back(
        tmp_path, monkeypatch):
    _environment(monkeypatch, tmp_path)
    rows = _pool()
    index = tmp_path / "shard_index.jsonl"
    _write_index(index, rows)
    out = tmp_path / "eval_clips.jsonl"

    written = _run_select(monkeypatch, index, out, 9)

    expected = _expected_order(rows)[:9]
    assert [row["audio_filename"] for row in written] == expected
    by_name = {row.audio_filename: row for row in rows}
    for row in written:
        source = by_name[row["audio_filename"]]
        assert (row["shard"], row["row_index"], row["reciter_id"], row["surah_ayah"]) == (
            source.shard, source.row_index, source.reciter_id, source.surah_ayah)
    assert planted_edits.requested_clips(out) == sorted(expected)


def test_a_longer_select_extends_the_shorter_one_and_reruns_are_byte_identical(
        tmp_path, monkeypatch):
    _environment(monkeypatch, tmp_path)
    index = tmp_path / "shard_index.jsonl"
    _write_index(index, _pool())
    short = _run_select(monkeypatch, index, tmp_path / "short.jsonl", 6)
    long = _run_select(monkeypatch, index, tmp_path / "long.jsonl", 15)
    assert long[:6] == short
    _run_select(monkeypatch, index, tmp_path / "again.jsonl", 6)
    assert (tmp_path / "again.jsonl").read_bytes() == (tmp_path / "short.jsonl").read_bytes()
