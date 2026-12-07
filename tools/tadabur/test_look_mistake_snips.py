"""The look-mistake snips (#380): aligning a clip's window, and the two word indexes.

Committed before ``tadabur/look_mistake_snips.py`` exists and **locked**: later turns may add tests
but never weaken or rewrite these.

A fresh.look clip is a **window** of its ayah (the printed words ``word_from..word_to``), not the
whole ayah. Phase A aligned a whole ayah, so its word times cannot be reused as they are. Two
traps this file locks:

* the alignment is of the **window's realized reference** (the one the frame carved, its word
  offsets counting the window's words), so a record holds ``len(offsets) - 1`` word times;
* the worklist's ``word_index`` is the printed word's **0-based place in the whole ayah** (the
  page highlights it in the ayah), while ``word_snips`` reads ``word_index`` as a place in the
  *record's* words, which for a window is the word's place in the window (the key's
  ``window_index``). Feeding the worklist to ``word_snips`` as it is places the wrong word, or
  none.

Contract this file pins (``tadabur.look_mistake_snips``)
--------------------------------------------------------
* ``spaceless(reference, offsets) -> (str, list[int])``: the window reference without its spaces
  and the word offsets into it. ``offsets`` are each word's start in the spaced reference, then
  its length; the result partitions the labels: ``0 = offsets[0] < ... < offsets[-1] =
  len(spaceless)``.
* ``window_record(row, *, reference, offsets, log_posteriors, duration_s) -> dict``: a
  ``tadabur.tlog_mining.word_times`` record of the look row's clip, aligned on the window's
  spaceless reference. ``row`` is a ``fresh/look.jsonl`` row. The record is
  ``build_record``'s, with ``surah_ayah`` the row's **assigned_label**, ``audio_sha256`` the
  row's file digest, ``len(word_times) == len(offsets) - 1``; a clip too short to hold the
  reference is an ``aligned: False`` record, never an exception.
* ``snip_inputs(worklist, key) -> list[dict]``: the worklist rows with ``word_index`` replaced by
  the key row's ``window_index`` (matched on ``id``), everything else unchanged; the inputs are
  not mutated. A worklist row with no key row, a key row with no worklist row, or a repeated id
  is ``ValueError``.
"""

from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from tadabur import tlog_ident, word_snips
from tadabur.look_mistake_snips import (
    align,
    bound_ident_files,
    snip_inputs,
    spaceless,
    window_record,
)
from tadabur.phoneme_vocab import NUM_PHONEME_CLASSES, PHONEME_CHAR_TO_ID
from tadabur.waqf_segments import uthmani_words

REFERENCE = "بت تتثج ح"
OFFSETS = [0, 3, 8, 9]
LABELS = [PHONEME_CHAR_TO_ID[char] for char in "بتتتثجح"]
LEAD, ON, OFF, TAIL = 4, 2, 2, 3
FRAMES = LEAD + len(LABELS) * (ON + OFF) + TAIL
PLANTED = [(LEAD + k * (ON + OFF), LEAD + k * (ON + OFF) + ON - 1) for k in range(len(LABELS))]
DIGEST = "ab" * 32
ROW = {"split": "clean", "shard_file": "clean-00002-of-00411", "row": 23,
       "audio_path": "3_144_77.flac", "audio_sha256": DIGEST, "filename_label": "3:143",
       "assigned_label": "3:144", "group_key": "3_144_77.flac"}


def posteriors(frames: int = FRAMES) -> np.ndarray:
    probabilities = np.full((frames, NUM_PHONEME_CLASSES), 0.1 / (NUM_PHONEME_CLASSES - 1))
    probabilities[:, 0] = 0.9
    for label, (first, last) in zip(LABELS, PLANTED):
        probabilities[first:last + 1] = 0.1 / (NUM_PHONEME_CLASSES - 1)
        probabilities[first:last + 1, label] = 0.9
    return np.log(probabilities / probabilities.sum(axis=1, keepdims=True))


# --- the window reference ---------------------------------------------------------------------
def test_spaceless_drops_the_spaces_and_moves_the_offsets_with_them():
    assert spaceless(REFERENCE, OFFSETS) == ("بتتتثجح", [0, 2, 6, 7])


def test_spaceless_offsets_partition_the_labels():
    text, offsets = spaceless(REFERENCE, OFFSETS)
    assert offsets[0] == 0 and offsets[-1] == len(text)
    assert all(later > earlier for earlier, later in zip(offsets, offsets[1:]))


def test_a_one_word_window_is_one_span():
    assert spaceless("بتث", [0, 3]) == ("بتث", [0, 3])


# --- the window's record ----------------------------------------------------------------------
def test_the_record_holds_one_time_per_word_of_the_window_not_of_the_ayah():
    record = window_record(ROW, reference=REFERENCE, offsets=OFFSETS,
                           log_posteriors=posteriors(), duration_s=FRAMES * 0.04)
    assert record["aligned"] is True
    assert len(record["word_times"]) == 3
    starts = [start for start, _ in record["word_times"]]
    assert starts == sorted(starts)
    first = PLANTED[0][0] * 0.04
    assert record["word_times"][0][0] == pytest.approx(first, abs=0.04 * 1.01)
    last_end = (PLANTED[-1][1] + 1) * 0.04
    assert record["word_times"][-1][1] == pytest.approx(last_end, abs=0.04 * 1.01)


def test_the_record_is_the_assigned_ayah_and_the_files_digest():
    record = window_record(ROW, reference=REFERENCE, offsets=OFFSETS,
                           log_posteriors=posteriors(), duration_s=FRAMES * 0.04)
    assert record["surah_ayah"] == "3:144"
    assert record["audio_sha256"] == DIGEST
    assert (record["split"], record["shard_file"], record["row"]) == (
        "clean", "clean-00002-of-00411", 23)


def test_a_clip_too_short_for_its_window_is_an_unaligned_record_not_an_error():
    record = window_record(ROW, reference=REFERENCE, offsets=OFFSETS,
                           log_posteriors=posteriors()[:3], duration_s=0.12)
    assert record["aligned"] is False
    assert record["word_times"] is None
    assert record["reason"]


# --- the two word indexes ---------------------------------------------------------------------
def worklist_row(ident: str, word_index: int, digest: str = DIGEST) -> dict:
    return {"id": ident, "split": "clean", "shard_file": "clean-00002-of-00411", "row": 23,
            "audio_filename": "3_144_77.flac", "audio_sha256": digest, "start_sample": 0,
            "end_sample": 16_000 * 20, "surah_ayah": "3:144", "word_index": word_index,
            "word": "x"}


def record(digest: str = DIGEST, words: int = 5, aligned: bool = True) -> dict:
    return {"audio_sha256": digest, "surah_ayah": "3:144", "aligned": aligned,
            "ll_per_frame": -0.1,
            "word_times": [[2.0 * n + 1.0, 2.0 * n + 2.5] for n in range(words)]
            if aligned else None}


def test_the_snip_input_takes_the_window_index_and_keeps_every_other_field():
    worklist = [worklist_row("a1", 12), worklist_row("b2", 15)]
    key = [{"id": "b2", "window_index": 4}, {"id": "a1", "window_index": 2}]
    inputs = snip_inputs(worklist, key)
    assert [row["id"] for row in inputs] == ["a1", "b2"]
    assert [row["word_index"] for row in inputs] == [2, 4]
    for before, after in zip(worklist, inputs):
        assert {k: v for k, v in after.items() if k != "word_index"} == {
            k: v for k, v in before.items() if k != "word_index"}
    assert [row["word_index"] for row in worklist] == [12, 15]


@pytest.mark.parametrize("worklist, key", [
    ([worklist_row("a", 1)], []),
    ([], [{"id": "a", "window_index": 1}]),
    ([worklist_row("a", 1), worklist_row("a", 1)], [{"id": "a", "window_index": 1}]),
    ([worklist_row("a", 1)], [{"id": "a", "window_index": 1}, {"id": "a", "window_index": 1}]),
])
def test_a_worklist_and_key_that_do_not_pair_up_are_refused(worklist, key):
    with pytest.raises(ValueError):
        snip_inputs(worklist, key)


def test_the_ayah_index_places_no_word_in_a_window_record_but_the_window_index_does():
    """Printed word 12 of the ayah is the window's word 2; the window has five words."""
    worklist = [worklist_row("a1", 12)]
    wrong = word_snips.build_snips(worklist, [record()])
    assert [snip.snip_source for snip in wrong] == [word_snips.WHOLE_CLIP]
    right = word_snips.build_snips(snip_inputs(worklist, [{"id": "a1", "window_index": 2}]),
                                   [record()])
    assert [snip.snip_source for snip in right] == [word_snips.ALIGNMENT]
    assert right[0].start_sample < 2 * 16_000 * 5 and right[0].end_sample <= 16_000 * 20


def _write_rows(rows: list[dict], path: Path) -> Path:
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
                    encoding="utf-8")
    return path


def _draw_slice(tmp_path, *, word_from: int = 1, word_to: int = 3,
                bind: bool = True) -> tuple[Path, Path, Path, Path]:
    """One drawn word of 1:2, its key, and an ident tree (plus its producer and the slice)."""
    ident = tmp_path / "ident"
    (ident / "fresh.look").mkdir(parents=True)
    tree = ident / "fresh.look" / "clean.jsonl.gz"
    row = {"split": "clean", "shard_file": "clean-00002-of-00411", "row": 23,
           "assigned_label": "1:2", "word_from": word_from, "word_to": word_to,
           "straddles": False}
    with gzip.open(tree, "wt", encoding="utf-8") as sink:
        sink.write(json.dumps(row) + "\n")
    digest = hashlib.sha256(tree.read_bytes()).hexdigest()
    (ident / "provenance.json").write_text(json.dumps({
        "kind": "label", "source": "tlog",
        "parents": [{"name": "muaalem-base", "hub_revision": tlog_ident.BASE_REVISION}],
        "label_files": [{"path": str(tree.resolve()), "sha256": digest}]}), encoding="utf-8")
    fresh = tmp_path / "fresh"
    fresh.mkdir()
    (fresh / "provenance.json").write_text(json.dumps({
        "label_files": [{"path": str(tree.resolve()),
                         "sha256": digest if bind else "00" * 32}]}), encoding="utf-8")
    words = uthmani_words("1:2")
    worklist = _write_rows([{
        "id": "a1", "split": "clean", "shard_file": "clean-00002-of-00411", "row": 23,
        "audio_filename": "1_2_100.flac", "audio_sha256": DIGEST, "start_sample": 0,
        "end_sample": 16_000, "surah_ayah": "1:2", "word_index": 1, "word": words[1]}],
        tmp_path / "worklist.jsonl")
    key = _write_rows([{"id": "a1", "window_index": 1,
                        "key": "clean:clean-00002-of-00411:23"}], tmp_path / "key.jsonl")
    return worklist, key, ident, fresh


def test_the_ident_tree_must_be_the_fresh_slices_binding(tmp_path):
    _, _, ident, fresh = _draw_slice(tmp_path)
    digest = hashlib.sha256((ident / "fresh.look" / "clean.jsonl.gz").read_bytes()).hexdigest()
    (citation,) = bound_ident_files(ident, fresh_dir=fresh)
    assert (citation["role"], citation["sha256"]) == ("fresh.look.ident", digest)
    (fresh / "provenance.json").write_text(json.dumps({"label_files": []}), encoding="utf-8")
    with pytest.raises(ValueError, match="binds no label files"):
        bound_ident_files(ident, fresh_dir=fresh)
    (fresh / "provenance.json").write_text(json.dumps({"label_files": [
        {"path": str((ident / "fresh.look" / "clean.jsonl.gz").resolve()),
         "sha256": "00" * 32}]}), encoding="utf-8")
    with pytest.raises(ValueError, match="does not bind"):
        bound_ident_files(ident, fresh_dir=fresh)


def test_align_refuses_a_tree_the_fresh_slice_does_not_bind(tmp_path):
    worklist, key, ident, fresh = _draw_slice(tmp_path, bind=False)
    with pytest.raises(ValueError, match="does not bind"):
        align(worklist=worklist, key=key, ident_dir=ident, clip_cache=tmp_path / "clips",
              out=tmp_path / "word_times.jsonl.gz", fresh_dir=fresh)


def test_align_refuses_a_same_size_window_shifted_off_the_drawn_word(tmp_path):
    """2..4 is as long as 1..3: only the draw's own indexes catch the shifted word."""
    worklist, key, ident, fresh = _draw_slice(tmp_path, word_from=2, word_to=4)
    with pytest.raises(ValueError, match="starts elsewhere"):
        align(worklist=worklist, key=key, ident_dir=ident, clip_cache=tmp_path / "clips",
              out=tmp_path / "word_times.jsonl.gz", fresh_dir=fresh)


def test_cache_fetches_each_drawn_clip_once_and_verifies_it(tmp_path, monkeypatch):
    from tadabur import tlog_eval_decode as ted
    from tadabur.look_mistake_snips import cache
    from tadabur.test_tlog_eval_decode import _stream

    payload = b"clip-1"
    digest = hashlib.sha256(payload).hexdigest()
    worklist = tmp_path / "worklist.jsonl"
    # Two drawn words of one clip: the clip is fetched once, not once per word.
    worklist.write_text("".join(json.dumps(worklist_row(ident, 0, digest=digest)) + "\n"
                                for ident in ("a1", "b2")), encoding="utf-8")
    calls: list[str] = []
    monkeypatch.setattr(ted, "shard_stream",
                        lambda cache_dir, on_download=None: _stream({23: payload}, calls))
    assert cache(worklist=worklist, clip_cache=tmp_path / "clips",
                 shard_cache=tmp_path / "shards") == {
        "shards": 1, "rows": 1, "written": 1, "bytes": len(payload)}
    assert (tmp_path / "clips" / f"{digest}.audio").read_bytes() == payload
    assert calls == ["data/clean-00002-of-00411.parquet"]

    def refuse(cache_dir, on_download=None):
        def stream(name):
            raise AssertionError("streamed a shard the cache already holds")
        return stream

    monkeypatch.setattr(ted, "shard_stream", refuse)
    assert cache(worklist=worklist, clip_cache=tmp_path / "clips",
                 shard_cache=tmp_path / "shards") == {
        "shards": 0, "rows": 0, "written": 0, "bytes": 0}


def test_stage_decodes_the_unclean_mp4_aac_container(tmp_path):
    """53 of the drawn words are unclean, whose clips are MP4/AAC behind ``.wav`` paths; the
    stage must read them with the decoder the #378 manifests used, not soundfile alone."""
    import soundfile as sf

    from tadabur.look_mistake_snips import stage
    from tadabur.test_tlog_pass1 import mp4_aac

    data = mp4_aac()
    digest = hashlib.sha256(data).hexdigest()
    clips = tmp_path / "clips"
    clips.mkdir()
    (clips / f"{digest}.audio").write_bytes(data)
    worklist = tmp_path / "worklist.jsonl"
    worklist.write_text(json.dumps(worklist_row("a1", 0, digest=digest)) + "\n", encoding="utf-8")
    manifest = stage(worklist=worklist, clip_cache=clips, wav_dir=tmp_path / "wav",
                     manifest=tmp_path / "manifest.jsonl.gz")
    with gzip.open(manifest, "rt", encoding="utf-8") as handle:
        (entry,) = [json.loads(line) for line in handle if line.strip()]
    assert entry["audio_sha256"] == digest and entry["samples"] > 0
    wav, rate = sf.read(tmp_path / "wav" / f"{digest}.wav")
    assert rate == 16_000 and len(wav) == entry["samples"]


def test_the_committed_snips_cover_the_blind_worklist_and_its_report():
    directory = Path(__file__).resolve().parent / "look_mistake"
    worklist = [json.loads(line) for line in
                (directory / "worklist.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()]
    snips = word_snips.read_snips(directory / "snips.jsonl")
    assert set(snips) == {row["id"] for row in worklist}
    digest = {row["id"]: row["audio_sha256"] for row in worklist}
    assert all(snip.audio_sha256 == digest[site] for site, snip in snips.items())
    summary = json.loads((directory / "snips.report.json").read_text(encoding="utf-8"))
    whole = sum(snip.snip_source == word_snips.WHOLE_CLIP for snip in snips.values())
    assert (summary["rows"], summary["whole_clip"], summary["alignment"]) == (
        len(worklist), whole, len(worklist) - whole)
    assert summary["fallback_rate"] == pytest.approx(whole / len(worklist))


def test_the_fallback_rate_of_a_window_draw_is_reported(tmp_path):
    other = "cd" * 32
    worklist = [worklist_row("a1", 12), worklist_row("b2", 13, digest=other),
                worklist_row("c3", 14, digest="ef" * 32)]
    key = [{"id": "a1", "window_index": 2}, {"id": "b2", "window_index": 1},
           {"id": "c3", "window_index": 0}]
    inputs = tmp_path / "inputs.jsonl"
    inputs.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n"
                              for row in snip_inputs(worklist, key)), encoding="utf-8")
    times = tmp_path / "word_times.jsonl.gz"
    with gzip.open(times, "wt", encoding="utf-8") as sink:
        sink.write(json.dumps(record()) + "\n" + json.dumps(record(other, aligned=False)) + "\n")
    out, report = tmp_path / "snips.jsonl", tmp_path / "snips.report.json"
    word_snips.main(["build", "--worklist", str(inputs), "--word-times", str(times),
                     "--out", str(out), "--report", str(report)])
    summary = json.loads(report.read_text(encoding="utf-8"))
    assert (summary["rows"], summary["alignment"], summary["whole_clip"]) == (3, 1, 2)
    assert summary["fallback_rate"] == pytest.approx(2 / 3)
