"""Extension snips: place only the new ids, merge with the pilot sidecar, keep old bytes."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tadabur import look_mistake_snips as snips
from tadabur.word_snips import read_snips

DIGEST = "ab" * 32
NEW_DIGEST = "cd" * 32
AYAH = "1:2"


def _write_jsonl(rows: list[dict], path: Path) -> Path:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


def _worklist_row(ident: str, digest: str) -> dict:
    return {"id": ident, "split": "clean", "shard_file": "clean-00002-of-00411", "row": 23,
            "audio_filename": "1_2_100.flac", "audio_sha256": digest, "start_sample": 0,
            "end_sample": 32_000, "surah_ayah": AYAH, "word_index": 0, "word": "x"}


def _key_row(ident: str) -> dict:
    return {"id": ident, "window_index": 0}


def _record(digest: str = NEW_DIGEST, ayah: str = AYAH) -> dict:
    return {"audio_sha256": digest, "surah_ayah": ayah, "aligned": True,
            "ll_per_frame": -0.1, "word_times": [[0.5, 1.5], [2.0, 3.0]]}


def _setup(tmp_path: Path, *, pilot_ids=("old1", "old2"), extra_worklist=("new1",)) -> tuple:
    worklist = [_worklist_row("old1", DIGEST), _worklist_row("old2", DIGEST),
                *(_worklist_row(ident, NEW_DIGEST) for ident in extra_worklist)]
    ids = [row["id"] for row in worklist]
    key = [_key_row(ident) for ident in ids]
    return (_write_jsonl(worklist, tmp_path / "worklist.jsonl"),
            _write_jsonl(key, tmp_path / "key.jsonl"),
            ids)


def _pilot_snips(tmp_path: Path, rows: list[str]) -> Path:
    path = tmp_path / "pilot_snips.jsonl"
    path.write_text("".join(line + "\n" for line in rows), encoding="utf-8")
    return path


def _pilot_row(ident: str, digest: str = DIGEST, *, start=100, end=400) -> dict:
    return {"id": ident, "audio_sha256": digest, "start_sample": start, "end_sample": end,
            "snip_source": "alignment"}


def test_merge_places_only_the_new_ids_and_keeps_old_rows_byte_identical(tmp_path):
    worklist, key, ids = _setup(tmp_path)
    old1 = json.dumps(_pilot_row("old1"), ensure_ascii=False, indent=None,
                      separators=(", ", ": "))
    old2 = json.dumps(_pilot_row("old2"), ensure_ascii=False, sort_keys=True)
    pilot = _pilot_snips(tmp_path, [old1, old2])
    times = tmp_path / "word_times.jsonl"
    _write_jsonl([_record()], times)
    out, report = tmp_path / "snips.jsonl", tmp_path / "snips.report.json"
    snips.main(["build", "--worklist", str(worklist), "--key", str(key),
                "--word-times", str(times), "--previous-snips", str(pilot),
                "--out", str(out), "--report", str(report)])
    lines = out.read_text(encoding="utf-8").splitlines()
    assert old1 in lines and old2 in lines
    assert len(lines) == 3
    assert set(read_snips(out)) == set(ids)
    assert json.loads(report.read_text(encoding="utf-8"))["rows"] == 1


def test_merge_refuses_an_extra_old_id_a_duplicate_and_a_missing_id(tmp_path):
    worklist, key, ids = _setup(tmp_path)
    times = tmp_path / "word_times.jsonl"
    _write_jsonl([_record()], times)
    out, report = tmp_path / "snips.jsonl", tmp_path / "snips.report.json"
    base = ["build", "--worklist", str(worklist), "--key", str(key),
            "--word-times", str(times), "--out", str(out), "--report", str(report)]

    extra = _pilot_snips(tmp_path, [
        json.dumps(_pilot_row("old1")), json.dumps(_pilot_row("old2")),
        json.dumps(_pilot_row("ghost"))])
    with pytest.raises(ValueError):
        snips.main([*base, "--previous-snips", str(extra)])

    duplicate = _pilot_snips(tmp_path, [
        json.dumps(_pilot_row("old1")), json.dumps(_pilot_row("old1")),
        json.dumps(_pilot_row("old2"))])
    with pytest.raises(ValueError):
        snips.main([*base, "--previous-snips", str(duplicate)])

    missing = _pilot_snips(tmp_path, [json.dumps(_pilot_row("old1"))])
    with pytest.raises(ValueError):           # old2 has no placement record
        snips.main([*base, "--previous-snips", str(missing)])

    empty_times = tmp_path / "empty_times.jsonl"
    empty_times.write_text("", encoding="utf-8")
    pilot = _pilot_snips(tmp_path, [json.dumps(_pilot_row("old1")),
                                    json.dumps(_pilot_row("old2"))])
    with pytest.raises(ValueError):
        snips.main(["build", "--worklist", str(worklist), "--key", str(key),
                    "--word-times", str(empty_times), "--previous-snips", str(pilot),
                    "--out", str(out), "--report", str(report)])


def test_align_selection_skips_exactly_the_previous_ids_and_refuses_an_unknown(tmp_path):
    rows = [_worklist_row(ident, DIGEST) for ident in ("a", "b", "c")]
    previous = _write_jsonl([_worklist_row("a", DIGEST), _worklist_row("b", DIGEST)],
                            tmp_path / "previous.jsonl")
    selected = snips._rows_to_align(rows, {"a", "b", "c"}, previous)
    assert [row["id"] for row in selected] == ["c"]
    foreign = _write_jsonl([_worklist_row("a", DIGEST), _worklist_row("z", DIGEST)],
                           tmp_path / "foreign.jsonl")
    with pytest.raises(ValueError):
        snips._rows_to_align(rows, {"a", "b", "c"}, foreign)
