"""The readout's mistake-row merge preserves other sittings and refuses conflicts (#381)."""

from __future__ import annotations

import json

import pytest

from tadabur import look_mistake_readout as readout
from tadabur.tlog_index import read_jsonl


def _run(out: object, mistakes: object) -> list[dict]:
    readout.main(["--out-dir", str(out), "--mistakes", str(mistakes)])
    return read_jsonl(mistakes)


def test_a_rebuild_preserves_another_sittings_row_and_does_not_duplicate(tmp_path):
    out, mistakes = tmp_path / "out", tmp_path / "m.jsonl"
    rows = _run(out, mistakes)
    assert len(rows) == 43
    other = {**rows[0], "id": "ffffffffffffffff"}
    assert other["id"] not in {row["id"] for row in rows}
    mistakes.write_text(
        mistakes.read_text(encoding="utf-8")
        + json.dumps(other, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8")
    again = _run(out, mistakes)
    assert len(again) == 44
    assert [row["id"] for row in again] == sorted(row["id"] for row in again)
    assert again.count(other) == 1
    assert len({row["id"] for row in again}) == 44
    before = mistakes.read_bytes()
    _run(out, mistakes)
    assert mistakes.read_bytes() == before


def test_a_conflicting_id_is_refused_and_the_file_is_unchanged(tmp_path):
    out, mistakes = tmp_path / "out", tmp_path / "m.jsonl"
    rows = _run(out, mistakes)
    conflict = {**rows[0], "verdict": "correct"}
    text = "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n"
                   for row in [conflict, *rows[1:]])
    mistakes.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match=conflict["id"]):
        _run(out, mistakes)
    assert mistakes.read_text(encoding="utf-8") == text
