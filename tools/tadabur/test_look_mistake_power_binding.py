"""The power check refuses a key that is not the draw the verified inputs give."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from tadabur import look_mistake_power as power
from tadabur.look_mistake_build import build_draw
from tadabur.tlog_index import read_jsonl

DIR = Path(__file__).resolve().parent / "look_mistake"
G1_CELLS = {"base_flagged:consonant", "base_flagged:shaddah", "base_flagged:skipped",
            "base_flagged:unrecorded"}


def _copy_draw(tmp_path: Path) -> Path:
    target = tmp_path / "draw"
    target.mkdir()
    for name in ("allocation.json", "draw.json", "key.jsonl", "worklist.jsonl", "order.jsonl",
                 "provenance.json"):
        shutil.copyfile(DIR / name, target / name)
    return target


def _verdicts(tmp_path: Path) -> Path:
    path = tmp_path / "verdicts.jsonl"
    rows = []
    for row in read_jsonl(DIR / "key.jsonl"):
        mistake = row["stratum"] in G1_CELLS
        rows.append(json.dumps({
            "id": row["id"], "verdict": "mistake" if mistake else "correct",
            "kinds": ["letter"] if mistake else [], "sub_reason": None,
            "whole_played": False, "note": ""}))
    path.write_text("".join(line + "\n" for line in rows), encoding="utf-8")
    return path


def _rewrite_key(draw: Path, rows: list[dict]) -> None:
    (draw / "key.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8")


def _assert_metadata_unchanged(draw: Path) -> None:
    for name in ("allocation.json", "draw.json", "worklist.jsonl", "order.jsonl",
                 "provenance.json"):
        assert (draw / name).read_bytes() == (DIR / name).read_bytes(), name


def test_a_truncated_key_with_unchanged_metadata_is_refused(tmp_path):
    draw, verdicts = _copy_draw(tmp_path), _verdicts(tmp_path)
    rows = read_jsonl(draw / "key.jsonl")
    _rewrite_key(draw, rows[:30])
    _assert_metadata_unchanged(draw)
    with pytest.raises(ValueError):
        power.main(["--draw-dir", str(draw), "--verdicts", str(verdicts)])


def test_a_key_with_a_changed_weight_and_unchanged_metadata_is_refused(tmp_path):
    draw, verdicts = _copy_draw(tmp_path), _verdicts(tmp_path)
    rows = read_jsonl(draw / "key.jsonl")
    rows[0]["weight"] = rows[0]["weight"] + 1.0
    _rewrite_key(draw, rows)
    _assert_metadata_unchanged(draw)
    with pytest.raises(ValueError):
        power.main(["--draw-dir", str(draw), "--verdicts", str(verdicts)])


def test_a_key_with_a_changed_stratum_and_unchanged_metadata_is_refused(tmp_path):
    draw, verdicts = _copy_draw(tmp_path), _verdicts(tmp_path)
    rows = read_jsonl(draw / "key.jsonl")
    rows[0]["stratum"] = ("base_flagged:tashkeel" if rows[0]["stratum"] != "base_flagged:tashkeel"
                          else "none")
    _rewrite_key(draw, rows)
    _assert_metadata_unchanged(draw)
    with pytest.raises(ValueError):
        power.main(["--draw-dir", str(draw), "--verdicts", str(verdicts)])


def test_a_self_consistent_regenerated_draw_with_one_seat_fewer_is_refused(tmp_path):
    draw = tmp_path / "regenerated"
    draw.mkdir()
    allocation = json.loads((DIR / "allocation.json").read_text(encoding="utf-8"))
    allocation["total"] -= 1
    allocation["cells"]["base_flagged:consonant"] -= 1
    (draw / "allocation.json").write_text(
        json.dumps(allocation, ensure_ascii=False, indent=1, sort_keys=True) + "\n",
        encoding="utf-8")
    build_draw(out_dir=draw, frame_path=DIR / "frame.jsonl.gz")
    assert len(read_jsonl(draw / "key.jsonl")) == 149
    with pytest.raises(ValueError, match="approved"):
        power.main(["--draw-dir", str(draw), "--verdicts", str(tmp_path / "none.jsonl")])
