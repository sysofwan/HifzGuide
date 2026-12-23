"""Writing the freeze pair and rendering its ``.md`` from the ``.json`` (#409, round 1).

Locked: later turns may add tests but never weaken or rewrite these.

Contract this file pins (``training.freeze_render``)
----------------------------------------------------
* ``serialize(record) -> bytes`` -- the canonical bytes of ``docs/clean-tlog-freeze.json``:
  UTF-8, ``ensure_ascii=False``, sorted keys, indent 1, one trailing newline, no NaN. The same
  record (in any key order) gives the same bytes.
* ``render_md(record_json: bytes) -> str`` -- the ``.md``, a pure function of the JSON **bytes**:
  the same bytes give the same text, the text carries exactly one line
  ``Record: docs/clean-tlog-freeze.json, SHA-256 <sha256 of those bytes>`` (the form
  ``freeze_guard`` reads), and it prints **every value** of the record (principal r11 §2: the
  ``.md`` "records" them), each computation under its signed section (prereg §6, amendment 1).
* ``write_freeze(record, out_dir) -> tuple[Path, Path]`` -- validates the record first (a record
  :func:`training.freeze_record.validate` refuses is raised as that ``ValueError`` before any
  file exists), then writes ``clean-tlog-freeze.json`` and ``clean-tlog-freeze.md`` into
  ``out_dir`` (created if needed) and nothing else; rewriting an unchanged record leaves both
  files byte-identical. Returns ``(json_path, md_path)``.

The record in these tests is the schema fixture (:mod:`training.freeze_fixtures`).
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
import subprocess

import pytest

from training import freeze_fixtures as fixtures
from training import freeze_guard, freeze_record, freeze_render

RECORD_LINE = re.compile(r"Record: docs/clean-tlog-freeze\.json, SHA-256 ([0-9a-f]{64})")


def _record() -> dict:
    return fixtures.valid_record()


def _md(record: dict) -> str:
    return freeze_render.render_md(freeze_render.serialize(record))


def _leaves(value, path=()):
    if isinstance(value, dict):
        for key, item in value.items():
            yield from _leaves(item, (*path, key))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            yield from _leaves(item, (*path, index))
    else:
        yield path, value


def _perturbed(value):
    """A different value that no sane rounding of the original would still print the same."""
    if isinstance(value, bool):
        return not value
    if isinstance(value, int):
        return value + 7777
    if isinstance(value, float):
        return value * 2 + 1
    if value is None:
        return "not-null"
    return value[:-1] + ("0" if value[-1] != "0" else "1")


def _set_path(record, path, value) -> None:
    holder = record
    for key in path[:-1]:
        holder = holder[key]
    holder[path[-1]] = value


# --- serialize ------------------------------------------------------------------------------


def test_the_json_is_utf8_sorted_indented_with_one_trailing_newline():
    data = freeze_render.serialize({"b": 1, "a": {"y": "ط", "x": [1, 2]}})

    assert data.endswith(b"\n") and not data.endswith(b"\n\n")
    assert "ط".encode("utf-8") in data                       # not \u-escaped
    assert data.decode("utf-8") == json.dumps(
        {"a": {"x": [1, 2], "y": "ط"}, "b": 1}, ensure_ascii=False, indent=1, sort_keys=True) + "\n"


def test_the_same_record_in_any_key_order_gives_the_same_bytes():
    record = _record()
    shuffled = {key: record[key] for key in reversed(list(record))}

    assert freeze_render.serialize(shuffled) == freeze_render.serialize(record)


def test_serialization_round_trips_the_record():
    record = _record()

    assert json.loads(freeze_render.serialize(record)) == record


def test_a_nan_cannot_be_serialized():
    with pytest.raises(ValueError):
        freeze_render.serialize({"x": float("nan")})


# --- render_md ------------------------------------------------------------------------------


def test_the_md_names_the_json_with_the_sha256_of_its_bytes_on_one_line():
    data = freeze_render.serialize(_record())

    md = freeze_render.render_md(data)

    matches = [RECORD_LINE.fullmatch(line.strip()) for line in md.splitlines()]
    matches = [match for match in matches if match]
    assert len(matches) == 1
    assert matches[0].group(1) == hashlib.sha256(data).hexdigest()


def test_re_rendering_from_the_same_json_gives_the_same_bytes():
    data = freeze_render.serialize(_record())

    assert freeze_render.render_md(data) == freeze_render.render_md(data)


def test_rendering_from_the_json_read_back_gives_the_same_md():
    record = _record()
    data = freeze_render.serialize(record)
    reread = freeze_render.serialize(json.loads(data.decode("utf-8")))

    assert reread == data
    assert freeze_render.render_md(reread) == freeze_render.render_md(data)


def test_the_md_changes_with_the_json_it_names():
    record = _record()
    other = copy.deepcopy(record)
    other["g2"]["n_mid_word"] = 101

    assert _md(record) != _md(other)


def test_the_md_prints_every_value_of_the_record():
    record = _record()
    unprinted = []
    for path, value in _leaves(record):
        changed = copy.deepcopy(record)
        _set_path(changed, path, _perturbed(value))
        if _md(changed) == _md(record):
            unprinted.append(".".join(map(str, path)))

    assert unprinted == []


@pytest.mark.parametrize("section", [
    "H1", "G1", "G2", "G3", "G6", "G8", "G9", "X1", "S1", "S3", "S4", "A8", "G7",
])
def test_every_computation_has_its_own_heading_that_cites_the_signed_text(section):
    md = _md(_record())

    headings = [line for line in md.splitlines() if line.startswith("#") and section in line]
    assert headings, section
    section_start = md.index(headings[0])
    assert re.search(r"§\s*\d|amendment|A\d|prereg", md[section_start:section_start + 1200],
                     re.IGNORECASE), section


def test_the_md_says_the_signed_text_was_silent_on_the_qdat_cluster():
    md = _md(_record())

    assert "reciter" in md
    assert re.search(r"silent", md, re.IGNORECASE)


def test_a_demoted_s1_is_stated_as_reported_only():
    record = _record()
    record["s1"] = {"population_n": 8, "ceiling_items": 0, "demoted": True, "engine": "harness"}

    assert re.search(r"reported[- ]only", _md(record), re.IGNORECASE)


# --- write_freeze ---------------------------------------------------------------------------


def test_writing_puts_the_pair_in_the_folder_and_the_md_names_the_written_json(tmp_path):
    json_path, md_path = freeze_render.write_freeze(_record(), tmp_path / "docs")

    assert (json_path.name, md_path.name) == ("clean-tlog-freeze.json", "clean-tlog-freeze.md")
    assert sorted(p.name for p in (tmp_path / "docs").iterdir()) == [
        "clean-tlog-freeze.json", "clean-tlog-freeze.md"]
    assert json_path.read_bytes() == freeze_render.serialize(_record())
    assert md_path.read_text(encoding="utf-8") == freeze_render.render_md(json_path.read_bytes())
    named = RECORD_LINE.search(md_path.read_text(encoding="utf-8")).group(1)
    assert named == hashlib.sha256(json_path.read_bytes()).hexdigest()


def test_writing_twice_leaves_identical_bytes(tmp_path):
    first = [p.read_bytes() for p in freeze_render.write_freeze(_record(), tmp_path)]
    second = [p.read_bytes() for p in freeze_render.write_freeze(_record(), tmp_path)]

    assert first == second


def test_a_record_the_schema_refuses_is_refused_before_any_file_exists(tmp_path):
    record = _record()
    record["g2"]["margin_pts"] = -15       # 100 sites give -20 (amendment A4)
    out = tmp_path / "out"

    with pytest.raises(ValueError, match="g2.margin_pts"):
        freeze_render.write_freeze(record, out)

    assert not out.exists() or not any(out.iterdir())


def test_the_written_pair_is_what_the_guard_accepts_once_committed(tmp_path, monkeypatch):
    root = tmp_path / "checkout"
    (root / "docs").mkdir(parents=True)
    git = ["git", "-C", str(root), "-c", "user.name=t", "-c", "user.email=t@e.x",
           "-c", "commit.gpgsign=false"]
    subprocess.run([*git, "init", "-q"], check=True)
    record = _record()
    freeze_render.write_freeze(record, root / "docs")
    subprocess.run([*git, "add", "docs"], check=True)
    subprocess.run([*git, "commit", "-qm", "freeze"], check=True)
    monkeypatch.setattr(freeze_guard, "REPO_ROOT", root)
    monkeypatch.setattr(freeze_guard, "FREEZE_DOC", root / "docs" / "clean-tlog-freeze.md")
    monkeypatch.setattr(freeze_guard, "FREEZE_RECORD", root / "docs" / "clean-tlog-freeze.json")

    accepted = freeze_guard._validated_freeze()

    assert accepted == record
    assert freeze_record.validate(accepted) is None
