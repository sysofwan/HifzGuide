"""The look-mistake draw's first extension block (#381, amendment 1 A3): 150 -> 195 words.

Committed before ``look_mistake/extension_1/`` exists and **locked**: later turns may add tests
but never weaken or rewrite these.

The owner keeps listening on the page he already has, so the extension is the pilot's draw grown
by :func:`look_mistake_draw.extend_allocation` (``allocation --total 195 --previous``), committed
in ``tools/tadabur/look_mistake/extension_1/`` **beside** the frozen pilot, whose bytes stay
unchanged. Its contract:

* ``allocation.json``, ``draw.json``, ``key.jsonl``, ``worklist.jsonl``, ``order.jsonl`` and
  ``provenance.json``: the draw's six files with the pilot's shapes, over all 195 words. The
  frame stays in the frozen directory.
* every pilot word is kept: its key row differs only by the HT weight and ``pi`` the larger cells
  give it, its worklist row is byte-identical, and ``order.jsonl`` opens with the frozen
  ``order.jsonl`` **verbatim** (the owner is mid-order), then the 45 new ids by the existing salted
  rank (``tlog_pool.rank(SALT, "order", id)``), positions continuing 151..195.
* ``look_mistake_build.build_draw(*, out_dir, frame_path=None, previous_order=None)`` reads the
  frame from ``frame_path`` (default ``out_dir/frame.jsonl.gz``, as before) and, given
  ``previous_order``, keeps that order as the prefix; a previous order naming a word the draw does
  not hold is ``ValueError``. The CLI is
  ``allocation --out-dir D --frame F --total 195 --previous P`` and
  ``draw --out-dir D --frame F --previous-order O``.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import shutil
import subprocess
from collections import Counter
from pathlib import Path

import pytest

from tadabur import tlog_pool
from tadabur.catch_loss_worklist import WORKLIST_FIELDS, read_catch_loss_worklist
from tadabur.look_mistake_build import SALT, _write_allocation, build_draw, main as build_main
from tadabur.look_mistake_draw import (
    HEADLINE_STRATA, draw_cells, extend_allocation, panel_heard_words,
)
from tadabur.look_mistake_frame import NONE, read_frame, stratum_of
from tadabur.waqf_segments import uthmani_words
from training import lineage

ROOT = Path(__file__).resolve().parents[2]
TADABUR = ROOT / "tools" / "tadabur"
DIR = TADABUR / "look_mistake"
EXT = DIR / "extension_1"
FILES = ("allocation.json", "draw.json", "key.jsonl", "worklist.jsonl", "order.jsonl",
         "provenance.json")
BASE_MANIFEST = TADABUR / "confidence_dial" / "base" / "manifest.json.gz"
G1_CELLS = tuple(cell for cell in HEADLINE_STRATA if not cell.endswith("tashkeel"))
#: The frozen pilot's bytes (committed in e503d4c3): the extension never rewrites them.
FROZEN_SHA256 = {
    "allocation.json": "1437f7f1031f29441ecf6177b3c3da9280572e115aac02bb5b9be8463fbfc16f",
    "draw.json": "4f75681819433d6c5c345dc7971d195568c04b96ada74c835057cdc9778ffde9",
    "key.jsonl": "6821e054ab46051cdcb18180c6cb6e02dda986dce6757adbb5abc43cd422ef62",
    "worklist.jsonl": "feefb74a42c59ef110430b5522a0ba992a7e9c9a4f92ac73c015318a14b0ed6b",
    "order.jsonl": "20eac8b9ece5dbf3072d2b1472ef32c65cbea3ef9558e318f13b2e24762cf6ca",
    "frame.jsonl.gz": "23782c198c5a965d4ecf33c918c6ce595a5dccd9a6ed2f03b5df9a00480e4e73",
    "provenance.json": "fb48059230cb066a86fdc92b194c1932ffbedf9bfeb3d40811f5f3651df2be6c",
}


def load_json(directory: Path, name: str):
    return json.loads((directory / name).read_text(encoding="utf-8"))


def load_jsonl(directory: Path, name: str) -> list[dict]:
    return [json.loads(line) for line in (directory / name).read_text(encoding="utf-8")
            .splitlines() if line.strip()]


def lines(directory: Path, name: str) -> list[str]:
    return (directory / name).read_text(encoding="utf-8").splitlines()


@pytest.fixture(scope="module")
def frame() -> list[dict]:
    return read_frame()


@pytest.fixture(scope="module")
def heard() -> set[tuple[str, int]]:
    raw = json.load(gzip.open(BASE_MANIFEST, "rt", encoding="utf-8"))
    return panel_heard_words({entry["key"]: entry["start_word"] for entry in raw["items"]})


@pytest.fixture(scope="module")
def frozen_key() -> list[dict]:
    return load_jsonl(DIR, "key.jsonl")


@pytest.fixture(scope="module")
def key() -> list[dict]:
    return load_jsonl(EXT, "key.jsonl")


@pytest.fixture(scope="module")
def order() -> list[dict]:
    return load_jsonl(EXT, "order.jsonl")


# --- the frozen pilot is untouched -------------------------------------------------------------
@pytest.mark.parametrize("name", sorted(FROZEN_SHA256))
def test_the_frozen_pilot_files_are_byte_for_byte_what_was_committed(name):
    assert hashlib.sha256((DIR / name).read_bytes()).hexdigest() == FROZEN_SHA256[name]


# --- the files ---------------------------------------------------------------------------------
@pytest.mark.parametrize("name", FILES)
def test_every_extension_file_is_committed_and_not_ignored(name):
    assert (EXT / name).is_file()
    ignored = subprocess.run(["git", "check-ignore", "-q", str(EXT / name)], cwd=ROOT)
    assert ignored.returncode == 1, f"{name} is git-ignored: add a ! entry to .gitignore"


def test_the_extension_is_reproduced_by_the_two_build_commands(tmp_path):
    frame_path = DIR / "frame.jsonl.gz"
    build_main(["allocation", "--out-dir", str(tmp_path), "--frame", str(frame_path),
                "--total", "195", "--previous", str(DIR / "allocation.json")])
    build_main(["draw", "--out-dir", str(tmp_path), "--frame", str(frame_path),
                "--previous-order", str(DIR / "order.jsonl")])
    for name in FILES:
        assert (tmp_path / name).read_bytes() == (EXT / name).read_bytes(), name


def test_building_the_frozen_pilot_with_the_defaults_still_gives_its_bytes(tmp_path):
    for name in ("frame.jsonl.gz", "allocation.json"):
        shutil.copyfile(DIR / name, tmp_path / name)
    build_draw(out_dir=tmp_path)
    for name in ("draw.json", "key.jsonl", "worklist.jsonl", "order.jsonl"):
        assert (tmp_path / name).read_bytes() == (DIR / name).read_bytes(), name


def test_a_previous_order_naming_a_word_the_draw_lacks_is_refused(tmp_path):
    _write_allocation(read_frame(), out_dir=tmp_path, total=195,
                      previous=DIR / "allocation.json")
    foreign = tmp_path / "previous_order.jsonl"
    rows = load_jsonl(DIR, "order.jsonl") + [{"id": "ffffffffffffffff", "position": 151}]
    foreign.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    with pytest.raises(ValueError):
        build_draw(out_dir=tmp_path, frame_path=DIR / "frame.jsonl.gz", previous_order=foreign)


# --- the allocation ----------------------------------------------------------------------------
def test_the_allocation_grows_the_frozen_one_to_195_and_keeps_every_seat():
    frozen, grown = load_json(DIR, "allocation.json"), load_json(EXT, "allocation.json")
    assert (grown["total"], grown["none"]) == (195, 20)
    assert sum(grown["cells"].values()) == 195
    assert grown["populations"] == frozen["populations"]
    assert all(grown["cells"][cell] >= seats for cell, seats in frozen["cells"].items())
    assert grown["cells"] == extend_allocation(frozen["cells"], frozen["populations"], total=195)
    assert grown["cells"][NONE] == 20


def test_the_manifest_binds_the_extended_allocation_and_keeps_the_pilots_selector_and_frame():
    frozen, draw = load_json(DIR, "draw.json"), load_json(EXT, "draw.json")
    assert draw["allocation_sha256"] == hashlib.sha256(
        (EXT / "allocation.json").read_bytes()).hexdigest()
    assert draw["allocation_sha256"] != frozen["allocation_sha256"]
    for field in ("selector", "seed", "frame", "estimand"):
        assert draw[field] == frozen[field], field
    cells = load_json(EXT, "allocation.json")["cells"]
    for stratum, cell in draw["cells"].items():
        assert cell["drawn"] == cells[stratum]
        assert cell["pi"] == pytest.approx(cell["drawn"] / cell["population"])
        assert cell["weight"] == pytest.approx(cell["population"] / cell["drawn"])


# --- the draw: nested prefix, no repeats, HT weights -------------------------------------------
def test_the_extended_draw_is_what_the_seed_and_the_extended_allocation_give(
        frame, heard, key):
    draw, allocation = load_json(EXT, "draw.json"), load_json(EXT, "allocation.json")
    again = draw_cells(frame, salt=draw["seed"], allocation=allocation["cells"], excluded=heard)
    committed: dict[str, list] = {}
    for row in sorted(key, key=lambda row: (row["stratum"], row["rank"])):
        committed.setdefault(row["stratum"], []).append((row["key"], row["word"]))
    assert committed == {stratum: [(row["key"], row["word"]) for row in cell.rows]
                         for stratum, cell in again.items()}
    assert len(key) == 195


def test_every_pilot_word_is_kept_with_the_same_rank_and_grades(key, frozen_key):
    by_id = {row["id"]: row for row in key}
    assert len(by_id) == 195
    for old in frozen_key:
        new = by_id[old["id"]]
        for field in ("stratum", "rank", "key", "word", "window_index", "group_key", "base",
                      "h448"):
            assert new[field] == old[field], field


def test_no_snip_repeats_and_no_new_word_is_one_the_owner_heard_in_340(key, frozen_key, heard):
    assert len({row["id"] for row in key}) == len({(row["key"], row["word"]) for row in key}) == 195
    new = [row for row in key if row["id"] not in {old["id"] for old in frozen_key}]
    assert len(new) == 45
    assert not {(row["key"], row["word"]) for row in key} & heard
    assert all(row["stratum"] != NONE for row in new)       # the 45 are base-flagged words


def test_the_ht_weights_follow_the_extended_allocation_in_every_row(key, frozen_key):
    cells = load_json(EXT, "draw.json")["cells"]
    for row in key:
        assert row["pi"] == pytest.approx(cells[row["stratum"]]["pi"])
        assert row["weight"] == pytest.approx(cells[row["stratum"]]["weight"])
    changed = [old for old in frozen_key
               if next(r for r in key if r["id"] == old["id"])["weight"] != old["weight"]]
    assert changed                                           # a grown cell's weight shrinks
    assert [row["id"] for row in key] == sorted(row["id"] for row in key)


def test_the_extended_weights_sum_to_the_frame_and_the_base_flagged_ones_to_base_flags(
        frame, heard, key):
    graded = sum(row["base"]["graded"] for row in frame)
    base_flags = sum(row["base"]["flagged"] for row in frame)
    heard_graded = sum((row["key"], row["word"]) in heard for row in frame
                       if row["base"]["graded"])
    heard_flags = sum((row["key"], row["word"]) in heard for row in frame
                      if row["base"]["flagged"])
    assert sum(row["weight"] for row in key) == pytest.approx(graded - heard_graded)
    assert sum(row["weight"] for row in key if row["stratum"] != NONE) == pytest.approx(
        base_flags - heard_flags)
    for stratum, count in Counter(stratum_of(row) for row in frame
                                  if (row["key"], row["word"]) not in heard).items():
        if stratum is not None:
            assert load_json(EXT, "allocation.json")["populations"][stratum] == count


# --- the worklist and the served order ---------------------------------------------------------
def test_the_worklist_keeps_every_pilot_row_byte_for_byte_and_covers_the_key(key):
    new, old = lines(EXT, "worklist.jsonl"), lines(DIR, "worklist.jsonl")
    assert len(new) == 195 and set(old) <= set(new)
    rows = load_jsonl(EXT, "worklist.jsonl")
    assert all(set(row) == set(WORKLIST_FIELDS) for row in rows)
    assert [row["id"] for row in rows] == sorted(row["id"] for row in rows)
    assert {row["id"] for row in rows} == {row["id"] for row in key}
    assert len(read_catch_loss_worklist(EXT / "worklist.jsonl", uthmani_words)) == 195


def test_the_order_opens_with_the_frozen_order_verbatim_then_the_new_ids_by_salted_rank(order):
    frozen = lines(DIR, "order.jsonl")
    assert lines(EXT, "order.jsonl")[:150] == frozen
    assert [row["position"] for row in order] == list(range(1, 196))
    old_ids = {json.loads(line)["id"] for line in frozen}
    tail = [row["id"] for row in order[150:]]
    assert len(tail) == 45 and not set(tail) & old_ids
    assert tail == sorted(tail, key=lambda ident: tlog_pool.rank(SALT, "order", ident))
    assert set(tail) | old_ids == {row["id"] for row in load_jsonl(EXT, "key.jsonl")}


# --- provenance, lineage and the owner's 150 verdicts ------------------------------------------
def test_the_extension_has_the_pilots_provenance_and_passes_the_lineage_guard():
    record = load_json(EXT, "provenance.json")
    assert record == load_json(DIR, "provenance.json")
    lineage.require_clean(record)
    hits = [hit for name in ("provenance.json", "draw.json", "allocation.json")
            for hit in lineage.scan_text(name, (EXT / name).read_text(encoding="utf-8"))]
    assert hits == []


def test_the_owners_150_verdicts_are_accepted_by_the_extension_and_are_not_a_block(
        frozen_key, tmp_path):
    """The pilot's ids are in the extended draw, so the page keeps its answers; the power check
    over the extension reads them as a partial file."""
    from tadabur import look_mistake_power as power

    by_id = {row["id"]: row for row in frozen_key}
    verdicts = tmp_path / "verdicts.jsonl"
    verdicts.write_text("".join(json.dumps({
        "id": ident, "verdict": "mistake" if row["stratum"] in G1_CELLS else "correct",
        "kinds": ["letter"] if row["stratum"] in G1_CELLS else [], "sub_reason": None,
        "whole_played": False, "note": ""}) + "\n" for ident, row in by_id.items()),
        encoding="utf-8")
    report = power.check_draw(EXT, verdicts)
    assert (report["answered"], report["drawn"]) == (150, 195)
    assert report["n"] == 127
    assert report["block_boundary"] is False and report["stop"] is False
