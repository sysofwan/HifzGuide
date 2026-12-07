"""The committed look-mistake draw (#380): its files, its HT weights, its exclusions, its lineage.

Committed before the draw exists and **locked**: later turns may add tests but never weaken or
rewrite these. They read ``tools/tadabur/look_mistake/`` and re-derive every number from the
committed inputs (the #378 manifests, ``fresh/look.jsonl``, the truth panel), so a draw that is
not the frame's, not reproducible from its seed, not blind, or not clean fails here.

The committed files (all under ``tools/tadabur/look_mistake/``, none git-ignored)
-------------------------------------------------------------------------------
* ``frame.jsonl.gz`` -- ``look_mistake_frame.read_frame`` rows (pinned by ``test_look_mistake_frame``).
* ``allocation.json`` -- written **before** the draw: ``{"total": 150, "none": 20, "populations":
  {stratum: words}, "cells": {stratum: n}}``; ``populations`` are the cells' words after the heard
  words go, ``cells`` is ``allocate_pilot(populations)``.
* ``draw.json`` -- the manifest: ``selector`` (``{"models": ["base"], "scoring": "strict",
  "fold": "none", "tau": null, "muraja_commit": mp.CURRENT_COMMIT}``), ``seed`` (the salt, a
  non-empty string), ``allocation_sha256`` (of ``allocation.json``'s bytes), ``frame`` (``items``,
  ``words``, ``graded``, ``ungraded``, ``heard_excluded`` = the heard words that are graded frame
  words), ``cells`` (per stratum ``population``, ``drawn``, ``pi``, ``weight``) and ``estimand``
  (``{"name": "catch_retention_within_base_flagged", "strata": list(HEADLINE_STRATA), "excludes":
  ["none"]}``).
* ``key.jsonl`` -- never served; one row per drawn word, sorted by id: ``id, stratum, rank`` (0-based
  place in its cell's draw), ``key, word`` (frame key and Muraja word), ``window_index`` (the word's
  place in its clip's window: ``word - start_word``), ``weight, pi, group_key, base, h448`` (the
  frame row's grades, h448 context only).
* ``worklist.jsonl`` -- the blind page's file, ``catch_loss_worklist.WORKLIST_FIELDS`` exactly,
  sorted by id; ``word_index`` is the printed word's 0-based place in the whole ayah.
* ``order.jsonl`` -- the served order, ``{"id", "position"}`` rows, each id once, not grouped by
  stratum.
* ``provenance.json`` -- a ``label`` record whose only parent is the base teacher.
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

from tadabur import tlog_fresh, tlog_pool
from tadabur.catch_loss_worklist import WORKLIST_FIELDS, read_catch_loss_worklist
from tadabur.look_mistake_draw import (
    HEADLINE_STRATA,
    allocate_pilot,
    draw_cells,
    panel_heard_words,
)
from tadabur.look_mistake_frame import NONE, read_frame, stratum_of
from tadabur.tlog_index import read_jsonl, sha256_file
from tadabur.waqf_segments import uthmani_words
from training import lineage
from training import muraja_policy as mp

ROOT = Path(__file__).resolve().parents[2]
TADABUR = ROOT / "tools" / "tadabur"
DIR = TADABUR / "look_mistake"
FILES = ("frame.jsonl.gz", "allocation.json", "draw.json", "key.jsonl", "worklist.jsonl",
         "order.jsonl", "provenance.json")
BASE_MANIFEST = TADABUR / "confidence_dial" / "base" / "manifest.json.gz"
BASE_REVISION = "01a1ef9fbe40d144ef845101e89ff924aed3fef5"


def load_json(name: str):
    return json.loads((DIR / name).read_text(encoding="utf-8"))


def load_jsonl(name: str) -> list[dict]:
    return [json.loads(line) for line in (DIR / name).read_text(encoding="utf-8").splitlines()
            if line.strip()]


@pytest.fixture(scope="module")
def frame() -> list[dict]:
    return read_frame()


@pytest.fixture(scope="module")
def manifest() -> dict[str, dict]:
    raw = json.load(gzip.open(BASE_MANIFEST, "rt", encoding="utf-8"))
    return {entry["key"]: entry for entry in raw["items"]}


@pytest.fixture(scope="module")
def look() -> dict[tuple, dict]:
    return {tlog_pool.row_key(row): row for row in read_jsonl(TADABUR / "tlog/fresh/look.jsonl")}


@pytest.fixture(scope="module")
def heard(manifest) -> set[tuple[str, int]]:
    return panel_heard_words({key: entry["start_word"] for key, entry in manifest.items()})


@pytest.fixture(scope="module")
def populations(frame, heard) -> Counter:
    return Counter(stratum for row in frame if (stratum := stratum_of(row)) is not None
                   and (row["key"], row["word"]) not in heard)


@pytest.fixture(scope="module")
def key_rows() -> list[dict]:
    return load_jsonl("key.jsonl")


def row_key_of(key: str) -> tuple[str, str, int]:
    split, shard, number = key.split(":")
    return split, shard, int(number)


# --- the files --------------------------------------------------------------------------------
@pytest.mark.parametrize("name", FILES)
def test_every_file_is_committed_and_not_ignored(name):
    assert (DIR / name).is_file()
    ignored = subprocess.run(["git", "check-ignore", "-q", str(DIR / name)], cwd=ROOT)
    assert ignored.returncode == 1, f"{name} is git-ignored: add a ! entry to .gitignore"


# --- allocation and manifest ------------------------------------------------------------------
def test_the_allocation_is_150_with_20_none_words_and_is_the_rule_over_the_populations(
        populations):
    allocation = load_json("allocation.json")
    assert (allocation["total"], allocation["none"]) == (150, 20)
    assert allocation["populations"] == dict(populations)
    assert allocation["cells"] == allocate_pilot(dict(populations))
    assert sum(allocation["cells"].values()) == 150
    assert allocation["cells"][NONE] == 20


def test_growing_the_allocation_extends_the_frozen_cells(tmp_path):
    """`allocation --previous` keeps every seat the committed pilot drew and adds only new
    ones; a bare larger total would re-sample and could drop a word (Alabama paradox)."""
    from tadabur.look_mistake_build import _write_allocation

    frozen = load_json("allocation.json")
    record = _write_allocation(read_frame(), out_dir=tmp_path, total=155,
                               previous=DIR / "allocation.json")
    assert sum(record["cells"].values()) == 155
    assert all(record["cells"][cell] >= seat for cell, seat in frozen["cells"].items())
    assert record["populations"] == frozen["populations"]


def test_the_manifest_binds_the_allocation_written_before_the_draw():
    draw = load_json("draw.json")
    assert draw["allocation_sha256"] == hashlib.sha256(
        (DIR / "allocation.json").read_bytes()).hexdigest()
    assert isinstance(draw["seed"], str) and draw["seed"]


def test_the_selector_is_base_strict_fold_none_at_tau_minus_infinity():
    assert load_json("draw.json")["selector"] == {
        "models": ["base"], "scoring": "strict", "fold": "none", "tau": None,
        "muraja_commit": mp.CURRENT_COMMIT}


def test_the_manifest_commits_the_population_the_drawn_count_and_pi_per_cell(populations):
    draw, allocation = load_json("draw.json"), load_json("allocation.json")
    assert set(draw["cells"]) == {NONE, *HEADLINE_STRATA}
    for stratum, cell in draw["cells"].items():
        assert set(cell) == {"population", "drawn", "pi", "weight"}
        assert cell["population"] == populations[stratum]
        assert cell["drawn"] == allocation["cells"][stratum]
        assert cell["pi"] == pytest.approx(cell["drawn"] / cell["population"])
        assert cell["weight"] == pytest.approx(cell["population"] / cell["drawn"])


def test_the_manifest_counts_the_frame_its_ungraded_and_its_heard_words(frame, heard):
    ungraded = sum(not row["base"]["graded"] for row in frame)
    in_frame = {(row["key"], row["word"]) for row in frame if row["base"]["graded"]}
    assert load_json("draw.json")["frame"] == {
        "items": len({row["key"] for row in frame}), "words": len(frame),
        "graded": len(frame) - ungraded, "ungraded": ungraded,
        "heard_excluded": len(heard & in_frame)}


def test_the_headline_estimand_is_committed_and_leaves_none_out():
    assert load_json("draw.json")["estimand"] == {
        "name": "catch_retention_within_base_flagged", "strata": list(HEADLINE_STRATA),
        "excludes": [NONE]}


# --- the draw ---------------------------------------------------------------------------------
def test_the_committed_draw_is_what_the_seed_and_the_inputs_give(frame, heard, key_rows):
    draw, allocation = load_json("draw.json"), load_json("allocation.json")
    again = draw_cells(frame, salt=draw["seed"], allocation=allocation["cells"], excluded=heard)
    drawn = {stratum: [(row["key"], row["word"]) for row in cell.rows]
             for stratum, cell in again.items()}
    committed: dict[str, list] = {}
    for row in sorted(key_rows, key=lambda row: (row["stratum"], row["rank"])):
        committed.setdefault(row["stratum"], []).append((row["key"], row["word"]))
    assert committed == drawn
    for stratum, words in committed.items():
        ranks = sorted(row["rank"] for row in key_rows if row["stratum"] == stratum)
        assert ranks == list(range(len(words)))
    assert len(key_rows) == 150


def test_the_draw_refuses_an_allocation_whose_populations_are_not_the_frames(tmp_path):
    """The `draw` command binds the allocation by digest, so a frame regenerated after the
    allocation (or a panel file changed between the two commands) must fail, not draw on the
    old digest with the new populations."""
    from tadabur.look_mistake_build import build_draw

    shutil.copyfile(DIR / "frame.jsonl.gz", tmp_path / "frame.jsonl.gz")
    allocation = load_json("allocation.json")
    cell = "base_flagged:consonant"
    doctored = {**allocation, "populations": {**allocation["populations"],
                                              cell: allocation["populations"][cell] + 1}}
    (tmp_path / "allocation.json").write_text(json.dumps(doctored), encoding="utf-8")
    with pytest.raises(ValueError):
        build_draw(out_dir=tmp_path)


def test_a_key_row_carries_the_weight_pi_and_the_frames_grades(frame, key_rows, manifest):
    by_word = {(row["key"], row["word"]): row for row in frame}
    cells = load_json("draw.json")["cells"]
    for row in key_rows:
        frame_row = by_word[(row["key"], row["word"])]
        assert stratum_of(frame_row) == row["stratum"]
        assert (row["base"], row["h448"]) == (frame_row["base"], frame_row["h448"])
        assert row["pi"] == pytest.approx(cells[row["stratum"]]["pi"])
        assert row["weight"] == pytest.approx(cells[row["stratum"]]["weight"])
        assert row["window_index"] == row["word"] - manifest[row["key"]]["start_word"]
    assert [row["id"] for row in key_rows] == sorted(row["id"] for row in key_rows)


def test_the_ht_weights_sum_to_the_frame_and_the_base_flagged_ones_to_base_flags(
        frame, heard, key_rows):
    total = sum(row["weight"] for row in key_rows)
    flagged = sum(row["weight"] for row in key_rows if row["stratum"] != NONE)
    graded = sum(row["base"]["graded"] for row in frame)
    base_flags = sum(row["base"]["flagged"] for row in frame)
    heard_graded = sum((row["key"], row["word"]) in heard for row in frame
                       if row["base"]["graded"])
    heard_flags = sum((row["key"], row["word"]) in heard for row in frame
                      if row["base"]["flagged"])
    assert total == pytest.approx(graded - heard_graded)
    assert flagged == pytest.approx(base_flags - heard_flags)
    assert sum(row["weight"] for row in key_rows if row["stratum"] == NONE) == pytest.approx(
        graded - base_flags - (heard_graded - heard_flags))


def test_no_drawn_word_is_one_the_owner_heard_in_the_340_panel(key_rows, heard):
    assert heard
    assert not {(row["key"], row["word"]) for row in key_rows} & heard


def test_a_drawn_words_group_key_is_the_look_rows(key_rows, look):
    for row in key_rows:
        assert row["group_key"] == look[row_key_of(row["key"])]["group_key"]


def test_group_keys_are_disjoint_from_fresh_confirm_and_tlog_training_v2(key_rows):
    drawn = {row["group_key"] for row in key_rows}
    groups = tlog_fresh.fresh_groups()
    assert drawn <= groups["tlog.fresh.look"]
    for use in ("tlog.fresh.confirm.1", "tlog.fresh.confirm.2"):
        assert groups[use], use
        assert not drawn & groups[use], use
    training = tlog_fresh.load_training_v2_rows(pool_rows=tlog_pool.load_training_rows())
    assert not drawn & {row["group_key"] for row in training}


# --- the blind worklist and its order ---------------------------------------------------------
def test_the_worklist_holds_only_the_blind_fields_sorted_by_id_over_the_keys_items(key_rows):
    worklist = load_jsonl("worklist.jsonl")
    assert all(set(row) == set(WORKLIST_FIELDS) for row in worklist)
    assert [row["id"] for row in worklist] == sorted(row["id"] for row in worklist)
    assert {row["id"] for row in worklist} == {row["id"] for row in key_rows}
    assert len(worklist) == 150


def test_each_worklist_row_is_the_look_rows_clip_by_its_file_digest(key_rows, look, manifest):
    keyed = {row["id"]: row for row in key_rows}
    for row in load_jsonl("worklist.jsonl"):
        item = keyed[row["id"]]
        source = look[row_key_of(item["key"])]
        assert row["audio_sha256"] == source["audio_sha256"]
        assert row["audio_sha256"] != manifest[item["key"]]["audio_sha256"]
        assert (row["split"], row["shard_file"], row["row"]) == row_key_of(item["key"])
        assert row["audio_filename"] == source["audio_path"]
        assert (row["start_sample"], row["end_sample"]) == (
            0, manifest[item["key"]]["audio_samples"])


def test_the_worklist_word_is_the_printed_word_in_the_whole_ayah(key_rows, manifest):
    text = mp.MurajaText(ROOT / "data" / "quran.db")
    keyed = {row["id"]: row for row in key_rows}
    path = DIR / "worklist.jsonl"
    rows = read_catch_loss_worklist(path, uthmani_words)       # also checks the word's text
    assert len(rows) == 150
    for row in load_jsonl("worklist.jsonl"):
        item = keyed[row["id"]]
        entry = manifest[item["key"]]
        assert row["surah_ayah"] == f"{entry['surah']}:{entry['ayah']}"
        (printed,) = text.text_words(entry["surah"], entry["ayah"], item["word"])
        assert row["word_index"] == printed - 1


def test_the_order_serves_every_word_once_and_does_not_group_strata(key_rows):
    order = load_jsonl("order.jsonl")
    assert [row["position"] for row in order] == list(range(1, 151))
    assert sorted(row["id"] for row in order) == sorted(row["id"] for row in key_rows)
    stratum = {row["id"]: row["stratum"] for row in key_rows}
    runs = 1 + sum(stratum[a["id"]] != stratum[b["id"]] for a, b in zip(order, order[1:]))
    assert runs > 40


# --- provenance and lineage -------------------------------------------------------------------
def test_provenance_names_base_as_the_only_parent_and_selector():
    record = load_json("provenance.json")
    assert record["kind"] == "label" and record["source"] == "tlog"
    assert record["parents"] == [lineage.base_parent(BASE_REVISION)]
    assert {"models": ["base"], "scoring": "strict", "model_ref": "obadx/muaalem-model-v3_2",
            "hub_revision": BASE_REVISION}.items() <= record["selector"].items()


def test_provenance_names_h448_as_a_context_grade_only():
    record = load_json("provenance.json")
    h448 = json.loads((TADABUR / "confidence_dial/h448/provenance.json").read_text(
        encoding="utf-8"))["parents"][0]["sha256"]
    assert h448.startswith("eadc3f75")
    assert record["context_grades"] == [{"model": "h448", "sha256": h448, "selector": False}]
    assert all(h448 not in json.dumps(parent) for parent in record["parents"])


def test_provenance_binds_the_frame_the_manifest_and_the_look_slice_by_digest():
    record = load_json("provenance.json")
    bound = {entry["path"]: entry["sha256"] for entry in record["label_files"]}
    for path in ("tools/tadabur/look_mistake/frame.jsonl.gz",
                 "tools/tadabur/confidence_dial/base/manifest.json.gz",
                 "tools/tadabur/confidence_dial/h448/manifest.json.gz"):
        assert bound[path] == sha256_file(ROOT / path), path
    assert {"role": "fresh.look", "rows": 9708} in record["data_slices"]
    assert {"path": "tools/tadabur/tlog/fresh/look.jsonl",
            "sha256": sha256_file(TADABUR / "tlog/fresh/look.jsonl")} in record["data_slices"]


def test_the_lineage_guard_passes_on_every_committed_look_mistake_file():
    lineage.require_clean(load_json("provenance.json"))
    hits = [hit for name in ("provenance.json", "draw.json", "allocation.json")
            for hit in lineage.scan_text(name, (DIR / name).read_text(encoding="utf-8"))]
    assert hits == []
