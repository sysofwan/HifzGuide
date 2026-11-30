"""Acceptance tests for the owner truth panel's real draw, phase 2 (#339): the draw's contract.

Committed before the change and **locked**: later turns may add tests but never weaken or rewrite
``test_truth_panel_draw.py``, ``test_truth_panel_page.py`` or this file. Synthetic slice only
(:mod:`tadabur.truth_panel_fixtures`); the real draw's committed artifacts are pinned in
:mod:`test_truth_panel_artifacts`, and the flag rule in :mod:`test_panel_rules`.

Pinned here (architect rulings 2, 4 and 5):

* every ``draw.json`` item carries its clip's ``audio_sha256``, the checksum of the look row it was
  drawn from (the committed manifest must hold each labelled item's audio provenance, not only the
  blind worklist), and the draw stays reproducible byte for byte;
* the strata are prefixes of fixed salted orderings: with the seed and the rule fixed, a larger size
  only appends tail items, a smaller one drops tail items, and one stratum's size never moves another
  stratum's picks, so choosing sizes after the draw cannot cherry-pick items;
* the README documents the real invocation: the rule, the seed literal and the cuda-dev paths and
  port rule, with no trace of the phase-1 placeholder.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from tadabur import truth_panel
from tadabur import truth_panel_fixtures as fx

SEED = "test-seed-not-a-real-seed"
README = truth_panel.PANEL_DIR / "README.md"


def _frame() -> list[dict]:
    return truth_panel.build_frame(fx.look_rows(), fx.decodes(), reference_of=fx.reference_of)


def _members(sizes: dict[str, int], seed: str = SEED) -> dict[str, set[str]]:
    """Each stratum's drawn item ids for ``sizes``."""
    manifest = truth_panel.draw_panel(_frame(), seed=seed, sizes=sizes, is_flagged=fx.is_flagged)
    return {name: {item["item_id"] for item in manifest["items"] if name in item["strata"]}
            for name in truth_panel.STRATA}


# --- audio_sha256 on every drawn item -----------------------------------------------------------


def test_every_frame_item_carries_its_clips_audio_sha256():
    by_row = {row["row"]: row for row in fx.look_rows()}

    for item in _frame():
        assert item["audio_sha256"] == by_row[item["row"]]["audio_sha256"]


def test_every_drawn_item_in_the_manifest_carries_its_look_rows_audio_sha256():
    manifest = truth_panel.draw_panel(
        _frame(), seed=SEED, sizes={"random": 6, "teacher_flagged": 8, "teacher_passed": 8},
        is_flagged=fx.is_flagged)
    by_row = {row["row"]: row for row in fx.look_rows()}

    assert manifest["items"]
    for item in manifest["items"]:
        assert re.fullmatch(r"[0-9a-f]{64}", item["audio_sha256"])
        assert item["audio_sha256"] == by_row[item["row"]]["audio_sha256"]


def test_the_written_draw_json_and_blind_worklist_agree_on_each_items_audio_sha256(tmp_path):
    fresh = fx.write_fresh_dir(tmp_path / "fresh")

    manifest = truth_panel.run_draw(
        tmp_path / "panel", fresh_dir=fresh, decodes=fx.decodes(), reference_of=fx.reference_of,
        seed=SEED, sizes={"random": 6, "teacher_flagged": 8, "teacher_passed": 8},
        is_flagged=fx.is_flagged, allow_synthetic=True)

    on_disk = json.loads((tmp_path / "panel" / "draw.json").read_text(encoding="utf-8"))
    worklist = {row["id"]: row for row in (
        json.loads(line) for line in (tmp_path / "panel" / "worklist.jsonl").read_text(
            encoding="utf-8").splitlines())}
    assert on_disk == json.loads(json.dumps(manifest))
    assert {item["item_id"]: item["audio_sha256"] for item in on_disk["items"]} == {
        item_id: row["audio_sha256"] for item_id, row in worklist.items()}


# --- the strata are prefixes of fixed orderings --------------------------------------------------

SMALL = {"random": 3, "teacher_flagged": 5, "teacher_passed": 4}
LARGE = {"random": 7, "teacher_flagged": 11, "teacher_passed": 9}
WHOLE = {"random": 500, "teacher_flagged": 500, "teacher_passed": 500}


def test_a_larger_size_only_appends_tail_items_to_each_stratum():
    small, large, whole = _members(SMALL), _members(LARGE), _members(WHOLE)

    for name in truth_panel.STRATA:
        assert len(small[name]) == SMALL[name] and len(large[name]) == LARGE[name]
        assert small[name] < large[name] < whole[name]


def test_one_strata_size_never_moves_another_strata_picks():
    base = _members(SMALL)

    for name in truth_panel.STRATA:
        moved = _members({**SMALL, name: LARGE[name]})
        for other in truth_panel.STRATA:
            if other != name:
                assert moved[other] == base[other]


def test_a_different_seed_reorders_every_strata():
    first, second = _members(SMALL), _members(SMALL, seed=SEED + "-2")

    assert all(first[name] != second[name] for name in truth_panel.STRATA)


# --- the README: the real invocation ------------------------------------------------------------


def test_the_readme_documents_the_real_invocation_and_drops_the_phase_one_placeholder():
    text = README.read_text(encoding="utf-8")

    assert "tadabur.panel_rules:teacher_disagrees_here" in text
    assert "tlog-fresh-2026-11:truth-panel" in text
    assert "/root/scratch/issue-337-fresh/decodes" in text
    assert "/root/scratch/issue-337-fresh/ident" in text
    assert "8001" in text  # the port when the #311 UI still holds 8000
    assert "owner_flag" not in text
    assert "real draw waits" not in text.replace("\n", " ")
    assert "until then every real `draw` refuses" not in text.replace("\n", " ")
