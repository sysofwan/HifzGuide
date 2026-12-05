"""Acceptance tests for what the #340 redraw commits under ``tools/tadabur/truth_panel/``.

Committed before the redraw and **locked**: later turns may add tests but never weaken or rewrite
these. They stay red until the fixed draw has been rerun on cuda-dev and the old panel and its answers
are committed as superseded data. Nothing here draws, decodes or reads audio, and the sealed
``fresh.confirm.*`` manifests are never opened.

Layout pinned (all under ``truth_panel/``)
------------------------------------------
* ``superseded/verdicts.jsonl`` — the owner's 26 answers on the one-word-late panel, byte for byte the
  snapshot (sha256 ``cf70c2ed…``); human data, kept for the record only, and the README says so;
* ``superseded/draw.json`` and ``superseded/worklist.jsonl`` — the old panel exactly as it was before
  the redraw overwrote it (the carry-over mapping can only be re-derived from them);
* ``carried_verdicts.jsonl`` — the answers that carry over, in the listening page's verdict format,
  keyed by the **new** worklist's ids, exactly what
  :func:`tadabur.truth_panel_carryover.carried_verdicts` returns for these files;
* ``draw.json`` — the new draw: no item whose page ayah is the unconfirmed tlog filename, and the
  skipped counts name ``not_confirmed``.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from tadabur import tlog_fresh, truth_panel
from tadabur.listening_session import read_verdicts, write_verdicts
from tadabur.tlog_index import read_jsonl, sha256_file

ROOT = Path(__file__).resolve().parents[2]
PANEL = truth_panel.PANEL_DIR
SUPERSEDED = PANEL / "superseded"
CARRIED = PANEL / "carried_verdicts.jsonl"
SNAPSHOT_SHA256 = "cf70c2edefbbae2bebe360679cda9793e72f9320d8e0cd92f95c4a1d45a0d9e5"
OLD_DRAW_SHA256 = "885e93a8079fc5fe4823714135ae28517326c8205200eca239585e7649ca02a6"
OLD_WORKLIST_SHA256 = "5624c2bf9124c69c3e79372107612b75eb8a9b1faeec74c2e379ca0bc0a99f3e"
SUPERSEDED_FILES = ("verdicts.jsonl", "draw.json", "worklist.jsonl")


def _json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


# --- the old panel and its answers are kept ------------------------------------------------------


def test_the_snapshot_of_the_26_answers_is_committed_unchanged():
    path = SUPERSEDED / "verdicts.jsonl"

    assert sha256_file(path) == SNAPSHOT_SHA256
    assert len(read_verdicts(path)) == 26


def test_the_old_draw_and_worklist_are_committed_exactly_as_they_were():
    assert sha256_file(SUPERSEDED / "draw.json") == OLD_DRAW_SHA256
    assert sha256_file(SUPERSEDED / "worklist.jsonl") == OLD_WORKLIST_SHA256


def test_every_superseded_answer_is_an_item_of_the_superseded_draw():
    ids = {item["item_id"] for item in _json(SUPERSEDED / "draw.json")["items"]}

    assert set(read_verdicts(SUPERSEDED / "verdicts.jsonl")) <= ids


def test_the_readme_says_why_the_answers_are_superseded():
    readme = (PANEL / "README.md").read_text(encoding="utf-8").lower()

    assert "superseded" in readme
    assert "one word late" in readme


@pytest.mark.parametrize("path", [SUPERSEDED / name for name in SUPERSEDED_FILES] + [CARRIED],
                         ids=lambda path: path.name)
def test_the_new_files_are_tracked_by_git_and_not_ignored(path):
    tracked = subprocess.run(["git", "ls-files", "--error-unmatch", str(path)], cwd=ROOT,
                             capture_output=True).returncode
    ignored = subprocess.run(["git", "check-ignore", "-q", str(path)], cwd=ROOT).returncode

    assert tracked == 0, f"{path.name} is not committed"
    assert ignored == 1, f"{path.name} is matched by .gitignore (add its `!` entry)"


# --- the carried answers -----------------------------------------------------------------------


def test_the_carried_answers_are_the_old_answers_on_new_site_ids():
    carried = read_verdicts(CARRIED)
    old = read_verdicts(SUPERSEDED / "verdicts.jsonl")
    new_ids = {row["id"] for row in read_jsonl(PANEL / "worklist.jsonl")}
    old_pairs = {(verdict.heard, verdict.note) for verdict in old.values()}

    assert set(carried) <= new_ids
    assert len(carried) <= len(old)
    assert {(verdict.heard, verdict.note) for verdict in carried.values()} <= old_pairs
    assert all(verdict.site_id == site_id for site_id, verdict in carried.items())


def test_the_carried_file_is_in_the_pages_verdict_format(tmp_path):
    rewritten = tmp_path / "verdicts.jsonl"

    write_verdicts(read_verdicts(CARRIED), rewritten)

    assert rewritten.read_bytes() == CARRIED.read_bytes()


@pytest.mark.slow
def test_the_carried_file_is_what_the_carry_over_derives_from_the_committed_panels():
    """Re-derives the mapping (phonetizes every old and new window): the file is deterministic."""
    pytest.importorskip("hafs_phonetizer")
    from tadabur import truth_panel_carryover

    derived = truth_panel_carryover.carried_verdicts(
        _json(SUPERSEDED / "draw.json"), read_jsonl(SUPERSEDED / "worklist.jsonl"),
        _json(PANEL / "draw.json"), read_jsonl(PANEL / "worklist.jsonl"),
        read_verdicts(SUPERSEDED / "verdicts.jsonl"))

    assert derived == read_verdicts(CARRIED)


# --- the new draw ------------------------------------------------------------------------------


def test_no_drawn_item_has_a_page_ayah_the_model_did_not_confirm():
    look = {(row["split"], row["shard_file"], row["row"]): row
            for row in read_jsonl(tlog_fresh.FRESH_DIR / "look.jsonl")}
    draw = _json(PANEL / "draw.json")

    unconfirmed = [item["item_id"] for item in draw["items"]
                   if look[(item["split"], item["shard_file"], item["row"])]["label_source"]
                   == "filename"]

    assert unconfirmed == []
    assert draw["skipped"].get("not_confirmed", 0) > 0
