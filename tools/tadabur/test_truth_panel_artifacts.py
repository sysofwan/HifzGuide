"""Acceptance tests for the REAL owner truth panel and what it commits (#339, phase 2).

Committed before the real draw and **locked**: later turns may add tests but never weaken or rewrite
these. Phase 1 pinned the tooling on synthetic slices (``test_truth_panel_draw.py``,
``test_truth_panel_page.py``); this file pins the artifacts the real run writes into
``tools/tadabur/truth_panel/`` from the committed ``tlog/fresh/look.jsonl``. Nothing here draws, decodes
or reads audio, and the sealed ``fresh.confirm.*`` manifests are never opened. It stays red until the
draw has run on cuda-dev (``python -m tadabur.truth_panel draw``, no ``--allow-synthetic``) and its
``draw.json``, ``worklist.jsonl`` and ``provenance.json`` are committed.

Contract this file pins (architect rulings 1, 2, 4 and 6)
---------------------------------------------------------
* ``draw.json``: ``synthetic`` false; the seed literal ``tlog-fresh-2026-11:truth-panel``; sizes
  40/40/40; ``flag_rule`` ``tadabur.panel_rules:teacher_disagrees_here``; ``look_manifest_sha256`` the
  committed look manifest's digest and ``amendment_sha256`` the approved amendment's.
* Every stratum draws ``min(size, population)`` at weight ``population / drawn``, and the flagged
  stratum is at most 30% of the frame (flagged + passed populations); a larger share means the rule
  needs revising before the draw is committed.
* Every item is a row of ``fresh.look`` (split, shard, row, group key and clip digest agree with
  ``look.jsonl``), carries its ``audio_sha256``, and the blind ``worklist.jsonl`` holds exactly the
  drawn ids, each with the same digest.
* ``provenance.json`` is clean and names only the base teacher; the panel's files are tracked.
"""

from __future__ import annotations

import json
import re
import subprocess
import unicodedata
from dataclasses import replace
from pathlib import Path

import pytest

from tadabur import tlog_fresh, tlog_ident, truth_panel
from tadabur.tlog_index import read_jsonl, sha256_file
from tadabur.truth_panel_worklist import panel_text, read_panel_worklist
from training import lineage

ROOT = Path(__file__).resolve().parents[2]
PANEL = truth_panel.PANEL_DIR
SEED = "tlog-fresh-2026-11:truth-panel"
SIZES = {"random": 40, "teacher_flagged": 40, "teacher_passed": 40}
FLAG_RULE = "tadabur.panel_rules:teacher_disagrees_here"
MAX_FLAGGED_SHARE = 0.30


@pytest.fixture(scope="module")
def draw() -> dict:
    return json.loads((PANEL / "draw.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def look() -> dict[tuple, dict]:
    return {(row["split"], row["shard_file"], row["row"]): row
            for row in read_jsonl(tlog_fresh.FRESH_DIR / "look.jsonl")}


def test_the_draw_is_the_real_one_under_the_approved_seed_sizes_and_rule(draw):
    meta = json.loads((tlog_fresh.FRESH_DIR / "meta.json").read_text(encoding="utf-8"))

    assert draw["synthetic"] is False
    assert (draw["seed"], draw["sizes"], draw["flag_rule"]) == (SEED, SIZES, FLAG_RULE)
    assert draw["look_manifest_sha256"] == sha256_file(tlog_fresh.FRESH_DIR / "look.jsonl")
    assert draw["amendment_sha256"] == meta["amendment_sha256"]
    assert truth_panel._slice_amendment(
        tlog_fresh.FRESH_DIR, truth_panel.AMENDMENT_PATH, ROOT, False) == draw["amendment_sha256"]


def test_each_stratum_draws_its_size_and_weighs_population_over_drawn(draw):
    assert tuple(draw["strata"]) == truth_panel.STRATA
    for name, stratum in draw["strata"].items():
        assert stratum["drawn"] == min(SIZES[name], stratum["population"])
        assert stratum["weight"] == pytest.approx(stratum["population"] / stratum["drawn"])
        listed = [item for item in draw["items"] if name in item["strata"]]
        assert len(listed) == stratum["drawn"]


def test_the_flag_rule_flags_at_most_thirty_percent_of_the_frame(draw):
    flagged = draw["strata"]["teacher_flagged"]["population"]
    frame = flagged + draw["strata"]["teacher_passed"]["population"]

    assert frame > 0 and flagged > 0
    assert flagged / frame <= MAX_FLAGGED_SHARE


def test_the_random_stratum_holds_one_item_per_group_and_records_its_groups_size(draw):
    randoms = [item for item in draw["items"] if "random" in item["strata"]]

    assert len({item["group_key"] for item in randoms}) == len(randoms)
    assert all(item["group_items"] >= 1 for item in randoms)


def test_every_item_is_a_look_row_with_its_audio_provenance(draw, look):
    ids = [item["item_id"] for item in draw["items"]]

    assert ids == sorted(set(ids))
    for item in draw["items"]:
        row = look[(item["split"], item["shard_file"], item["row"])]
        assert item["group_key"] == row["group_key"]
        assert re.fullmatch(r"[0-9a-f]{64}", item["audio_sha256"])
        assert item["audio_sha256"] == row["audio_sha256"]
        assert set(item["strata"]) <= set(truth_panel.STRATA)


def test_the_blind_worklist_holds_exactly_the_drawn_ids_with_their_clips(draw):
    rows = read_panel_worklist(PANEL / "worklist.jsonl")  # refuses a leaked field
    drawn = {item["item_id"]: item["audio_sha256"] for item in draw["items"]}

    assert {row.site.site_id: row.site.audio_sha256 for row in rows} == drawn
    assert len(rows) == len(drawn)


def test_the_provenance_names_only_the_base_teacher_and_is_clean():
    record = json.loads((PANEL / lineage.FILENAME).read_text(encoding="utf-8"))

    assert (record["kind"], record["source"]) == ("label", "tlog")
    assert record["parents"] == [lineage.base_parent(tlog_ident.BASE_REVISION)]
    assert lineage.forbidden_hits(record) == []


def test_the_draw_its_worklist_and_provenance_are_tracked_by_git():
    for name in ("draw.json", "worklist.jsonl", "provenance.json"):
        path = PANEL / name
        tracked = subprocess.run(["git", "ls-files", "--error-unmatch", str(path)], cwd=ROOT,
                                 capture_output=True).returncode
        assert tracked == 0, f"{name} is not committed"


# --- the page's text is resolved for every drawn item ------------------------------------------


@pytest.mark.slow
def test_every_committed_panel_item_renders_its_unvocalized_window():
    """The page's words come back for every committed row, so no item can stop the sitting from
    loading: a row no window of its ayah reproduces would raise in ``load_panel``."""
    pytest.importorskip("quran_transcript")
    rows = read_panel_worklist(PANEL / "worklist.jsonl")
    for row in rows:
        text = panel_text(row)
        assert len(text.words) == len(row.word_offsets) - 1
        assert (text.carrier is None) == (row.word_index is not None)
        assert all(text.words)
        for word in text.words:
            assert not [char for char in word if unicodedata.category(char) == "Mn"]
            assert not [char for char in word if "\u06d6" <= char <= "\u06ed"]


def test_a_row_no_window_of_its_ayah_reproduces_is_refused():
    """The recovered window is the page's only guard: a reference no window phonetizes to must
    fail loudly rather than show other words."""
    pytest.importorskip("quran_transcript")
    (row,) = read_panel_worklist(PANEL / "worklist.jsonl")[:1]
    doctored = replace(row, site=replace(row.site, reference=row.site.reference + "x"))

    with pytest.raises(ValueError, match="phonetize"):
        panel_text(doctored)
