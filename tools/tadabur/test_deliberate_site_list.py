"""Acceptance tests for the committed deliberate-takes site list (#341), locked once committed.

The site list, its population counts, the seed and ``provenance.json`` are committed **before any
recording** (#345 cites them), under ``tools/tadabur/deliberate_takes/``:

* ``sites.jsonl`` — the 100 ``mid_word`` then the 10 ``final_wasl`` sites, each stratum in its
  salted selection order: one row per :class:`tadabur.deliberate_sites.Site` field, plus the
  site's ``position`` in its stratum and ``first_intent`` (ADR-0006: ``correct`` at an even
  position, ``drop`` at an odd one);
* ``summary.json`` — ``salt``, ``caps``, ``counts`` (selected per stratum), ``population`` (every
  site of the readable in-scope ayat, per stratum) and ``skipped_ayat`` (the ``"s:a"`` of the ayat
  the phonetizer cannot read, or whose word count disagrees);
* ``provenance.json`` — names no model and no parent, and records ``sites.jsonl``'s checksum.

``python -m tadabur.deliberate_sites [--out-dir DIR]`` writes the three (the committed directory
by default) and must reproduce them byte for byte. The audio never goes in git: the ``.gitignore``
holds ``tools/tadabur/deliberate_takes/**/*.wav`` and ``!`` entries for ``sites.jsonl`` and
``takes.jsonl`` (``*.jsonl`` is ignored by default).
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import subprocess
from pathlib import Path

import pytest

from tadabur.deliberate_sites import (
    CAPS,
    COUNTS,
    FINAL_WASL,
    MID_WORD,
    SALT,
    STRATA,
    Site,
    in_scope,
    main,
    read_sites,
    worklist,
)
from tadabur.synthetic_edit_plan import rank
from training.lineage import forbidden_hits

REPO_ROOT = Path(__file__).resolve().parents[2]
SITE_DIR = Path(__file__).parent / "deliberate_takes"
SITES_PATH = SITE_DIR / "sites.jsonl"
SUMMARY_PATH = SITE_DIR / "summary.json"
PROVENANCE_PATH = SITE_DIR / "provenance.json"
RELATIVE_DIR = "tools/tadabur/deliberate_takes"


def _rows() -> list[dict]:
    return [json.loads(line) for line in SITES_PATH.read_text(encoding="utf-8").splitlines()]


def _stratum(stratum: str) -> list[dict]:
    return [row for row in _rows() if row["stratum"] == stratum]


def test_the_site_list_holds_100_mid_word_then_10_final_wasl_sites():
    rows = _rows()
    assert [row["stratum"] for row in rows] == [MID_WORD] * 100 + [FINAL_WASL] * 10
    assert len({row["site_id"] for row in rows}) == 110


def test_every_row_has_the_site_fields_its_position_and_its_first_intent():
    expected = {field.name for field in dataclasses.fields(Site)} | {"position", "first_intent"}
    for row in _rows():
        assert set(row) == expected
        assert row["site_id"] == f"{row['stratum']}:{row['surah']}:{row['ayah']}:{row['c1_index']}"


def test_every_site_is_in_scope_and_its_phrase_is_three_to_five_words_around_it():
    for row in _rows():
        assert in_scope(row["surah"], row["ayah"])
        start, end = row["window_start"], row["window_end"]
        assert len(row["words"]) == end - start and 3 <= len(row["words"]) <= 5
        assert start <= row["word_index"] < end
        if row["stratum"] == FINAL_WASL:
            assert row["word_index"] + 1 < end


@pytest.mark.parametrize("stratum", STRATA)
def test_each_stratum_is_in_salted_rank_order_within_its_cap(stratum):
    rows = _stratum(stratum)
    ranks = [rank(row["site_id"], SALT) for row in rows]
    assert ranks == sorted(ranks)
    surahs = [row["surah"] for row in rows]
    assert max(surahs.count(surah) for surah in set(surahs)) <= CAPS[stratum]
    assert [row["position"] for row in rows] == list(range(len(rows)))


def test_the_first_intent_alternates_with_the_position_in_the_stratum():
    for row in _rows():
        assert row["first_intent"] == ("correct" if row["position"] % 2 == 0 else "drop")


def test_the_site_list_reads_back_into_the_worklist_the_page_serves():
    sites = read_sites(SITES_PATH)
    assert [site.site_id for site in sites] == [row["site_id"] for row in _rows()]
    first = {item.site.site_id: item.intent for item in worklist(sites) if item.order == 1}
    assert first == {row["site_id"]: row["first_intent"] for row in _rows()}


def test_the_summary_records_the_seed_the_caps_and_the_population_of_each_stratum():
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    assert summary["salt"] == SALT and summary["caps"] == CAPS
    assert summary["counts"] == COUNTS
    assert set(summary["population"]) == set(STRATA)
    for stratum in STRATA:
        assert summary["population"][stratum] >= COUNTS[stratum]


def test_the_summary_lists_the_skipped_ayat_in_mushaf_order():
    skipped = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))["skipped_ayat"]
    pairs = [tuple(int(part) for part in key.split(":")) for key in skipped]
    assert pairs == sorted(pairs) and all(in_scope(*pair) for pair in pairs)
    assert "106:1" in skipped  # the phonetizer's waqf-on-leen fallback ayat


def test_the_provenance_names_no_model_and_pins_the_site_list():
    manifest = json.loads(PROVENANCE_PATH.read_text(encoding="utf-8"))
    assert manifest["parents"] == [] and forbidden_hits(manifest) == []
    (label,) = [entry for entry in manifest["label_files"]
                if entry["path"].endswith(f"{RELATIVE_DIR}/sites.jsonl")]
    assert label["sha256"] == hashlib.sha256(SITES_PATH.read_bytes()).hexdigest()


def _ignored(path: str) -> bool:
    """Whether the repo's ignore rules cover ``path`` (checked as if untracked)."""
    return subprocess.run(["git", "check-ignore", "--no-index", "-q", path],
                          cwd=REPO_ROOT).returncode == 0


def test_audio_is_ignored_and_the_site_list_and_take_log_are_not():
    assert _ignored(f"{RELATIVE_DIR}/audio/take.wav")
    assert not _ignored(f"{RELATIVE_DIR}/sites.jsonl")
    assert not _ignored(f"{RELATIVE_DIR}/takes.jsonl")


def test_no_audio_is_tracked_in_git():
    tracked = subprocess.run(["git", "ls-files", "--", RELATIVE_DIR], cwd=REPO_ROOT,
                             capture_output=True, text=True, check=True).stdout.split()
    assert tracked and not [name for name in tracked if name.lower().endswith(
        (".wav", ".flac", ".mp3", ".ogg", ".m4a", ".webm"))]


@pytest.mark.slow
def test_regenerating_the_site_list_reproduces_the_committed_files(tmp_path):
    """Needs ``quran-transcript``; phonetizes every ayat of juz 1-3, 29 and 30 (about a minute)."""
    pytest.importorskip("quran_transcript")
    main(["--out-dir", str(tmp_path)])
    for name in ("sites.jsonl", "summary.json", "provenance.json"):
        assert (tmp_path / name).exists()
    for path in (SITES_PATH, SUMMARY_PATH):
        assert (tmp_path / path.name).read_bytes() == path.read_bytes()
