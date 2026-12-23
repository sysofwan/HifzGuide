"""Acceptance tests for the committed deliberate-takes site list (#341), locked once committed.

The site list, its population counts, the seed and ``provenance.json`` are committed **before any
recording** (#345 cites them), under ``tools/tadabur/deliberate_takes/``:

* ``sites.jsonl`` — the first 100 ``mid_word``, the 10 ``final_wasl`` and then 100 more
  ``mid_word`` sites (the A4 extension to 200, 2026-12-23): one row per
  :class:`tadabur.deliberate_sites.Site` field, plus the site's ``position`` in its stratum and
  ``first_intent`` (ADR-0006: ``correct`` at an even position, ``drop`` at an odd one). The
  first 110 rows are the list recorded against first and keep their bytes. The extension is the
  salted rank walk at cap 5 continued until exhausted (``mid_word`` 101-197), then the
  remaining sites in rank order at cap 6 until 200 (the last 3);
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
from collections import Counter
from pathlib import Path

import pytest

from tadabur.deliberate_sites import (
    CAPS,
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
README_PATH = SITE_DIR / "README.md"
RELATIVE_DIR = "tools/tadabur/deliberate_takes"

#: The list the owner was first given: 100 ``mid_word`` then 10 ``final_wasl`` rows. Its
#: checksum is the one the first ``provenance.json`` recorded for the whole file.
FIRST_ROWS = 110
FIRST_LIST_SHA256 = "0683bf792074a880f3af712500ee852a70725e2c27f1750e383018054dbabb4f"

#: ``mid_word`` rows after the first draw: 97 at cap 5 (the original rule, continued until
#: every surah with five sites holds five), then 3 at cap 6.
EXTENDED_MID_WORD = 200
CAP_5_WALK = 197
CAP_6_TAIL = ["mid_word:2:268:75", "mid_word:3:40:68", "mid_word:67:15:97"]
#: sha256 of the 100 new ``mid_word`` site ids, in file order, joined by newlines.
EXTENSION_IDS_SHA256 = "5c7601665b2f38b3ae1f08281ce33740cc17820c643846f05b1e9f521917af9a"


def _rows() -> list[dict]:
    return [json.loads(line) for line in SITES_PATH.read_text(encoding="utf-8").splitlines()]


def _stratum(stratum: str) -> list[dict]:
    return [row for row in _rows() if row["stratum"] == stratum]


def test_the_site_list_holds_the_first_110_rows_then_100_more_mid_word_sites():
    rows = _rows()
    assert [row["stratum"] for row in rows] == [MID_WORD] * 100 + [FINAL_WASL] * 10 \
        + [MID_WORD] * (EXTENDED_MID_WORD - 100)
    assert len({row["site_id"] for row in rows}) == len(rows) == 210


def test_the_first_110_rows_keep_their_bytes_as_an_exact_prefix():
    lines = SITES_PATH.read_bytes().splitlines(keepends=True)
    assert hashlib.sha256(b"".join(lines[:FIRST_ROWS])).hexdigest() == FIRST_LIST_SHA256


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


def _mid_word() -> list[dict]:
    rows = _stratum(MID_WORD)
    assert len(rows) == EXTENDED_MID_WORD
    return rows


def test_final_wasl_is_in_salted_rank_order_within_its_cap():
    rows = _stratum(FINAL_WASL)
    ranks = [rank(row["site_id"], SALT) for row in rows]
    assert ranks == sorted(ranks)
    surahs = [row["surah"] for row in rows]
    assert max(surahs.count(surah) for surah in set(surahs)) <= CAPS[FINAL_WASL]


def test_mid_word_continues_the_original_rule_at_cap_5_through_site_197():
    rows = _mid_word()
    walk = rows[:CAP_5_WALK]
    ranks = [rank(row["site_id"], SALT) for row in walk]
    assert ranks == sorted(ranks)
    per_surah = Counter(row["surah"] for row in walk)
    assert max(per_surah.values()) <= 5


def test_the_last_three_mid_word_sites_are_the_cap_6_tail_in_rank_order():
    rows = _mid_word()
    walk, tail = rows[:CAP_5_WALK], rows[CAP_5_WALK:]
    assert [row["site_id"] for row in tail] == CAP_6_TAIL
    ranks = [rank(row["site_id"], SALT) for row in tail]
    assert ranks == sorted(ranks)
    held = Counter(row["surah"] for row in walk)
    # A tail surah was full at cap 5 (so the cap-5 walk was exhausted there) and ends at 6.
    assert all(held[row["surah"]] == 5 for row in tail)
    assert max(Counter(row["surah"] for row in rows).values()) == 6


def test_the_extension_is_the_pinned_deterministic_draw():
    new = [row["site_id"] for row in _rows()[FIRST_ROWS:]]
    assert len(new) == 100
    assert hashlib.sha256("\n".join(new).encode("utf-8")).hexdigest() == EXTENSION_IDS_SHA256


def test_positions_count_up_within_each_stratum():
    for stratum in STRATA:
        assert [row["position"] for row in _stratum(stratum)] \
            == list(range(len(_stratum(stratum))))


def test_every_mid_word_prefix_from_100_to_200_is_balanced():
    rows = _mid_word()
    for n in range(100, EXTENDED_MID_WORD + 1):
        prefix = rows[:n]
        first = Counter(row["first_intent"] for row in prefix)
        assert 0 <= first["correct"] - first["drop"] <= 1, n
        cap = 5 if n <= CAP_5_WALK else 6
        assert max(Counter(row["surah"] for row in prefix).values()) <= cap, n


def test_n_160_is_still_the_original_cap_5_rule_in_rank_order():
    rows = _mid_word()
    ranks = [rank(row["site_id"], SALT) for row in rows[:160]]
    assert ranks == sorted(ranks)
    assert max(Counter(row["surah"] for row in rows[:160]).values()) <= 5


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
    assert summary["salt"] == SALT
    assert summary["counts"] == {MID_WORD: EXTENDED_MID_WORD, FINAL_WASL: 10}
    assert summary["population"] == {MID_WORD: 1551, FINAL_WASL: 3236}


def test_the_summary_counts_match_the_rows():
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    assert summary["counts"] == {stratum: len(_stratum(stratum)) for stratum in STRATA}


def test_the_readme_records_the_extension_and_both_caps():
    text = README_PATH.read_text(encoding="utf-8")
    assert "200" in text and "cap 5" in text and "cap 6" in text
    assert "`mid_word` (100 sites" not in text  # the first draw's count, now stale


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
