"""Truth-site discovery excludes the listening-verdict artifact without hiding schema errors."""

from __future__ import annotations

import pytest

from tadabur import exposure, synthetic_edits
from tadabur.staged_audio import load_staged_clips
from tadabur.truth_sites import TRUTH_SITES_DIR, load_truth_sites, truth_site_files
from training import truth_baseline


def test_the_committed_truth_site_files_exclude_tlog_mistakes():
    names = [path.name for path in truth_site_files()]
    assert "waqf_boundaries.jsonl" in names and "p35_fixtures.jsonl" in names
    assert "tlog_mistakes.jsonl" not in names
    assert "p35_fixtures.relocation.jsonl" not in names
    for path in truth_site_files():
        assert load_truth_sites(path)
    assert truth_baseline.truth_site_files(TRUTH_SITES_DIR) == truth_site_files()


def test_new_truth_site_files_are_picked_up_and_schema_errors_still_fail(tmp_path):
    for name in ("new_audit.jsonl", "p35_fixtures.relocation.jsonl", "tlog_mistakes.jsonl"):
        (tmp_path / name).write_text("", encoding="utf-8")
    expected = [tmp_path / "new_audit.jsonl"]
    assert truth_site_files(tmp_path) == expected
    assert truth_baseline.truth_site_files(tmp_path) == expected
    (tmp_path / "new_audit.jsonl").write_text("{}\n", encoding="utf-8")
    with pytest.raises(ValueError):
        for path in truth_baseline.truth_site_files(tmp_path):
            load_truth_sites(path)


def test_exposure_and_synthetic_reciter_scans_skip_the_verdict_file():
    assert exposure.staged_exposures(load_staged_clips())
    assert synthetic_edits.evaluation_reciters()
