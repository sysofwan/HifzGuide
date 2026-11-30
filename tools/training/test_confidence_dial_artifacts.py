"""Acceptance tests for #338 phase 1: the REAL committed readout and what it is bound to.

Committed before the real run and **locked**: later turns may add tests but never weaken or
rewrite these. They stay red until ``produce`` (cuda-dev, architect r7 ruling 7) and ``run`` (the
Mac, at ``muraja_policy.CURRENT_COMMIT``) have written, per baseline, the four files below and
the readout page has been assembled from the two reports. Nothing here decodes or reads audio;
the one regrade needs the built harness and is ``slow``.

Contract this file pins (paths from the repository root)
--------------------------------------------------------
* ``tools/tadabur/confidence_dial/<model>/`` for ``base`` and ``h448``: ``manifest.json.gz``
  (``confidence_dial_fresh.write_manifest``, under 20 MB), ``report.json`` and ``report.md``
  (``confidence_dial_run.run``) and ``provenance.json`` (``write_run_provenance``).
* ``docs/confidence-dial-readout.md``: the page, every table line of both ``report.md`` files
  carried over verbatim.
* Only ``tlog/fresh/look.jsonl`` is read: every manifest key is a look row, and the sealed
  ``fresh.confirm.*`` manifests and the ``tlog.fresh.*`` clip uses stay byte-identical to the
  commit #337 landed (3e3a520b). This file never opens a confirm manifest.
"""

from __future__ import annotations

import gzip
import json
import math
import re
import subprocess
from pathlib import Path

import pytest

from tadabur import tlog_ident
from tadabur.tlog_index import sha256_file
from training import lineage
from training import muraja_policy as mp
from training.confidence_dial_fresh import (
    MAX_PARITY_SHARE,
    SKIP_REASONS,
    read_look_rows,
    read_manifest,
    write_manifest,
)
from training.confidence_dial_produce import require_producer
from training.confidence_dial_run import DEFAULT_TAUS, run

ROOT = Path(__file__).resolve().parents[2]
TADABUR = ROOT / "tools" / "tadabur"
DIAL = TADABUR / "confidence_dial"
LOOK = TADABUR / "tlog" / "fresh" / "look.jsonl"
DOC = ROOT / "docs" / "confidence-dial-readout.md"
MODELS = ("base", "h448")
FOLDS = ("none", "rare_marks", "madd_collapse", "all")
FILES = ("manifest.json.gz", "report.json", "report.md", "provenance.json")
LANDED = "3e3a520b"
GZ_LIMIT = 20 * 1024 * 1024


def _committed(model: str, name: str) -> Path:
    path = DIAL / model / name
    assert path.is_file(), f"{path.relative_to(ROOT)} is not committed: the #338 phase-1 run is due"
    return path


def _manifest(model: str) -> dict:
    return read_manifest(_committed(model, "manifest.json.gz"))


def _report(model: str) -> dict:
    return json.loads(_committed(model, "report.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def look_rows() -> list[dict]:
    return read_look_rows(LOOK)


# --- the manifests ------------------------------------------------------------------------------
@pytest.mark.parametrize("model", MODELS)
def test_each_baseline_has_its_four_files_in_its_own_directory(model):
    for name in FILES:
        _committed(model, name)


@pytest.mark.parametrize("model", MODELS)
def test_the_manifest_is_a_small_deterministic_gz(model):
    path = _committed(model, "manifest.json.gz")
    data = path.read_bytes()
    assert len(data) < GZ_LIMIT
    assert data[4:8] == b"\0\0\0\0" and data[3] == 0  # mtime 0, no file name in the header
    assert gzip.decompress(data)  # a real gzip stream


@pytest.mark.parametrize("model", MODELS)
def test_rewriting_the_manifest_reproduces_its_bytes(model, tmp_path):
    path = _committed(model, "manifest.json.gz")
    assert write_manifest(read_manifest(path), tmp_path / "again.json.gz").read_bytes() \
        == path.read_bytes()


@pytest.mark.parametrize("model", MODELS)
def test_the_producer_record_binds_the_weights_the_baseline_names(model):
    manifest = _manifest(model)
    producer = require_producer(manifest, model)
    if model == "base":
        assert producer["identity"]["hub_revision"] == tlog_ident.BASE_REVISION
    else:
        assert re.fullmatch(r"[0-9a-f]{64}", producer["identity"]["checkpoint_sha256"])


@pytest.mark.parametrize("model", MODELS)
def test_every_item_is_a_look_row_and_the_gating_ones_are_gating_rows(model, look_rows):
    items = _manifest(model)["items"]
    keys = [item["key"] for item in items]
    assert len(set(keys)) == len(keys)
    by_key = {f"{row['split']}:{row['shard_file']}:{row['row']}": row for row in look_rows}
    assert set(keys) <= set(by_key)
    gating = {item["key"] for item in items if item["gating"]}
    assert gating and all(by_key[key]["stratum"] == "gating" for key in gating)
    assert all(isinstance(item["gating"], bool) for item in items)


@pytest.mark.parametrize("model", MODELS)
def test_the_frame_summary_accounts_for_every_look_row(model, look_rows):
    manifest = _manifest(model)
    frame, items = manifest["frame"], manifest["items"]
    assert frame["look_rows"] == len(look_rows) == 9708
    assert frame["items"] == len(items)
    assert frame["gating_items"] == sum(1 for item in items if item["gating"])
    assert set(frame["skipped"]) <= set(SKIP_REASONS)
    assert frame["items"] + sum(frame["skipped"].values()) == frame["look_rows"]


@pytest.mark.parametrize("model", MODELS)
def test_parity_refusals_stay_within_two_percent_of_the_frame(model):
    frame = _manifest(model)["frame"]
    refused = frame["skipped"].get("word_parity", 0)
    assert refused <= MAX_PARITY_SHARE * (frame["items"] + refused)


@pytest.mark.parametrize("model", MODELS)
def test_every_item_carries_finite_margins_checks_and_an_audio_digest(model):
    for item in _manifest(model)["items"]:
        assert item["margins"] and item["checks"]
        assert all(math.isfinite(margin) for margin in item["margins"].values())
        assert re.fullmatch(r"[0-9a-f]{64}", item["audio_sha256"])
        assert item.get("labels", []) == []  # phase 1 joins no verdicts


def test_both_baselines_decoded_the_same_frame_of_the_same_audio():
    base, h448 = _manifest("base"), _manifest("h448")
    assert base["frame"] == h448["frame"]
    assert {item["key"]: item["audio_sha256"] for item in base["items"]} \
        == {item["key"]: item["audio_sha256"] for item in h448["items"]}


# --- the reports --------------------------------------------------------------------------------
@pytest.mark.parametrize("model", MODELS)
def test_the_report_is_bound_to_its_manifest_and_the_current_muraja_commit(model):
    report, manifest = _report(model), _manifest(model)
    assert (report["model"], report["muraja_commit"]) == (model, mp.CURRENT_COMMIT)
    assert report["producer"] == manifest["producer"]
    assert report["audio_sha256"] == {item["key"]: item["audio_sha256"] for item in manifest["items"]}
    assert report["frame"] == manifest["frame"]
    assert report["taus"] == [None if tau == -math.inf else tau for tau in DEFAULT_TAUS]


@pytest.mark.parametrize("model", MODELS)
def test_the_report_covers_every_scoring_fold_and_population_without_catches(model):
    rows = _report(model)["rows"]
    assert {row["scoring"] for row in rows} == {"strict", "shipped_default"}
    assert {row["fold"] for row in rows} == set(FOLDS)
    assert {row["population"] for row in rows} == {"frame", "gating"}
    assert all(row["catches"] == {} and row["false_flags"] == {}
               and row["false_flags_weighted"] == {} for row in rows)  # phase 1: no labels


@pytest.mark.parametrize("model", MODELS)
def test_flags_only_fall_as_tau_rises_and_the_no_floor_row_keeps_everything(model):
    rows = [row for row in _report(model)["rows"]
            if (row["scoring"], row["fold"], row["population"]) == ("strict", "none", "frame")]
    rows.sort(key=lambda row: -math.inf if row["tau"] is None else row["tau"])
    flags = [row["flags"] for row in rows]
    assert flags == sorted(flags, reverse=True)
    assert rows[0]["tau"] is None and rows[0]["kept_share"] == 1.0
    assert rows[0]["flags"] > 0 and rows[0]["pages"] > 1


@pytest.mark.slow
@pytest.mark.parametrize("model", MODELS)
def test_regrading_the_committed_manifest_reproduces_the_committed_report(model, tmp_path):
    if mp.Harness.locate(commit=mp.CURRENT_COMMIT) is None:
        pytest.skip("the Muraja harness is not built here")
    run(_committed(model, "manifest.json.gz"), model=model, out=tmp_path / "report.json")
    for name in ("report.json", "report.md"):
        assert (tmp_path / name).read_bytes() == _committed(model, name).read_bytes()


# --- provenance ---------------------------------------------------------------------------------
@pytest.mark.parametrize("model", MODELS)
def test_provenance_is_a_clean_eval_of_the_baseline_over_look(model, look_rows):
    record = json.loads(_committed(model, "provenance.json").read_text(encoding="utf-8"))
    lineage.require_clean(record)
    assert (record["kind"], record["source"]) == ("eval", "tlog")
    producer = _manifest(model)["producer"]
    if model == "base":
        assert record["parents"] == [lineage.base_parent(tlog_ident.BASE_REVISION)]
    else:
        assert record["parents"] == lineage.identity_parents({"h448": {"identity": producer["identity"]}})
    slices = json.dumps(record["data_slices"])
    assert any(entry.get("role") == "fresh.look" and entry.get("rows") == len(look_rows)
               for entry in record["data_slices"])
    assert sha256_file(LOOK) in slices
    assert record["label_files"] == [{
        "path": f"tools/tadabur/confidence_dial/{model}/manifest.json.gz",
        "sha256": sha256_file(DIAL / model / "manifest.json.gz")}]


def test_the_sealed_slices_and_their_clip_uses_are_untouched():
    # The sealed claim is about #337's slices and their *tlog* clip uses. The exposure tree
    # also holds other tasks' use files (e.g. #343's planted edits), which this guard must not
    # police.
    changed = subprocess.run(
        ["git", "diff", "--name-only", LANDED, "--", "tools/tadabur/tlog/fresh",
         "tools/tadabur/exposure/tlog*"], cwd=ROOT, check=True, capture_output=True,
        text=True).stdout
    assert changed.split() == []


# --- the readout page ---------------------------------------------------------------------------
def _page() -> str:
    assert DOC.is_file(), f"{DOC.relative_to(ROOT)} is not written: the #338 phase-1 readout is due"
    return DOC.read_text(encoding="utf-8")


def test_the_page_carries_both_reports_tables_verbatim():
    text = _page()
    for model in MODELS:
        tables = [line for line in _committed(model, "report.md").read_text(encoding="utf-8")
                  .splitlines() if line.startswith("|")]
        assert tables and all(line in text for line in tables)


def test_the_page_names_phase_1s_claims_and_leaves_the_catches_to_phase_2():
    text = _page()
    assert "flags per page (an upper bound on false flags)" in text
    assert "not yet measured" in text and "phase 2" in text
    assert mp.CURRENT_COMMIT in text


def test_the_page_uses_the_code_fold_names_strict_first_and_never_ft_labels():
    text = _page()
    assert not re.search(r"\bFT[0-3]\b", text)
    assert all(fold in text for fold in FOLDS)
    assert text.index("strict") < text.index("shipped_default")
    assert "## Fold test" in text and "−∞" in text.split("## Fold test", 1)[1]


def test_the_page_reports_both_baselines():
    text = _page()
    assert "base" in text and "h448" in text
