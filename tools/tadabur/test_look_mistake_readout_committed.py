"""The committed #381 pilot outcome: verdicts, power check, readout and the mistake rows.

Committed before those files exist and **locked**: later turns may add tests but never weaken or
rewrite these. The files (all git-tracked, none ignored):

* ``look_mistake/verdicts.jsonl`` -- the owner's 150 answers, byte-identical to the sitting's
  backup (SHA-256 below).
* ``look_mistake/power.json`` -- the exact line ``python -m tadabur.look_mistake_power --json``
  prints over the committed pilot draw and verdicts, plus a newline.
* ``look_mistake/readout.json`` -- ``look_mistake_readout.build_readout`` over the committed key,
  verdicts and ``power.json``, written ``json.dumps(..., ensure_ascii=False, sort_keys=True,
  indent=2, allow_nan=False) + "\\n"``.
* ``look_mistake/readout.md`` -- ``render_markdown`` of that readout, to the byte.
* ``truth_sites/tlog_mistakes.jsonl`` -- ``tlog_mistake_rows`` over the same inputs, one line per
  row, ``json.dumps(row, ensure_ascii=False, sort_keys=True)``.

``python -m tadabur.look_mistake_readout --out-dir DIR --mistakes PATH`` rebuilds the last three
from the committed inputs (defaults: the committed ``look_mistake`` directory), and
``--sitting-minutes M`` fills the timing block.
"""

from __future__ import annotations

import json
import re
import subprocess
from collections import Counter
from pathlib import Path

import pytest

from tadabur import look_mistake_power as power
from tadabur.look_mistake_draw import HEADLINE_STRATA
from tadabur.tlog_index import read_jsonl, sha256_file
from training.counterfactual_eval import wilson_interval

ROOT = Path(__file__).resolve().parents[2]
TADABUR = ROOT / "tools" / "tadabur"
DIR = TADABUR / "look_mistake"
VERDICTS = DIR / "verdicts.jsonl"
POWER = DIR / "power.json"
READOUT_JSON = DIR / "readout.json"
READOUT_MD = DIR / "readout.md"
MISTAKES = TADABUR / "truth_sites" / "tlog_mistakes.jsonl"
VERDICTS_SHA256 = "815ee9be89a7df99b858ea5507e6e1765f5a87333245bb1507f413731882324c"
NONE = "none"
CONSONANT, SHADDAH, TASHKEEL, SKIPPED, UNRECORDED = (
    "base_flagged:consonant", "base_flagged:shaddah", "base_flagged:tashkeel",
    "base_flagged:skipped", "base_flagged:unrecorded")


@pytest.fixture(scope="module")
def look_readout():
    from tadabur import look_mistake_readout
    return look_mistake_readout


@pytest.fixture(scope="module")
def key() -> list[dict]:
    return read_jsonl(DIR / "key.jsonl")


@pytest.fixture(scope="module")
def verdicts() -> list[dict]:
    return read_jsonl(VERDICTS)


@pytest.fixture(scope="module")
def stratum_of(key) -> dict[str, str]:
    return {row["id"]: row["stratum"] for row in key}


@pytest.fixture(scope="module")
def readout_json() -> dict:
    return json.loads(READOUT_JSON.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def readout_md() -> str:
    return READOUT_MD.read_text(encoding="utf-8")


def _tracked_and_not_ignored(path: Path) -> None:
    assert path.is_file(), f"{path} is not committed"
    ignored = subprocess.run(["git", "check-ignore", "-q", str(path)], cwd=ROOT).returncode == 0
    assert not ignored, f"{path} is git-ignored"


# --- the verdicts --------------------------------------------------------------------------------
def test_the_verdicts_are_the_sittings_150_rows_byte_for_byte():
    assert sha256_file(VERDICTS) == VERDICTS_SHA256
    assert len(VERDICTS.read_text(encoding="utf-8").splitlines()) == 150


@pytest.mark.parametrize("path", [VERDICTS, POWER, READOUT_JSON, READOUT_MD, MISTAKES])
def test_every_outcome_file_is_committed_and_not_ignored(path):
    _tracked_and_not_ignored(path)


# --- the power check -----------------------------------------------------------------------------
def test_the_committed_power_check_is_what_the_registered_tool_prints_over_the_committed_inputs(
        capsys):
    power.main(["--draw-dir", str(DIR), "--verdicts", str(VERDICTS), "--json"])
    assert POWER.read_text(encoding="utf-8") == capsys.readouterr().out


def test_the_committed_power_check_is_the_pilots_registered_numbers():
    report = json.loads(POWER.read_text(encoding="utf-8"))
    assert (report["n"], report["x"]) == (42, 40)
    assert report["retention"] == pytest.approx(0.9505, abs=5e-5)
    assert report["se_bootstrap"] == pytest.approx(0.0339, abs=5e-5)
    assert report["se_binomial"] == pytest.approx(0.0389, abs=5e-5)
    assert report["p10"] == pytest.approx(0.7294, abs=5e-5)
    assert report["p15"] == pytest.approx(0.9711, abs=5e-5)
    assert report["stop"] is True and report["block_boundary"] is True
    assert (report["answered"], report["drawn"]) == (150, 150)


# --- the readout reproduces ----------------------------------------------------------------------
def _json_text(value) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n"


def test_the_committed_readout_is_what_the_builder_gives_the_committed_inputs(
        look_readout, key, verdicts):
    built = look_readout.build_readout(
        key, {row["id"]: row for row in verdicts}, json.loads(POWER.read_text(encoding="utf-8")))
    assert READOUT_JSON.read_text(encoding="utf-8") == _json_text(built)


def test_the_committed_markdown_is_the_rendering_of_the_committed_readout(
        look_readout, readout_json):
    assert READOUT_MD.read_text(encoding="utf-8") == look_readout.render_markdown(readout_json)


def test_the_script_rebuilds_all_three_committed_files_byte_for_byte(look_readout, tmp_path):
    out, mistakes = tmp_path / "out", tmp_path / "tlog_mistakes.jsonl"
    look_readout.main(["--out-dir", str(out), "--mistakes", str(mistakes)])
    assert (out / "readout.json").read_bytes() == READOUT_JSON.read_bytes()
    assert (out / "readout.md").read_bytes() == READOUT_MD.read_bytes()
    assert mistakes.read_bytes() == MISTAKES.read_bytes()


def test_a_second_run_gives_the_same_bytes(look_readout, tmp_path):
    runs = []
    for name in ("first", "second"):
        out = tmp_path / name
        look_readout.main(["--out-dir", str(out), "--mistakes", str(out / "m.jsonl")])
        runs.append(((out / "readout.json").read_bytes(), (out / "readout.md").read_bytes(),
                     (out / "m.jsonl").read_bytes()))
    assert runs[0] == runs[1]


def test_a_recorded_sitting_time_fills_the_timing_block_from_the_command_line(
        look_readout, tmp_path):
    look_readout.main(["--out-dir", str(tmp_path), "--mistakes", str(tmp_path / "m.jsonl"),
                       "--sitting-minutes", "50"])
    timing = json.loads((tmp_path / "readout.json").read_text(encoding="utf-8"))["timing"]
    assert timing["sitting_minutes"] == 50
    assert timing["seconds_per_snip"] == pytest.approx(20.0)
    assert timing["mistakes_per_owner_hour"] == pytest.approx(43 * 60 / 50)


# --- the readout's numbers, recounted from the raw files -----------------------------------------
def test_the_pilots_counts_are_the_owners_answers(readout_json):
    assert readout_json["answered"] == 150
    headline = readout_json["headline"]
    assert {name: headline[name] for name in
            ("answered", "correct", "mistake", "unclear", "different_text")} == {
        "answered": 130, "correct": 70, "mistake": 43, "unclear": 12, "different_text": 5}
    assert headline["kinds"] == {"letter": 29, "haraka": 7, "shaddah": 3, "skipped": 5, "added": 0}
    assert headline["unclear_rate"]["unclear"] == pytest.approx(12 / 130)
    assert headline["unclear_rate"]["with_different_text"] == pytest.approx(17 / 130)


def test_the_counts_per_stratum_match_a_recount_of_key_and_verdicts(
        readout_json, verdicts, stratum_of):
    seen = Counter((stratum_of[row["id"]], row["verdict"]) for row in verdicts)
    assert set(readout_json["strata"]) == set(HEADLINE_STRATA)
    for stratum, cell in readout_json["strata"].items():
        assert cell["mistake"] == seen[(stratum, "mistake")]
        assert cell["correct"] == seen[(stratum, "correct")]
        assert cell["unclear"] == seen[(stratum, "unclear")]
        assert cell["different_text"] == seen[(stratum, "different text")]
        assert cell["answered"] == sum(
            count for (name, _), count in seen.items() if name == stratum)
    assert {name: cell["mistake"] for name, cell in readout_json["strata"].items()} == {
        CONSONANT: 33, SHADDAH: 6, SKIPPED: 2, TASHKEEL: 1, UNRECORDED: 1}


def test_yield_per_stratum_carries_the_wilson_interval(readout_json):
    for cell in readout_json["strata"].values():
        mistakes, answered = cell["yield"]["mistakes"], cell["yield"]["answered"]
        assert (mistakes, answered) == (cell["mistake"], cell["answered"])
        assert cell["yield"]["rate"] == pytest.approx(mistakes / answered)
        assert cell["yield"]["wilson95"] == pytest.approx(list(wilson_interval(mistakes, answered)))


def test_kinds_per_stratum_sum_to_the_overall_kinds(readout_json):
    total = Counter()
    for cell in readout_json["strata"].values():
        total.update(cell["kinds"])
    assert dict(total) == readout_json["headline"]["kinds"]


def test_none_is_a_zero_of_twenty_miss_bound_outside_the_headline(readout_json):
    assert NONE not in readout_json["strata"]
    assert readout_json["none"]["answered"] == 20 and readout_json["none"]["mistakes"] == 0
    assert readout_json["none"]["wilson95"] == pytest.approx(list(wilson_interval(0, 20)))


def test_haraka_mistakes_are_reported_apart_with_their_label(readout_json):
    haraka = readout_json["headline"]["haraka"]
    assert haraka["mistakes"] == 7 == readout_json["headline"]["kinds"]["haraka"]
    assert sum(haraka["by_stratum"].values()) == 7
    assert "wrong or dropped vowel, not separable from the verdicts" in haraka["label"]


def test_seconds_per_snip_is_not_measured_because_the_page_recorded_no_times(readout_json):
    assert readout_json["timing"] == {
        "sitting_minutes": None, "seconds_per_snip": None, "mistakes_per_owner_hour": None}


# --- the scale-up decision -----------------------------------------------------------------------
def test_the_committed_decision_is_the_power_checks_numbers_and_the_a3_rule(readout_json):
    decision, report = readout_json["decision"], json.loads(POWER.read_text(encoding="utf-8"))
    assert readout_json["power"] == report
    assert (decision["n"], decision["p10"], decision["p15"]) == (42, report["p10"], report["p15"])
    assert decision["stop"] is True
    assert decision["bar"] == 0.85 and decision["minimum_n"] == 30
    assert "amendment 1" in decision["rule"] and "A3" in decision["rule"]
    assert "~60 confirmed mistakes" in decision["replaces"]


def test_the_pilot_stops_at_its_boundary_so_extension_1_is_not_served(readout_json):
    decision = readout_json["decision"]
    assert decision["extension_1_served"] is False and decision["extension_1_needed"] is False
    extension = DIR / "extension_1"
    assert not (extension / "verdicts.jsonl").exists()
    assert not (extension / "snips.jsonl").exists()


def test_minus_10_fails_minus_15_passes_and_no_freeze_is_performed(readout_json):
    decision = readout_json["decision"]
    assert decision["check_10_passes"] is False and decision["check_15_passes"] is True
    assert decision["g1_margin_pts"] == 15
    assert decision["freeze_performed"] is False


# --- the markdown says it -------------------------------------------------------------------------
def _shows(text: str, value: float, digits: int = 4) -> bool:
    return f"{value:.{digits}f}" in text


def test_the_markdown_gives_the_power_numbers_and_the_two_margin_checks(readout_md, readout_json):
    for name in ("p10", "p15"):
        assert _shows(readout_md, readout_json["power"][name])
    assert re.search(r"[-−]10[^\n]*fail", readout_md, re.IGNORECASE)
    assert re.search(r"[-−]15[^\n]*pass", readout_md, re.IGNORECASE)
    assert "0.85" in readout_md


def test_the_markdown_records_the_rule_that_replaces_the_60_target_and_the_unserved_extension(
        readout_md):
    assert "amendment 1" in readout_md.lower() and "A3" in readout_md
    assert "~60" in readout_md
    assert re.search(r"extension_1[^\n]*not served", readout_md, re.IGNORECASE)


def test_the_markdown_says_the_freeze_takes_minus_15_and_is_not_done_here(readout_md):
    assert re.search(r"freeze[^\n]*[-−]15|[-−]15[^\n]*freeze", readout_md, re.IGNORECASE)
    assert re.search(r"(not|never)[^\n]*(perform|claim|do)[^\n]*freeze"
                     r"|freeze[^\n]*(is not|not) (performed|done|claimed)",
                     readout_md, re.IGNORECASE)


def test_the_markdown_reports_each_stratum_and_the_unmeasured_time(readout_md):
    for stratum in HEADLINE_STRATA:
        assert stratum.split(":")[1] in readout_md
    assert "not measured" in readout_md
    assert "not separable from the verdicts" in readout_md


def test_the_markdown_gives_the_none_miss_bound_apart_from_the_headline(readout_md, readout_json):
    upper = readout_json["none"]["wilson95"][1]
    assert _shows(readout_md, upper) or _shows(readout_md, 100 * upper, 1)
    assert re.search(r"\bnone\b[^\n]*(miss bound|outside the headline)"
                     r"|(miss bound|outside the headline)[^\n]*\bnone\b",
                     readout_md, re.IGNORECASE)


# --- the dataset rows ----------------------------------------------------------------------------
def test_tlog_mistakes_holds_one_row_per_confirmed_mistake_sorted_by_id(verdicts):
    rows = read_jsonl(MISTAKES)
    expected = sorted(row["id"] for row in verdicts if row["verdict"] == "mistake")
    assert len(rows) == 43
    assert [row["id"] for row in rows] == expected


def test_the_committed_rows_are_what_the_builder_gives_the_committed_inputs(
        look_readout, key, verdicts):
    by_id = {row["id"]: row for row in verdicts}
    rows = look_readout.tlog_mistake_rows(
        key, by_id, read_jsonl(DIR / "worklist.jsonl"), read_jsonl(DIR / "snips.jsonl"))
    text = "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows)
    assert MISTAKES.read_text(encoding="utf-8") == text


def test_each_row_agrees_with_its_verdict_key_and_worklist_row(
        key, verdicts, stratum_of):
    by_id = {row["id"]: row for row in verdicts}
    worklist = {row["id"]: row for row in read_jsonl(DIR / "worklist.jsonl")}
    group = {row["id"]: row["group_key"] for row in key}
    for row in read_jsonl(MISTAKES):
        owner, clip = by_id[row["id"]], worklist[row["id"]]
        assert row["verdict"] == "mistake" and row["kinds"] == owner["kinds"]
        assert row["whole_played"] == owner["whole_played"]
        assert row["stratum"] == stratum_of[row["id"]] != NONE
        assert row["group_key"] == group[row["id"]]
        assert (row["audio_path"], row["audio_sha256"]) == (
            clip["audio_filename"], clip["audio_sha256"])
        assert (row["split"], row["shard_file"], row["row"]) == (
            clip["split"], clip["shard_file"], clip["row"])
        assert f"{row['surah']}:{row['ayah']}" == clip["surah_ayah"]
        assert row["word_index"] == clip["word_index"]
        assert row["license"] == "CC-BY-4.0"
        assert re.fullmatch(r"[0-9a-f]{40}", row["dataset_revision"])
        assert 0 <= row["start_sample"] < row["end_sample"] <= clip["end_sample"]


def test_the_rows_hold_no_note_weight_or_model_grade():
    banned = {"note", "weight", "pi", "base", "h448", "sub_reason"}
    for row in read_jsonl(MISTAKES):
        assert not banned & set(row)
