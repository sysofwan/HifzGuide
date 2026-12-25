"""Reviewer r2 findings for the verdict readout (#348, PR 2).

R2.1: the grade boundary enforces the producer's finite numeric margin contract in both
``verdict_grades.write_run`` and ``verdict_grades.read_run``, and refuses nonstandard JSON
numbers even when a malformed file's digest matches its header.

R2.2: G3, G8 and G9 carry the h448 self-comparison (dialled h448 vs undialed h448) for every
frozen τ, evaluated once on the same set draw with the arm guards' denominator, adverse-endpoint
and demotion logic, defined and undefined.
"""

from __future__ import annotations

import gzip
import hashlib
import json

import pytest

from training import verdict_grades
from training import verdict_readout_fixtures as fx
from training import verdict_readout_oracle as o

CONFIRM = fx.CONFIRM_1
KEY = (CONFIRM, "control", "strict", "off", "checks")
REC = fx.record()
RECORD_SHA = "ab" * 32
BAD_MARGINS = [None, "0.5", True, float("nan"), float("inf"), float("-inf")]


# --- R2.1: the margin contract at the grade boundary ------------------------------------------


@pytest.mark.parametrize("value", BAD_MARGINS, ids=["null", "string", "bool", "nan", "inf", "-inf"])
def test_write_run_refuses_a_margin_that_is_not_the_producers_finite_number(tmp_path, value):
    def edit(rows):
        rows[KEY][0]["margin"] = value

    with pytest.raises(ValueError, match="margin"):
        fx.write(tmp_path / "run", REC, RECORD_SHA, edit=edit)


def test_write_run_refuses_a_nonstandard_json_number_outside_the_margin(tmp_path):
    def edit(rows):
        rows[KEY][0]["letters"]["ب"] = float("nan")

    with pytest.raises(ValueError, match="JSON"):
        fx.write(tmp_path / "run", REC, RECORD_SHA, edit=edit)


def _rewrite_with_matching_digest(tmp_path, mutate):
    directory = fx.write(tmp_path / "run", REC, RECORD_SHA)
    header = json.loads((directory / "run.json").read_text(encoding="utf-8"))
    entry = next(
        item for item in header["files"]
        if (item["set"], item["model"], item["scoring"], item["flag"], item["stream"]) == KEY
    )
    path = directory / entry["path"]
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle]
    mutate(rows)
    body = "".join(
        json.dumps(row, ensure_ascii=False, allow_nan=True) + "\n" for row in rows
    )
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        handle.write(body)
    entry["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    (directory / "run.json").write_text(
        json.dumps(header, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return directory


@pytest.mark.parametrize("value", BAD_MARGINS, ids=["null", "string", "bool", "nan", "inf", "-inf"])
def test_read_run_refuses_a_malformed_margin_even_with_a_matching_digest(tmp_path, value):
    def mutate(rows):
        rows[0]["margin"] = value

    directory = _rewrite_with_matching_digest(tmp_path, mutate)
    with pytest.raises(ValueError, match="margin|nonstandard"):
        verdict_grades.read_run(directory, REC, RECORD_SHA)


def test_read_run_refuses_a_nan_literal_in_a_file_with_a_matching_digest(tmp_path):
    def mutate(rows):
        rows[0]["margin"] = float("nan")

    directory = _rewrite_with_matching_digest(tmp_path, mutate)
    with pytest.raises(ValueError, match="nonstandard"):
        verdict_grades.read_run(directory, REC, RECORD_SHA)


# --- R2.2: the h448 dial-only fallback on the invariant guards --------------------------------


def _drop_view(model):
    stream = "checks_sukun_stripped" if model == "labels_sukun" else "checks"
    rows = fx.all_rows()[(CONFIRM, model, "strict", "off", stream)]
    return o.gating(rows)


def _ship_view(model):
    rows = fx.all_rows()[(CONFIRM, model, "strict", fx.SHIP_FLAG[model], "checks")]
    return o.gating(rows)


def _commits(row):
    return o.drop_slots(row) - o.drops(row)


@pytest.fixture(scope="module")
def readout(tmp_path_factory):
    return fx.readout(tmp_path_factory.mktemp("r2"))


def _h448_dial(out, row_id):
    return out["rows"][row_id]["value"]["h448_dial"]


def test_h448_fallback_is_defined_and_passes_on_the_arm_draw(readout):
    h448 = _ship_view("h448")
    universe = o.universe_of(h448)
    expected = {
        "G9": o.paired_rate_difference(
            universe, o.both_graded(h448, h448), o.swaps, o.slots
        ),
        "G8": o.paired_rate_difference(
            universe, o.both_graded(h448, h448), o.tah_to_qaf, o.has_tah
        ),
    }
    h448_drop = _drop_view("h448")
    expected["G3"] = o.paired_rate_difference(
        universe, o.both_graded(h448_drop, h448_drop), _commits, o.drop_slots, scale=100.0
    )
    for row_id in ("G3", "G8", "G9"):
        entries = _h448_dial(readout, row_id)
        assert set(entries) == {str(tau) for tau in fx.TAUS}
        for tau in fx.TAUS:
            got = entries[str(tau)]
            assert (got["point"], got["lower"], got["upper"]) == pytest.approx(
                expected[row_id], rel=1e-9
            )
            assert got["verdict"] == "pass"
        assert all(entries[str(tau)] == entries[str(fx.TAUS[0])] for tau in fx.TAUS)


def test_h448_fallback_carries_the_record_margin_and_demotion(readout):
    assert _h448_dial(readout, "G3")["2"]["margin_pts"] == pytest.approx(5.0)
    for row_id in ("G8", "G9"):
        entry = _h448_dial(readout, row_id)["2"]
        assert entry["margin"] == 5.0 and entry["demoted"] is False


def test_a_demoted_hurdle_reports_the_h448_fallback_as_reported(tmp_path):
    from training import freeze_fixtures as ff

    demoted = ff.hurdle(se_confirm_1=5.0 / 3.6, h448_look_rate=1.0, discordant=100,
                        demoted=True, demotion_reason="its margin exceeds h448's own rate")
    out = fx.readout(tmp_path, rec=fx.record(g9=demoted))
    for tau in fx.TAUS:
        got = _h448_dial(out, "G9")[str(tau)]
        assert got["demoted"] is True
        assert got["verdict"] == "reported"


def _no_h448_slots(rows):
    for key, file_rows in rows.items():
        if key[0] == CONFIRM and key[1] == "h448":
            for row in file_rows:
                row["slots"] = dict.fromkeys(o.HARAKAS, 0)
                row["drop_slots"] = dict.fromkeys(o.HARAKAS, 0)
                row["swaps"] = []
                row["drops"] = []


def test_h448_fallback_is_undefined_and_fails_when_h448_has_no_eligible_slots(tmp_path):
    out = fx.readout(tmp_path, edit=_no_h448_slots)
    for row_id in ("G3", "G9"):
        entries = _h448_dial(out, row_id)
        assert set(entries) == {str(tau) for tau in fx.TAUS}
        for tau in fx.TAUS:
            got = entries[str(tau)]
            assert got["point"] is None
            assert (got["lower"], got["upper"]) == (None, None)
            assert (got["lower_status"], got["upper_status"]) == ("unbounded", "unbounded")
            assert got["verdict"] == "fail"


def test_h448_fallback_is_undefined_and_fails_when_no_word_has_a_tah(tmp_path):
    def no_tah(rows):
        for key, file_rows in rows.items():
            if key[0] == CONFIRM:
                for row in file_rows:
                    row["letters"] = {"ب": 1}
                    row["pairs"] = []

    out = fx.readout(tmp_path, edit=no_tah)
    for tau in fx.TAUS:
        got = _h448_dial(out, "G8")[str(tau)]
        assert got["point"] is None
        assert (got["lower_status"], got["upper_status"]) == ("unbounded", "unbounded")
        assert got["verdict"] == "fail"
