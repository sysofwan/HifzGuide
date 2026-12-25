"""Self-check r1 findings for the verdict readout (#348, PR 2).

Covers the graded-only own rates (S1.1), all-model reported rates (S1.2), H1 per 1,000 graded
words (S1.3), null undefined points with fail/inconclusive verdicts (S1.4), and the cross-file
invariant row fields in ``verdict_grades.read_run``.
"""

from __future__ import annotations

import math

import pytest

from training import verdict_grades
from training import verdict_readout_fixtures as fx
from training import verdict_readout_oracle as o

CONFIRM = fx.CONFIRM_1
ROWS = fx.all_rows()
REC = fx.record()
RECORD_SHA = "ab" * 32


def ship_rows(model):
    return o.gating(ROWS[(CONFIRM, model, "strict", fx.SHIP_FLAG[model], "checks")])


def drop_rows(model, scoring="strict"):
    stream = "checks_sukun_stripped" if model == "labels_sukun" else "checks"
    return o.gating(ROWS[(CONFIRM, model, scoring, "off", stream)])


def graded_rate(rows, event, denominator, scale=1000.0):
    graded = [row for row in rows if row["graded"]]
    total = sum(denominator(row) for row in graded)
    if total == 0:
        return None
    return scale * sum(event(row) for row in graded) / total


def commits(row):
    return o.drop_slots(row) - o.drops(row)


def net(row):
    return o.swaps(row) + o.drops(row)


def assert_no_nan(value):
    if isinstance(value, float):
        assert not math.isnan(value)
    elif isinstance(value, dict):
        for item in value.values():
            assert_no_nan(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            assert_no_nan(item)


@pytest.fixture(scope="module")
def readout(tmp_path_factory):
    return fx.readout(tmp_path_factory.mktemp("findings"))


@pytest.mark.parametrize("model", fx.MODELS)
def test_g8_g9_and_h5_report_each_models_graded_only_rate(readout, model):
    rows = ship_rows(model)
    for row_id, event, denominator in (
        ("G8", o.tah_to_qaf, o.has_tah),
        ("G9", o.swaps, o.slots),
        ("H5", o.tah_to_qaf, o.has_tah),
    ):
        got = readout["rows"][row_id]["value"]["models"][model]
        assert got["graded"] == sum(row["graded"] for row in rows)
        assert got["rate_per_1000"] == pytest.approx(
            graded_rate(rows, event, denominator)
        )


@pytest.mark.parametrize("model", fx.MODELS)
def test_g3_and_h4_report_each_models_graded_only_own_rates(readout, model):
    dropped = drop_rows(model)
    g3 = readout["rows"]["G3"]["value"]["models"][model]
    assert g3["graded"] == sum(row["graded"] for row in dropped)
    assert g3["commit_rate_pts"] == pytest.approx(
        graded_rate(dropped, commits, o.drop_slots, scale=100.0)
    )

    ship = ship_rows(model)
    h4 = readout["rows"]["H4"]["value"]["models"][model]
    assert h4["graded"] == sum(row["graded"] for row in ship)
    assert h4["wrong_vowel_per_1000"] == pytest.approx(
        graded_rate(ship, o.swaps, o.slots)
    )
    assert h4["net_per_1000"] == pytest.approx(
        graded_rate(dropped, net, o.slots)
    )


def test_h1_per_1000_words_is_computed_for_every_model(readout):
    row = readout["rows"]["H1_PER_1000_WORDS"]
    assert row["status"] == "computed"
    assert row["role"] == "reported"
    for model in fx.MODELS:
        rows = ship_rows(model)
        flags = sum(1 for r in rows if r["graded"] and r["flagged"])
        graded = sum(1 for r in rows if r["graded"])
        got = row["value"]["models"][model]
        assert got["flags"] == flags
        assert got["graded"] == graded
        assert got["per_1000"] == pytest.approx(1000.0 * flags / graded)


# --- undefined points --------------------------------------------------------------------------


def _clear_tah(rows):
    for key, file_rows in rows.items():
        if key[0] == CONFIRM:
            for row in file_rows:
                row["letters"] = {"ب": 1}
                row["pairs"] = []


def _zero_slots(rows):
    for key, file_rows in rows.items():
        if key[0] == CONFIRM:
            for row in file_rows:
                row["slots"] = {mark: 0 for mark in ("fatha", "damma", "kasra")}
                row["drop_slots"] = {mark: 0 for mark in ("fatha", "damma", "kasra")}


def _no_h448_flags(rows):
    for key, file_rows in rows.items():
        if key[0] == CONFIRM and key[1] == "h448":
            for row in file_rows:
                row["flagged"] = False


def test_an_undefined_g8_point_is_null_fails_and_makes_h5_inconclusive(tmp_path):
    out = fx.readout(tmp_path, edit=_clear_tah)
    assert_no_nan(out)
    for arm in fx.ARMS:
        g8 = out["rows"]["G8"]["value"]["candidates"][arm]
        assert g8["point"] is None
        assert g8["verdict"] == "fail"
        assert out["verdicts"][arm]["G8"] == "fail"
        h5 = out["rows"]["H5"]["value"]["candidates"][arm]
        assert h5["point"] is None
        assert h5["outcome"] == "inconclusive"
        assert "H5" not in out["verdicts"][arm]
    for model in fx.MODELS:
        assert out["rows"]["G8"]["value"]["models"][model]["rate_per_1000"] is None
        assert out["rows"]["H5"]["value"]["models"][model]["rate_per_1000"] is None


def test_an_undefined_slot_point_is_null_fails_and_makes_h4_inconclusive(tmp_path):
    out = fx.readout(tmp_path, edit=_zero_slots)
    assert_no_nan(out)
    for arm in fx.ARMS:
        for row_id in ("G9", "G3"):
            got = out["rows"][row_id]["value"]["candidates"][arm]
            assert got["point"] is None
            assert got["verdict"] == "fail"
            assert out["verdicts"][arm][row_id] == "fail"
        h4 = out["rows"]["H4"]["value"]["candidates"][arm]
        assert h4["wrong_vowel"]["point"] is None
        assert h4["net"]["point"] is None
        assert h4["outcome"] == "inconclusive"
        assert h4["gap_closed"]["point"] is None
        assert h4["gap_closed"]["reason"].strip()
        assert "H4" not in out["verdicts"][arm]
    for model in fx.MODELS:
        assert out["rows"]["G3"]["value"]["models"][model]["commit_rate_pts"] is None
        assert out["rows"]["H4"]["value"]["models"][model]["wrong_vowel_per_1000"] is None
        assert out["rows"]["H4"]["value"]["models"][model]["net_per_1000"] is None


def test_an_undefined_h1_denominator_is_null_and_fails(tmp_path):
    out = fx.readout(tmp_path, edit=_no_h448_flags)
    assert_no_nan(out)
    for arm in fx.ARMS:
        h1 = out["rows"]["H1"]["value"]["candidates"][arm]
        assert h1["point"] is None
        assert h1["verdict"] == "fail"
        assert out["verdicts"][arm]["H1"] == "fail"


# --- cross-file invariant row fields -----------------------------------------------------------


def _write_and_read(tmp_path, edit):
    directory = fx.write(tmp_path / "run", REC, RECORD_SHA, edit=edit)
    return verdict_grades.read_run(directory, REC, RECORD_SHA)


def _change_one_row(field, value_factory):
    def edit(rows):
        row = rows[(CONFIRM, "base", "strict", "off", "checks")][0]
        row[field] = value_factory(row[field])
    return edit


@pytest.mark.parametrize("field,value_factory", [
    ("cluster", lambda _: 99),
    ("gating", lambda value: not value),
    ("letters", lambda _: {"ز": 1}),
])
def test_read_run_refuses_files_that_disagree_on_an_invariant_field(
        tmp_path, field, value_factory):
    with pytest.raises(ValueError, match=field):
        _write_and_read(tmp_path, _change_one_row(field, value_factory))


def test_read_run_allows_slot_outcomes_to_differ_between_gradings(tmp_path):
    def edit(rows):
        row = rows[(CONFIRM, "base", "strict", "off", "checks")][0]
        row["slots"] = {"fatha": 9, "damma": 9, "kasra": 9}
        row["drop_slots"] = {"fatha": 8, "damma": 8, "kasra": 8}

    run = _write_and_read(tmp_path, edit)
    rows = run.rows((CONFIRM, "base", "strict", "off", "checks"))
    assert rows[0]["slots"] == {"fatha": 9, "damma": 9, "kasra": 9}
    assert verdict_grades.INVARIANT_FIELDS == ("cluster", "gating", "letters")
