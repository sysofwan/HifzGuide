"""G1 and the two cells reported beside it: TASHKEEL_CELL and NONE_STRATUM (#348, PR 3a), written
before the code.

Locked: later turns may add tests but never weaken or rewrite these.

Contract this file pins (``verdict_readout.run(run_dir)["rows"][id]["value"]``, with ``sites.json``)
---------------------------------------------------------------------------------------------------
Inputs: the frozen ``look_mistake_key`` (``id``, ``stratum``, ``key``, ``word``, ``weight``) and
``look_mistake_verdicts`` (``id``, ``verdict``: ``mistake`` / ``correct`` / ``unclear``), read
sha-bound from the checkout, and the ``look_words`` site files (the model's strict grade of the
key's ``(key, word)``, own flag setting; ``margin`` is the dial margin).

* **G1** (prereg §5.2, A3). HT catch retention over G1's cells (``freeze.g1.cells``: the strata
  ``base_flagged:consonant``, ``:shaddah``, ``:skipped``, ``:unrecorded``): Σ weight·mistake·caught
  ÷ Σ weight·mistake over the ANSWERED key rows, a mistake being ``verdict == "mistake"``; caught =
  graded and flagged (an ungraded word is not caught); a dial row also needs ``margin > tau``.
  Candidate − h448 (h448 undialed) in POINTS, on ONE ``UnitDraw`` whose cells are the key strata
  and whose units are the answered key ids (any verdict). ``candidates[arm]`` =
  ``{point, lower, upper, margin_pts, verdict}`` with the record's ``g1.margin_pts`` and ``pass``
  iff lower ≥ margin_pts. ``dial[model][str(tau)]`` for h448, control and labels_sukun likewise
  (``verdict`` too). ``models[model]`` = ``{retention_pts, mistakes, caught}`` undialed over the
  G1 cells.
* **TASHKEEL_CELL**: the same statistic on ``base_flagged:tashkeel`` alone, same draw:
  ``candidates[arm]`` = ``{point, lower, upper}`` and ``models[model]`` =
  ``{answered, mistakes, caught}``. **NONE_STRATUM**: ``models[model]`` = the same counts on the
  ``none`` stratum (a miss bound: nothing weighted, nothing compared). Neither has a verdict.
* Neither the tashkeel nor the ``none`` words move G1. A key row with no verdict moves nothing.
* A key ``(key, word)`` missing from a model's ``look_words`` is a ``ValueError`` naming
  ``look_words``; a verdict id outside the key is one naming ``verdict``.
"""

from __future__ import annotations

import pytest

from training import verdict_readout_site_fixtures as sfx
from training import verdict_readout_site_oracle as so

DATA = sfx.Data()
KEY = sfx.look_key()
VERDICTS = {row["id"]: row["verdict"] for row in sfx.look_verdicts()}
CELLS = so.answered_cells(KEY, VERDICTS)
WORDS = {m: {(r["key"], r["word"]): r for r in DATA.rows("look_words", m)} for m in sfx.MODELS}
MARGIN = sfx.record(DATA)["g1"]["margin_pts"]
TASHKEEL = ("base_flagged:tashkeel",)


@pytest.fixture(scope="module")
def readout(tmp_path_factory):
    return sfx.readout(tmp_path_factory.mktemp("look"))


def close(got, expected):
    assert got["point"] == pytest.approx(expected[0], abs=1e-9)
    assert got["lower"] == pytest.approx(expected[1], abs=1e-9)
    assert got["upper"] == pytest.approx(expected[2], abs=1e-9)


def diff(model, strata=sfx.G1_CELLS, tau=None):
    return so.retention_difference(KEY, VERDICTS, CELLS, strata, WORDS[model], WORDS["h448"], tau)


@pytest.mark.parametrize("arm", sfx.ARMS)
def test_g1_is_the_ht_retention_difference_on_one_within_cell_draw(readout, arm):
    got = readout["rows"]["G1"]["value"]["candidates"][arm]
    close(got, diff(arm))
    assert got["margin_pts"] == MARGIN
    assert got["verdict"] == ("pass" if got["lower"] >= MARGIN else "fail")


def test_the_arms_split_on_the_bar(readout):
    verdicts = readout["verdicts"]
    assert verdicts["control"]["G1"] == "pass"
    assert verdicts["labels_sukun"]["G1"] == "fail"


@pytest.mark.parametrize("model", sfx.DIAL_MODELS)
@pytest.mark.parametrize("tau", sfx.TAUS)
def test_the_dial_rows_keep_only_flags_above_tau_against_h448_undialed(readout, model, tau):
    got = readout["rows"]["G1"]["value"]["dial"][model][str(tau)]
    close(got, diff(model, tau=tau))
    assert got["verdict"] == ("pass" if got["lower"] >= MARGIN else "fail")


def test_g1_can_only_worsen_with_tau(readout):
    dial = readout["rows"]["G1"]["value"]["dial"]
    for model in sfx.DIAL_MODELS:
        points = [dial[model][str(tau)]["point"] for tau in sfx.TAUS]
        assert points == sorted(points, reverse=True)
    assert {dial["control"][str(tau)]["verdict"] for tau in sfx.TAUS} == {"pass", "fail"}


@pytest.mark.parametrize("model", sfx.MODELS)
def test_each_models_own_retention_counts_mistakes_and_catches(readout, model):
    got = readout["rows"]["G1"]["value"]["models"][model]
    num, den = so.retention_terms(KEY, VERDICTS, WORDS[model], sfx.G1_CELLS)
    assert got["retention_pts"] == pytest.approx(100 * sum(num.values()) / sum(den.values()))
    mistakes = [i for i, weight in den.items() if weight > 0]
    assert got["mistakes"] == len(mistakes)
    assert got["caught"] == sum(1 for i in mistakes if num[i] > 0)


def test_an_ungraded_word_is_not_caught_and_is_still_a_mistake(tmp_path):
    graded_flagged = next(
        row for row in KEY if row["stratum"] == "base_flagged:consonant"
        and VERDICTS.get(row["id"]) == "mistake"
        and WORDS["control"][(row["key"], row["word"])]["graded"]
        and WORDS["control"][(row["key"], row["word"])]["flagged"])

    def drop_grade(files):
        from training import verdict_sites

        for entry in files[verdict_sites.SiteKey("look_words", "control", "")].rows:
            if (entry["key"], entry["word"]) == (graded_flagged["key"], graded_flagged["word"]):
                entry["graded"] = False

    out = sfx.readout(tmp_path, files_edit=drop_grade)
    words = {k: dict(v) for k, v in WORDS["control"].items()}
    words[(graded_flagged["key"], graded_flagged["word"])]["graded"] = False
    expected = so.retention_difference(KEY, VERDICTS, CELLS, sfx.G1_CELLS, words, WORDS["h448"])
    close(out["rows"]["G1"]["value"]["candidates"]["control"], expected)
    assert out["rows"]["G1"]["value"]["models"]["control"]["mistakes"] == \
        readout_mistakes("control")


def readout_mistakes(model):
    _, den = so.retention_terms(KEY, VERDICTS, WORDS[model], sfx.G1_CELLS)
    return sum(1 for weight in den.values() if weight > 0)


def test_the_tashkeel_cell_is_reported_beside_g1_and_never_inside_it(readout, tmp_path):
    cell = readout["rows"]["TASHKEEL_CELL"]
    assert cell["status"] == "computed" and cell["role"] == "reported"
    for arm in sfx.ARMS:
        close(cell["value"]["candidates"][arm], diff(arm, TASHKEEL))
        assert "verdict" not in cell["value"]["candidates"][arm]
    for model in sfx.MODELS:
        answered = [r for r in KEY if r["stratum"] in TASHKEEL and r["id"] in VERDICTS]
        mistakes = [r for r in answered if VERDICTS[r["id"]] == "mistake"]
        assert cell["value"]["models"][model] == {
            "answered": len(answered), "mistakes": len(mistakes),
            "caught": sum(1 for r in mistakes if so.caught(WORDS[model][(r["key"], r["word"])]))}

    tashkeel_keys = {(r["key"], r["word"]) for r in KEY if r["stratum"] in TASHKEEL}

    def flip(files):
        from training import verdict_sites

        for entry in files[verdict_sites.SiteKey("look_words", "labels_sukun", "")].rows:
            if (entry["key"], entry["word"]) in tashkeel_keys:
                entry["flagged"] = not entry["flagged"]

    moved = sfx.readout(tmp_path, files_edit=flip)
    assert moved["rows"]["G1"]["value"] == readout["rows"]["G1"]["value"]
    assert moved["rows"]["TASHKEEL_CELL"]["value"] != cell["value"]


def test_the_none_stratum_is_a_miss_bound_with_counts_only(readout):
    row = readout["rows"]["NONE_STRATUM"]
    assert row["status"] == "computed" and row["role"] == "reported"
    answered = [r for r in KEY if r["stratum"] == "none" and r["id"] in VERDICTS]
    mistakes = [r for r in answered if VERDICTS[r["id"]] == "mistake"]
    for model in sfx.MODELS:
        assert row["value"]["models"][model] == {
            "answered": len(answered), "mistakes": len(mistakes),
            "caught": sum(1 for r in mistakes if so.caught(WORDS[model][(r["key"], r["word"])]))}
    assert "candidates" not in row["value"]


def test_an_unanswered_key_row_moves_nothing(readout, tmp_path):
    unanswered = {(r["key"], r["word"]) for r in KEY if r["id"] not in VERDICTS}
    assert unanswered

    def flip(files):
        from training import verdict_sites

        for model in ("h448", "control"):
            for entry in files[verdict_sites.SiteKey("look_words", model, "")].rows:
                if (entry["key"], entry["word"]) in unanswered:
                    entry["flagged"] = not entry["flagged"]

    out = sfx.readout(tmp_path, files_edit=flip)
    for row_id in ("G1", "TASHKEEL_CELL", "NONE_STRATUM"):
        assert out["rows"][row_id]["value"] == readout["rows"][row_id]["value"]


def test_a_key_word_missing_from_a_models_look_words_is_refused(tmp_path):
    def drop(files):
        from training import verdict_sites

        files[verdict_sites.SiteKey("look_words", "h448", "")].rows.pop(0)

    with pytest.raises(ValueError, match="look_words"):
        sfx.readout(tmp_path, files_edit=drop)


def test_a_verdict_for_an_id_outside_the_key_is_refused(tmp_path):
    def stray(inputs):
        inputs["look_mistake_verdicts"] += (
            b'{"id": "zz99", "kinds": [], "note": "", "sub_reason": null, '
            b'"verdict": "mistake", "whole_played": false}\n')

    with pytest.raises(ValueError, match="verdict"):
        sfx.readout(tmp_path, input_edit=stray)
