"""Muraja 18d300b4's sukun grading, through the harness built from it, flag on (#347).

``muraja_harness/sukun_parity_fixtures.json`` records one case per cell of the architect's
ruling that Muraja's own ``SukunGradingTests`` pin (2:80, and 112:3 for the ڇ reference), under
strict, balanced and lenient with ``model_hears_sukun`` on. The cells are the acceptance
criteria of #347: heard sukun at a sukun site, no reference mark and a heard sukun (no error),
an empty slot (not graded), ڇ as sukun evidence, and the و ا ء ي exemption with lenient's
forgiveness unchanged. The old flag-off cases replay at this harness unchanged.

Skipped where the 18d300b4 harness is not built (``bash muraja_harness/build.sh <sha>``). The
change is not done until these run: report their pass counts, with zero skips."""

from __future__ import annotations

import json

import pytest

from muraja_harness.make_parity_fixtures import (
    CASES,
    FIXTURES_PATH,
    SUKUN_CASES,
    SUKUN_FIXTURES_PATH,
    request,
)
from training.muraja_policy import SUKUN_COMMIT, Harness

HARNESS = Harness.locate(commit=SUKUN_COMMIT)
pytestmark = pytest.mark.skipif(HARNESS is None, reason="the Muraja harness at the sukun pin is not built here")
SUKUN_FIXTURES = json.loads(SUKUN_FIXTURES_PATH.read_text(encoding="utf-8"))
FLAG_OFF_FIXTURES = json.loads(FIXTURES_PATH.read_text(encoding="utf-8"))

FATHA, KASRA, SUKUN = "َ", "ِ", "ْ"
CORRECT, TASHKEEL = "correct", "tashkeelError"
MODES = ("strict", "balanced", "lenient")
#: (surah, ayah, word, heard) as the case records them; the heard word replaces the reference's.
#: Muraja's SukunGradingTests cells, by name.
CELLS = {
    "sukun_empty_slot": (2, 80, 3, "تمَسسَنَ"),
    "sukun_every_slot_empty": (2, 80, 14, "يخلف"),
    "sukun_heard_on_haraka_slot": (2, 80, 3, "تْمَسسَنَ"),
    "sukun_qalqala_on_haraka_slot": (2, 80, 3, "تڇمَسسَنَ"),
    "sukun_heard_on_every_slot": (2, 80, 14, "يْخْلْفْ"),
    "sukun_site_heard_empty": (2, 80, 9, "ءَتتَخَذتُم"),
    "sukun_site_heard_sukun": (2, 80, 9, "ءَتتَخَذْتُمْ"),
    "sukun_site_heard_qalqala": (2, 80, 9, "ءَتتَخَذڇتُم"),
    "sukun_site_heard_haraka": (2, 80, 9, "ءَتتَخَذَتُم"),
    "sukun_no_ref_mark_heard_sukun": (2, 80, 10, "عِںںںْدَ"),
    "sukun_no_ref_mark_heard_haraka": (2, 80, 10, "عِںںںَدَ"),
    "sukun_exempt_waw_bare": (2, 80, 1, "وقَاالُۥۥ"),
    "sukun_exempt_waw_sukun": (2, 80, 1, "وْقَاالُۥۥ"),
    "sukun_exempt_hamza_bare": (2, 80, 6, "ءييَاامَ"),
    "sukun_exempt_hamza_sukun": (2, 80, 6, "ءْييَاامَ"),
    "sukun_ref_qalqala_heard_haraka": (112, 3, 2, "يَلِدَ"),
    "sukun_ref_qalqala_heard_empty": (112, 3, 2, "يَلِد"),
    "sukun_ref_qalqala_heard_sukun": (112, 3, 2, "يَلِدْ"),
    "sukun_ref_qalqala_heard_qalqala": (112, 3, 2, "يَلِدڇ"),
}

#: What each mode keeps for the case's word: its quality and its tashkeel errors as (expected,
#: heard). A mode that forgives keeps ``correct`` and no errors.
NOT_GRADED = {m: (CORRECT, []) for m in MODES}
#: A heard ڇ is graded as the sukun it makes audible; Muraja's test pins only what was expected.
ANY = object()


def _flagged(errors, lenient=(CORRECT, [])):
    return {"strict": (TASHKEEL, errors), "balanced": (TASHKEEL, errors), "lenient": lenient}


GRADES = {
    "sukun_empty_slot": NOT_GRADED,
    "sukun_every_slot_empty": NOT_GRADED,
    "sukun_heard_on_haraka_slot": _flagged([(FATHA, SUKUN)]),
    "sukun_qalqala_on_haraka_slot": _flagged([(FATHA, ANY)]),
    "sukun_heard_on_every_slot": _flagged([(KASRA, SUKUN), (FATHA, SUKUN)]),
    "sukun_site_heard_empty": NOT_GRADED,
    "sukun_site_heard_sukun": NOT_GRADED,
    "sukun_site_heard_qalqala": NOT_GRADED,
    "sukun_site_heard_haraka": _flagged([(SUKUN, FATHA)], lenient=(TASHKEEL, [(SUKUN, FATHA)])),
    "sukun_no_ref_mark_heard_sukun": NOT_GRADED,
    "sukun_no_ref_mark_heard_haraka": _flagged([(None, FATHA)], lenient=(TASHKEEL, [(None, FATHA)])),
    "sukun_exempt_waw_bare": NOT_GRADED,
    "sukun_exempt_waw_sukun": NOT_GRADED,
    "sukun_exempt_hamza_bare": NOT_GRADED,
    "sukun_exempt_hamza_sukun": NOT_GRADED,
    "sukun_ref_qalqala_heard_haraka": _flagged([(SUKUN, FATHA)], lenient=(TASHKEEL, [(SUKUN, FATHA)])),
    "sukun_ref_qalqala_heard_empty": NOT_GRADED,
    "sukun_ref_qalqala_heard_sukun": NOT_GRADED,
    "sukun_ref_qalqala_heard_qalqala": NOT_GRADED,
}


def _rounded(value):
    if isinstance(value, float):
        return round(value, 9)
    if isinstance(value, dict):
        return {k: _rounded(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_rounded(v) for v in value]
    return value


def _kept(case: dict, scoring: str) -> dict:
    result = next(r for r in case["expected"] if r["scoring"] == scoring)
    (word,) = case["report_words"]
    return next(s for s in result["final"] if s["word"] == word)


def test_the_cases_are_the_cells_of_the_ruling():
    assert [c["case"] for c in SUKUN_CASES] == list(CELLS) == list(GRADES)


@pytest.mark.parametrize("case", SUKUN_CASES, ids=lambda c: c["case"])
def test_each_case_asks_for_its_cell_with_the_flag_on(case):
    surah, ayah, word, heard = CELLS[case["case"]]
    assert (case["surah"], case["ayah"], case["report_words"], case["heard"]) == (surah, ayah, [word], heard)
    asked = request(case)
    assert (asked["surah"], asked["ayah"]) == (surah, ayah)
    assert [s["name"] for s in asked["scorings"]] == list(MODES)
    assert [s["mode"] for s in asked["scorings"]] == list(MODES)
    assert all(s["model_hears_sukun"] is True for s in asked["scorings"])


@pytest.mark.parametrize("case", SUKUN_FIXTURES["cases"], ids=lambda c: c["case"])
def test_the_engine_reproduces_its_recorded_sukun_grades(case):
    build, results = HARNESS.run([request(case)])
    assert build["muraja_commit"] == SUKUN_COMMIT
    assert _rounded(results) == _rounded(case["expected"])


@pytest.mark.parametrize("case", SUKUN_FIXTURES["cases"], ids=lambda c: c["case"])
def test_the_recorded_grades_are_what_muraja_s_sukun_tests_pin(case):
    for mode, (quality, errors) in GRADES[case["case"]].items():
        kept = _kept(case, mode)
        kinds = [(e["kind"]["expected"], e["kind"]["heard"]) for e in kept["errors"]]
        assert kept["quality"] == quality, f"{case['case']} {mode}"
        assert len(kinds) == len(errors), f"{case['case']} {mode}"
        for (expected, heard), (wanted_expected, wanted_heard) in zip(kinds, errors):
            assert expected == wanted_expected, f"{case['case']} {mode}"
            assert wanted_heard is ANY or heard == wanted_heard, f"{case['case']} {mode}"


def test_with_the_flag_off_an_empty_slot_is_still_a_missing_haraka():
    """The flag is what changes the cell: strip it and 2:80 w3 heard without its fatha is the
    tashkeel error it always was (balanced)."""
    case = next(c for c in SUKUN_FIXTURES["cases"] if c["case"] == "sukun_empty_slot")
    scorings = [{k: v for k, v in s.items() if k != "model_hears_sukun"} for s in case["scorings"]]
    _, results = HARNESS.run([{**request(case), "scorings": scorings}])
    balanced = next(r for r in results if r["scoring"] == "balanced")
    (kept,) = balanced["final"]
    assert kept["quality"] == TASHKEEL
    assert [(e["kind"]["expected"], e["kind"]["heard"]) for e in kept["errors"]] == [(FATHA, None)]


def _grades(results: list[dict]) -> list[tuple]:
    """Each result's kept grades: per scoring and word, the quality, score, withheld quality and
    every error's kind (expected, heard)."""
    return [
        (
            r["item"], r["scoring"],
            [(s["word"], s["quality"], round(s["score"], 9), s.get("withheld"),
              [(e["kind"]["type"], e["kind"].get("expected"), e["kind"].get("heard")) for e in s["errors"]])
             for s in r["final"]],
        )
        for r in results
    ]


def test_the_flag_off_parity_cases_replay_at_the_sukun_pin_exactly_as_recorded():
    """Muraja#296: with a 43-class model every grade and error label is byte-identical. Compared
    are the grades and error labels, which are that guarantee. Not compared: each error's
    ``group_index`` and each check's ``position``, which Muraja moved at 028bc51 (the word rows
    of ``MurajaText.word_rows``, e0b8b18), not in #347; the frozen 99c326f recording differs from
    any later pin in them alone."""
    requests = [request(case) for case in FLAG_OFF_FIXTURES["cases"]]
    _, results = HARNESS.run(requests)
    recorded = [r for c in FLAG_OFF_FIXTURES["cases"] for r in c["expected"]]
    assert _grades(results) == _grades(recorded)
    assert [c["case"] for c in FLAG_OFF_FIXTURES["cases"]] == [c["case"] for c in CASES]
