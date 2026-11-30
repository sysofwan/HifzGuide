"""Muraja 18d300b4's sukun grading, through the harness built from it, flag on (#347).

``muraja_harness/sukun_parity_fixtures.json`` records one case per cell of the architect's
ruling that Muraja's own ``SukunGradingTests`` pin (2:80, and 112:3 for the ڇ reference), under
strict, balanced and lenient with ``model_hears_sukun`` on. The cells are the acceptance
criteria of #347: heard sukun at a sukun site, no reference mark and a heard sukun (no error),
an empty slot (not graded), ڇ as sukun evidence, the و ا ء ي exemption with lenient's
forgiveness unchanged, and the denominator rule (a mark never enters the word score). The old
flag-off cases replay at this harness unchanged.

Skipped where the 18d300b4 harness is not built (``bash muraja_harness/build.sh <sha>``). The
change is not done until these run: report their pass counts, with zero skips."""

from __future__ import annotations

import json
from typing import NamedTuple

import pytest

from muraja_harness.make_parity_fixtures import (
    CASES,
    FIXTURES_PATH,
    SUKUN_CASES,
    SUKUN_FIXTURES_PATH,
    request,
)
from training.muraja_policy import SUKUN_COMMIT, Harness
from training.test_muraja_harness import _rounded

HARNESS = Harness.locate(commit=SUKUN_COMMIT)
pytestmark = pytest.mark.skipif(HARNESS is None, reason="the Muraja harness at the sukun pin is not built here")
SUKUN_FIXTURES = json.loads(SUKUN_FIXTURES_PATH.read_text(encoding="utf-8"))
FLAG_OFF_FIXTURES = json.loads(FIXTURES_PATH.read_text(encoding="utf-8"))
#: Each recorded case by name; a case the generator asks for without a recording fails on lookup.
RECORDED = {case["case"]: case for case in SUKUN_FIXTURES["cases"]}

FATHA, KASRA, SUKUN = "َ", "ِ", "ْ"
SEEN = "س"
CORRECT, TASHKEEL, MINOR = "correct", "tashkeelError", "minor"
MODES = ("strict", "balanced", "lenient")
TASHKEEL_ERROR, DELETION = "tashkeel", "deletion"
#: A heard ڇ is graded as the sukun it makes audible; Muraja's test pins only what was expected.
ANY = object()

#: A grade as the record holds it: quality, every error as (kind type, expected, heard), the
#: word score. The score is pinned because a tashkeel slot must never enter it (#347).
Grade = tuple[str, tuple[tuple[str, str | None, str | None], ...], float]


class Cell(NamedTuple):
    """One cell of Muraja's sukun grading table: the heard word and what each mode keeps."""

    surah: int
    ayah: int
    word: int
    heard: str
    grades: dict[str, Grade]


def _every_mode(quality: str, errors: tuple = (), *, score: float = 1.0) -> dict[str, Grade]:
    """Every mode's kept grade for a cell's word."""
    return {mode: (quality, tuple(errors), score) for mode in MODES}


def _flagged(errors: list, *, lenient: Grade | None = None, score: float = 1.0) -> dict[str, Grade]:
    """Strict and balanced keep ``errors``; lenient keeps ``correct`` unless it names its grade."""
    graded = (TASHKEEL, tuple(errors), score)
    return {"strict": graded, "balanced": graded, "lenient": lenient or (CORRECT, (), score)}


#: The same word with its س dropped, which scores 0.8: a deletion and the grade its consonants
#: give, whatever its mark slot holds — the denominator rule's two cells share it.
DROPPED_CONSONANT: dict[str, Grade] = {
    "strict": (MINOR, ((DELETION, SEEN, None),), 0.8),
    "balanced": (CORRECT, ((DELETION, SEEN, None),), 0.8),
    "lenient": (CORRECT, ((DELETION, SEEN, None),), 0.8),
}

#: Muraja's ``SukunGradingTests`` cells (#347), by name.
CELLS: dict[str, Cell] = {
    # an empty tashkeel slot is not graded in any mode (the one cell the flag changes)
    "sukun_empty_slot": Cell(2, 80, 3, "تمَسسَنَ", _every_mode(CORRECT)),
    "sukun_every_slot_empty": Cell(2, 80, 14, "يخلف", _every_mode(CORRECT)),
    # a heard ْ or ڇ on a haraka slot is that vowel replaced, forgiven in lenient only
    "sukun_heard_on_haraka_slot": Cell(
        2, 80, 3, "تْمَسسَنَ", _flagged([(TASHKEEL_ERROR, FATHA, SUKUN)])
    ),
    "sukun_qalqala_on_haraka_slot": Cell(
        2, 80, 3, "تڇمَسسَنَ", _flagged([(TASHKEEL_ERROR, FATHA, ANY)])
    ),
    "sukun_heard_on_every_slot": Cell(
        2, 80, 14, "يْخْلْفْ", _flagged([(TASHKEEL_ERROR, KASRA, SUKUN), (TASHKEEL_ERROR, FATHA, SUKUN)])
    ),
    # a sukun site met empty, with ْ or with ڇ; a haraka there is an error in every mode
    "sukun_site_heard_empty": Cell(2, 80, 9, "ءَتتَخَذتُم", _every_mode(CORRECT)),
    "sukun_site_heard_sukun": Cell(2, 80, 9, "ءَتتَخَذْتُمْ", _every_mode(CORRECT)),
    "sukun_site_heard_qalqala": Cell(2, 80, 9, "ءَتتَخَذڇتُم", _every_mode(CORRECT)),
    "sukun_site_heard_haraka": Cell(
        2, 80, 9, "ءَتتَخَذَتُم",
        _flagged([(TASHKEEL_ERROR, SUKUN, FATHA)], lenient=(TASHKEEL, ((TASHKEEL_ERROR, SUKUN, FATHA),), 1.0)),
    ),
    # a bare run is no sukun site: a heard ْ there is no error, a haraka is (expecting nothing)
    "sukun_no_ref_mark_heard_sukun": Cell(2, 80, 10, "عِںںںْدَ", _every_mode(CORRECT)),
    "sukun_no_ref_mark_heard_haraka": Cell(
        2, 80, 10, "عِںںںَدَ",
        _flagged([(TASHKEEL_ERROR, None, FATHA)], lenient=(TASHKEEL, ((TASHKEEL_ERROR, None, FATHA),), 1.0)),
    ),
    # the و ا ء ي exemption covers a heard sukun, so those letters are no stricter than before
    "sukun_exempt_waw_bare": Cell(2, 80, 1, "وقَاالُۥۥ", _every_mode(CORRECT)),
    "sukun_exempt_waw_sukun": Cell(2, 80, 1, "وْقَاالُۥۥ", _every_mode(CORRECT)),
    "sukun_exempt_hamza_bare": Cell(2, 80, 6, "ءييَاامَ", _every_mode(CORRECT)),
    "sukun_exempt_hamza_sukun": Cell(2, 80, 6, "ءْييَاامَ", _every_mode(CORRECT)),
    # the reference's ڇ is sukun evidence: a fatha is an error, nothing or ْ or ڇ is a match
    "sukun_ref_qalqala_heard_haraka": Cell(
        112, 3, 2, "يَلِدَ",
        _flagged([(TASHKEEL_ERROR, SUKUN, FATHA)], lenient=(TASHKEEL, ((TASHKEEL_ERROR, SUKUN, FATHA),), 1.0)),
    ),
    "sukun_ref_qalqala_heard_empty": Cell(112, 3, 2, "يَلِد", _every_mode(CORRECT)),
    "sukun_ref_qalqala_heard_sukun": Cell(112, 3, 2, "يَلِدْ", _every_mode(CORRECT)),
    "sukun_ref_qalqala_heard_qalqala": Cell(112, 3, 2, "يَلِدڇ", _every_mode(CORRECT)),
    # the denominator rule: an empty mark slot scores as the mark heard does
    "sukun_empty_slot_dropped_consonant": Cell(2, 80, 3, "تمَسنَ", DROPPED_CONSONANT),
    "sukun_mark_heard_dropped_consonant": Cell(2, 80, 3, "تَمَسنَ", DROPPED_CONSONANT),
}


def _kept(case: dict, scoring: str) -> dict:
    result = next(r for r in case["expected"] if r["scoring"] == scoring)
    (word,) = case["report_words"]
    return next(s for s in result["final"] if s["word"] == word)


@pytest.mark.parametrize("case", SUKUN_CASES, ids=lambda c: c["case"])
def test_each_case_asks_for_its_cell_with_the_flag_on(case):
    cell = CELLS[case["case"]]
    assert (case["surah"], case["ayah"], case["report_words"], case["heard"]) == (
        cell.surah, cell.ayah, [cell.word], cell.heard)
    asked = request(case)
    assert (asked["surah"], asked["ayah"]) == (cell.surah, cell.ayah)
    assert [s["name"] for s in asked["scorings"]] == list(MODES)
    assert [s["mode"] for s in asked["scorings"]] == list(MODES)
    assert all(s["model_hears_sukun"] is True for s in asked["scorings"])


@pytest.mark.parametrize("case", CELLS)
def test_the_engine_reproduces_its_recorded_sukun_grades(case):
    recorded = RECORDED[case]
    build, results = HARNESS.run([request(recorded)])
    assert build["muraja_commit"] == SUKUN_COMMIT
    assert _rounded(results) == _rounded(recorded["expected"])


@pytest.mark.parametrize("case", CELLS)
def test_the_recorded_grades_are_what_muraja_s_sukun_tests_pin(case):
    for mode, (quality, errors, score) in CELLS[case].grades.items():
        kept = _kept(RECORDED[case], mode)
        kinds = [
            (e["kind"]["type"], e["kind"].get("expected"), e["kind"].get("heard"))
            for e in kept["errors"]
        ]
        assert kept["quality"] == quality, f"{case} {mode}"
        assert kept["score"] == pytest.approx(score), f"{case} {mode}"
        assert len(kinds) == len(errors), f"{case} {mode}"
        for (kind, expected, heard), (wanted_kind, wanted_expected, wanted_heard) in zip(kinds, errors):
            assert (kind, expected) == (wanted_kind, wanted_expected), f"{case} {mode}"
            assert wanted_heard is ANY or heard == wanted_heard, f"{case} {mode}"


def test_with_the_flag_off_an_empty_slot_is_still_a_missing_haraka():
    """The flag is what changes the cell: strip it and 2:80 w3 heard without its fatha is the
    tashkeel error it always was (balanced)."""
    case = RECORDED["sukun_empty_slot"]
    scorings = [{k: v for k, v in s.items() if k != "model_hears_sukun"} for s in case["scorings"]]
    _, results = HARNESS.run([{**request(case), "scorings": scorings}])
    balanced = next(r for r in results if r["scoring"] == "balanced")
    (kept,) = balanced["final"]
    assert kept["quality"] == TASHKEEL
    assert [(e["kind"]["expected"], e["kind"]["heard"]) for e in kept["errors"]] == [(FATHA, None)]


def _grades(results: list[dict]) -> list[tuple]:
    """Each result's kept grades: per scoring and word, the quality, score, withheld quality and
    every error's kind (type, expected, heard)."""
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
    """Muraja#296: with a 43-class model no sukun gate can move a grade, so the kept final grades
    and error kinds replay identically, and that equality is the whole assertion. Full traces are
    not compared, because they differ between pins by the newer pin's own bookkeeping: ``e0b8b18``
    introduced ``oneErrorPerRow``, so hold_buffer's duplicated mismatch is gone by 028bc51, and by
    18d300b4 partial_word's check sits at ``2:80:1`` where 028bc51 has ``2:80:2``. Neither is a
    #347 grading change."""
    requests = [request(case) for case in FLAG_OFF_FIXTURES["cases"]]
    _, results = HARNESS.run(requests)
    recorded = [r for c in FLAG_OFF_FIXTURES["cases"] for r in c["expected"]]
    assert _grades(results) == _grades(recorded)
    assert [c["case"] for c in FLAG_OFF_FIXTURES["cases"]] == [c["case"] for c in CASES]
