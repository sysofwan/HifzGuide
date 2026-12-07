"""The look-mistake frame (#380): which words base grades, flags and files under which cell.

Committed before ``tadabur/look_mistake_frame.py`` exists and **locked**: later turns may add tests
but never weaken or rewrite these.

The draw reads the #378 manifests (``tadabur/confidence_dial/{base,h448}/manifest.json.gz``):
strict scoring, fold ``none``, τ = −∞, Muraja ``028bc51``. **Base's strict grade is the only
selector** (owner, 2026-12-06): h448's grade rides along as context and the balanced
(``shipped_default``) grade appears nowhere in a frame row.

Contract this file pins (``tadabur.look_mistake_frame``)
--------------------------------------------------------
* ``CAUSE_CELLS``: the five ``base_flagged`` cells in precedence order, ``("skipped", "shaddah",
  "tashkeel", "consonant", "unrecorded")``. ``NONE = "none"`` is base's passing stratum.
* ``cell_of(causes) -> str``: the one cell of a flagged word's ``training.word_flags`` causes. A
  word carrying several causes lands in the first cell of :data:`CAUSE_CELLS` it carries;
  ``soft_pair``, ``target_pair`` and ``other_consonant`` are all ``consonant``; ``("unrecorded",)``
  is ``unrecorded``. No cause, or a cause outside ``word_flags.CAUSES``, is ``ValueError``.
* ``stratum_of(row) -> str | None``: ``"base_flagged:<cell>"`` for a graded word base flags,
  ``"none"`` for a graded word base passes, ``None`` for a word base did not grade (excluded from
  every cell). Reads ``row["base"]`` only; a flagged word with no causes is ``ValueError``.
* ``graded_words(item, result, phonemes) -> list[dict]``: one row per word of the manifest item's
  ``margins`` (ascending word), ``{"key", "word", "graded", "flagged", "causes"}``. ``result`` is
  the harness result of the item under ``training.muraja_policy.STRICT`` (its ``final`` list of
  ``{"word", "quality", "score", "errors"}``); ``phonemes`` are Muraja's phoneme words of the
  ayah (word ``w`` is ``phonemes[w - 1]``). A word the result lacks, or whose quality is
  ``pending``, is not graded (``flagged`` false, no causes). A graded word is flagged when
  ``muraja_policy.displayed(quality, STRICT)`` is not ``correct``; its ``causes`` are
  ``word_flags.flag(...).causes`` (a list), and ``[]`` when it is not flagged.
* ``join_models(base, h448) -> list[dict]``: ``graded_words`` rows of the two models joined into
  frame rows ``{"key", "word", "base": {"graded", "flagged", "causes"}, "h448": {...}}`` sorted by
  ``(key, word)``. Two row sets over different ``(key, word)`` are ``ValueError``.
* ``read_frame(path=FRAME_PATH) -> list[dict]``: the committed ``look_mistake/frame.jsonl.gz``
  (gzip JSONL of frame rows, sorted by ``(key, word)``).
"""

from __future__ import annotations

import gzip
import json
from functools import partial
from pathlib import Path

import pytest

from tadabur.look_mistake_frame import (
    CAUSE_CELLS,
    NONE,
    cell_of,
    graded_words,
    join_models,
    read_frame,
    stratum_of,
)
from training import muraja_policy as mp
from training import word_flags

ROOT = Path(__file__).resolve().parents[2]
DIAL = ROOT / "tools" / "tadabur" / "confidence_dial"
FATHA = "َ"


def mismatch(expected: str, heard: str) -> dict:
    return {"kind": {"type": "mismatch", "expected": expected, "heard": heard}, "group_index": 0}


def deletion(expected: str, group: int = 0) -> dict:
    return {"kind": {"type": "deletion", "expected": expected}, "group_index": group}


def tashkeel_error() -> dict:
    return {"kind": {"type": "tashkeel", "expected": FATHA, "heard": None}, "group_index": 0}


def word_row(key: str, word: int, *, flagged=False, graded=True, causes=()) -> dict:
    return {"key": key, "word": word, "graded": graded, "flagged": flagged, "causes": list(causes)}


# --- the cells --------------------------------------------------------------------------------
def test_the_cells_are_the_four_causes_and_unrecorded_in_precedence_order():
    assert CAUSE_CELLS == ("skipped", "shaddah", "tashkeel", "consonant", "unrecorded")
    assert NONE == "none"


@pytest.mark.parametrize("causes, cell", [
    (("skipped",), "skipped"),
    (("shaddah",), "shaddah"),
    (("tashkeel",), "tashkeel"),
    (("soft_pair",), "consonant"),
    (("target_pair",), "consonant"),
    (("other_consonant",), "consonant"),
    (("soft_pair", "other_consonant"), "consonant"),
    (("unrecorded",), "unrecorded"),
])
def test_a_flagged_words_causes_name_one_cell(causes, cell):
    assert cell_of(causes) == cell


@pytest.mark.parametrize("causes, cell", [
    (("other_consonant", "shaddah"), "shaddah"),
    (("soft_pair", "shaddah"), "shaddah"),
    (("skipped", "shaddah"), "skipped"),
    (("shaddah", "tashkeel"), "shaddah"),
    (("tashkeel", "other_consonant"), "tashkeel"),
    (("skipped", "tashkeel", "other_consonant"), "skipped"),
])
def test_overlapping_causes_land_in_the_first_cell_of_the_precedence(causes, cell):
    assert cell_of(causes) == cell
    assert cell_of(tuple(reversed(causes))) == cell


@pytest.mark.parametrize("causes", [(), ("frobnicated",), ("skipped", "frobnicated")])
def test_no_cause_or_an_unknown_one_is_refused(causes):
    with pytest.raises(ValueError):
        cell_of(causes)


def test_every_cause_word_flags_can_give_has_a_cell():
    assert {cell_of((cause,)) for cause in word_flags.CAUSES} == set(CAUSE_CELLS)


# --- the stratum ------------------------------------------------------------------------------
def test_a_flagged_word_is_in_its_base_flagged_cell():
    row = {"key": "k", "word": 1, "base": word_row("k", 1, flagged=True, causes=["shaddah"]),
           "h448": word_row("k", 1)}
    assert stratum_of(row) == "base_flagged:shaddah"


def test_a_word_base_passes_is_none_and_an_ungraded_word_is_in_no_stratum():
    passed = {"key": "k", "word": 1, "base": word_row("k", 1), "h448": word_row("k", 1)}
    ungraded = {"key": "k", "word": 2, "base": word_row("k", 2, graded=False),
                "h448": word_row("k", 2, flagged=True, causes=["other_consonant"])}
    assert stratum_of(passed) == NONE
    assert stratum_of(ungraded) is None


def test_a_flagged_word_with_no_causes_is_refused_not_dropped():
    row = {"key": "k", "word": 1, "base": word_row("k", 1, flagged=True), "h448": word_row("k", 1)}
    with pytest.raises(ValueError):
        stratum_of(row)


@pytest.mark.parametrize("h448", [
    word_row("k", 1),
    word_row("k", 1, flagged=True, causes=["other_consonant"]),
    word_row("k", 1, flagged=True, causes=["skipped"]),
    word_row("k", 1, graded=False),
])
def test_h448_never_changes_a_words_stratum(h448):
    flagged = {"key": "k", "word": 1, "base": word_row("k", 1, flagged=True, causes=["tashkeel"])}
    passed = {"key": "k", "word": 1, "base": word_row("k", 1)}
    assert stratum_of({**flagged, "h448": h448}) == "base_flagged:tashkeel"
    assert stratum_of({**passed, "h448": h448}) == NONE


def test_a_word_only_h448_flags_is_none_not_a_candidate():
    row = {"key": "k", "word": 1, "base": word_row("k", 1),
           "h448": word_row("k", 1, flagged=True, causes=["other_consonant"])}
    assert stratum_of(row) == NONE


# --- strict grades of one item ----------------------------------------------------------------
PHONEMES = ["aa", "bb", "cc", "dd", "ee"]


def item(margins=("2", "3", "4", "5")) -> dict:
    return {"key": "clean:clean-00001-of-00411:7", "surah": 1, "ayah": 2, "start_word": 2,
            "margins": {word: 0.0 for word in margins}}


def final(word: int, quality: str, errors=()) -> dict:
    return {"word": word, "quality": quality, "score": 0.5, "errors": list(errors)}


def test_graded_words_reads_the_strict_display_and_the_flag_causes():
    result = {"final": [
        final(2, mp.CORRECT),
        final(3, mp.MINOR, [mismatch("ب", "م")]),
        final(4, mp.TASHKEEL_ERROR, [tashkeel_error()]),
        final(5, "skipped"),
    ]}
    rows = graded_words(item(), result, PHONEMES)
    assert [row["word"] for row in rows] == [2, 3, 4, 5]
    assert {row["key"] for row in rows} == {"clean:clean-00001-of-00411:7"}
    assert [(row["graded"], row["flagged"], row["causes"]) for row in rows] == [
        (True, False, []),
        (True, True, ["other_consonant"]),
        (True, True, ["tashkeel"]),
        (True, True, ["skipped"]),
    ]


def test_a_pending_word_and_a_word_the_result_lacks_are_not_graded():
    result = {"final": [final(2, mp.PENDING), final(4, mp.CORRECT)]}
    rows = graded_words(item(), result, PHONEMES)
    assert [(row["word"], row["graded"], row["flagged"], row["causes"]) for row in rows] == [
        (2, False, False, []), (3, False, False, []), (4, True, False, []),
        (5, False, False, [])]


def test_there_is_one_row_per_margin_word_in_ascending_order():
    result = {"final": [final(5, mp.CORRECT), final(3, mp.CORRECT), final(10, mp.CORRECT)]}
    rows = graded_words(item(margins=("5", "3")), result, PHONEMES)
    assert [row["word"] for row in rows] == [3, 5]


def test_a_rows_deletion_reads_the_words_phoneme_row_not_its_units():
    """Muraja 028bc51 numbers an error's group by ``phoneme_groups`` row (e0b8b18), and 27:16's
    ``ييُ`` is one such row: the deletion on it is a shaddah. Read against the word's own units,
    the same group index lands on an ``ا`` and the run is unidentified, so the cause would be
    ``other_consonant`` — the row must be passed."""
    text = mp.MurajaText(ROOT / "data" / "quran.db")
    phonemes = text.phonemes(27, 16).split(" ")
    it = {"key": "clean:clean-00131-of-00411:573", "surah": 27, "ayah": 16, "start_word": 5,
          "margins": {"5": 0.0}}
    result = {"final": [final(5, mp.MINOR, [deletion("ي", 3)])]}
    assert graded_words(it, result, phonemes)[0]["causes"] == ["other_consonant"]
    assert graded_words(it, result, phonemes,
                        rows_of=partial(text.word_rows, 27, 16))[0]["causes"] == ["shaddah"]


# --- joining the two models -------------------------------------------------------------------
def test_join_models_pairs_the_rows_and_sorts_by_key_then_word():
    base = [word_row("b", 2, flagged=True, causes=["skipped"]), word_row("a", 1)]
    h448 = [word_row("a", 1, flagged=True, causes=["shaddah"]), word_row("b", 2)]
    rows = join_models(base, h448)
    assert [(row["key"], row["word"]) for row in rows] == [("a", 1), ("b", 2)]
    assert rows[0]["base"] == {"graded": True, "flagged": False, "causes": []}
    assert rows[0]["h448"] == {"graded": True, "flagged": True, "causes": ["shaddah"]}
    assert set(rows[0]) == {"key", "word", "base", "h448"}


def test_join_models_refuses_two_populations():
    with pytest.raises(ValueError):
        join_models([word_row("a", 1)], [word_row("a", 2)])
    with pytest.raises(ValueError):
        join_models([word_row("a", 1), word_row("a", 2)], [word_row("a", 1)])


# --- the committed frame ----------------------------------------------------------------------
@pytest.fixture(scope="module")
def frame() -> list[dict]:
    return read_frame()


@pytest.fixture(scope="module")
def manifests() -> dict[str, dict]:
    return {model: json.load(gzip.open(DIAL / model / "manifest.json.gz", "rt", encoding="utf-8"))
            for model in ("base", "h448")}


def strict_flags(model: str) -> int:
    report = json.loads((DIAL / model / "report.json").read_text(encoding="utf-8"))
    (row,) = [r for r in report["rows"] if (r["scoring"], r["population"], r["fold"], r["tau"])
              == ("strict", "frame", "none", None)]
    return row["flags"]


def test_the_frame_holds_exactly_the_manifests_words_in_key_then_word_order(frame, manifests):
    words = [(entry["key"], int(word)) for entry in manifests["base"]["items"]
             for word in entry["margins"]]
    assert sorted(words) == [(row["key"], row["word"]) for row in frame]
    assert len(frame) == len(set(words)) == 40139


def test_a_frame_row_is_the_key_the_word_and_the_two_strict_grades_only(frame):
    grade = {"graded", "flagged", "causes"}
    assert all(set(row) == {"key", "word", "base", "h448"} for row in frame)
    assert all(set(row["base"]) == grade == set(row["h448"]) for row in frame)


def test_the_strict_flag_counts_are_the_committed_reports(frame):
    assert sum(row["base"]["flagged"] for row in frame) == strict_flags("base") == 4183
    assert sum(row["h448"]["flagged"] for row in frame) == strict_flags("h448")


def test_flags_carry_causes_and_nothing_else_does(frame):
    for row in frame:
        for model in ("base", "h448"):
            grade = row[model]
            assert bool(grade["causes"]) == grade["flagged"]
            assert not grade["flagged"] or grade["graded"]


def test_every_flagged_base_word_has_a_cell_and_the_cells_partition_the_graded_words(frame):
    counts: dict[str | None, int] = {}
    for row in frame:
        counts[stratum_of(row)] = counts.get(stratum_of(row), 0) + 1
    assert set(counts) == {None, NONE, *(f"base_flagged:{cell}" for cell in CAUSE_CELLS)}
    assert sum(count for stratum, count in counts.items()
               if stratum and stratum.startswith("base_flagged:")) == 4183
    assert counts[None] + counts[NONE] + 4183 == 40139
    assert counts[None] == sum(not row["base"]["graded"] for row in frame)
