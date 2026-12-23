"""Substitution sizing on fresh.look (#345 input): how often base and h448 hear ط as ق and one haraka as another.

Committed before ``tadabur/substitution_sizing.py`` exists and **locked**: later turns may add
tests but never weaken or rewrite these.

Base and h448 only, on the committed fresh.look manifests (``tadabur/confidence_dial/{base,h448}/
manifest.json.gz``), replayed through Muraja's own engine under strict and the shipped default.
Nothing here opens a confirm set, decodes audio or names another model. The frame's bytes are
frozen (#380): the module reads ``look_mistake/frame.jsonl.gz`` and never rewrites it.

Contract this file pins (``tadabur.substitution_sizing``)
---------------------------------------------------------
Inputs
* ``MANIFEST_SHA256 == {"base": "99667a7d…b906", "h448": "5c4dcd43…ddb"}``, ``QURAN_DB_SHA256``
  (``5ce204f3…7c56``), ``REGRESSION_COMMIT == mp.CURRENT_COMMIT`` (028bc51), ``PIN_COMMIT ==
  mp.SUKUN_COMMIT`` (18d300b4, ``modelHearsSukun`` off), ``SEED ==
  "clean-tlog-substitution-sizing-2026-12"``, ``REPLICATES == 10_000``.
* ``require_inputs(manifests: Mapping[str, Path], quran_db: Path = QURAN_DB)``: ``ValueError``
  unless ``manifests`` is exactly ``{"base": <committed base manifest>, "h448": <committed h448
  manifest>}`` (by path **and** SHA-256) and ``quran_db`` is ``data/quran.db`` at its pinned digest.
* ``require_commit(commit)``: ``ValueError`` unless ``commit`` is ``REGRESSION_COMMIT`` or
  ``PIN_COMMIT``.

One row per margin word, ascending, per model and scoring
* ``item_rows(item, result, scoring, *, phonemes, rows_of, printed_of) -> list[dict]``. ``item`` is a
  manifest item (``key, surah, ayah, gating, margins``); ``result`` the harness result of the item
  under ``scoring`` (an ``mp.Scoring``); ``phonemes`` Muraja's phoneme words of the ayah;
  ``rows_of(w)`` the word's ``phoneme_groups`` rows; ``printed_of(w)`` its printed text. A row:
  ``key, surah, word, gating, graded, flagged, causes`` (``graded_words``' meaning, under
  ``scoring``'s display), ``pairs`` (every consonant *mismatch* of the kept grade as
  ``[mushaf letter, heard letter]``, once per word), ``letters`` (``{letter: count}`` of the
  reference word's letters), ``tashkeel`` (how many tashkeel errors the kept grade lists),
  ``swaps`` (``[expected, heard, group_index]``: a fatha/damma/kasra slot heard as another of the
  three, marks named ``fatha``/``damma``/``kasra``; one event per ``(word, group_index)``),
  ``drops`` (``[expected, group_index]``: heard no mark) and ``slots``
  (``{"fatha": n, "damma": n, "kasra": n}``: the word's eligible slots, rows ending in that mark).
  Tashkeel errors are read off **every** graded word, consonant-flagged ones included. A heard
  sukun, or an expected mark of ``None`` (a mushaf sukun), is neither a swap nor a drop. An ungraded
  word has no pairs, swaps, drops or slots. The final consonant's row (the last row that is not only
  madd or ghunna markers) leaves a word's slots when the word is ayah-final, has a waqf sign in its
  printed text (U+06D6-U+06DB), or is the item's last graded word; و ا ء ي rows do not leave.
* ``replay(manifest, *, harness, text) -> {"strict": rows, "shipped_default": rows}``: every margin
  word of ``manifest``, both scorings from one harness run.
* ``check_against_frame(rows, frame, model)``: ``ValueError`` unless the strict ``rows`` of
  ``model`` give every word of their items the frame's ``graded``/``flagged``/``causes`` for that
  model, and the frame has no other word of those items.
* ``lists_tashkeel_on_consonant_flagged(rows) -> bool``: some consonant-flagged word lists a tashkeel
  error.
* ``read_words(path=WORDS_PATH)`` / ``write_words(rows, path)``: deterministic gzip JSONL.

Rates and guards (the #348 readout calls these same functions on confirm.1)
* ``DIRECTED_PAIRS``: both directions of each ``TARGET_PAIRS`` pair. ``SWAPS``: the six
  ``(expected, heard)`` mark names.
* ``pair_unit(expected, heard, *, shown=False)``: events are the words with ``[expected, heard]``
  among their pairs (``shown``: only words the app shows as not correct); the denominator is the
  graded words holding ``expected``. ``swap_unit(expected, heard)``: events are swaps, the
  denominator the graded words' ``expected`` slots. ``POOLED_SWAPS``: the six swaps over all slots.
* ``rate(rows, unit) -> {"events", "denominator", "per_1000"}``; ``per_1000`` is ``None`` (not zero)
  without a denominator.
* ``paired_difference(base, h448, unit, *, replicates=REPLICATES) -> {"point", "lower", "upper",
  "se", "discordant"}``, h448 − base per 1,000, each model over its own graded rows, rows joined by
  ``(key, word)``, one shared bootstrap draw over surahs; ``discordant`` the events in exactly one
  model; every field ``None`` (``discordant`` 0) without a denominator on either side.
* ``CONFIRM_SCALE == sqrt(2828 / 5428)``, ``MARGIN_FACTOR == 3.6``, ``MIN_DISCORDANT == 10``;
  ``project_se(se)``, ``margin(se_confirm)`` and ``is_demoted(m, h448_rate, discordant)`` (strictly
  ``m > h448_rate``, or ``discordant < MIN_DISCORDANT``).

Committed outputs
* ``tools/tadabur/substitution_sizing/words.jsonl.gz`` (rows plus ``model`` and ``scoring``, at
  ``PIN_COMMIT``), ``provenance.json`` beside it (parents: base and h448 only), and
  ``docs/substitution-sizing.{md,json}``; the json is recomputable from the words with the functions
  above.

Revision after review round 1 (corrections to the contract above; where they differ, this wins)
* Eligibility is by **group index**. An exempt word (ayah-final, waqf sign, or the item's last graded
  word) loses the group of its final consonant: the last row left after trailing connection rows
  (a bare و run such as ``وو``, a ghunna run such as ``ںںں``) and madd/ghunna-marker rows are
  trimmed. A trailing long-vowel row (``اا``) is itself the final consonant, so the haraka before it
  stays. Muraja does emit errors at excluded final groups (the last-graded-word proxy and the
  scorer's transcription end disagree), so the raw errors are kept apart (``tashkeel_errors``) and
  both guard counts, ``swaps`` and ``drops``, hold **only errors on eligible groups**.
* ``tashkeel_errors``: every tashkeel error of the kept grade as ``[expected mark name | None,
  heard mark name | None, group_index]`` (``fatha``/``damma``/``kasra``/``sukun``), in the grade's
  order, duplicates kept; ``tashkeel`` is its length.
* ``slot_outcomes``: one ``{"group", "mark", "carrier", "outcome", "heard"}`` per eligible
  fatha/damma/kasra group, ascending. ``carrier`` is true for a و ا ء ي row. ``outcome`` is
  ``swapped`` (``heard`` another haraka), ``dropped`` (``heard`` None), ``other`` (``heard`` a sukun),
  ``matched`` (no error, ``heard`` the mark) or ``unobserved`` (a carrier with no error: Muraja exempts a
  drop there, so only "not swapped" is established; ``heard`` None). ``slots`` counts the outcomes by
  mark; ``drop_slots`` counts the non-carrier ones.
* ``drop_unit(expected)``: events are ``drops``, the denominator ``drop_slots``; swaps keep carriers.
* ``require_grader_database(path)``: ``ValueError`` unless ``path`` is a verified grader database
  (the one the harness opens). ``replay`` and ``build`` call it on the harness's database before any
  grading, whatever the digest of the Python-side ``quran.db``.
* ``paired_difference`` is ``None`` in ``se``, ``lower`` and ``upper`` (``point`` and ``discordant``
  kept) when any bootstrap replicate has no denominator, never NaN or infinite.
* ``guard(base, h448, unit, *, replicates=REPLICATES)``: the report's guard entry (``difference``,
  ``h448_rate``, ``discordant``, ``se_look``, ``se_confirm``, ``m``, ``demoted``); ``demoted`` is true
  whenever ``m`` or ``h448_rate`` is ``None``.
* The report json has ``populations[pop]["paired"][scoring]`` = ``{"pairs": {label: difference},
  "swaps": {label: difference}, "pooled_swaps": difference}`` for both scorings; the markdown lists
  every one of them on a line naming the population, the scoring and the label (``pooled six`` for the
  pooled swaps) as ``point [lower, upper]`` to two decimals, ``n/a`` when undefined. Neither file
  holds a NaN or an infinity.

Revision after review round 2 (wins over the above where they differ)
* Final-group selection mirrors the pin's ``waqfTrimCount`` (``QuranFollowAlong+WordScoring.swift``
  :93-122, applied at ``:454-460``). The waqf trim applies to a word with a waqf sign in its printed
  text or the item's last graded word (an ayah-final word that is graded is always the last graded
  word); an ayah-final word the reader connected on is trimmed only by the connection rule. At such
  a waqf a trailing group that is a single bare ن or ں is trimmed, and so is a trailing ``نِ`` group
  when the word's printed text carries tanween (U+064B-U+064D, U+08F0-U+08F2): the pin treats any
  bare ن there as tanween, root letter or not, and keeps a ``نِ`` of a word without tanween (عَنِ).
  The trimmed groups are not scored, so they are neither the final consonant nor eligible slots.
  Remaining approximations (the scorer's real transcription end, the shaddah ``isSameGroup``
  suppression) are stated in the report.
* ``slot_outcomes``: ``matched`` and ``unobserved`` are gone. An eligible slot with no tashkeel error
  on its group is ``no_reported_error`` with ``heard`` None, carrier or not, whatever else the kept
  grade lists there (a consonant deletion included). ``swapped``, ``dropped`` and ``other`` are as
  before; ``carrier`` stays. Denominators do not change. No report text claims a match.
* ``paired_difference`` and ``guard`` raise ``ValueError`` for ``replicates < 2`` (a sample SE needs
  two replicates).
"""

from __future__ import annotations

import dataclasses
import gzip
import json
import math
import re
import shutil
import sqlite3
from pathlib import Path

import pytest

from tadabur.look_mistake_frame import graded_words, read_frame
from tadabur.substitution_sizing import (
    CONFIRM_SCALE,
    DIRECTED_PAIRS,
    MANIFEST_SHA256,
    MARGIN_FACTOR,
    MIN_DISCORDANT,
    PIN_COMMIT,
    POOLED_SWAPS,
    QURAN_DB_SHA256,
    REGRESSION_COMMIT,
    REPLICATES,
    SEED,
    SWAPS,
    check_against_frame,
    drop_unit,
    guard,
    is_demoted,
    item_rows,
    lists_tashkeel_on_consonant_flagged,
    margin,
    pair_unit,
    paired_difference,
    project_se,
    rate,
    read_words,
    replay,
    require_commit,
    require_grader_database,
    require_inputs,
    swap_unit,
    write_words,
)
from tadabur.truth_sites import TARGET_PAIRS
from training import lineage
from training import muraja_policy as mp
from training.confidence_dial_fresh import QURAN_DB, read_manifest

ROOT = Path(__file__).resolve().parents[2]
DIAL = ROOT / "tools" / "tadabur" / "confidence_dial"
MANIFEST_PATHS = {model: DIAL / model / "manifest.json.gz" for model in ("base", "h448")}
OUT = ROOT / "tools" / "tadabur" / "substitution_sizing"
REPORT_JSON = ROOT / "docs" / "substitution-sizing.json"
REPORT_MD = ROOT / "docs" / "substitution-sizing.md"

FATHA, DAMMA, KASRA, SUKUN = "َ", "ُ", "ِ", "ْ"
TA, QAF = "ط", "ق"
SCORINGS = ("strict", "shipped_default")
POPULATIONS = ("gating", "frame")
SURAH_COUNT = 10


# --- synthetic harness results -----------------------------------------------------------------
def mismatch(expected: str, heard: str, group: int = 0) -> dict:
    return {"kind": {"type": "mismatch", "expected": expected, "heard": heard}, "group_index": group}


def deletion(expected: str, group: int = 0) -> dict:
    return {"kind": {"type": "deletion", "expected": expected}, "group_index": group}


def tashkeel(expected: str | None, heard: str | None, group: int = 0) -> dict:
    return {"kind": {"type": "tashkeel", "expected": expected, "heard": heard}, "group_index": group}


def final(word: int, quality: str, errors=()) -> dict:
    return {"word": word, "quality": quality, "score": 0.5, "errors": list(errors)}


def item(margins=("2", "3", "4", "5"), *, gating: bool = True) -> dict:
    return {"key": "clean:clean-00001-of-00411:7", "surah": 2, "ayah": 5, "start_word": 2,
            "gating": gating, "margins": {word: 0.0 for word in margins}}


LATER = {"word": 3, "quality": mp.CORRECT, "score": 0.5, "errors": []}
PHONEMES = ["بَطَقَ", "وَيَمُ", "لَهُۥۥ", "بَسِمُ", "تَاا", "كَتَبَ", "سَمِعَ", "قَالَ"]
PLAIN = ["بَ", "سِ", "مُ"]


def rows_by_word(mapping: dict[int, list[str]]):
    return lambda word: mapping.get(word, PLAIN)


def printed(waqf_words=()):
    return lambda word: "كلمة\u06d6" if word in waqf_words else "كلمة"


def rows_of_item(it, result, scoring=mp.STRICT, *, phonemes=PHONEMES, rows=None, waqf=()):
    return item_rows(it, result, scoring, phonemes=phonemes, rows_of=rows_by_word(rows or {}),
                     printed_of=printed(waqf))


# --- one word's row ----------------------------------------------------------------------------
def test_a_row_names_the_word_its_grade_flag_and_causes_as_the_frames_do():
    result = {"final": [
        final(2, mp.CORRECT),
        final(3, mp.MINOR, [mismatch("ب", "م")]),
        final(4, mp.TASHKEEL_ERROR, [tashkeel(FATHA, None)]),
        final(5, mp.PENDING),
    ]}
    rows = rows_of_item(item(), result)
    assert [row["word"] for row in rows] == [2, 3, 4, 5]
    assert {row["key"] for row in rows} == {"clean:clean-00001-of-00411:7"}
    assert {row["surah"] for row in rows} == {2}
    assert all(row["gating"] is True for row in rows)
    bridge = graded_words(item(), result, PHONEMES, rows_of=rows_by_word({}))
    assert [(r["graded"], r["flagged"], r["causes"]) for r in rows] == \
        [(b["graded"], b["flagged"], b["causes"]) for b in bridge]


def test_a_non_gating_item_gives_non_gating_rows():
    rows = rows_of_item(item(gating=False), {"final": [final(2, mp.CORRECT)]})
    assert all(row["gating"] is False for row in rows)


def test_substitutions_are_directed_mushaf_letter_then_heard_letter():
    result = {"final": [
        final(2, mp.MINOR, [mismatch(TA, QAF), mismatch("ب", "م", 1)]),
        final(3, mp.MINOR, [mismatch(QAF, TA)]),
    ]}
    first, second, *_ = rows_of_item(item(), result)
    assert sorted(first["pairs"]) == [["ب", "م"], [TA, QAF]]
    assert second["pairs"] == [[QAF, TA]]


def test_one_ta_heard_as_qaf_counts_once_per_word_however_often_the_grade_lists_it():
    result = {"final": [final(2, mp.MINOR, [mismatch(TA, QAF, 0), mismatch(TA, QAF, 4)])]}
    (row, *_) = rows_of_item(item(), result)
    assert row["pairs"] == [[TA, QAF]]
    words = [{**row, "letters": {TA: 2}}, {**row, "word": 3, "pairs": [], "letters": {TA: 1}}]
    assert rate(words, pair_unit(TA, QAF))["events"] == 1


def test_deletions_are_not_substitutions():
    (row, *_) = rows_of_item(item(), {"final": [final(2, mp.MINOR, [deletion(TA)])]})
    assert row["pairs"] == []


def test_a_row_holds_the_reference_words_letter_counts():
    (row,) = rows_of_item(item(("2",)), {"final": [final(2, mp.CORRECT)]}, phonemes=["x", "بَطَقَ"])
    assert row["letters"][TA] == 1
    assert row["letters"].get(QAF, 0) == 1
    assert row["letters"].get("ك", 0) == 0


def test_a_pending_word_and_a_word_the_result_lacks_are_ungraded_with_nothing_counted():
    result = {"final": [final(2, mp.PENDING, [mismatch(TA, QAF), tashkeel(FATHA, KASRA)]),
                        final(4, mp.CORRECT)]}
    rows = rows_of_item(item(), result)
    assert [row["graded"] for row in rows] == [False, False, True, False]
    for row in (rows[0], rows[1], rows[3]):
        assert (row["pairs"], row["swaps"], row["drops"]) == ([], [], [])
        assert row["slots"] == {"fatha": 0, "damma": 0, "kasra": 0}


# --- tashkeel: swaps, drops and what is neither ------------------------------------------------
def test_a_slot_heard_as_another_haraka_is_a_swap_and_heard_as_nothing_is_a_drop():
    errors = [tashkeel(FATHA, KASRA, 0), tashkeel(DAMMA, None, 1), tashkeel(KASRA, FATHA, 2)]
    (row, *_) = rows_of_item(item(("2", "3")), {"final": [final(2, mp.TASHKEEL_ERROR, errors), LATER]},
                             rows={2: ["بَ", "سُ", "مِ", "هَ"]})
    assert sorted(row["swaps"]) == [["fatha", "kasra", 0], ["kasra", "fatha", 2]]
    assert row["drops"] == [["damma", 1]]
    assert row["tashkeel"] == 3


def test_a_vowel_slot_heard_as_sukun_is_not_a_g9_swap():
    errors = [tashkeel(FATHA, SUKUN, 1), tashkeel(DAMMA, SUKUN, 2), tashkeel(KASRA, SUKUN, 3)]
    (row, *_) = rows_of_item(item(), {"final": [final(2, mp.TASHKEEL_ERROR, errors)]})
    assert row["swaps"] == []
    assert row["drops"] == []
    rows = [{**row, "letters": {}, "slots": {"fatha": 10, "damma": 10, "kasra": 10}}]
    assert rate(rows, POOLED_SWAPS) == {"events": 0, "denominator": 30, "per_1000": 0.0}


def test_a_mushaf_sukun_heard_as_a_haraka_is_not_one_of_the_six_swaps():
    errors = [tashkeel(None, FATHA, 1), tashkeel(None, KASRA, 2), tashkeel(None, None, 3)]
    (row, *_) = rows_of_item(item(), {"final": [final(2, mp.TASHKEEL_ERROR, errors)]})
    assert (row["swaps"], row["drops"]) == ([], [])


def test_one_slot_listed_twice_is_one_event():
    errors = [tashkeel(KASRA, FATHA, 1), tashkeel(KASRA, FATHA, 1)]
    (row, *_) = rows_of_item(item(("2", "3")), {"final": [final(2, mp.TASHKEEL_ERROR, errors), LATER]})
    assert row["swaps"] == [["kasra", "fatha", 1]]
    assert row["tashkeel"] == 2


def test_tashkeel_errors_are_read_off_a_consonant_flagged_word_too():
    errors = [mismatch("ب", "م", 0), tashkeel(DAMMA, FATHA, 2)]
    (row, *_) = rows_of_item(item(("2", "3")), {"final": [final(2, mp.MINOR, errors), LATER]})
    assert row["causes"] == ["other_consonant"]
    assert row["swaps"] == [["damma", "fatha", 2]]
    assert row["tashkeel"] == 1


def test_the_grade_lists_tashkeel_on_consonant_flagged_words_only_when_one_does():
    flagged = {"causes": ["other_consonant"], "tashkeel": 1}
    assert lists_tashkeel_on_consonant_flagged([flagged])
    assert not lists_tashkeel_on_consonant_flagged([{**flagged, "tashkeel": 0}])
    assert not lists_tashkeel_on_consonant_flagged([{"causes": ["tashkeel"], "tashkeel": 2}])
    assert not lists_tashkeel_on_consonant_flagged([{"causes": [], "tashkeel": 1}])


# --- eligible slots ----------------------------------------------------------------------------
def test_a_slot_is_a_phoneme_row_ending_in_a_haraka_and_a_long_vowel_row_is_none():
    (row, *_) = rows_of_item(item(), {"final": [final(2, mp.CORRECT), final(3, mp.CORRECT)]},
                             rows={2: ["مَ", "سُ", "هِ", "تَ", "اا", "ۦۦ"]})
    assert row["slots"] == {"fatha": 2, "damma": 1, "kasra": 1}


def test_waqf_words_and_the_last_graded_word_lose_their_final_consonants_slot():
    result = {"final": [final(2, mp.CORRECT), final(3, mp.CORRECT), final(4, mp.CORRECT),
                        final(5, mp.PENDING)]}
    rows = rows_of_item(item(), result, waqf={3},
                        rows={2: ["وَ", "يَ", "مُ"], 3: ["لَ", "هُ", "ۥۥ"], 4: PLAIN})
    by_word = {row["word"]: row["slots"] for row in rows}
    # و and ي keep their slots: a swap there is graded.
    assert by_word[2] == {"fatha": 2, "damma": 1, "kasra": 0}
    # the waqf word's final consonant is هُ, not the madd row after it.
    assert by_word[3] == {"fatha": 1, "damma": 0, "kasra": 0}
    # word 4 is the last graded word: its final row مُ leaves.
    assert by_word[4] == {"fatha": 1, "damma": 0, "kasra": 1}
    assert by_word[5] == {"fatha": 0, "damma": 0, "kasra": 0}


def test_an_ayah_final_word_loses_its_final_consonants_slot():
    phonemes = PHONEMES[:3]
    result = {"final": [final(2, mp.CORRECT), final(3, mp.CORRECT)]}
    rows = rows_of_item(item(("2", "3")), result, phonemes=phonemes, rows={2: PLAIN, 3: PLAIN})
    assert [row["slots"] for row in rows] == [
        {"fatha": 1, "damma": 1, "kasra": 1}, {"fatha": 1, "damma": 0, "kasra": 1}]


def test_a_swap_or_drop_on_the_excluded_final_group_is_kept_raw_and_is_no_event():
    """Muraja does emit errors at a group the denominator excludes (the last-graded-word proxy and
    the scorer's transcription end disagree), so the raw errors are kept apart and neither guard
    count holds an event without an eligible slot."""
    errors = [tashkeel(DAMMA, FATHA, 2), tashkeel(DAMMA, None, 2), tashkeel(FATHA, None, 0)]
    result = {"final": [final(2, mp.TASHKEEL_ERROR, errors)]}
    (row,) = rows_of_item(item(("2",)), result, rows={2: PLAIN})
    assert row["swaps"] == []
    assert row["drops"] == [["fatha", 0]]
    assert row["tashkeel_errors"] == [["damma", "fatha", 2], ["damma", None, 2], ["fatha", None, 0]]
    assert row["slots"] == {"fatha": 1, "damma": 0, "kasra": 1}
    assert [outcome["group"] for outcome in row["slot_outcomes"]] == [0, 1]


@pytest.mark.parametrize("tail", ["وو", "ںںں"])
def test_a_trailing_connection_group_is_trimmed_before_the_final_consonant_is_found(tail):
    """10:10 word 7 (سَلَٰمٞۚ) ends ``مُ``, ``وو``: the scorer trims the connection sound, so ``مُ`` is
    the final consonant and its damma slot is exempt."""
    rows = {2: ["بَ", "مُ", tail]}
    result = {"final": [final(2, mp.TASHKEEL_ERROR, [tashkeel(DAMMA, FATHA, 1)])]}
    (row,) = rows_of_item(item(("2",)), result, rows=rows, waqf={2})
    assert row["slots"] == {"fatha": 1, "damma": 0, "kasra": 0}
    assert row["swaps"] == []
    assert row["tashkeel_errors"] == [["damma", "fatha", 1]]
    # the same word, not exempt, keeps its damma slot and the event
    (kept, *_) = rows_of_item(item(("2", "3")), {"final": [result["final"][0], LATER]}, rows=rows)
    assert kept["slots"] == {"fatha": 1, "damma": 1, "kasra": 0}
    assert kept["swaps"] == [["damma", "fatha", 1]]


def test_a_trailing_long_vowel_row_is_the_final_consonant_so_the_haraka_before_it_stays():
    rows = {2: ["بَ", "مَ", "اا"]}
    result = {"final": [final(2, mp.TASHKEEL_ERROR, [tashkeel(FATHA, KASRA, 1)])]}
    (row,) = rows_of_item(item(("2",)), result, rows=rows)
    assert row["slots"] == {"fatha": 2, "damma": 0, "kasra": 0}
    assert row["swaps"] == [["fatha", "kasra", 1]]


def test_the_raw_tashkeel_tuples_are_kept_in_the_grades_order_duplicates_included():
    errors = [tashkeel(None, FATHA, 1), tashkeel(FATHA, SUKUN, 0), tashkeel(DAMMA, None, 2),
              tashkeel(DAMMA, None, 2)]
    result = {"final": [final(2, mp.TASHKEEL_ERROR, errors), LATER, final(4, mp.PENDING, errors)]}
    rows = rows_of_item(item(("2", "3", "4")), result)
    assert rows[0]["tashkeel_errors"] == [
        [None, "fatha", 1], ["fatha", "sukun", 0], ["damma", None, 2], ["damma", None, 2]]
    assert rows[0]["tashkeel"] == 4
    assert rows[1]["tashkeel_errors"] == [] == rows[2]["tashkeel_errors"]


def test_each_eligible_slot_has_an_explicit_outcome_and_no_error_is_never_a_match():
    errors = [tashkeel(FATHA, KASRA, 1), tashkeel(KASRA, None, 2), tashkeel(DAMMA, SUKUN, 3)]
    result = {"final": [final(2, mp.TASHKEEL_ERROR, errors), LATER]}
    (row, *_) = rows_of_item(item(("2", "3")), result, rows={2: ["وَ", "بَ", "سِ", "هُ", "مَ", "اا"]})
    assert row["slot_outcomes"] == [
        {"group": 0, "mark": "fatha", "carrier": True, "outcome": "no_reported_error", "heard": None},
        {"group": 1, "mark": "fatha", "carrier": False, "outcome": "swapped", "heard": "kasra"},
        {"group": 2, "mark": "kasra", "carrier": False, "outcome": "dropped", "heard": None},
        {"group": 3, "mark": "damma", "carrier": False, "outcome": "other", "heard": "sukun"},
        {"group": 4, "mark": "fatha", "carrier": False, "outcome": "no_reported_error", "heard": None},
    ]
    assert row["swaps"] == [["fatha", "kasra", 1]] and row["drops"] == [["kasra", 2]]


def test_a_swap_on_a_carrier_is_an_observed_swap():
    result = {"final": [final(2, mp.TASHKEEL_ERROR, [tashkeel(FATHA, KASRA, 0)]), LATER]}
    (row, *_) = rows_of_item(item(("2", "3")), result, rows={2: ["وَ", "بَ"]})
    assert row["slot_outcomes"][0] == {
        "group": 0, "mark": "fatha", "carrier": True, "outcome": "swapped", "heard": "kasra"}
    assert row["swaps"] == [["fatha", "kasra", 0]]


def test_the_slot_counts_are_the_outcomes_counted_and_an_ungraded_word_has_none():
    result = {"final": [final(2, mp.CORRECT), LATER, final(4, mp.PENDING)]}
    first, _, pending = rows_of_item(item(("2", "3", "4")), result, rows={2: ["وَ", "ءِ", "بَ", "سُ", "مَ"]})
    assert first["slots"] == {"fatha": 3, "damma": 1, "kasra": 1}
    assert first["drop_slots"] == {"fatha": 2, "damma": 1, "kasra": 0}
    outcomes = first["slot_outcomes"]
    assert [o["mark"] for o in outcomes].count("fatha") == first["slots"]["fatha"]
    assert sum(not o["carrier"] for o in outcomes if o["mark"] == "fatha") == first["drop_slots"]["fatha"]
    assert pending["slot_outcomes"] == [] and pending["drop_slots"] == {"fatha": 0, "damma": 0, "kasra": 0}


def test_a_carrier_stays_a_swap_slot_but_is_no_drop_slot_or_drop_event():
    errors = [tashkeel(FATHA, None, 0), tashkeel(FATHA, None, 1)]
    result = {"final": [final(2, mp.TASHKEEL_ERROR, errors), LATER]}
    (row, *_) = rows_of_item(item(("2", "3")), result, rows={2: ["وَ", "بَ", "مُ"]})
    assert row["slots"]["fatha"] == 2 and row["drop_slots"]["fatha"] == 1
    assert row["drops"] == [["fatha", 1]]
    assert [e[:2] for e in row["tashkeel_errors"]] == [["fatha", None]] * 2


def item_rows_with_text(texts: dict[int, str], result, rows, *, margins=("2", "3"), phonemes=PHONEMES):
    return item_rows(item(margins), result, mp.STRICT, phonemes=phonemes, rows_of=rows_by_word(rows),
                     printed_of=lambda word: texts.get(word, "كلمة"))


WAQF_SIGN = "\u06da"
TANWEEN = "\u064b"


@pytest.mark.parametrize("trigger", ["waqf sign", "last graded word", "ayah-final word"])
def test_a_trailing_bare_noon_is_trimmed_at_a_waqf_so_the_consonant_before_it_is_the_final_one(trigger):
    """10:21 word 17 (مَكۡرًاۚ): groups ``مَ ك رَ ن``. The pin's waqfTrimCount drops the trailing bare ن
    at a waqf, so ``رَ`` is the exempt final consonant, and the trimmed ن is no slot either."""
    rows = {2: ["مَ", "ك", "رَ", "ن"]}
    errors = [tashkeel(FATHA, KASRA, 2), tashkeel(FATHA, KASRA, 0)]
    if trigger == "waqf sign":
        result = {"final": [final(2, mp.TASHKEEL_ERROR, errors), LATER]}
        (row, *_) = item_rows_with_text({2: "مَكۡرًا" + WAQF_SIGN}, result, rows)
    elif trigger == "last graded word":
        result = {"final": [final(2, mp.TASHKEEL_ERROR, errors)]}
        (row,) = item_rows_with_text({}, result, rows, margins=("2",))
    else:
        result = {"final": [final(2, mp.TASHKEEL_ERROR, errors)]}
        (row,) = item_rows_with_text({}, result, rows, margins=("2",), phonemes=PHONEMES[:2])
    assert row["slots"] == {"fatha": 1, "damma": 0, "kasra": 0}
    assert [outcome["group"] for outcome in row["slot_outcomes"]] == [0]
    assert row["swaps"] == [["fatha", "kasra", 0]]
    assert [e[2] for e in row["tashkeel_errors"]] == [2, 0]


def test_the_same_word_away_from_a_waqf_keeps_every_slot():
    rows = {2: ["مَ", "ك", "رَ", "ن"]}
    result = {"final": [final(2, mp.TASHKEEL_ERROR, [tashkeel(FATHA, KASRA, 2)]), LATER]}
    (row, *_) = item_rows_with_text({2: "مَكۡرًا"}, result, rows)
    assert row["slots"] == {"fatha": 2, "damma": 0, "kasra": 0}
    assert row["swaps"] == [["fatha", "kasra", 2]]


def test_a_bare_noon_is_tanween_to_the_pin_even_when_it_is_a_root_letter():
    result = {"final": [final(2, mp.CORRECT), LATER]}
    (row, *_) = item_rows_with_text({2: "مِن" + WAQF_SIGN}, result, {2: ["مِ", "ن"]})
    assert row["slots"] == {"fatha": 0, "damma": 0, "kasra": 0}


def test_a_tanween_noon_with_kasra_is_trimmed_only_in_a_word_whose_text_has_tanween():
    result = {"final": [final(2, mp.CORRECT), LATER]}
    rows = {2: ["خَ", "يَ", "رَ", "نِ"]}
    (tanween, *_) = item_rows_with_text({2: "خَيۡرًا" + WAQF_SIGN}, result, rows)
    assert tanween["slots"] == {"fatha": 2, "damma": 0, "kasra": 0}       # رَ exempt, نِ trimmed
    (plain, *_) = item_rows_with_text({2: "خَيۡرَنِ" + WAQF_SIGN}, result, rows)
    assert plain["slots"] == {"fatha": 3, "damma": 0, "kasra": 0}         # نِ is the final consonant


def test_a_real_kasra_noon_of_a_waqf_word_without_tanween_is_the_exempt_final_consonant():
    result = {"final": [final(2, mp.CORRECT), LATER]}
    (row, *_) = item_rows_with_text({2: "عَنِ" + WAQF_SIGN}, result, {2: ["عَ", "نِ"]})
    assert row["slots"] == {"fatha": 1, "damma": 0, "kasra": 0}


def test_a_kept_grade_with_a_consonant_deletion_on_an_eligible_group_reports_no_matched_heard_mark():
    """36:9 word 5 (ددَ) at the pin: the kept grade deletes a د in group 1; a deletion is no
    evidence of what was heard on that slot."""
    errors = [deletion("س", 1)]
    result = {"final": [final(2, mp.MINOR, errors), LATER]}
    (row, *_) = rows_of_item(item(("2", "3")), result, rows={2: ["بَ", "سَ", "مُ"]})
    assert row["slot_outcomes"][1] == {
        "group": 1, "mark": "fatha", "carrier": False, "outcome": "no_reported_error", "heard": None}
    assert row["slots"] == {"fatha": 2, "damma": 1, "kasra": 0}
    assert (row["swaps"], row["drops"]) == ([], [])


@pytest.mark.parametrize("replicates", [-1, 0, 1])
def test_a_bootstrap_of_fewer_than_two_replicates_is_refused(replicates):
    base, h448 = sparse_rows()
    with pytest.raises(ValueError):
        paired_difference(base, h448, pair_unit(TA, QAF), replicates=replicates)
    with pytest.raises(ValueError):
        guard(base, h448, pair_unit(TA, QAF), replicates=replicates)


def test_two_replicates_are_enough_and_never_publish_a_nonfinite_number():
    base, h448 = surah_rows({1, 2, 3, 4, 5})
    entry = guard(base, h448, pair_unit(TA, QAF), replicates=2)
    json.dumps(entry, allow_nan=False)


# --- rates -------------------------------------------------------------------------------------
def word(key="k", number=1, surah=1, *, graded=True, flagged=False, pairs=(), letters=None,
         slots=None, swaps=(), drops=(), causes=(), tashkeel_errors=0, gating=True,
         drop_slots=None) -> dict:
    return {"key": key, "word": number, "surah": surah, "gating": gating, "graded": graded,
            "flagged": flagged, "causes": list(causes), "pairs": [list(p) for p in pairs],
            "letters": letters or {}, "tashkeel": tashkeel_errors,
            "swaps": [list(s) for s in swaps], "drops": [list(d) for d in drops],
            "slots": slots or {"fatha": 0, "damma": 0, "kasra": 0},
            "drop_slots": drop_slots or {"fatha": 0, "damma": 0, "kasra": 0}}


def test_the_directed_pairs_are_every_target_pair_both_ways():
    assert len(DIRECTED_PAIRS) == 2 * len(TARGET_PAIRS) == len(set(DIRECTED_PAIRS))
    assert (TA, QAF) in DIRECTED_PAIRS and (QAF, TA) in DIRECTED_PAIRS
    assert {"↔".join(sorted(pair)) for pair in DIRECTED_PAIRS} == set(TARGET_PAIRS)
    assert len(SWAPS) == 6 and ("fatha", "damma") in SWAPS and ("kasra", "fatha") in SWAPS
    assert all(a != b for a, b in SWAPS)


def test_a_pair_rate_is_the_words_with_the_event_per_1000_graded_words_holding_the_letter():
    rows = [word(number=1, letters={TA: 1}, pairs=[(TA, QAF)]),
            word(number=2, letters={TA: 2}),
            word(number=3, letters={TA: 1}),
            word(number=4, letters={TA: 1}),
            word(number=5, letters={}, pairs=[(QAF, TA)]),           # holds no ط: not at risk
            word(number=6, letters={TA: 1}, pairs=[(TA, QAF)], graded=False)]
    assert rate(rows, pair_unit(TA, QAF)) == {"events": 1, "denominator": 4, "per_1000": 250.0}


def test_the_shown_version_of_a_pair_rate_counts_only_words_the_app_shows_as_not_correct():
    rows = [word(number=1, letters={"ح": 1}, pairs=[("ح", "ه")], flagged=True),
            word(number=2, letters={"ح": 1}, pairs=[("ح", "ه")], flagged=False),   # forgiven
            word(number=3, letters={"ح": 1})]
    assert rate(rows, pair_unit("ح", "ه"))["events"] == 2
    shown = rate(rows, pair_unit("ح", "ه", shown=True))
    assert (shown["events"], shown["denominator"]) == (1, 3)


def test_a_rate_without_a_denominator_is_none_not_zero_and_does_not_raise():
    empty = rate([], pair_unit(TA, QAF))
    assert empty == {"events": 0, "denominator": 0, "per_1000": None}
    assert rate([word()], POOLED_SWAPS)["per_1000"] is None


def test_a_swap_rate_is_the_slots_heard_as_another_haraka_per_1000_slots_of_the_expected_mark():
    rows = [word(number=1, slots={"fatha": 4, "damma": 2, "kasra": 0}, swaps=[("fatha", "kasra", 1)]),
            word(number=2, slots={"fatha": 6, "damma": 0, "kasra": 4},
                 swaps=[("fatha", "damma", 0), ("kasra", "fatha", 3)])]
    assert rate(rows, swap_unit("fatha", "kasra")) == {"events": 1, "denominator": 10, "per_1000": 100.0}
    assert rate(rows, swap_unit("fatha", "damma"))["per_1000"] == 100.0
    assert rate(rows, swap_unit("kasra", "fatha")) == {"events": 1, "denominator": 4, "per_1000": 250.0}
    assert rate(rows, swap_unit("damma", "kasra")) == {"events": 0, "denominator": 2, "per_1000": 0.0}
    assert rate(rows, POOLED_SWAPS) == {"events": 3, "denominator": 16, "per_1000": 187.5}


def test_a_swap_listed_twice_for_one_slot_counts_once():
    rows = [word(slots={"fatha": 10, "damma": 0, "kasra": 0},
                 swaps=[("fatha", "kasra", 1), ("fatha", "kasra", 1)])]
    assert rate(rows, POOLED_SWAPS)["events"] == 1


def test_drops_and_ungraded_words_are_not_swaps_or_slots():
    rows = [word(slots={"fatha": 5, "damma": 0, "kasra": 0}, drops=[("fatha", 1)]),
            word(number=2, graded=False, slots={"fatha": 5, "damma": 0, "kasra": 0},
                 swaps=[("fatha", "kasra", 1)])]
    assert rate(rows, POOLED_SWAPS) == {"events": 0, "denominator": 5, "per_1000": 0.0}


def test_a_drop_rate_is_over_the_non_carrier_slots_while_a_swap_rate_keeps_the_carriers():
    rows = [word(slots={"fatha": 4, "damma": 0, "kasra": 0}, drop_slots={"fatha": 2, "damma": 0, "kasra": 0},
                 swaps=[("fatha", "kasra", 0)], drops=[("fatha", 1)])]
    assert rate(rows, swap_unit("fatha", "kasra")) == {"events": 1, "denominator": 4, "per_1000": 250.0}
    assert rate(rows, drop_unit("fatha")) == {"events": 1, "denominator": 2, "per_1000": 500.0}
    assert rate(rows, drop_unit("damma")) == {"events": 0, "denominator": 0, "per_1000": None}


# --- paired differences ------------------------------------------------------------------------
def surah_rows(h448_event_surahs: set[int], *, per_surah: int = 4, event_in_base=()) -> tuple[list, list]:
    """Words of ``SURAH_COUNT`` surahs each holding a ط; h448 hears ق in every word of the
    ``h448_event_surahs``."""
    base, h448 = [], []
    for surah in range(1, SURAH_COUNT + 1):
        for number in range(1, per_surah + 1):
            key = f"k{surah}"
            base.append(word(key, number, surah, letters={TA: 1},
                             pairs=[(TA, QAF)] if (surah, number) in event_in_base else ()))
            h448.append(word(key, number, surah, letters={TA: 1},
                             pairs=[(TA, QAF)] if surah in h448_event_surahs else ()))
    return base, h448


def test_the_seed_and_the_replicate_count_are_the_specs():
    assert SEED == "clean-tlog-substitution-sizing-2026-12"
    assert REPLICATES == 10_000


def test_the_difference_is_h448_minus_base_per_1000_each_over_its_own_graded_words():
    base = [word(number=n, letters={TA: 1}, surah=n, pairs=[(TA, QAF)] if n == 1 else ())
            for n in range(1, 5)]
    h448 = [word(number=n, letters={TA: 1}, surah=n, pairs=[(TA, QAF)] if n <= 2 else (),
                 graded=n != 4)
            for n in range(1, 5)]
    diff = paired_difference(base, h448, pair_unit(TA, QAF), replicates=200)
    expected = rate(h448, pair_unit(TA, QAF))["per_1000"] - rate(base, pair_unit(TA, QAF))["per_1000"]
    assert diff["point"] == pytest.approx(expected)
    assert expected == pytest.approx(2 / 3 * 1000 - 250)


def test_discordant_counts_the_units_exactly_one_model_has():
    base = [word(number=1, letters={TA: 1}, pairs=[(TA, QAF)]),
            word(number=2, letters={TA: 1}, pairs=[(TA, QAF)]),
            word(number=3, letters={TA: 1}),
            word(number=4, letters={TA: 1})]
    h448 = [word(number=1, letters={TA: 1}, pairs=[(TA, QAF)]),
            word(number=2, letters={TA: 1}),
            word(number=3, letters={TA: 1}, pairs=[(TA, QAF)]),
            word(number=4, letters={TA: 1}, pairs=[(TA, QAF)])]
    assert paired_difference(base, h448, pair_unit(TA, QAF), replicates=100)["discordant"] == 3


def test_discordant_slots_are_matched_by_item_word_and_group():
    slots = {"fatha": 5, "damma": 0, "kasra": 0}
    base = [word(slots=slots, swaps=[("fatha", "kasra", 1), ("fatha", "damma", 2)])]
    h448 = [word(slots=slots, swaps=[("fatha", "kasra", 1), ("fatha", "damma", 4)])]
    assert paired_difference(base, h448, POOLED_SWAPS, replicates=100)["discordant"] == 2


def test_identical_models_differ_by_exactly_zero_in_every_replicate_of_the_shared_draw():
    rows, _ = surah_rows(set(), event_in_base={(1, 1), (3, 2), (7, 4), (9, 1)})
    diff = paired_difference(rows, [dict(row) for row in rows], pair_unit(TA, QAF), replicates=500)
    assert diff["point"] == 0.0
    assert (diff["lower"], diff["upper"], diff["se"]) == (0.0, 0.0, 0.0)
    assert diff["discordant"] == 0


def test_the_bootstrap_resamples_whole_surahs_not_words():
    """h448 hears ق in every ط word of five of ten surahs: 40 words, point 500. Resampling words
    would give an SE near 3; resampling the ten surahs gives one near 158."""
    base, h448 = surah_rows({1, 2, 3, 4, 5})
    diff = paired_difference(base, h448, pair_unit(TA, QAF), replicates=2000)
    assert diff["point"] == 500.0
    assert 100 < diff["se"] < 230
    assert diff["lower"] < 500.0 < diff["upper"]
    assert diff["lower"] >= 0.0 and diff["upper"] <= 1000.0
    assert diff["discordant"] == 20


def test_the_difference_is_deterministic():
    base, h448 = surah_rows({2, 4, 6})
    first = paired_difference(base, h448, pair_unit(TA, QAF), replicates=300)
    assert paired_difference(base, h448, pair_unit(TA, QAF), replicates=300) == first


def test_a_difference_without_a_denominator_is_none_and_does_not_raise():
    diff = paired_difference([word()], [word()], pair_unit(TA, QAF), replicates=50)
    assert diff == {"point": None, "lower": None, "upper": None, "se": None, "discordant": 0}


def test_a_difference_with_no_events_in_either_model_is_zero_and_does_not_raise():
    base, h448 = surah_rows(set())
    diff = paired_difference(base, h448, pair_unit(TA, QAF), replicates=100)
    assert diff["point"] == 0.0 and diff["discordant"] == 0


def sparse_rows() -> tuple[list, list]:
    """Ten ط words in surah 1, all heard as ق by h448 only; surah 2 has no opportunity at all."""
    base = [word("a", n, 1, letters={TA: 1}) for n in range(1, 11)]
    h448 = [word("a", n, 1, letters={TA: 1}, pairs=[(TA, QAF)]) for n in range(1, 11)]
    for rows in (base, h448):
        rows += [word("b", n, 2) for n in range(1, 4)]
    return base, h448


def test_a_difference_with_an_undefined_replicate_publishes_no_uncertainty_not_nan_or_infinity():
    base, h448 = sparse_rows()
    diff = paired_difference(base, h448, pair_unit(TA, QAF), replicates=500)
    assert diff == {"point": 1000.0, "lower": None, "upper": None, "se": None, "discordant": 10}
    json.dumps(diff, allow_nan=False)


def test_a_guard_whose_margin_is_undefined_is_reported_only_and_serialises():
    base, h448 = sparse_rows()
    entry = guard(base, h448, pair_unit(TA, QAF), replicates=500)
    assert (entry["se_look"], entry["se_confirm"], entry["m"]) == (None, None, None)
    assert entry["demoted"] is True
    assert entry["discordant"] == 10 and entry["h448_rate"] == 1000.0
    json.dumps(entry, allow_nan=False)


def test_a_defined_guard_is_the_difference_its_projection_and_its_demotion():
    base, h448 = surah_rows({1, 2, 3, 4, 5})
    entry = guard(base, h448, pair_unit(TA, QAF), replicates=300)
    assert entry["difference"] == paired_difference(base, h448, pair_unit(TA, QAF), replicates=300)
    assert entry["se_look"] == entry["difference"]["se"] and entry["discordant"] == 20
    assert entry["m"] == pytest.approx(margin(project_se(entry["se_look"])))
    assert entry["h448_rate"] == 500.0
    assert entry["demoted"] is is_demoted(entry["m"], 500.0, 20)


# --- the guard arithmetic ----------------------------------------------------------------------
def test_the_confirm_projection_and_the_margin_are_the_specs():
    assert CONFIRM_SCALE == pytest.approx(math.sqrt(2828 / 5428))
    assert MARGIN_FACTOR == 3.6 and MIN_DISCORDANT == 10
    assert project_se(100.0) == pytest.approx(100 * math.sqrt(2828 / 5428))
    assert margin(10.0) == pytest.approx(36.0)


@pytest.mark.parametrize("m, h448_rate, discordant, demoted", [
    (26.0, 39.0, 19, False),        # today's G8
    (1.4, 7.8, 538, False),         # today's G9
    (40.0, 39.0, 19, True),         # the margin is larger than h448's own rate
    (39.0, 39.0, 19, False),        # strictly larger
    (26.0, 39.0, 9, True),          # fewer than 10 discordant units
    (26.0, 39.0, 10, False),
])
def test_a_guard_is_demoted_when_its_margin_exceeds_h448s_rate_or_few_units_differ(
        m, h448_rate, discordant, demoted):
    assert is_demoted(m, h448_rate, discordant) is demoted


def test_an_undefined_margin_or_rate_demotes_the_guard_and_projects_to_none():
    assert is_demoted(None, 5.0, 500) is True
    assert is_demoted(1.0, None, 500) is True
    assert project_se(None) is None and margin(None) is None


# --- the allowlist -----------------------------------------------------------------------------
def test_the_pinned_digests_are_the_committed_files():
    import hashlib

    assert MANIFEST_SHA256["base"].startswith("99667a7d") and MANIFEST_SHA256["base"].endswith("b906")
    assert MANIFEST_SHA256["h448"].startswith("5c4dcd43") and MANIFEST_SHA256["h448"].endswith("ddb")
    assert QURAN_DB_SHA256 == "5ce204f349deb4484a9fd04fa35ac020965a7af77705ecad8de7b2514c357c56"
    for model, path in MANIFEST_PATHS.items():
        assert hashlib.sha256(path.read_bytes()).hexdigest() == MANIFEST_SHA256[model]


def test_the_two_committed_manifests_and_quran_db_are_accepted():
    require_inputs(MANIFEST_PATHS)
    require_inputs(MANIFEST_PATHS, QURAN_DB)


def test_a_manifest_under_another_path_is_refused_even_with_the_right_bytes(tmp_path):
    copy = tmp_path / "manifest.json.gz"
    shutil.copy(MANIFEST_PATHS["base"], copy)
    with pytest.raises(ValueError):
        require_inputs({"base": copy, "h448": MANIFEST_PATHS["h448"]})


def test_another_manifest_is_refused(tmp_path):
    other = tmp_path / "manifest.json.gz"
    other.write_bytes(gzip.compress(b'{"frame": {}, "items": [], "producer": {}}'))
    with pytest.raises(ValueError):
        require_inputs({"base": other, "h448": MANIFEST_PATHS["h448"]})
    with pytest.raises(ValueError):
        require_inputs({"base": MANIFEST_PATHS["base"], "h448": other})


def test_the_models_manifests_cannot_be_swapped():
    with pytest.raises(ValueError):
        require_inputs({"base": MANIFEST_PATHS["h448"], "h448": MANIFEST_PATHS["base"]})


def test_no_third_model_and_no_missing_model_is_accepted(tmp_path):
    third = tmp_path / "manifest.json.gz"
    shutil.copy(MANIFEST_PATHS["base"], third)
    with pytest.raises(ValueError):
        require_inputs({**MANIFEST_PATHS, "third": third})
    with pytest.raises(ValueError):
        require_inputs({"base": MANIFEST_PATHS["base"]})


def test_another_quran_db_is_refused(tmp_path):
    other = tmp_path / "quran.db"
    other.write_bytes(b"not the pinned database")
    with pytest.raises(ValueError):
        require_inputs(MANIFEST_PATHS, other)


def test_only_the_regression_and_pin_commits_are_accepted():
    assert REGRESSION_COMMIT == mp.CURRENT_COMMIT and PIN_COMMIT == mp.SUKUN_COMMIT
    assert require_commit(REGRESSION_COMMIT) in (None, REGRESSION_COMMIT)
    assert require_commit(PIN_COMMIT) in (None, PIN_COMMIT)
    for commit in (mp.MURAJA_COMMIT, "", "0" * 40):
        with pytest.raises(ValueError):
            require_commit(commit)


# --- the frame regression check ----------------------------------------------------------------
def frame_row(key: str, number: int, *, base=(True, False, ()), h448=(True, False, ())) -> dict:
    def grade(values):
        graded, flagged, causes = values
        return {"graded": graded, "flagged": flagged, "causes": list(causes)}
    return {"key": key, "word": number, "base": grade(base), "h448": grade(h448)}


def test_rows_that_match_the_frame_pass_for_their_own_model_only():
    rows = [word("a", 1), word("a", 2, flagged=True, causes=["skipped"]),
            word("a", 3, graded=False)]
    frame = [frame_row("a", 1), frame_row("a", 2, base=(True, True, ["skipped"])),
             frame_row("a", 3, base=(False, False, ())), frame_row("b", 1)]
    check_against_frame(rows, frame, "base")
    with pytest.raises(ValueError):
        check_against_frame(rows, frame, "h448")


@pytest.mark.parametrize("change", [{"flagged": True, "causes": ["skipped"]}, {"graded": False},
                                    {"causes": ["tashkeel"]}])
def test_a_word_graded_flagged_or_caused_differently_from_the_frame_is_refused(change):
    rows = [{**word("a", 1), **change}]
    with pytest.raises(ValueError):
        check_against_frame(rows, [frame_row("a", 1)], "base")


def test_a_frame_word_of_a_replayed_item_that_the_rows_lack_is_refused():
    with pytest.raises(ValueError):
        check_against_frame([word("a", 1)], [frame_row("a", 1), frame_row("a", 2)], "base")


def test_a_row_the_frame_lacks_is_refused():
    with pytest.raises(ValueError):
        check_against_frame([word("a", 1), word("a", 2)], [frame_row("a", 1)], "base")


# --- the words file ----------------------------------------------------------------------------
def test_the_words_file_round_trips_and_is_byte_deterministic(tmp_path):
    rows = [{**word("a", 1, pairs=[(TA, QAF)], letters={TA: 1}), "model": "base",
             "scoring": "strict"}]
    first, second = tmp_path / "one.jsonl.gz", tmp_path / "two.jsonl.gz"
    write_words(rows, first)
    write_words(rows, second)
    assert first.read_bytes() == second.read_bytes()
    assert read_words(first) == rows


# --- the replay through the harness ------------------------------------------------------------
REGRESSION_HARNESS = mp.Harness.locate(commit=mp.CURRENT_COMMIT)
PIN_HARNESS = mp.Harness.locate(commit=mp.SUKUN_COMMIT)
needs_regression_harness = pytest.mark.skipif(
    REGRESSION_HARNESS is None, reason="the Muraja harness at 028bc51 is not built here")
needs_pin_harness = pytest.mark.skipif(
    PIN_HARNESS is None, reason="the Muraja harness at the 18d300b4 pin is not built here")


@pytest.fixture(scope="module")
def manifests() -> dict[str, dict]:
    return {model: read_manifest(path) for model, path in MANIFEST_PATHS.items()}


@pytest.fixture(scope="module")
def frame() -> list[dict]:
    return read_frame()


def slice_of(manifest: dict, every: int = 160) -> dict:
    return {**manifest, "items": manifest["items"][::every]}


@pytest.fixture(scope="module")
def text() -> mp.MurajaText:
    return mp.MurajaText(QURAN_DB)


@needs_regression_harness
@pytest.mark.parametrize("model", ["base", "h448"])
def test_a_slice_of_items_replayed_at_028bc51_gives_the_frames_strict_grades(
        model, manifests, frame, text):
    sliced = slice_of(manifests[model])
    replayed = replay(sliced, harness=REGRESSION_HARNESS, text=text)
    assert set(replayed) == set(SCORINGS)
    margin_words = sum(len(entry["margins"]) for entry in sliced["items"])
    assert all(len(rows) == margin_words for rows in replayed.values())
    assert any(row["flagged"] for row in replayed["strict"])
    check_against_frame(replayed["strict"], frame, model)


@needs_pin_harness
def test_a_slice_of_items_replayed_at_the_pin_has_every_field_under_both_scorings(manifests, text):
    sliced = slice_of(manifests["base"])
    replayed = replay(sliced, harness=PIN_HARNESS, text=text)
    for scoring, rows in replayed.items():
        assert rows, scoring
        for row in rows:
            assert {"key", "surah", "word", "gating", "graded", "flagged", "causes", "pairs",
                    "letters", "tashkeel", "swaps", "drops", "slots"} <= set(row)
    graded = [row for row in replayed["strict"] if row["graded"]]
    assert sum(sum(row["slots"].values()) for row in graded) > 0
    assert sum(row["tashkeel"] for row in graded) > 0


@pytest.mark.parametrize("commit, harness, built", [
    (mp.CURRENT_COMMIT, REGRESSION_HARNESS, REGRESSION_HARNESS is not None),
    (mp.SUKUN_COMMIT, PIN_HARNESS, PIN_HARNESS is not None),
])
def test_the_grade_lists_tashkeel_errors_on_consonant_flagged_words_at_each_commit(
        commit, harness, built, manifests, text):
    if not built:
        pytest.skip(f"the Muraja harness at {commit} is not built here")
    replayed = replay(slice_of(manifests["base"]), harness=harness, text=text)
    assert lists_tashkeel_on_consonant_flagged(replayed["strict"])


@needs_regression_harness
@pytest.mark.slow
@pytest.mark.parametrize("model", ["base", "h448"])
def test_every_word_replayed_at_028bc51_has_the_frames_graded_flagged_and_causes(
        model, manifests, frame, text):
    replayed = replay(manifests[model], harness=REGRESSION_HARNESS, text=text)
    assert len(replayed["strict"]) == 40139
    check_against_frame(replayed["strict"], frame, model)


# --- the grader database ------------------------------------------------------------------------
def installed_grader_databases() -> list[Path]:
    return [Path(h.quran_db) for h in (REGRESSION_HARNESS, PIN_HARNESS) if h is not None]


def test_the_grader_database_the_installed_harnesses_open_is_verified():
    databases = installed_grader_databases()
    if not databases:
        pytest.skip("no Muraja harness is built here")
    for database in databases:
        require_grader_database(database)


def test_a_file_that_is_not_the_verified_grader_database_is_refused(tmp_path):
    other = tmp_path / "quran.db"
    other.write_bytes(b"not a grader database")
    with pytest.raises(ValueError):
        require_grader_database(other)
    with pytest.raises(ValueError):
        require_grader_database(QURAN_DB)      # the pinned input is not the split the harness opens


def test_a_tampered_copy_of_the_installed_grader_database_is_refused(tmp_path):
    databases = installed_grader_databases()
    if not databases:
        pytest.skip("no Muraja harness is built here")
    copy = tmp_path / "quran.db"
    shutil.copy(databases[0], copy)
    with sqlite3.connect(copy) as connection:
        connection.execute("UPDATE ayahs SET phonemes = phonemes || 'x' WHERE surah = 1 AND ayah = 1")
    with pytest.raises(ValueError):
        require_grader_database(copy)


@needs_pin_harness
def test_a_harness_with_an_unverified_grader_database_is_refused_before_any_grading(
        manifests, text, tmp_path):
    """The pinned ``data/quran.db`` the Python side reads has the right digest (``text`` is built on
    it); the database the harness binary opens must be verified on its own."""
    other = tmp_path / "quran.db"
    other.write_bytes(b"not a grader database")
    unverified = dataclasses.replace(PIN_HARNESS, quran_db=other)
    with pytest.raises(ValueError):
        replay(slice_of(manifests["base"], every=4000), harness=unverified, text=text)


# --- the committed words, provenance and report ------------------------------------------------
@pytest.fixture(scope="module")
def words() -> list[dict]:
    return read_words(OUT / "words.jsonl.gz")


def select(words, model, scoring, population="frame"):
    return [row for row in words if row["model"] == model and row["scoring"] == scoring
            and (population == "frame" or row["gating"])]


def test_the_words_hold_every_margin_word_of_each_model_under_each_scoring(words, manifests):
    expected = sorted((entry["key"], int(w)) for entry in manifests["base"]["items"]
                      for w in entry["margins"])
    assert len(expected) == 40139
    assert len(words) == 4 * 40139
    gating = {entry["key"] for entry in manifests["base"]["items"] if entry["gating"]}
    for model in ("base", "h448"):
        for scoring in SCORINGS:
            rows = select(words, model, scoring)
            assert [(row["key"], row["word"]) for row in rows] == expected
            assert all(row["gating"] == (row["key"] in gating) for row in rows)
            assert len(select(words, model, scoring, "gating")) == 26510


def test_the_words_carry_the_row_fields(words):
    fields = {"key", "surah", "word", "gating", "graded", "flagged", "causes", "pairs", "letters",
              "tashkeel", "swaps", "drops", "slots", "model", "scoring"}
    assert all(fields <= set(row) for row in words)
    assert {row["model"] for row in words} == {"base", "h448"}
    assert {row["scoring"] for row in words} == set(SCORINGS)


def test_the_provenance_lists_base_and_h448_and_nothing_else():
    path = OUT / "provenance.json"
    text = path.read_text(encoding="utf-8")
    record = json.loads(text)
    assert len(record["parents"]) == 2
    base = [p for p in record["parents"] if p.get("name") == "muaalem-base"]
    h448 = [p for p in record["parents"] if p.get("sha256") ==
            "eadc3f7504653cf4f88f4fb77482e1eb0f307e786ca5844d54ad72bc5483aa7a"]
    assert len(base) == len(h448) == 1
    assert {entry["sha256"] for entry in record["label_files"]} >= set(MANIFEST_SHA256.values())
    assert {"fresh.look"} == {s["role"] for s in record["data_slices"] if "role" in s}
    assert "confirm" not in text
    assert lineage.scan_text(str(path), text) == []


def test_the_report_text_names_no_excluded_lineage():
    text = REPORT_MD.read_text(encoding="utf-8")
    assert lineage.scan_text(str(REPORT_MD), text) == []
    assert "base" in text and "h448" in text and "G8" in text and "G9" in text


@pytest.fixture(scope="module")
def report() -> dict:
    return json.loads(REPORT_JSON.read_text(encoding="utf-8"))


def test_the_report_records_its_pins(report):
    assert report["seed"] == SEED and report["replicates"] == REPLICATES
    assert report["pin_commit"] == PIN_COMMIT and report["regression_commit"] == REGRESSION_COMMIT
    assert set(report["populations"]) == set(POPULATIONS)
    assert report["tashkeel_listed_on_consonant_flagged"] == {PIN_COMMIT: True, REGRESSION_COMMIT: True}


def check_cell(cell, rows):
    assert set(cell["pairs"]) == {f"{a}→{b}" for a, b in DIRECTED_PAIRS}
    assert set(cell["pairs_shown"]) == set(cell["pairs"])
    assert set(cell["swaps"]) == {f"{a}→{b}" for a, b in SWAPS}
    for a, b in DIRECTED_PAIRS:
        assert cell["pairs"][f"{a}→{b}"] == rate(rows, pair_unit(a, b))
        assert cell["pairs_shown"][f"{a}→{b}"] == rate(rows, pair_unit(a, b, shown=True))
    for a, b in SWAPS:
        assert cell["swaps"][f"{a}→{b}"] == rate(rows, swap_unit(a, b))
    assert cell["pooled_swaps"] == rate(rows, POOLED_SWAPS)


def test_the_report_rates_of_h448_on_the_gating_set_are_the_words_rates(report, words):
    cell = report["populations"]["gating"]["models"]["h448"]["strict"]
    check_cell(cell, select(words, "h448", "strict", "gating"))


@pytest.mark.slow
@pytest.mark.parametrize("population", POPULATIONS)
@pytest.mark.parametrize("model", ["base", "h448"])
@pytest.mark.parametrize("scoring", SCORINGS)
def test_every_report_rate_is_the_words_rate(report, words, population, model, scoring):
    cell = report["populations"][population]["models"][model][scoring]
    check_cell(cell, select(words, model, scoring, population))


@pytest.mark.parametrize("population", POPULATIONS)
def test_the_guards_are_ta_as_qaf_and_the_pooled_swaps_with_their_margins(report, words, population):
    cell = report["populations"][population]
    for guard, unit in (("G8", pair_unit(TA, QAF)), ("G9", POOLED_SWAPS)):
        entry = cell["guards"][guard]
        base, h448 = (select(words, model, "strict", population) for model in ("base", "h448"))
        assert entry["difference"] == paired_difference(base, h448, unit)
        assert entry["h448_rate"] == rate(h448, unit)["per_1000"]
        assert entry["discordant"] == entry["difference"]["discordant"]
        assert entry["se_look"] == entry["difference"]["se"]
        assert entry["se_confirm"] == pytest.approx(project_se(entry["se_look"]))
        assert entry["m"] == pytest.approx(margin(entry["se_confirm"]))
        assert entry["demoted"] is is_demoted(entry["m"], entry["h448_rate"], entry["discordant"])


# --- review round 1: the committed words keep their evidence and their counts follow it --------------
HARAKAS = ("fatha", "damma", "kasra")


def test_the_words_carry_the_raw_tashkeel_and_the_slot_outcomes(words):
    assert all({"tashkeel_errors", "slot_outcomes", "drop_slots"} <= set(row) for row in words)


def test_every_counted_swap_and_drop_sits_on_an_eligible_slot_and_the_slot_counts_follow_the_outcomes(
        words):
    for row in words:
        outcomes = row["slot_outcomes"]
        by_group = {outcome["group"]: outcome for outcome in outcomes}
        assert len(by_group) == len(outcomes), row["key"]
        assert row["tashkeel"] == len(row["tashkeel_errors"])
        for mark in HARAKAS:
            assert row["slots"][mark] == sum(o["mark"] == mark for o in outcomes)
            assert row["drop_slots"][mark] == sum(o["mark"] == mark and not o["carrier"] for o in outcomes)
        for mark, heard, group in row["swaps"]:
            assert by_group[group]["outcome"] == "swapped"
            assert (by_group[group]["mark"], by_group[group]["heard"]) == (mark, heard)
        for mark, group in row["drops"]:
            assert by_group[group]["outcome"] == "dropped" and not by_group[group]["carrier"]
        assert len(row["swaps"]) == sum(o["outcome"] == "swapped" for o in outcomes)
        assert len(row["drops"]) == sum(o["outcome"] == "dropped" for o in outcomes)
        if not row["graded"]:
            assert not outcomes and not row["tashkeel_errors"]


def test_h448s_swap_at_the_excluded_final_group_of_2_8_is_raw_only(words):
    (row,) = [r for r in words if (r["model"], r["scoring"], r["key"], r["word"]) ==
              ("h448", "strict", "clean:clean-00053-of-00411:286", 8)]
    assert ["fatha", "damma", 6] in row["tashkeel_errors"]
    assert [swap for swap in row["swaps"] if swap[2] == 6] == []
    assert 6 not in [outcome["group"] for outcome in row["slot_outcomes"]]


def test_the_trailing_connection_group_of_10_10_word_7_does_not_hide_its_exempt_final_slot(words):
    graded = [r for r in words if r["key"] == "clean:clean-00010-of-00411:777" and r["word"] == 7
              and r["graded"]]
    assert graded
    assert all(row["slots"]["damma"] == 0 for row in graded)


# --- review round 1: the report -----------------------------------------------------------------
PAIR_LABELS = {f"{a}→{b}" for a, b in DIRECTED_PAIRS}
SWAP_LABELS = {f"{a}→{b}" for a, b in SWAPS}
DIFFERENCE_KEYS = {"point", "lower", "upper", "se", "discordant"}


def unit_of(kind: str, label: str | None):
    if kind == "pooled_swaps":
        return POOLED_SWAPS
    first, second = label.split("→")
    return pair_unit(first, second) if kind == "pairs" else swap_unit(first, second)


def recomputed_difference(words, population, scoring, kind, label):
    base, h448 = (select(words, model, scoring, population) for model in ("base", "h448"))
    return paired_difference(base, h448, unit_of(kind, label))


def test_the_report_pairs_every_reported_pair_and_swap_under_both_scorings_and_populations(report):
    for population in POPULATIONS:
        for scoring in SCORINGS:
            cell = report["populations"][population]["paired"][scoring]
            assert set(cell) == {"pairs", "swaps", "pooled_swaps"}
            assert set(cell["pairs"]) == PAIR_LABELS and set(cell["swaps"]) == SWAP_LABELS
            differences = [*cell["pairs"].values(), *cell["swaps"].values(), cell["pooled_swaps"]]
            assert all(set(d) == DIFFERENCE_KEYS for d in differences)


SAMPLED_CELLS = [
    ("gating", "strict", "pairs", "ط→ق"),
    ("gating", "shipped_default", "swaps", "fatha→kasra"),
    ("frame", "shipped_default", "pooled_swaps", None),
    ("frame", "strict", "pairs", "ق→ط"),
]


@pytest.mark.parametrize("population, scoring, kind, label", SAMPLED_CELLS)
def test_a_paired_cell_is_the_h448_minus_base_difference_of_the_words(
        report, words, population, scoring, kind, label):
    cell = report["populations"][population]["paired"][scoring]
    reported = cell[kind] if kind == "pooled_swaps" else cell[kind][label]
    assert reported == recomputed_difference(words, population, scoring, kind, label)


@pytest.mark.slow
@pytest.mark.parametrize("population", POPULATIONS)
@pytest.mark.parametrize("scoring", SCORINGS)
def test_every_paired_cell_is_the_h448_minus_base_difference_of_the_words(
        report, words, population, scoring):
    cell = report["populations"][population]["paired"][scoring]
    for label in sorted(PAIR_LABELS):
        assert cell["pairs"][label] == recomputed_difference(words, population, scoring, "pairs", label)
    for label in sorted(SWAP_LABELS):
        assert cell["swaps"][label] == recomputed_difference(words, population, scoring, "swaps", label)
    assert cell["pooled_swaps"] == recomputed_difference(words, population, scoring, "pooled_swaps", None)


@pytest.mark.parametrize("population", POPULATIONS)
def test_the_strict_guards_are_the_strict_paired_cells(report, population):
    cell = report["populations"][population]
    assert cell["guards"]["G8"]["difference"] == cell["paired"]["strict"]["pairs"]["ط→ق"]
    assert cell["guards"]["G9"]["difference"] == cell["paired"]["strict"]["pooled_swaps"]


def interval_text(difference: dict) -> str | None:
    if any(difference[key] is None for key in ("point", "lower", "upper")):
        return None
    return f"{difference['point']:.2f} [{difference['lower']:.2f}, {difference['upper']:.2f}]"


def test_the_markdown_lists_every_paired_difference_beside_its_population_scoring_and_label(report):
    lines = [line for line in REPORT_MD.read_text(encoding="utf-8").splitlines() if line.startswith("|")]
    for population in POPULATIONS:
        for scoring in SCORINGS:
            cell = report["populations"][population]["paired"][scoring]
            cells = [*((label, d) for label, d in cell["pairs"].items()),
                     *((label, d) for label, d in cell["swaps"].items()),
                     ("pooled six", cell["pooled_swaps"])]
            for label, difference in cells:
                shown = interval_text(difference) or "n/a"
                assert any(f"| {population} |" in line and f"| {scoring} |" in line
                           and f"| {label} |" in line and shown in line for line in lines), \
                    (population, scoring, label, shown)


def test_the_report_holds_no_nan_or_infinity_in_either_file(report):
    def refuse(constant):
        raise AssertionError(f"{constant} in {REPORT_JSON}")

    json.loads(REPORT_JSON.read_text(encoding="utf-8"), parse_constant=refuse)

    def finite(value):
        if isinstance(value, float):
            assert math.isfinite(value)
        elif isinstance(value, dict):
            for item_ in value.values():
                finite(item_)
        elif isinstance(value, list):
            for item_ in value:
                finite(item_)

    finite(report)
    markdown = REPORT_MD.read_text(encoding="utf-8")
    assert not re.search(r"\b(nan|inf|infinity)\b", markdown, re.IGNORECASE)


def test_a_reported_drop_rate_leaves_the_carriers_out_while_the_swap_rates_keep_them(report, words):
    cell = report["populations"]["gating"]["models"]["h448"]["strict"]
    rows = select(words, "h448", "strict", "gating")
    assert set(cell["drops"]) == set(HARAKAS)
    for mark in HARAKAS:
        assert cell["drops"][mark] == rate(rows, drop_unit(mark))
    assert cell["drops"]["fatha"]["denominator"] < cell["swaps"]["fatha→kasra"]["denominator"]
    assert cell["drops"]["kasra"]["denominator"] < cell["swaps"]["kasra→fatha"]["denominator"]


def test_the_markdown_says_carriers_leave_the_drop_denominators_only():
    lines = [line for line in REPORT_MD.read_text(encoding="utf-8").splitlines() if "و ا ء ي" in line]
    assert lines and all("drop" in line for line in lines)


# --- review round 2: the committed words and the report --------------------------------------------
def test_10_21_word_17_keeps_one_slot_because_the_waqf_trims_its_trailing_noon(words):
    graded = [r for r in words if r["key"] == "clean:clean-00011-of-00411:389" and r["word"] == 17
              and r["graded"]]
    assert graded
    for row in graded:
        assert row["slots"] == {"fatha": 1, "damma": 0, "kasra": 0}
        assert [outcome["group"] for outcome in row["slot_outcomes"]] == [0]
        assert [swap for swap in row["swaps"] if swap[2] != 0] == []


def test_a_slot_outcome_is_a_reported_swap_drop_or_other_mark_or_no_reported_error(words):
    outcomes = {o["outcome"] for row in words for o in row["slot_outcomes"]}
    assert {"swapped", "dropped", "no_reported_error"} <= outcomes
    assert outcomes <= {"swapped", "dropped", "other", "no_reported_error"}
    for row in words:
        for outcome in row["slot_outcomes"]:
            if outcome["outcome"] in ("no_reported_error", "dropped"):
                assert outcome["heard"] is None


def test_36_9_word_5_deletion_group_is_no_reported_error_not_a_heard_fatha(words):
    (row,) = [r for r in words if (r["model"], r["scoring"], r["key"], r["word"]) ==
              ("base", "shipped_default", "clean:clean-00193-of-00411:10", 5)]
    outcome = {o["group"]: o for o in row["slot_outcomes"]}[1]
    assert outcome["outcome"] == "no_reported_error" and outcome["heard"] is None


def test_no_report_text_claims_a_match():
    markdown = REPORT_MD.read_text(encoding="utf-8").lower()
    assert "matched" not in markdown and "unobserved" not in markdown
    assert "no_reported_error" in markdown or "no reported error" in markdown
