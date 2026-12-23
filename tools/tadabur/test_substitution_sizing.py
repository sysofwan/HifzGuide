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
"""

from __future__ import annotations

import gzip
import json
import math
import shutil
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
    errors = [tashkeel(FATHA, KASRA, 2), tashkeel(DAMMA, None, 3), tashkeel(KASRA, FATHA, 5)]
    (row, *_) = rows_of_item(item(), {"final": [final(2, mp.TASHKEEL_ERROR, errors)]})
    assert sorted(row["swaps"]) == [["fatha", "kasra", 2], ["kasra", "fatha", 5]]
    assert row["drops"] == [["damma", 3]]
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
    errors = [tashkeel(FATHA, KASRA, 2), tashkeel(FATHA, KASRA, 2)]
    (row, *_) = rows_of_item(item(), {"final": [final(2, mp.TASHKEEL_ERROR, errors)]})
    assert row["swaps"] == [["fatha", "kasra", 2]]
    assert row["tashkeel"] == 2


def test_tashkeel_errors_are_read_off_a_consonant_flagged_word_too():
    errors = [mismatch("ب", "م", 0), tashkeel(DAMMA, FATHA, 2)]
    (row, *_) = rows_of_item(item(), {"final": [final(2, mp.MINOR, errors)]})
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


def test_a_swap_on_the_final_row_is_still_an_event():
    """Muraja emits no wrong-haraka error at an exempt slot, so numerators are never filtered."""
    result = {"final": [final(2, mp.TASHKEEL_ERROR, [tashkeel(DAMMA, FATHA, 2)])]}
    (row, *_) = rows_of_item(item(("2",)), result, rows={2: PLAIN})
    assert row["swaps"] == [["damma", "fatha", 2]]


# --- rates -------------------------------------------------------------------------------------
def word(key="k", number=1, surah=1, *, graded=True, flagged=False, pairs=(), letters=None,
         slots=None, swaps=(), drops=(), causes=(), tashkeel_errors=0, gating=True) -> dict:
    return {"key": key, "word": number, "surah": surah, "gating": gating, "graded": graded,
            "flagged": flagged, "causes": list(causes), "pairs": [list(p) for p in pairs],
            "letters": letters or {}, "tashkeel": tashkeel_errors,
            "swaps": [list(s) for s in swaps], "drops": [list(d) for d in drops],
            "slots": slots or {"fatha": 0, "damma": 0, "kasra": 0}}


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
