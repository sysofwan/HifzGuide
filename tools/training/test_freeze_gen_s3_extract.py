"""The S3 slot extractor (#409 round 3; architect r27 §2.3 M2, r28 §7, principal r13 §1).

Contract this file pins (``training.freeze_calc``)
--------------------------------------------------
``s3_slots(item, decode, phonemes, *, graded_words, waqf_words, marks_from=None) -> list[dict]``:
the mushaf-sukun slots of ONE fresh.look dial item, as ``{"surah", "ayah", "prescribed": "sukun",
"heard"}`` dicts that ``s3_unseen_count`` counts (``heard`` is ``None`` for a slot left with no
mark).

* ``item`` is the dial manifest item (``gating``, ``surah``, ``ayah``, ``key``); a non-gating
  item has no slots. ``decode`` is base's committed text for the item
  (``decoding.committed_text(item["checks"])``), ``phonemes`` the ayah's Muraja phonemes
  (``MurajaText.phonemes``, words separated by one space, 1-based word numbers), ``graded_words``
  the word numbers base graded (strict, at the pin) and ``waqf_words`` the word numbers Muraja
  treats as a waqf (a waqf sign, or the item's last graded word).
* Sites are ``tadabur.sukun_reference.sukun_sites`` restricted to its ``GRADED_CASES``
  (``mid_word``, ``wasl_final``, ``sakt``); ``geminate`` and ``waqf_final`` are out, and so is a
  ``wasl_final`` site on a word of ``waqf_words`` (the exemption G3 and G9 use, P:220-224).
* A site counts only on a word of ``graded_words``. The carrier is read with
  ``training.site_outcomes``: an unaligned or wrong carrier is skipped (not a slot); an aligned
  carrier with no mark has ``heard`` ``None``; a haraka, or two, has ``heard`` set (so it is not
  counted).
* The slot set is built from base alone. With ``marks_from`` (a candidate's committed text) the
  SAME slots come back, each ``heard`` read from that text instead; a site base left unaligned
  never appears, and a candidate that leaves a base slot unaligned does not remove it.
* ``require_reference_db(path, provenance)``: ``ValueError`` naming ``grading_sha256`` unless the
  grading-data digest of the database at ``path`` (``substitution_sizing._grading_digest``'s
  tables) equals the ``grading_sha256`` of the sizing provenance's ``grader_database`` entry. It
  ties S3's reference to the pinned grader database without the harness.
"""

from __future__ import annotations

import gzip
import json
import random
import sqlite3
from pathlib import Path

import pytest

from tadabur import substitution_sizing as sizing_module
from training import decoding, freeze_calc
from training import muraja_policy as mp

REPO = Path(__file__).resolve().parents[2]
ITEM = {"key": "clean:shard:1", "gating": True, "surah": 2, "ayah": 7}
MID_WORD = "يَكذِبُ"           # the ك is sakin inside the word
GEMINATE = "رَببِ"
WAQF_FINAL = "رَحِۦۦم"          # the last letter before the stop
WASL_FINAL = "مِن بَدَ"         # the ن ends word 1 and the recitation goes on
SAKT = "مَنۜ رَاقَ"
HARAKAT = {"fatha": "َ", "damma": "ُ"}


def _slots(reference, decode=None, *, item=ITEM, graded=None, waqf=frozenset(), **extra):
    words = reference.split(" ")
    graded = set(range(1, len(words) + 1)) if graded is None else graded
    return freeze_calc.s3_slots(item, reference if decode is None else decode, reference,
                                graded_words=graded, waqf_words=waqf, **extra)


def _count(slots) -> int:
    return freeze_calc.s3_unseen_count(slots, set())


# --- the five M2 cases ------------------------------------------------------------------------


def test_a_sukun_slot_with_no_mark_counts():
    slots = _slots(MID_WORD)

    assert _count(slots) == 1
    assert slots[0]["prescribed"] == "sukun" and slots[0]["heard"] is None
    assert (slots[0]["surah"], slots[0]["ayah"]) == (2, 7)


@pytest.mark.parametrize("decode", ["يَكَذِبُ", "يَكَُذِبُ"], ids=["haraka", "two marks"])
def test_a_sukun_slot_with_a_haraka_is_a_slot_but_does_not_count(decode):
    slots = _slots(MID_WORD, decode)

    assert len(slots) == 1 and slots[0]["heard"] is not None
    assert _count(slots) == 0


def test_an_unaligned_carrier_is_not_a_slot():
    assert _slots(MID_WORD, "سَمَعَ") == []


def test_a_non_gating_item_has_no_slots():
    assert _slots(MID_WORD, item={**ITEM, "gating": False}) == []


def test_a_word_base_did_not_grade_has_no_slots():
    assert _slots(MID_WORD, graded={2}) == []
    assert _count(_slots(MID_WORD, graded={1})) == 1


# --- the cases that are out ------------------------------------------------------------------


@pytest.mark.parametrize("reference", [GEMINATE, WAQF_FINAL], ids=["geminate", "waqf_final"])
def test_geminates_and_waqf_final_letters_are_not_slots(reference):
    assert _slots(reference) == []


def test_a_sakt_and_a_wasl_final_site_are_slots():
    assert _count(_slots(SAKT)) == 1
    assert _count(_slots(WASL_FINAL)) == 1


def test_a_wasl_final_site_on_a_waqf_word_is_not_a_slot():
    assert _slots(WASL_FINAL, waqf={1}) == []
    assert _count(_slots(WASL_FINAL, waqf={2})) == 1


def test_a_mid_word_site_on_a_waqf_word_still_counts():
    assert _count(_slots(MID_WORD, waqf={1})) == 1


def test_one_slot_per_site():
    reference = "يَكذِبُ مِن بَدَ"

    assert len(_slots(reference)) == 2


# --- the slot set is base's alone -------------------------------------------------------------


def test_the_candidates_marks_are_read_at_base_slots():
    slots = _slots(MID_WORD, marks_from="يَكَذِبُ")

    assert len(slots) == 1 and slots[0]["heard"] is not None
    assert _count(slots) == 0


def test_a_candidate_that_leaves_a_base_slot_unaligned_does_not_remove_it():
    assert len(_slots(MID_WORD, marks_from="سَمَعَ")) == 1


def test_a_site_base_left_unaligned_stays_out_whatever_the_candidate_says():
    assert _slots(MID_WORD, "سَمَعَ", marks_from=MID_WORD) == []


def test_without_marks_from_the_marks_are_the_decodes_own():
    assert _slots(MID_WORD, marks_from=None) == _slots(MID_WORD)


# --- the reference database ------------------------------------------------------------------


def test_the_committed_quran_db_is_the_pinned_grading_data():
    provenance = json.loads(
        (REPO / "tools/tadabur/substitution_sizing/provenance.json").read_text(encoding="utf-8"))

    assert freeze_calc.require_reference_db(REPO / "data" / "quran.db", provenance) is None


def test_a_database_with_other_grading_data_is_refused_naming_the_digest(tmp_path):
    other = tmp_path / "quran.db"
    with sqlite3.connect(other) as connection:
        for name, query in sizing_module.GRADING_QUERIES:
            columns = query.split("SELECT ", 1)[1].split(" FROM ", 1)[0]
            table = query.split(" FROM ", 1)[1].split()[0]
            connection.execute(f"CREATE TABLE {table} ({columns})")
    provenance = json.loads(
        (REPO / "tools/tadabur/substitution_sizing/provenance.json").read_text(encoding="utf-8"))

    with pytest.raises(ValueError, match="grading_sha256"):
        freeze_calc.require_reference_db(other, provenance)


# --- the committed data ----------------------------------------------------------------------


def test_on_committed_items_the_count_is_positive_and_independent_of_order():
    """A smoke test on 30 real gating items of base's dial manifest (the full 2,798 take ~50 s)."""
    with gzip.open(REPO / "tools/tadabur/confidence_dial/base/manifest.json.gz", "rt",
                   encoding="utf-8") as handle:
        items = [item for item in json.load(handle)["items"] if item["gating"]][:30]
    with gzip.open(REPO / "tools/tadabur/substitution_sizing/words.jsonl.gz", "rt",
                   encoding="utf-8") as handle:
        graded: dict[str, set[int]] = {}
        for line in handle:
            row = json.loads(line)
            if row["model"] == "base" and row["scoring"] == "strict" and row["graded"]:
                graded.setdefault(row["key"], set()).add(row["word"])
    text = mp.MurajaText(REPO / "data" / "quran.db")

    def slots_of(batch):
        out = []
        for item in batch:
            out += freeze_calc.s3_slots(
                item, decoding.committed_text(item["checks"]),
                text.phonemes(item["surah"], item["ayah"]),
                graded_words=graded.get(item["key"], set()), waqf_words=set())
        return out

    forward = slots_of(items)
    shuffled = list(items)
    random.Random(7).shuffle(shuffled)

    assert _count(forward) > 0
    assert _count(slots_of(shuffled)) == _count(forward)
