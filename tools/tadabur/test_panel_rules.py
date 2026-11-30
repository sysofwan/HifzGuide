"""Acceptance tests for the real truth panel's flag rule, phase 2 (#339).

Committed before ``tadabur.panel_rules`` exists and **locked**: later turns may add tests but never
weaken or rewrite these. Hand-written strings only: no tlog row, no audio, no model.

Contract this file pins (``tadabur.panel_rules``, architect ruling 1)
---------------------------------------------------------------------
``teacher_disagrees_here(item) -> bool`` is the ``--flag-rule tadabur.panel_rules:
teacher_disagrees_here`` of the real draw: a **pure function of the item's own fields** (``kind``,
``teacher``, ``reference``, ``word_offsets``, ``reference_index`` + ``prescribed`` for a site,
``word_index`` for a word), so stratum membership never depends on the frame around it.

* Both sides are normalised alike: spaces dropped (the reference keeps them; the teacher's decode
  has none, and an index map keeps the reference's positions), ``ں`` -> ``ن``, ``۾`` -> ``م``,
  ``ڇ ۜ ؙ`` dropped, ``۪`` -> ``َ``, ``ٲ`` -> ``ء``, ``ـ`` -> ``ا``, and a run of one madd letter
  (``ا ۦ ۥ``) collapsed to one. The differences Muraja ignores therefore never flag.
* The normalised reference is aligned **inside** the normalised decode (edlib ``HW``, infix), so
  extra speech before or after the identified window costs nothing.
* A **site** (carrier ``c`` = ``reference_index``) is flagged when the carrier is substituted or
  deleted; when the prescribed mark is a haraka and the reference haraka after ``c`` is substituted
  or deleted; or, when the prescribed mark is sukun, when the teacher inserted a haraka between the
  carrier and the next reference character.
* A **word** is flagged when a substitution or deletion falls on one of its reference characters,
  or an insertion falls between two reference characters of that word. An insertion at a word
  boundary counts for neither neighbour.
"""

from __future__ import annotations

import copy

import pytest

from tadabur import panel_rules, truth_panel
from tadabur import truth_panel_fixtures as fx

# The synthetic reference ``و َ ' ' ي َ ك ذ ِ ب``: word 0 ``وَ`` (0-2), word 1 ``يَكذِب`` (3-8).
# Sites: the fatha on the ``ي`` (carrier 3), the sukun on the ``ك`` (5), the kasra on the ``ذ`` (6).
REFERENCE = fx.REFERENCE
OFFSETS = tuple(fx.OFFSETS)
CLEAN = "وَيَكذِب"  # the decode that says exactly the reference (a decode carries no spaces)

FATHA_SITE = ("site", 3)
SUKUN_SITE = ("site", 5)
KASRA_SITE = ("site", 6)
FIRST_WORD = ("word", 0)
PLACES = {
    FATHA_SITE: {"kind": "site", "reference_index": 3, "prescribed": "fatha"},
    SUKUN_SITE: {"kind": "site", "reference_index": 5, "prescribed": "sukun"},
    KASRA_SITE: {"kind": "site", "reference_index": 6, "prescribed": "kasra"},
    FIRST_WORD: {"kind": "word", "word_index": 0},
}


def _item(place: dict, teacher: str, reference: str = REFERENCE,
          offsets: tuple[int, ...] = OFFSETS) -> dict:
    return {**place, "teacher": teacher, "reference": reference, "word_offsets": offsets}


def _flagged(teacher: str, places: dict = PLACES, reference: str = REFERENCE,
             offsets: tuple[int, ...] = OFFSETS) -> set:
    """The names of the places whose item the rule flags for this decode."""
    return {name for name, place in places.items()
            if panel_rules.teacher_disagrees_here(_item(place, teacher, reference, offsets))}


def test_a_decode_that_says_the_reference_flags_nothing():
    assert _flagged(CLEAN) == set()


def test_the_rule_is_the_one_the_cli_resolves():
    assert truth_panel._flag_rule("tadabur.panel_rules:teacher_disagrees_here") is (
        panel_rules.teacher_disagrees_here)


# --- a site: the carrier, the prescribed haraka, or a haraka the teacher added to a sukun -------


@pytest.mark.parametrize("teacher, expected", [
    pytest.param("وَيَقذِب", {SUKUN_SITE}, id="sukun-carrier-substituted"),
    pytest.param("وَيَذِب", {SUKUN_SITE}, id="sukun-carrier-deleted"),
    pytest.param("وَيَكَذِب", {SUKUN_SITE}, id="haraka-inserted-after-the-sukun-carrier"),
    pytest.param("وَتَكذِب", {FATHA_SITE}, id="haraka-carrier-substituted"),
    pytest.param("وَيُكذِب", {FATHA_SITE}, id="prescribed-fatha-substituted"),
    pytest.param("وَيكذِب", {FATHA_SITE}, id="prescribed-fatha-deleted"),
    pytest.param("وَيَكدِب", {KASRA_SITE}, id="kasra-carrier-substituted"),
    pytest.param("وَيَكذَب", {KASRA_SITE}, id="prescribed-kasra-substituted"),
    pytest.param("وَيَكذب", {KASRA_SITE}, id="prescribed-kasra-deleted"),
])
def test_a_site_is_flagged_only_by_its_own_carrier_or_mark(teacher, expected):
    assert _flagged(teacher, {name: place for name, place in PLACES.items()
                              if name != FIRST_WORD}) == expected


# --- a word: a substitution or deletion on it, or an insertion inside it -----------------------


@pytest.mark.parametrize("teacher", [
    pytest.param("فَيَكذِب", id="letter-substituted"),
    pytest.param("وِيَكذِب", id="mark-substituted"),
    pytest.param("ويَكذِب", id="mark-deleted"),
    pytest.param("وكَيَكذِب", id="letter-inserted-inside-the-word"),
])
def test_a_word_is_flagged_by_a_change_on_it_or_an_insertion_inside_it(teacher):
    assert _flagged(teacher) == {FIRST_WORD}


def test_a_word_missing_from_the_decode_is_flagged_and_the_next_words_sites_are_not():
    assert _flagged("يَكذِب") == {FIRST_WORD}


def test_an_insertion_at_a_word_boundary_counts_for_neither_word():
    teacher = "وَتيَكذِب"  # the extra ت sits between word 0's fatha and word 1's ي

    assert _flagged(teacher) == set()
    second_word = {"kind": "word", "word_index": 1}
    assert not panel_rules.teacher_disagrees_here(_item(second_word, teacher))


# --- what Muraja ignores, and what lies outside the window, never flags -------------------------


def test_extra_decode_before_and_after_the_window_flags_nothing():
    assert _flagged("سلم" + CLEAN + "صدق") == set()
    assert _flagged("سلم" + CLEAN) == set()
    assert _flagged(CLEAN + "صدق") == set()


def _site(index, prescribed):
    return {"kind": "site", "reference_index": index, "prescribed": prescribed}


_WORD0 = {"kind": "word", "word_index": 0}
#: (reference, word offsets, places to judge, a decode that differs only as Muraja ignores).
IGNORED = [
    pytest.param("قَاااالَ", (0, 8), [_WORD0, _site(0, "fatha"), _site(6, "fatha")],
                 "قَالَ", id="madd-run-longer-in-the-reference"),
    pytest.param("قَالَ", (0, 5), [_WORD0, _site(0, "fatha"), _site(3, "fatha")],
                 "قَاااالَ", id="madd-run-longer-in-the-decode"),
    pytest.param("رَحِۦۦمُ", (0, 8), [_WORD0, _site(0, "fatha"), _site(2, "kasra")],
                 "رَحِۦمُ", id="long-and-short-yaa-madd"),
    pytest.param("مَنكُم", (0, 6), [_WORD0, _site(2, "sukun")], "مَںكُم",
                 id="noon-ghunna-in-the-decode"),
    pytest.param("مَںكُم", (0, 6), [_WORD0, _site(2, "sukun")], "مَنكُم",
                 id="noon-ghunna-in-the-reference"),
    pytest.param("ءَ۾بَر", (0, 6), [_WORD0, _site(2, "sukun")], "ءَمبَر",
                 id="meem-ghunna-in-the-reference"),
    pytest.param("ءَحَدڇ", (0, 6), [_WORD0, _site(4, "sukun")], "ءَحَد",
                 id="qalqala-mark-in-the-reference"),
    pytest.param("ءَحَد", (0, 5), [_WORD0, _site(4, "sukun")], "ءَحَدڇ",
                 id="qalqala-mark-in-the-decode"),
    pytest.param("مَنۜ رَ", (0, 5, 7), [_WORD0, {"kind": "word", "word_index": 1},
                                        _site(2, "sukun")], "مَنرَ",
                 id="sakt-mark-in-the-reference"),
    pytest.param("مُؙنَ", (0, 5), [_WORD0, _site(0, "damma"), _site(3, "fatha")],
                 "مُنَ", id="zwarakay-in-the-reference"),
    pytest.param("ر۪ــهَ", (0, 6), [_WORD0, _site(4, "fatha")], "رَاهَ",
                 id="imala-fatha-and-tatweel-in-the-reference"),
    pytest.param("سَٲلَ", (0, 5), [_WORD0, _site(0, "fatha")], "سَءلَ",
                 id="alef-with-wavy-hamza-in-the-reference"),
]


@pytest.mark.parametrize("reference, offsets, places, teacher", IGNORED)
def test_a_difference_muraja_ignores_flags_no_item(reference, offsets, places, teacher):
    named = {index: place for index, place in enumerate(places)}

    assert _flagged(teacher, named, reference, offsets) == set()


def test_a_real_difference_after_a_collapsed_madd_run_still_flags_its_own_carrier():
    reference, offsets = "قَاااالَ", (0, 8)
    places = {"first": _site(0, "fatha"), "last": _site(6, "fatha")}

    # the ل (reference index 6, after the four-letter run) is replaced by م
    assert _flagged("قَاامَ", places, reference, offsets) == {"last"}


# --- purity: the answer is the item's own ------------------------------------------------------


def test_the_flag_depends_only_on_the_items_own_fields():
    frame = truth_panel.build_frame(fx.look_rows(), fx.decodes(), reference_of=fx.reference_of)
    bare = ("kind", "teacher", "reference", "word_offsets", "reference_index", "prescribed",
            "word_index")

    for item in frame:
        before = copy.deepcopy(item)
        answer = panel_rules.teacher_disagrees_here(item)
        assert answer is panel_rules.teacher_disagrees_here({
            key: value for key, value in item.items() if key in bare})
        assert item == before  # the rule reads the item; it never edits it
        assert isinstance(answer, bool)


# --- every carrier the panel can emit is kept by the normalisation ------------------------------


def test_every_carrier_a_site_can_name_survives_normalisation():
    """``_sites`` names a carrier only from ``CONSONANTS``; each must survive ``_normalised``.

    If one were folded away or collapsed, the rule's invariant check would abort a whole
    slice's draw. Pin the set rather than let a future mark table make that path reachable."""
    from tadabur.truth_sites import CONSONANTS

    for char in CONSONANTS:
        assert panel_rules._normalised(char) == (char, [0])

