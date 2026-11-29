"""Tests for where a dropped vowel is planted (#343).

A plant drops the vowel V1 of ``C0 V0 C1 V1 C2 V2`` inside one word, so a heard CV.CV becomes
CVC.CV: C1 turns sakin. The site rule is a pure function of a phonetizer reference and its
word offsets (word ``j`` spans ``[offsets[j], offsets[j + 1])``, trailing space included, as
:func:`tadabur.sukun_reference.sukun_sites` reads them). Whether the rule found a real
site is not a second rule: the **planted** reference must give the #335 sukun rule a
non-harmless mid-word sukun at C1, and the unplanted one none there.

The table is over hand-written phonetizer-style strings; one test runs the rule over real
ayat (needs ``quran-transcript``).
"""

from __future__ import annotations

import dataclasses

import pytest

from tadabur.plant_sites import PlantSite, labelled_reference, plan_plants, planted_reference, plant_sites
from tadabur.planted_fixtures import FATHA, REFERENCE, SITES, recitation
from tadabur.sukun_reference import MID_WORD, SukunSite, sukun_sites
from tadabur.synthetic_edit_plan import DECOY, EDIT


def _consonants(reference: str, offsets: list[int]) -> list[int]:
    return [site.consonant for site in plant_sites(reference, offsets)]


#: (what it tests, reference, word offsets, C1 indices that are sites)
SITE_TABLE = [
    ("every CV.CV inside a word, but not the first letter and not the last",
     REFERENCE, [0, len(REFERENCE)], SITES),
    ("a C1 that starts a word is no site; one that ends a word, its C2 in the next word, none",
     "مَنَ بَدَرَ", [0, 5, 11], [7]),
    ("a sakin consonant before C1 makes three consonants in a row",
     "مَكتَبَرَ", [0, 9], [5]),
    ("a sakin C2 followed by another consonant makes three in a row",
     "كَتَبمَرَ", [0, 9], []),
    ("a madd letter before C1 makes it a heavy syllable, not CV",
     "كَاتَبَرَ", [0, 9], [5]),
    ("a madd letter after V1 means no C2 follows the vowel",
     "بَدَارَمَ", [0, 9], []),
    ("C2 is the first half of a geminate",
     "كَتَببَرَ", [0, 9], []),
    ("C2 is C1's own letter: the drop would make a geminate",
     "مَتَتَرَ", [0, 8], [4]),
    ("C0 is the second half of a geminate: C1 is next to one",
     "مَتتَبَرَ", [0, 9], []),
    ("C2 has no vowel after it: the waqf form of a word end",
     "كَتَب", [0, 5], []),
]


@pytest.mark.parametrize("reference, offsets, expected", [row[1:] for row in SITE_TABLE],
                         ids=[row[0] for row in SITE_TABLE])
def test_a_site_is_a_cv_cv_inside_one_word_that_becomes_cvc_cv(reference, offsets, expected):
    assert _consonants(reference, offsets) == expected


def test_a_site_names_the_vowel_after_its_consonant():
    (site, *_) = plant_sites(REFERENCE, [0, len(REFERENCE)])
    assert site == PlantSite(consonant=2) and site.vowel == 3
    assert REFERENCE[site.vowel] == FATHA


@pytest.mark.parametrize("reference, offsets", [row[1:3] for row in SITE_TABLE])
def test_the_planted_reference_gives_a_sakin_the_reference_never_had(reference, offsets):
    """The #335 rule is the oracle: a mid-word sukun at C1 after the drop, nothing there
    before it."""
    before = {site.index for site in sukun_sites(reference, offsets)}
    for site in plant_sites(reference, offsets):
        planted, planted_offsets = planted_reference(reference, offsets, site)
        assert SukunSite(site.consonant, MID_WORD) in sukun_sites(planted, planted_offsets)
        assert site.consonant not in before


def test_planting_drops_exactly_the_vowel_and_moves_the_later_word_offsets_back_one():
    reference, offsets = "مَنَ بَدَرَ", [0, 5, 11]
    (site,) = plant_sites(reference, offsets)
    assert site.vowel == 8
    assert planted_reference(reference, offsets, site) == (reference[:8] + reference[9:],
                                                           [0, 5, 10])
    reference, offsets = REFERENCE, [0, 6, len(REFERENCE)]
    site = PlantSite(consonant=2)
    planted, planted_offsets = planted_reference(reference, offsets, site)
    assert planted == REFERENCE[:3] + REFERENCE[4:]
    assert planted_offsets == [0, 5, len(REFERENCE) - 1]


def test_real_ayat_hold_sites_and_every_one_is_a_sukun_the_planted_reference_gains():
    pytest.importorskip("quran_transcript")
    from tadabur.waqf_segments import hafs_segment_reference, uthmani_words

    reference_of = hafs_segment_reference()
    found = 0
    for key in ("1:2", "2:255", "18:1"):
        reference, offsets = reference_of(uthmani_words(key))
        for site in plant_sites(reference, offsets):
            planted, planted_offsets = planted_reference(reference, offsets, site)
            assert SukunSite(site.consonant, MID_WORD) in sukun_sites(planted, planted_offsets)
            found += 1
    assert found > 0


# --- planning on a clip's timing -------------------------------------------------------------


def test_every_site_of_a_clip_is_planned_over_exactly_its_vowels_emission():
    clip, _ = recitation("a.wav")
    pairs = plan_plants(clip, [0, len(REFERENCE)])
    assert [pair.reference_index for pair in pairs] == SITES
    for pair in pairs:
        vowel = clip.tokens[pair.reference_index + 1]
        assert (pair.start_sample, pair.end_sample) == (vowel.start, vowel.end)
        assert (pair.audio_filename, pair.audio_sha256, pair.reciter_id, pair.reference) == (
            "a.wav", clip.audio_sha256, clip.reciter_id, REFERENCE)
        assert pair.word_offsets == (0, len(REFERENCE))
    assert len({pair.pair_id for pair in pairs}) == len(pairs)


def test_a_site_whose_letters_the_teacher_did_not_hear_is_not_planted():
    clip, _ = recitation("a.wav")
    anchors = {i: j for i, j in clip.anchors.items() if i != 5}  # V1 of the site at 4
    pairs = plan_plants(dataclasses.replace(clip, anchors=anchors), [0, len(REFERENCE)])
    assert [pair.reference_index for pair in pairs] == [i for i in SITES if i != 4]


@pytest.mark.parametrize("neighbour, edge", [(6, "end"), (8, "start")],
                         ids=["C1 reaches the vowel", "C2 reaches the vowel"])
def test_a_vowel_whose_crossfade_would_reach_a_neighbouring_emission_is_not_planted(neighbour, edge):
    """Both joins of a crop crossfade half of ``FADE`` either side of the vowel: touching
    C1's or C2's emission would blend a consonant into the join."""
    clip, _ = recitation("a.wav")
    tokens = list(clip.tokens)
    vowel = tokens[7]  # the vowel of the site at 6
    tokens[neighbour] = dataclasses.replace(
        tokens[neighbour], **{edge: vowel.start if edge == "end" else vowel.end})
    pairs = plan_plants(dataclasses.replace(clip, tokens=tuple(tokens)), [0, len(REFERENCE)])
    assert [pair.reference_index for pair in pairs] == [i for i in SITES if i != 6]


def test_the_plant_is_labelled_without_its_vowel_and_the_decoy_unchanged():
    clip, _ = recitation("a.wav")
    pair = plan_plants(clip, [0, len(REFERENCE)])[0]
    assert labelled_reference(pair, DECOY) == REFERENCE
    assert labelled_reference(pair, EDIT) == REFERENCE[:3] + REFERENCE[4:]
