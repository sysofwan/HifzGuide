"""Tests for the one sukun reference rule (#335): where a realized reference prescribes sukun.

The rule reads a phonetizer reference (spaces kept) and its per-word offsets
(``waqf_segments.hafs_segment_reference``, the strings the mining pool, the sealed panel and
the listening session all hold). Sukun is a consonant with no haraka after it, so the table
below is over real phonetizer strings: each expected string is the phonetizer's output with a
tag right after every carrier. ``ڇ`` is the sukun evidence for a qalqala letter, never a
carrier itself.
"""

from __future__ import annotations

import pytest

from tadabur.sukun_reference import (
    GEMINATE,
    MID_WORD,
    SAKT,
    WAQF_FINAL,
    WASL_FINAL,
    SukunSite,
    sukun_by_ayah,
    sukun_sites,
)

FATHA, DAMMA, KASRA = "َ", "ُ", "ِ"

TAGS = {
    MID_WORD: "{m}",
    WASL_FINAL: "{w}",
    SAKT: "{s}",
    WAQF_FINAL: "{p}",
    GEMINATE: "{g}",
}


def _tagged(reference: str, sites: list[SukunSite]) -> str:
    """``reference`` with each carrier followed by the tag of its case."""
    tags = {site.index: TAGS[site.case] for site in sites}
    return "".join(char + tags.get(i, "") for i, char in enumerate(reference))


def _real(surah_ayah: str) -> tuple[str, list[int]]:
    """The ayah's realized reference and word offsets, as the phonetizer gives them."""
    pytest.importorskip("quran_transcript")
    from tadabur.waqf_segments import hafs_segment_reference, uthmani_words

    return hafs_segment_reference()(uthmani_words(surah_ayah))


# --- the table: every case, over real phonetizer strings -------------------------------

#: ayah -> its phonetizer string with a tag after each carrier.
#:   {m} mid-word sakin: leen و/ي (83:5 ``لِيَو{m}مِ``, 105:1 ``كَي{m}فَ``), lam qamariyya
#:       (1:2 ``ءَل{m}حَم{m}دُ``), qalqala (2:10 ``يَك{m}ذِب``, the ڇ stays unmarked)
#:   {w} wasl word-final sakin, tanween-izhar ن included (83:5 ``مِن{w} عَظِۦۦم``, 2:10
#:       ``عَذَاابُن{w}``); a qalqala letter keeps its ڇ (112:3 ``يَلِد{w}ڇ``)
#:   {s} sakt: the carrier is the consonant before ۜ (75:27 ``مَن{s}ۜ``)
#:   {p} the waqf-final consonant at the pause (``ءَحَد{p}ڇ``, ``رَحِۦۦم{p}``)
#:   {g} the first half of a geminate: lam shamsiyya, or an idgham written as a doubled letter
#: Never tagged: madd (ا ۥ ۦ), ikhfa ں and iqlab ۾, idgham runs of three (``مَرَضَوووَ`` 2:10),
#: a consonant with a haraka (the connecting kasra of ``ءَنِ ع{m}بُدُ`` 71:3 is not sukun), or
#: one with the imala fatha ۪ (11:41 ``مَج{m}ڇر۪ــهَاا``: the ر is vowelled with imala).
TABLE = {
    "1:1": "بِس{m}مِ ل{g}لَااهِ ر{g}رَح{m}مَاانِ ر{g}رَحِۦۦم{p}",
    "1:2": "ءَل{m}حَم{m}دُ لِل{g}لَااهِ رَب{g}بِ ل{m}عَاالَمِۦۦن{p}",
    "105:1": "ءَلَم{w} تَرَ كَي{m}فَ فَعَلَ رَب{g}بُكَ بِءَص{m}حَاابِ ل{m}فِۦۦل{p}",
    "112:1": "قُل{w} هُوَ ل{g}لَااهُ ءَحَد{p}ڇ",
    "112:3": "لَم{w} يَلِد{w}ڇ وَلَم{w} يُۥۥلَد{p}ڇ",
    "83:5": "لِيَو{m}مِن{w} عَظِۦۦم{p}",
    "75:27": "وَقِۦۦلَ مَن{s}ۜ رَااق{p}ڇ",
    "83:14": "كَل{g}لَاا بَل{s}ۜ رَاانَ عَلَاا قُلُۥۥبِهِممممَاا كَاانُۥۥ يَك{m}سِبُۥۥن{p}",
    "2:10": "فِۦۦ قُلُۥۥبِهِممممَرَضُںںںفَزَاادَهُمُ ل{g}لَااهُ مَرَضَوووَلَهُم{w} عَذَاابُن{w}"
            " ءَلِۦۦمُ۾۾۾بِمَاا كَاانُۥۥ يَك{m}ذِبُۥۥن{p}",
    "71:3": "ءَنِ ع{m}بُدُ ل{g}لَااهَ وَت{g}تَقُۥۥهُ وَءَطِۦۦعُۥۥن{p}",
    "11:41": "وَقَاالَ ر{m}كَبُۥۥ فِۦۦهَاا بِس{m}مِ ل{g}لَااهِ مَج{m}ڇر۪ــهَاا وَمُر{m}سَااهَاااا"
             " ءِننننَ رَب{g}بِۦۦ لَغَفُۥۥرُر{g}رَحِۦۦم{p}",
}


@pytest.mark.parametrize("surah_ayah", TABLE)
def test_the_rule_marks_every_prescribed_sukun_in_a_real_phonetizer_string(surah_ayah):
    reference, offsets = _real(surah_ayah)
    assert _tagged(reference, sukun_sites(reference, offsets)) == TABLE[surah_ayah]


def test_only_a_geminate_first_half_is_harmless():
    reference, offsets = _real("2:10")
    sites = sukun_sites(reference, offsets)
    assert {site.case for site in sites if site.harmless} == {GEMINATE}
    assert {site.case for site in sites} == {MID_WORD, WASL_FINAL, WAQF_FINAL, GEMINATE}
    assert all(not site.harmless for site in sites if site.case != GEMINATE)


def test_sites_come_in_reference_order_one_per_carrier():
    reference, offsets = _real("1:1")
    indices = [site.index for site in sukun_sites(reference, offsets)]
    assert indices == sorted(set(indices))


def test_a_site_is_the_consonant_never_the_qalqala_mark_or_the_sakt_mark():
    reference, offsets = _real("75:27")
    carriers = [reference[site.index] for site in sukun_sites(reference, offsets)]
    assert carriers == ["ن", "ق"]  # not ۜ, not ڇ


# --- waqf-final geminates and runs of three, in real strings ---------------------------


def test_a_waqf_final_geminate_is_harmless():
    reference, offsets = _real("54:2")  # ends ``...تَمِرر``: a pausal doubled ر
    assert reference.endswith("رر")
    final = [site for site in sukun_sites(reference, offsets) if site.index >= len(reference) - 2]
    assert final and all(site.harmless for site in final)


def test_a_waqf_final_run_of_three_is_not_a_site():
    reference, offsets = _real("55:39")  # ends ``جَااااااننن``: a nasal run, not a sukun
    assert reference.endswith("ننن")
    assert not [site for site in sukun_sites(reference, offsets) if site.index >= len(reference) - 3]


# --- word boundaries come from the offsets, not the spaces -----------------------------


def test_a_geminate_across_a_word_boundary_is_one_harmless_first_half():
    reference = f"ك{FATHA}ت{FATHA}بب{FATHA}ر{FATHA}"  # كَتَب|بَرَ merged with no space
    sites = sukun_sites(reference, [0, 5, len(reference)])
    assert [(site.index, site.case, site.harmless) for site in sites] == [(4, GEMINATE, True)]


def test_a_word_end_is_the_offset_even_where_no_space_marks_it():
    # كَتَب|رَ with no separating space: the ب ends word 0, so it is wasl-final, not mid-word.
    reference = f"ك{FATHA}ت{FATHA}بر{FATHA}"
    split = sukun_sites(reference, [0, 5, len(reference)])
    joined = sukun_sites(reference, [0, len(reference)])
    assert [(site.index, site.case) for site in split] == [(4, WASL_FINAL)]
    assert [(site.index, site.case) for site in joined] == [(4, MID_WORD)]


def test_the_end_of_the_reference_is_the_pause():
    reference = f"ق{DAMMA}ل"
    assert [(site.index, site.case) for site in sukun_sites(reference, [0, len(reference)])] \
        == [(2, WAQF_FINAL)]


def test_a_sakin_qalqala_letter_is_a_site_wherever_its_mark_stands():
    mid = f"ي{FATHA}قڇت{DAMMA}ل"
    end = f"ي{FATHA}قڇ"
    assert [(s.index, s.case) for s in sukun_sites(mid, [0, len(mid)])] \
        == [(2, MID_WORD), (6, WAQF_FINAL)]
    assert [(s.index, s.case) for s in sukun_sites(end, [0, len(end)])] == [(2, WAQF_FINAL)]


def test_madd_ghunna_marks_and_runs_of_three_are_never_sites():
    # كَاا تُ ننن بِۦۦ | ءَںںںبَ: madd ا ۦ, a nasal run of three, ikhfa ں; every consonant has
    # its haraka or sits in the run.
    reference = f"ك{FATHA}اات{DAMMA}ننن" + f"ب{KASRA}ۦۦ ء{FATHA}ںںںب{FATHA}"
    assert sukun_sites(reference, [0, 14, len(reference)]) == []


# --- the ayat the phonetizer cannot handle ---------------------------------------------


def test_the_ayat_the_phonetizer_raises_on_are_listed_and_skipped():
    pytest.importorskip("quran_transcript")
    sites, skipped = sukun_by_ayah(["1:1", "106:2", "106:4", "112:1"])
    assert skipped == ["106:2", "106:4"]  # KeyError: waqf on leen
    assert list(sites) == ["1:1", "112:1"]
    reference, offsets = _real("112:1")
    assert sites["112:1"] == sukun_sites(reference, offsets)


@pytest.mark.slow
def test_the_whole_mushaf_skips_exactly_the_eight_unsupported_ayat():
    pytest.importorskip("quran_transcript")
    from generate_phonemes import FALLBACK_PHONEMES, expected_ayah_keys

    keys = sorted(expected_ayah_keys(), key=lambda k: tuple(map(int, k.split(":"))))
    sites, skipped = sukun_by_ayah(keys)
    assert sorted(skipped) == sorted(FALLBACK_PHONEMES) and len(skipped) == 8
    assert len(sites) == 6236 - 8
    assert sum(site.case == SAKT for found in sites.values() for site in found) == 2
