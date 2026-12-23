"""Acceptance tests for the deliberate-takes site list (#341), committed before the code and locked.

The owner records one correct and one dropped-vowel take per site. A **site** is the consonant
C1 that turns sakin when its vowel is dropped, named by its index in the ayah's
``hafs_segment_reference`` reference. Contract these tests pin (architect r5), for
``tadabur.deliberate_sites``:

* two strata, never pooled: ``MID_WORD`` (exactly :func:`tadabur.plant_sites.plant_sites`) and
  ``FINAL_WASL`` (a dropped word-final short vowel recited in wasl, below);
* ``ayah_sites(surah, ayah, reference, offsets, words)`` lists every site of one ayah, each a
  :class:`Site` with ``site_id = "<stratum>:<surah>:<ayah>:<c1_index>"``, the word that holds C1
  (``word_index``) and a five-word phrase window ``[window_start, window_end)`` around it:
  ``start = max(0, min(j - 2, n - 5))``, ``end = min(n, start + 5)``. An ayah of fewer than three
  words has no site; an ayah whose Uthmani word count differs from its offsets' raises
  ``ValueError``. Sites come back in reference order;
* a word ``j`` is a ``FINAL_WASL`` site when (a) its last reference character is a plain haraka
  after a consonant (tanween, a madd letter and sukun are out), (b) word ``j + 1`` exists and its
  reference starts with consonant + vowel (joins into hamzat wasl or a sakin letter are out),
  (c) its Uthmani word carries no waqf sign U+06D6..U+06DC, and (d) the #335 oracle: dropping
  the vowel gives ``SukunSite(i, WASL_FINAL)`` at its consonant and the unplanted reference none;
* ``select_sites(sites, stratum, count, cap)``: a stratum's sites in the salted order
  ``rank(site_id, SALT)``, a site skipped when its surah already holds ``cap`` sites, the first
  ``count`` kept. The cap holds at every prefix and ``count`` cuts a nested prefix;
* ``worklist(sites)``: at a site's position k in its own stratum an even k records ``correct``
  first and an odd k ``drop`` first (ADR-0006), the site's two takes back to back;
* ``build_site_list(ayat, load_ayah, counts=COUNTS, caps=CAPS)`` runs the whole draw over the
  in-scope ayat (juz 1-3, 29 and 30), skipping and listing the ayat ``load_ayah`` cannot read.

Hand-written phonetizer-style strings, as in ``test_plant_sites``; the real-ayah tests need
``quran-transcript``.
"""

from __future__ import annotations

import dataclasses
from collections import Counter

import pytest

from tadabur.deliberate_sites import (
    CAPS,
    COUNTS,
    EXTENSIONS,
    FINAL_WASL,
    MID_WORD,
    SALT,
    STRATA,
    Site,
    ayah_sites,
    build_site_list,
    extend_sites,
    in_scope,
    select_sites,
    worklist,
)
from tadabur.plant_sites import plant_sites
from tadabur.synthetic_edit_plan import rank

#: A word with one mid-word site (C1 at index 2) that ends in a madd letter, so not a final site.
MID_ONLY = "بَدَرَاا"
#: A word with a final site and no mid-word one: C1 at index 2, the haraka after it last.
FINAL_ONLY = "بَدَ"
#: A word with neither.
FILLER = "قُل"
#: One word that is a site of both strata: mid-word at index 2, final at index 4.
BOTH = "بَدَرَ"


def _ayah(*words: str) -> tuple[str, list[int], list[str]]:
    """The reference, word offsets and placeholder Uthmani words of an ayah of ``words``
    (a trailing space inside every span but the last)."""
    offsets = [0]
    for word in words:
        offsets.append(offsets[-1] + len(word) + 1)
    offsets[-1] -= 1
    return " ".join(words), offsets, [f"w{j}" for j in range(len(words))]


def _sites(*words: str, uthmani: list[str] | None = None) -> list[tuple[str, int, int]]:
    """``(stratum, word_index, index of C1 inside its word)`` of every site of an ayah."""
    reference, offsets, placeholders = _ayah(*words)
    found = ayah_sites(2, 255, reference, offsets, uthmani or placeholders)
    return [(s.stratum, s.word_index, s.c1_index - offsets[s.word_index]) for s in found]


def _site(surah: int, ayah: int, c1_index: int = 2, stratum: str = MID_WORD) -> Site:
    return Site(f"{stratum}:{surah}:{ayah}:{c1_index}", stratum, surah, ayah, c1_index,
                word_index=1, window_start=0, window_end=3, words=("a", "b", "c"))


# --- the constants the brief and architect fix --------------------------------------------


def test_the_draw_is_salted_capped_and_sized_as_the_architect_fixed_it():
    assert SALT == "issue-341-deliberate-takes-v1"
    assert STRATA == (MID_WORD, FINAL_WASL) == ("mid_word", "final_wasl")
    assert COUNTS == {MID_WORD: 100, FINAL_WASL: 10}
    assert CAPS == {MID_WORD: 5, FINAL_WASL: 2}
    assert EXTENSIONS == {MID_WORD: (200, 6)}


@pytest.mark.parametrize("surah, ayah, expected", [
    (1, 1, True), (2, 286, True), (3, 92, True), (3, 93, False), (4, 1, False),
    (28, 88, False), (66, 12, False), (67, 1, True), (100, 11, True), (114, 6, True),
])
def test_scope_is_juz_1_to_3_and_juz_29_and_30(surah, ayah, expected):
    assert in_scope(surah, ayah) is expected


# --- the sites of one ayah ----------------------------------------------------------------

#: (what it tests, the ayah's reference words, [(stratum, word, C1 index inside the word)])
SITE_TABLE = [
    ("a mid-word site is the plant rule's",
     (MID_ONLY, FILLER, FILLER), [(MID_WORD, 0, 2)]),
    ("a word-final haraka after a consonant, with a vowelled word after it, is a final site "
     "(never the ayah's last word)",
     (FINAL_ONLY, "رَمَ", "كَتَ"), [(FINAL_WASL, 0, 2), (FINAL_WASL, 1, 2)]),
    ("a word of both kinds is one site of each stratum",
     (BOTH, FILLER, FILLER), [(MID_WORD, 0, 2), (FINAL_WASL, 0, 4)]),
    ("tanween: the word ends in a bare nun, no final site",
     ("بَدُن", "رَمَ", "كَتَ"), [(FINAL_WASL, 1, 2)]),
    ("a madd letter last: no final site",
     ("بَدَا", "رَمَ", "كَتَ"), [(FINAL_WASL, 1, 2)]),
    ("a bare consonant last: no final site",
     (FILLER, FILLER, FILLER), []),
    ("the next word starts with a doubled letter (a join into hamzat wasl): the vowel is a "
     "helping vowel",
     (FINAL_ONLY, "للَاهَ", "كَتَ"), [(FINAL_WASL, 1, 4)]),
    ("the next word starts with a sakin letter: the vowel is a helping vowel",
     (FINAL_ONLY, "كتَابَ", "كَتَ"), [(FINAL_WASL, 1, 4)]),
    ("the word ends in the second half of a geminate: the oracle finds no sukun to drop",
     ("كَببَ", FILLER, FILLER), []),
    ("an ayah of two words has no site even where the rule would find one",
     (FINAL_ONLY, "رَمَ"), []),
]


@pytest.mark.parametrize("words, expected", [row[1:] for row in SITE_TABLE],
                         ids=[row[0] for row in SITE_TABLE])
def test_a_site_is_where_the_stratum_rule_says(words, expected):
    assert sorted(_sites(*words)) == sorted(expected)


@pytest.mark.parametrize("sign", ["ۖ", "ۚ", "ۜ"])
def test_a_waqf_sign_on_the_word_rules_out_a_final_site(sign):
    uthmani = [f"w0{sign}", "w1", "w2"]
    assert _sites(FINAL_ONLY, FILLER, FILLER, uthmani=uthmani) == []


@pytest.mark.parametrize("mark", ["ە", "۝", "َ"])
def test_a_mark_outside_the_waqf_sign_range_does_not(mark):
    uthmani = [f"w0{mark}", "w1", "w2"]
    assert _sites(FINAL_ONLY, FILLER, FILLER, uthmani=uthmani) == [(FINAL_WASL, 0, 2)]


def test_the_waqf_sign_on_the_next_word_does_not_matter():
    assert _sites(FINAL_ONLY, FILLER, FILLER, uthmani=["w0", "w1ۖ", "w2"]) \
        == [(FINAL_WASL, 0, 2)]


def test_the_mid_word_stratum_is_exactly_the_plant_sites():
    words = (MID_ONLY, "كَتَبَرَاا", FILLER)
    reference, offsets, uthmani = _ayah(*words)
    mid = [s.c1_index for s in ayah_sites(2, 255, reference, offsets, uthmani)
           if s.stratum == MID_WORD]
    assert mid == [p.consonant for p in plant_sites(reference, offsets)] and len(mid) == 3


def test_a_site_carries_its_id_surah_ayah_and_the_reference_index_of_c1():
    reference, offsets, uthmani = _ayah(FILLER, MID_ONLY, FINAL_ONLY, FILLER)
    found = {s.stratum: s for s in ayah_sites(2, 255, reference, offsets, uthmani)}
    mid, final = found[MID_WORD], found[FINAL_WASL]
    assert (mid.surah, mid.ayah, mid.word_index, mid.c1_index) == (2, 255, 1, offsets[1] + 2)
    assert mid.site_id == f"mid_word:2:255:{offsets[1] + 2}"
    assert (final.word_index, final.c1_index) == (2, offsets[2] + 2)
    assert final.site_id == f"final_wasl:2:255:{offsets[2] + 2}"
    assert reference[mid.c1_index] == "د" and reference[final.c1_index] == "د"


def test_sites_come_back_in_reference_order():
    reference, offsets, uthmani = _ayah(FINAL_ONLY, MID_ONLY, BOTH, FILLER)
    indices = [s.c1_index for s in ayah_sites(1, 1, reference, offsets, uthmani)]
    assert indices == sorted(indices) and len(indices) == 4


def test_an_ayah_whose_word_count_differs_from_its_offsets_is_refused():
    reference, offsets, uthmani = _ayah(MID_ONLY, FILLER, FILLER)
    with pytest.raises(ValueError):
        ayah_sites(2, 255, reference, offsets, uthmani[:-1])


# --- the phrase window --------------------------------------------------------------------


def _window_of(words: tuple[str, ...], j: int, stratum: str) -> tuple[int, int, tuple[str, ...]]:
    reference, offsets, uthmani = _ayah(*words)
    (site,) = [s for s in ayah_sites(2, 255, reference, offsets, uthmani)
               if s.stratum == stratum]
    assert site.word_index == j
    return site.window_start, site.window_end, site.words


def _ayah_with(word: str, j: int, n: int) -> tuple[str, ...]:
    return tuple(word if k == j else FILLER for k in range(n))


#: (ayah words, site word, expected window): five words where the ayah allows, the site two in
#: from the start, slid left against the ayah's end, the whole ayah when it has 3-5 words.
WINDOW_TABLE = [(8, j, window) for j, window in enumerate(
    [(0, 5), (0, 5), (0, 5), (1, 6), (2, 7), (3, 8), (3, 8), (3, 8)])] + [
    (3, 1, (0, 3)), (4, 1, (0, 4)), (4, 3, (0, 4)), (5, 4, (0, 5)),
    (6, 0, (0, 5)), (6, 5, (1, 6)),
]


@pytest.mark.parametrize("n, j, window", WINDOW_TABLE)
def test_the_mid_word_phrase_is_five_words_around_the_site_word(n, j, window):
    start, end, words = _window_of(_ayah_with(MID_ONLY, j, n), j, MID_WORD)
    assert (start, end) == window
    assert words == tuple(f"w{k}" for k in range(*window)) and 3 <= len(words) <= 5


@pytest.mark.parametrize("j, window", [
    (0, (0, 5)), (1, (0, 5)), (2, (0, 5)), (3, (1, 6)), (4, (2, 7)), (5, (3, 8)), (6, (3, 8)),
])
def test_the_final_phrase_always_runs_on_past_the_site_word(j, window):
    start, end, _ = _window_of(_ayah_with(FINAL_ONLY, j, 8), j, FINAL_WASL)
    assert (start, end) == window
    assert j + 1 < end


# --- the draw -----------------------------------------------------------------------------


def _pool() -> list[Site]:
    """Sites in 5 surahs, 6 ayat each, in an order that is not the salted one."""
    return [_site(surah, ayah) for ayah in range(1, 7) for surah in range(2, 7)]


def test_selection_is_in_salted_rank_order_and_independent_of_the_input_order():
    pool = _pool()
    chosen = select_sites(pool, MID_WORD, count=8, cap=2)
    assert chosen == select_sites(list(reversed(pool)), MID_WORD, count=8, cap=2)
    ranks = [rank(site.site_id, SALT) for site in chosen]
    assert ranks == sorted(ranks) and len(set(ranks)) == 8


def test_a_site_is_skipped_only_when_its_surah_is_already_at_the_cap():
    chosen = select_sites(_pool(), MID_WORD, count=10, cap=2)
    last = max(rank(site.site_id, SALT) for site in chosen)
    per_surah = {s: [c.surah for c in chosen].count(s) for s in range(2, 7)}
    assert max(per_surah.values()) == 2 and sum(per_surah.values()) == 10
    for site in _pool():
        if site not in chosen and rank(site.site_id, SALT) < last:
            assert per_surah[site.surah] == 2


def test_selection_extends_as_a_nested_prefix():
    full = select_sites(_pool(), MID_WORD, count=10, cap=2)
    for count in range(11):
        assert select_sites(_pool(), MID_WORD, count=count, cap=2) == full[:count]


def test_the_cap_holds_at_every_prefix_length():
    full = select_sites(_pool(), MID_WORD, count=10, cap=2)
    for length in range(len(full) + 1):
        surahs = [site.surah for site in full[:length]]
        assert all(surahs.count(surah) <= 2 for surah in set(surahs))


def test_a_stratum_is_selected_from_its_own_sites_alone():
    pool = _pool() + [_site(s, a, 4, FINAL_WASL) for s in range(2, 7) for a in range(1, 4)]
    chosen = select_sites(pool, FINAL_WASL, count=6, cap=1)
    assert {site.stratum for site in chosen} == {FINAL_WASL} and len(chosen) == 5
    assert select_sites(pool, MID_WORD, count=3, cap=5) \
        == select_sites(_pool(), MID_WORD, count=3, cap=5)


def test_extension_keeps_the_frozen_prefix_and_counts_it_against_the_cap():
    pool = _pool()
    chosen = select_sites(pool, MID_WORD, count=8, cap=2)
    grown = extend_sites(chosen, pool, MID_WORD, count=12, cap=3)
    assert grown[:8] == chosen
    assert len(grown) == 12 and len({site.site_id for site in grown}) == 12
    extended = grown[8:]
    assert [rank(site.site_id, SALT) for site in extended] == sorted(
        rank(site.site_id, SALT) for site in extended)
    per_surah = {s: [c.surah for c in grown].count(s) for s in range(2, 7)}
    assert max(per_surah.values()) <= 3
    for cap in range(9, 13):
        assert extend_sites(chosen, pool, MID_WORD, count=cap, cap=3)[:cap] \
            == extend_sites(chosen, pool, MID_WORD, count=12, cap=3)[:cap]


def test_extension_refuses_to_unseat_a_frozen_site():
    pool = _pool()
    chosen = select_sites(pool, MID_WORD, count=8, cap=2)
    with pytest.raises(ValueError):
        extend_sites(chosen, pool, MID_WORD, count=7, cap=3)


# --- the alternation ----------------------------------------------------------------------


def test_which_take_comes_first_alternates_site_by_site_within_a_stratum():
    sites = [_site(2, 1), _site(2, 2), _site(3, 1), _site(3, 2)]
    plan = [(w.site.site_id, w.intent, w.order) for w in worklist(sites)]
    assert plan == [
        (sites[0].site_id, "correct", 1), (sites[0].site_id, "drop", 2),
        (sites[1].site_id, "drop", 1), (sites[1].site_id, "correct", 2),
        (sites[2].site_id, "correct", 1), (sites[2].site_id, "drop", 2),
        (sites[3].site_id, "drop", 1), (sites[3].site_id, "correct", 2),
    ]


def test_every_site_gets_one_correct_and_one_drop_take_and_every_prefix_is_balanced():
    sites = [_site(s, a) for s in range(2, 5) for a in range(1, 5)]
    items = worklist(sites)
    assert len(items) == 2 * len(sites)
    for pair in range(0, len(items), 2):
        first, second = items[pair], items[pair + 1]
        assert first.site == second.site and (first.order, second.order) == (1, 2)
        assert {first.intent, second.intent} == {"correct", "drop"}
    for length in range(1, len(sites) + 1):
        first_correct = sum(items[2 * k].intent == "correct" for k in range(length))
        assert abs(2 * first_correct - length) <= 1


def test_the_alternation_counts_positions_within_each_strata_own_order():
    mid = [_site(2, a) for a in range(1, 4)]
    final = [_site(3, a, 4, FINAL_WASL) for a in range(1, 4)]
    firsts = {item.site.site_id: item.intent for item in worklist(mid[:1] + final + mid[1:])
              if item.order == 1}
    assert [firsts[s.site_id] for s in mid] == ["correct", "drop", "correct"]
    assert [firsts[s.site_id] for s in final] == ["correct", "drop", "correct"]


# --- the whole draw over a fake corpus ----------------------------------------------------


def _corpus() -> tuple[list[tuple[int, int]], dict]:
    """Ayat of three words, each holding one mid-word and one final site; some out of scope,
    one the phonetizer cannot read, one whose word count disagrees."""
    ayat = ([(2, a) for a in range(1, 33)] + [(3, a) for a in range(1, 21)]
            + [(67, a) for a in range(1, 11)] + [(114, a) for a in range(1, 7)]
            + [(3, 93), (4, 1), (66, 12)])
    text = {key: _ayah(BOTH, FILLER, FILLER) for key in ayat}
    text[(2, 31)] = None
    reference, offsets, uthmani = text[(2, 32)]
    text[(2, 32)] = (reference, offsets, uthmani[:-1])
    return ayat, text


def _load(text: dict):
    def load_ayah(surah: int, ayah: int):
        if text[(surah, ayah)] is None:
            raise KeyError((surah, ayah))
        return text[(surah, ayah)]
    return load_ayah


def _draw(counts, caps):
    ayat, text = _corpus()
    return build_site_list(ayat, _load(text), counts=counts, caps=caps)


def test_the_draw_covers_only_in_scope_ayat_and_lists_the_ones_it_skipped():
    result = _draw({MID_WORD: 8, FINAL_WASL: 3}, {MID_WORD: 3, FINAL_WASL: 1})
    assert result.skipped == ["2:31", "2:32"]
    assert result.population == {MID_WORD: 66, FINAL_WASL: 66}
    assert {(s.surah, s.ayah) for s in result.selected if (s.surah, s.ayah) in
            {(3, 93), (4, 1), (66, 12)}} == set()


def test_the_draw_takes_each_stratum_to_its_count_and_its_cap_independently():
    result = _draw({MID_WORD: 8, FINAL_WASL: 3}, {MID_WORD: 3, FINAL_WASL: 1})
    by_stratum = {stratum: [s for s in result.selected if s.stratum == stratum]
                  for stratum in STRATA}
    assert [len(by_stratum[stratum]) for stratum in STRATA] == [8, 3]
    for stratum, cap in {MID_WORD: 3, FINAL_WASL: 1}.items():
        surahs = [s.surah for s in by_stratum[stratum]]
        assert max(surahs.count(surah) for surah in set(surahs)) <= cap
    assert [s.stratum for s in result.selected] == [MID_WORD] * 8 + [FINAL_WASL] * 3


def test_the_draw_is_deterministic_and_extends_as_a_nested_prefix():
    caps = {MID_WORD: 3, FINAL_WASL: 1}
    small = _draw({MID_WORD: 5, FINAL_WASL: 2}, caps)
    large = _draw({MID_WORD: 8, FINAL_WASL: 3}, caps)
    assert small == _draw({MID_WORD: 5, FINAL_WASL: 2}, caps)
    for stratum in STRATA:
        short = [s for s in small.selected if s.stratum == stratum]
        long = [s for s in large.selected if s.stratum == stratum]
        assert long[:len(short)] == short


def test_the_draw_extension_follows_the_first_draw_and_continues_the_original_cap():
    ayat, text = _corpus()
    base = build_site_list(ayat, _load(text), counts={MID_WORD: 8, FINAL_WASL: 3},
                           caps={MID_WORD: 3, FINAL_WASL: 1})
    grown = build_site_list(ayat, _load(text), counts={MID_WORD: 8, FINAL_WASL: 3},
                            caps={MID_WORD: 3, FINAL_WASL: 1},
                            extensions={MID_WORD: (16, 4)})
    assert grown.selected[:len(base.selected)] == base.selected
    pool = []
    for surah, ayah in ayat:
        loaded = text[(surah, ayah)]
        if not in_scope(surah, ayah) or loaded is None:
            continue
        try:
            sites = ayah_sites(surah, ayah, *loaded)
        except ValueError:
            continue
        pool.extend(site for site in sites if site.stratum == MID_WORD)
    cap3 = select_sites(pool, MID_WORD, len(pool), 3)
    assert len(cap3) == 12
    taken = {site.site_id for site in cap3}
    per_surah = Counter(site.surah for site in cap3)
    tail = []
    for site in sorted((site for site in pool if site.site_id not in taken),
                       key=lambda site: rank(site.site_id, SALT)):
        if len(tail) == 4:
            break
        if per_surah[site.surah] >= 4:
            continue
        per_surah[site.surah] += 1
        tail.append(site)
    assert len(tail) == 4
    mid = [site for site in grown.selected if site.stratum == MID_WORD]
    assert mid == cap3 + tail
    assert grown.extensions == {MID_WORD: (16, 4)}
    with pytest.raises(ValueError):
        build_site_list(ayat, _load(text), counts={MID_WORD: 8, FINAL_WASL: 3},
                        caps={MID_WORD: 3, FINAL_WASL: 1},
                        extensions={MID_WORD: (5, 4)})


def test_the_draw_names_its_sites_by_their_phonetizer_reference():
    result = _draw({MID_WORD: 2, FINAL_WASL: 2}, {MID_WORD: 3, FINAL_WASL: 3})
    for site in result.selected:
        assert dataclasses.is_dataclass(site)
        assert site.site_id == f"{site.stratum}:{site.surah}:{site.ayah}:{site.c1_index}"
        assert site.c1_index == (2 if site.stratum == MID_WORD else 4)


# --- real ayat ----------------------------------------------------------------------------


def test_a_real_ayah_gives_its_one_final_site_and_the_geminate_join_is_not_one():
    """112:1 ``قُل هُوَ للَااهُ ءَحَدڇ``: هُوَ is followed by a doubled lam (hamzat wasl joined),
    so only ``للَااهُ`` before ``ءَحَدڇ`` is a site."""
    pytest.importorskip("quran_transcript")
    from tadabur.deliberate_sites import load_ayah

    reference, offsets, words = load_ayah(112, 1)
    assert len(words) == len(offsets) - 1 == 4
    (site,) = ayah_sites(112, 1, reference, offsets, words)
    assert (site.site_id, site.word_index, (site.window_start, site.window_end)) \
        == ("final_wasl:112:1:14", 2, (0, 4))


def test_an_ayah_the_phonetizer_cannot_read_raises_a_lookup_error():
    pytest.importorskip("quran_transcript")
    from tadabur.deliberate_sites import load_ayah

    with pytest.raises(LookupError):
        load_ayah(106, 1)
