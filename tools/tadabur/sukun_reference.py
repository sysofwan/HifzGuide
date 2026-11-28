"""The one sukun reference rule (#335): where a realized reference prescribes sukun.

The input is a phonetizer reference as :func:`tadabur.waqf_segments.hafs_segment_reference`
returns it — spaces kept, the segment's terminal word in waqf form — plus its per-word
character offsets (word ``j`` spans ``[offsets[j], offsets[j + 1])``, the trailing space in
its span). The rule is one sentence: **a sukun is a consonant with no haraka after it**. The
phonetizer writes no sukun character, so the absence of a haraka is the evidence, and the
``ڇ`` a sakin qalqala letter keeps (``ءَحَدڇ``) is that same sukun made audible, not a
carrier of its own.

Each site is the **consonant** that carries the sukun and the case that names where it sits:

* :data:`MID_WORD` — another consonant of the same word follows (``يَكذِب``, the leen
  ``و`` of ``لِيَومِن``, the lam qamariyya of ``ءَلحَمدُ``);
* :data:`WASL_FINAL` — no consonant of its word follows, but the recitation continues into
  the next word (``قُل هُوَ``), tanween-izhar's ``ن`` included (``عَذَاابُن ءَلِۦۦمُ``: the
  same rule, a word-final bare consonant before the next word);
* :data:`SAKT` — the ``ۜ`` right after it says to read it sakin and pause briefly
  (``مَنۜ رَااقڇ``, the carrier is the ``ن``);
* :data:`WAQF_FINAL` — no consonant follows it in the reference at all, so the pause at the
  reference's end falls on it (``رَحِۦۦم``);
* :data:`GEMINATE` — the first half of a doubled consonant (``رَببِ``, lam shamsiyya, or an
  idgham written as a doubled letter across a word boundary). It is ``harmless``: the
  sukun is real but nothing about the recitation distinguishes it, so a label drawn there
  tests nothing.

Never a site: a consonant that carries a haraka, the madd letters ``ا ۥ ۦ``, the ghunna
``ں`` / ``۾``, and a run of three or more identical letters (a ghunna or madd elongation, or
an idgham run like ``مَرَضَوووَلَهُم``) — no single one of them is a prescribed sukun.

The ayat the phonetizer raises on (``generate_phonemes.FALLBACK_PHONEMES``: a waqf on leen)
are skipped and listed, never labelled from the hand-made fallback strings: those have no
word offsets, so a position in them is not a position in any other reference.

Usage (from ``tools/``)::

  python -m tadabur.sukun_reference   # per-case counts over the whole mushaf, and the skipped ayat
"""

from __future__ import annotations

import argparse
import bisect
import json
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from training.tashkeel_eval import SHORT_VOWELS

from .truth_sites import CONSONANTS

#: The qalqala mark a sakin qalqala letter keeps: the sukun made audible, never a carrier.
QALQALA = "ڇ"
#: The sakt mark. The consonant before it is the carrier: read sakin, then pause briefly.
SAKT_MARK = "ۜ"

MID_WORD = "mid_word"
WASL_FINAL = "wasl_final"
SAKT = "sakt"
WAQF_FINAL = "waqf_final"
GEMINATE = "geminate"
#: Every case, in the order the rule prefers them.
CASES = (MID_WORD, WASL_FINAL, SAKT, WAQF_FINAL, GEMINATE)
#: The cases Muraja grades, so the ones a listening session draws: it exempts waqf-final
#: tashkeel, and a geminate's first half is :attr:`SukunSite.harmless`.
GRADED_CASES = frozenset({MID_WORD, WASL_FINAL, SAKT})


@dataclass(frozen=True)
class SukunSite:
    """One consonant the reference prescribes sukun on: its index in the reference, the
    case that names where it sits, and whether the sukun is harmless (a geminate's first
    half)."""

    index: int
    case: str
    harmless: bool = False


def sukun_sites(reference: str, offsets: Sequence[int]) -> list[SukunSite]:
    """Every prescribed-sukun carrier of ``reference``, in reference order.

    ``offsets`` are the per-word character offsets (:func:`tadabur.waqf_segments.
    hafs_segment_reference`): they decide wasl-final from mid-word, since a wasl merge
    leaves no space where a word ends. The end of the reference is the pause.
    """
    if not offsets or offsets[0] != 0 or offsets[-1] != len(reference) \
            or any(b <= a for a, b in zip(offsets, offsets[1:])):
        raise ValueError("word offsets do not partition the reference")
    sites: list[SukunSite] = []
    for i, char in enumerate(reference):
        if char not in CONSONANTS:
            continue
        if i and reference[i - 1] == char:
            continue  # the second half of a geminate, or any later member of a longer run
        following = reference[i + 1] if i + 1 < len(reference) else ""
        if following == char:
            # A doubled consonant: one sukun, read held. A run of three or more (a ghunna
            # elongation, an idgham run) has no single prescribed sukun in it.
            if i + 2 >= len(reference) or reference[i + 2] != char:
                sites.append(SukunSite(i, GEMINATE, harmless=True))
            continue
        if following in SHORT_VOWELS:
            continue
        if following == SAKT_MARK:
            sites.append(SukunSite(i, SAKT))
            continue
        sites.append(SukunSite(i, _case(reference, offsets, i)))
    return sites


def _case(reference: str, offsets: Sequence[int], index: int) -> str:
    """Where a sakin ``index`` sits: mid-word, wasl-final, or the reference's waqf."""
    following = next(
        (j for j in range(index + 1, len(reference)) if reference[j] in CONSONANTS), None
    )
    if following is None:
        return WAQF_FINAL
    word = bisect.bisect_right(offsets, index)
    return MID_WORD if bisect.bisect_right(offsets, following) == word else WASL_FINAL


def sukun_case_counts(reference: str, offsets: Sequence[int]) -> Counter:
    """The sukun sites of one reference, by case: the capacity counts both the mining pool
    and the sealed panel report."""
    return Counter(site.case for site in sukun_sites(reference, offsets))


def sukun_by_ayah(
    ayah_keys: Iterable[str],
) -> tuple[dict[str, list[SukunSite]], list[str]]:
    """Every ayah's sukun sites keyed by ``"surah:ayah"``, and the ayat the phonetizer
    raises on (``KeyError`` / ``IndexError``), in the order given.

    Phonetizes each ayah through :func:`tadabur.waqf_segments.hafs_segment_reference`, the
    same realized reference the mining pool, the sealed panel and the listening session
    hold, so a site's index is a position in the reference those pipelines align against.
    """
    from .waqf_segments import hafs_segment_reference, uthmani_words

    reference_of = hafs_segment_reference()
    sites: dict[str, list[SukunSite]] = {}
    skipped: list[str] = []
    for key in ayah_keys:
        try:
            reference, offsets = reference_of(uthmani_words(key))
        except (KeyError, IndexError):
            skipped.append(key)
            continue
        sites[key] = sukun_sites(reference, offsets)
    return sites, skipped


def _ayah_order(key: str) -> tuple[int, int]:
    surah, ayah = key.split(":")
    return int(surah), int(ayah)


def main(argv: list[str] | None = None) -> int:
    """Print the sukun sites of every ayah, per case, and the ayat skipped."""
    from generate_phonemes import expected_ayah_keys

    parser = argparse.ArgumentParser(description="Count sukun sites over the whole mushaf.")
    parser.parse_args(argv)
    sites, skipped = sukun_by_ayah(sorted(expected_ayah_keys(), key=_ayah_order))
    cases = Counter(site.case for found in sites.values() for site in found)
    print(json.dumps({
        "ayat": len(sites),
        "sites": sum(cases.values()),
        "cases": {case: cases[case] for case in CASES},
        "skipped": skipped,
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
