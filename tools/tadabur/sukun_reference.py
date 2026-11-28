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
* :data:`WAQF_FINAL` — no consonant follows it before the next pause, so the pause falls on
  it: the reference's end (``رَحِۦۦم``), or, in a corrected segment that joins paused runs,
  the end of the run it is in;
* :data:`GEMINATE` — the first half of a doubled consonant (``رَببِ``, lam shamsiyya, or an
  idgham written as a doubled letter across a word boundary). It is ``harmless``: the
  sukun is real but nothing about the recitation distinguishes it, so a label drawn there
  tests nothing.

Never a site: a consonant that carries a vowel — a haraka or the imala fatha ``۪``
(11:41 ``مَجڇر۪ــهَاا``, a vowel with no model class) — the madd letters ``ا ۥ ۦ``, the ghunna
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
#: The imala fatha (``۪``, written ``۪ــ``: 11:41 ``مَجڇر۪ــهَاا``) — a vowel on the page with
#: no model class, so the phonetizer's three harakat alone would read the ر as sakin.
IMALA = "۪"
#: Every vowel the phonetizer writes after a consonant: the three harakat plus the imala
#: fatha. A consonant followed by one of them is vowelled, never prescribed a sukun.
VOWELS = SHORT_VOWELS | {IMALA}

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


def sukun_sites(
    reference: str, offsets: Sequence[int], pauses: Sequence[int] = ()
) -> list[SukunSite]:
    """Every prescribed-sukun carrier of ``reference``, in reference order.

    ``offsets`` are the per-word character offsets (:func:`tadabur.waqf_segments.
    hafs_segment_reference`): they decide wasl-final from mid-word, since a wasl merge
    leaves no space where a word ends. The end of the reference is the pause.

    ``pauses`` are the reference indices at which a new run begins after a pause, as
    :func:`tadabur.waqf_correction.paused_segment` realizes a corrected segment's cuts (it
    joins independently phonetized runs, each with its own waqf at its end): a run's last
    consonant is :data:`WAQF_FINAL` too, for the same reason.
    """
    if not offsets or offsets[0] != 0 or offsets[-1] != len(reference) \
            or any(b <= a for a, b in zip(offsets, offsets[1:])):
        raise ValueError("word offsets do not partition the reference")
    if any(b <= a for a, b in zip(pauses, pauses[1:])) \
            or any(not 0 < pause < len(reference) for pause in pauses):
        raise ValueError("pause indices do not split the reference")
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
        if following in VOWELS:
            continue
        if following == SAKT_MARK:
            sites.append(SukunSite(i, SAKT))
            continue
        run_end = _run_end(pauses, i, len(reference))
        sites.append(SukunSite(i, _case(reference, offsets, i, run_end)))
    return sites


def _run_end(pauses: Sequence[int], index: int, end: int) -> int:
    """The end of the paused run ``index`` is in: the next pause, or the reference's end."""
    following = bisect.bisect_right(pauses, index)
    return pauses[following] if following < len(pauses) else end


def _case(reference: str, offsets: Sequence[int], index: int, run_end: int) -> str:
    """Where a sakin ``index`` sits: mid-word, wasl-final, or a run's waqf at ``run_end``."""
    following = next(
        (j for j in range(index + 1, len(reference)) if reference[j] in CONSONANTS), None
    )
    if following is None or following >= run_end:
        return WAQF_FINAL
    word = bisect.bisect_right(offsets, index)
    return MID_WORD if bisect.bisect_right(offsets, following) == word else WASL_FINAL


def sukun_case_counts(
    reference: str, offsets: Sequence[int], pauses: Sequence[int] = ()
) -> Counter:
    """The sukun sites of one reference, by case: the capacity counts both the mining pool
    and the sealed panel report."""
    return Counter(site.case for site in sukun_sites(reference, offsets, pauses))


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
