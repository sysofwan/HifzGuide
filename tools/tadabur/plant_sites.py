"""Where a dropped vowel is planted, from a realized reference and its word offsets (#343).

A **plant** removes the short vowel V1 of a ``C0 V0 C1 V1 C2 V2`` window, so a heard CV.CV
becomes CVC.CV: C1 turns sakin. The window lies inside one word, and the plant is a mistake
a listener can hear in place: C1 is neither the first nor the last letter of its word, V0 and
V1 are vowels, V2 is present, and C2 is another consonant.

**The #335 rule is the oracle.** Whether a window is a site is decided by the reference and
`tadabur.sukun_reference.sukun_sites`, never by a second sukun rule: the planted reference
(V1 dropped, every later word offset moved back one) must give the rule a mid-word sukun at
C1, and the unplanted one must not. The structural checks below only keep the edit local and
audible; the rule decides the sukun.

What the window excludes, and why:

* V0 or V2 not a vowel, or V1 not one of the three harakat — not ``CV.CV`` (a madd letter
  makes a heavy syllable), or no vowel can be dropped;
* C2 not a consonant, or C2 the same letter as C1 — the drop would make a geminate, whose
  hold is read differently from a dropped vowel;
* a doubled consonant beside the window — a geminate is written doubled and its second half
  carries the vowel, so C1 (with a vowel after it) and C2 (with V2 after it) cannot be half of
  one, but C0 can: its first half lies before the window, so C0 must be
  :func:`tadabur.synthetic_edit_plan.single` too, its neighbour before it checked across a
  word space;
* the window crossing a word boundary, or C1 word-initial or word-final — a dropped
  word-final haraka in wasl is confusable with a legitimate pause, which Muraja exempts.

**Timing** (:func:`plan_plants`) needs the base teacher's emissions at C1 and V1, adjacent
and anchored: the crop removes exactly V1's emission, and both crossfade halves must fall
between emissions, so no consonant is blended into the join.
"""

from __future__ import annotations

import bisect
from collections.abc import Sequence
from dataclasses import dataclass

from .sukun_reference import MID_WORD, SukunSite, VOWELS, sukun_sites
from .synthetic_edit_plan import (
    DECOY,
    HARAKAT,
    JOIN_CONTEXT,
    MADD_LETTERS,
    TimedClip,
    single,
    syllable,
)
from .truth_sites import CONSONANTS


@dataclass(frozen=True)
class PlantSite:
    """The consonant a dropped vowel turns sakin; the vowel is the reference character
    right after it."""

    consonant: int

    @property
    def vowel(self) -> int:
        return self.consonant + 1


@dataclass(frozen=True)
class PlantPair:
    """One plant and its decoy: the vowel emission ``[start_sample, end_sample)`` of one
    clip, to be cropped whole (plant) or in part (decoy)."""

    audio_filename: str
    audio_sha256: str
    reciter_id: int
    reference: str
    word_offsets: tuple[int, ...]
    reference_index: int
    start_sample: int
    end_sample: int
    #: The id's leading token: v1's ``vowel_crop:`` or v2's ``vowel_run:``, so one work's
    #: item ids and opaque file names never collide with another's.
    prefix: str = "vowel_crop:"

    @property
    def pair_id(self) -> str:
        return f"{self.prefix}{self.audio_filename}:{self.reference_index}"


def drop_vowel(reference: str, vowel: int) -> str:
    """``reference`` without the character at ``vowel``."""
    return reference[:vowel] + reference[vowel + 1:]


def planted_reference(
    reference: str, offsets: Sequence[int], site: PlantSite
) -> tuple[str, list[int]]:
    """The reference with ``site``'s vowel dropped, and its word offsets after the drop:
    every offset past the vowel moves back one."""
    return drop_vowel(reference, site.vowel), [
        offset - 1 if offset > site.vowel else offset for offset in offsets
    ]


def _one_word(offsets: Sequence[int], index: int, width: int) -> bool:
    """``[index, index + width)`` lies inside one word: no boundary crossed."""
    word = bisect.bisect_right(offsets, index) - 1
    return 0 <= word < len(offsets) - 1 and index >= offsets[word] \
        and index + width < offsets[word + 1]


def plant_sites(reference: str, offsets: Sequence[int]) -> list[PlantSite]:
    """Every place a dropped vowel is planted, in reference order (module docstring)."""
    already_sakin = {site.index for site in sukun_sites(reference, offsets)}
    sites = []
    for i in range(2, len(reference) - 3):
        c0, v0, v1, c2, v2 = (reference[j] for j in (i - 2, i - 1, i + 1, i + 2, i + 3))
        if (reference[i] not in CONSONANTS or c0 not in CONSONANTS or v0 not in VOWELS
                or v1 not in HARAKAT or c2 not in CONSONANTS or c2 == reference[i]
                or v2 not in VOWELS | MADD_LETTERS or not single(reference, i - 2)
                or not _one_word(offsets, i - 2, 5) or i in already_sakin):
            continue
        site = PlantSite(i)
        planted, planted_offsets = planted_reference(reference, offsets, site)
        if SukunSite(i, MID_WORD) not in sukun_sites(planted, planted_offsets):
            continue
        sites.append(site)
    return sites


def labelled_reference(pair: PlantPair, role: str) -> str:
    """The reference an item of ``pair`` carries: the decoy keeps the source's, the plant
    drops the vowel its crop removes."""
    if role == DECOY:
        return pair.reference
    return drop_vowel(pair.reference, pair.reference_index + 1)


def plan_plants(clip: TimedClip, offsets: Sequence[int]) -> list[PlantPair]:
    """Every plant the teacher's timing allows on ``clip``, one per :func:`plant_sites` site.

    The emission at C1 and at V1 must be anchored and adjacent, and the crop's crossfade
    (``FADE // 2`` either side) must fall between C1's emission and V1's and between V1's
    and the next emission, so neither join blends a consonant into the vowel.
    """
    pairs = []
    for site in plant_sites(clip.reference, offsets):
        j = clip.anchors.get(site.consonant)
        if j is None or j < 1 or clip.anchors.get(site.vowel) != j + 1:
            continue
        s = syllable(clip, site.consonant)
        if (s.haraka.start - JOIN_CONTEXT < s.carrier.end
                or s.haraka.end + JOIN_CONTEXT > s.next_start):
            continue
        pairs.append(PlantPair(
            clip.audio_filename, clip.audio_sha256, clip.reciter_id, clip.reference,
            tuple(offsets), site.consonant, s.haraka.start, s.haraka.end,
        ))
    return pairs
