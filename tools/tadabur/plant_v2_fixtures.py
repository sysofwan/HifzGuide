"""Fixture recitations for the whole-vowel plant pilot's tests (#379).

Unlike :mod:`tadabur.planted_fixtures`, whose vowel is exactly the span the teacher emitted,
these recitations reproduce the failure #343 found: the teacher emits **one 40 ms CTC step**
at the start of a vowel that sounds for much longer, so cropping the emission leaves the
vowel in. Every fatha is a long tone (:data:`VOWEL_STEPS` steps, 240 ms) of which the teacher
emitted only the first step, and every consonant is a burst of loud white noise (two steps,
the first emitted). The voicing onset and offset of each vowel are known to the sample
(:attr:`VowelClip.vowels`), so a finder is checked against them.

Layout of ``C1 V1 C2`` (steps of 640 samples): ``C1`` noise (2), ``V1`` tone (6) with its
voicing from the start of the tone to its end, then ``C2`` noise. The consonant noise is
louder than the tone (0.5 against 0.3), so energy alone cannot tell them apart; only
periodicity can.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np

from .phoneme_vocab import PHONEME_ID_TO_CHAR
from .synthetic_edit_plan import SAMPLES_PER_STEP, TimedClip

FATHA = "َ"
STEP = SAMPLES_PER_STEP
CONSONANT_STEPS, VOWEL_STEPS = 2, 6
TONE, NOISE, FAINT = 0.3, 0.5, 0.002
RECITER = 7
TOKEN_ID = {char: token_id for token_id, char in enumerate(PHONEME_ID_TO_CHAR)}


ALIF = "ا"


def reference_of(*consonants: str) -> str:
    """One word with a fatha after every consonant and a closing alif: ``ثَفَتَا`` for
    ``("ث", "ف", "ت")``. The teacher's alignment leaves the first and last two characters
    unanchored, so the alif keeps the last consonant's C2 anchored; the plant sites are the
    consonants from the third (index 2) whose C1, V1 and C2 are all inside the word."""
    return "".join(consonant + FATHA for consonant in consonants) + ALIF


#: One site: C1 ``ف`` (index 2) with C2 ``ت`` (voiceless, tier 1).
ONE_SITE = reference_of("ث", "ف", "ت")
#: Three sites, C1 at indices 2, 4 and 6: ``ف``→``ت``, ``ت``→``س``, ``س``→``ك``.
THREE_SITES = reference_of("ث", "ف", "ت", "س", "ك")


def hexdigest(name: str) -> str:
    return hashlib.sha256(name.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class VowelClip:
    """A fixture recitation: its timed clip, its audio, and for each fatha (by reference
    index) the ``[onset, offset)`` samples of its voicing (the loud tone, never the faint
    tail)."""

    clip: TimedClip
    samples: np.ndarray
    steps: list[list[int]]
    vowels: dict[int, tuple[int, int]]

    def c1_end(self, c1: int) -> int:
        """Where the teacher's emission of the consonant at ``c1`` ends."""
        return self.clip.token(c1).end

    def c2_end(self, c1: int) -> int:
        """Where the teacher's emission of the consonant after ``c1``'s vowel ends."""
        return self.clip.token(c1 + 2).end


def vowel_recitation(
    name: str, reference: str = ONE_SITE, reciter: int = RECITER, hz: int = 100, seed: int = 0,
    voiced: bool = True, tail: int = 0, audio_sha256: str | None = None,
) -> VowelClip:
    """A recitation of ``reference`` (one word) in the layout of the module docstring.

    ``hz`` should divide 16,000 (a whole-sample pitch period). ``voiced=False`` makes every
    vowel noise as well, so no voicing run exists. ``tail`` samples of the vowel's tone at
    :data:`FAINT` amplitude (about -43 dB) follow each vowel, before the next consonant:
    audible to a periodicity test, inaudible to an energy one."""
    rng = np.random.default_rng(seed)
    pieces: list[np.ndarray] = []
    steps: list[list[int]] = []
    vowels: dict[int, tuple[int, int]] = {}
    cursor = 0
    for i, char in enumerate(reference):
        length = (VOWEL_STEPS if char == FATHA else CONSONANT_STEPS) * STEP
        if char == FATHA and voiced:
            t = (np.arange(length + tail) + cursor) / 16000.0
            piece = np.sin(2 * np.pi * hz * t)
            piece[:length] *= TONE
            piece[length:] *= FAINT
            vowels[i] = (cursor, cursor + length)
        else:
            piece = NOISE * rng.uniform(-1, 1, length)
        pieces.append(piece)
        steps.append([TOKEN_ID[char], cursor // STEP, cursor // STEP])
        cursor += len(piece)
    samples = np.concatenate(pieces).astype(np.float32)
    clip = TimedClip.from_steps(name, audio_sha256 or hexdigest(name), reciter, len(samples),
                                reference, [tuple(step) for step in steps])
    return VowelClip(clip, samples, steps, vowels)
