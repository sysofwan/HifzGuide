"""Muraja's app outcome at truth sites, graded by Muraja's own Swift engine (ADR-0012).

The app outcome is never re-implemented here. ``tools/muraja_harness`` compiles the
FollowAlong sources of a pinned Muraja checkout, kept outside this repo, together with a small
driver of our own, and replays each item's checks through ``FollowAlongEngine``: query assembly,
placement, word scoring, and the ``GradeStore`` ratchet with its hold buffer and the end-word
holdback. This module holds what is ours:

* the **scorings** to replay (:class:`Scoring`): a Muraja mode, the two allowance flags of
  ``ScoringParameters`` (``softPairsEnabled``, ``shaddahSuppression``,
  ``FollowAlong/FollowAlongTypes.swift:66-71``) and the Tashkeel toggle;
* the **checks** an item is graded on (:class:`Item`): the check sequence recorded from its
  audio (:data:`RECORDED_CHECKS`), or, as a fallback, the checks its one decode stands for
  (:func:`single_decode_checks`, :data:`SINGLE_DECODE`);
* where each truth site sits in Muraja's reference (:class:`MurajaText`), and what the grade the
  engine keeps means for it (:func:`site_outcome`).

Muraja paths are under ``ios/HifzGuide/`` of ``sysofwan/Muraja`` at :data:`MURAJA_COMMIT`.

Scorings and allowances (ADR-0012)
----------------------------------
ADR-0012 judges a model with an allowance switched off. Three are in scope, pooled as Muraja
pools them, each expressed through Muraja's own flags:

* **soft-pair forgiveness**: ``softPairsEnabled``, one switch for all six pairs
  (``FollowAlong/PhonemeSifat.swift:214-225``);
* **shaddah suppression**: ``shaddahSuppression`` (``QuranFollowAlong+WordScoring.swift:740``);
* **the Tashkeel toggle**: the display filter that shows a tashkeelError as correct when the
  reader turned tashkeel detection off (``FollowAlong/GradeFilter+iOS.swift:68-73``). That
  source is iOS-only, so :func:`displayed` applies it to the grade the engine keeps, together
  with ``.lenient``'s minor mask (``:80-85``).

The protected exemptions (a dropped haraka on و ا ء ي, the waqf-final consonant, the geminate-gap
tashkeel discard, the word-initial assimilation skip, ``.lenient``'s ``suppressHarakaDrop``) are
scoring rules, not switches, and stay on in every scoring. The two ``ScoringParameters`` flags
have no runtime setter (``ScoringParameters.forMode``, ``FollowAlongTypes.swift:141-147``, is a
fixed switch), so the harness build renames that one function and wraps it in Muraja's own
``ScoringParameters.with`` (``:83-107``); no scoring logic is edited.

:data:`ALLOWANCES_ON` is balanced with all three allowances on: tashkeel hidden, as readers who
turn the toggle off see it. The shipped default (:data:`SHIPPED_DEFAULT`: tashkeel shown,
``Data/AppSettings+iOS.swift:63``) is the same engine run with the Tashkeel allowance off.
:data:`SCORINGS` adds each allowance off alone and all three off.

The checks: recorded, or cut from one decode
--------------------------------------------
Muraja checks every hop (the first second of a full 5 s window) and every preview of the pending
audio, run each time 200 ms of new audio has arrived once 2 s are pending
(``Models/RealtimeTranscriber+iOS.swift:566-660``); each check regrades the words it reaches. The
faithful input is that sequence decoded from the item's audio, one inference per check
(:meth:`training.decoding.Decoder.app_checks`, whose docstring cites the transcriber and states what
it bypasses): :data:`RECORDED_CHECKS`. Where only one decode per item exists,
:func:`single_decode_checks` replays the same schedule (:func:`training.decoding.check_schedule`)
with every check cut from that decode, its characters spread evenly over the span's duration (whole
Swift Characters, so a haraka never leaves its consonant), on exact sample counts. Either way, the
session starts on the item's first word (the harness moves the engine there after ``setPage``, as
the app's explicit navigation does). The engine then places, grades and ratchets as in the app; what
the single-decode approximation cannot show is a check decoding differently from the whole-item
decode. Each item is one session. A recorded sequence ends as the app's stop does: the decode of
everything pending, handed to ``handleFinalFlush`` for a final alignment pass (no silence flush
fires, as no speech detector is modelled). The single-decode approximation ends, as #123 defined
it, with a silence flush of the pending audio (which does not align) and an empty
``handleFinalFlush``. Both then settle the reader's word (``settleReadersWord``).

What a kept grade means for a site
----------------------------------
A site is placed on Muraja's reference for its ayah (:class:`MurajaText`) in two steps kept
apart: its **word** (from the carrier, or else from the carrier's immediate anchored
neighbours, never from whitespace; a pausal ه maps to the wasl ت it stands for), and its
**letter**:
the printed graphemes the app marks for the carrier's phoneme group. The app maps an error's
``WordError.groupIndex`` to printed graphemes through ``QuranDatabase.phonemeGroupCharIndices``
(``Data/QuranDatabase.swift:676-735``, which the harness runs and reports) and then scalar to
grapheme (``App/MistakeSnippetRenderer.swift:140-150, 350-363``, :func:`highlights`), and so
does this module: two groups that print on one letter mark the same letter, and a group whose
scalars fall past the printed text marks none. That mapping counts the ۥ/ۦ madd groups
the word scorer skips, so after one the app marks the letter after the erring one
(sysofwan/Muraja#260); the outcome reproduces what the app shows. A site's outcome
(:func:`site_outcome`) is

* :data:`FLAGGED`: the word shows as not correct and the app marks the site's letter;
* :data:`FLAGGED_ELSEWHERE`: the word shows as not correct; the app marks other letters only;
* :data:`FLAGGED_UNATTRIBUTED`: the word shows as not correct, and the site's carrier has no
  counterpart on Muraja's reference, so whether its letter is marked is unknown;
* :data:`NOT_FLAGGED`: the word shows as correct;
* :data:`NOT_GRADED`: the engine shows no grade for the word (never reached, or still pending
  at the session's end);
* :data:`UNPLACED`: no character of the site's word has a counterpart on Muraja's reference (a
  mapping failure, not an engine outcome).
"""

from __future__ import annotations

import difflib
import json
import os
import sqlite3
import subprocess
import unicodedata
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING

from tadabur.truth_sites import HELD, SHADDAH, SOFT_PAIRS, TruthSite
from training.decoding import (
    FLUSH,
    HOP_SAMPLES,
    PREVIEW,
    WINDOW,
    check_schedule,
    clusters,
    make_check,
)
from training.site_outcomes import TASHKEEL, family

if TYPE_CHECKING:
    from tadabur.word_sample import SampledWord

#: The frozen pin: the Muraja build the committed readouts (#151, #153, round 2, round 3, #300)
#: were recorded with, and the default every caller that does not name a commit still gets.
MURAJA_COMMIT = "99c326f3fb7c6c53ff525568976c7e2442ccde3c"
#: The commit the follow-along audit grades with (Muraja ``main``, v1.0.28, issue #306). New
#: work passes it explicitly; the frozen readouts stay on :data:`MURAJA_COMMIT`.
CURRENT_COMMIT = "028bc513eeb233caa7240a5c37c423da59f3d9d7"
#: Muraja#296 (squash 18d300b4): the 44-class head's sukun grading, behind ``modelHearsSukun``.
#: The vocabulary snapshot is pinned to it (``tadabur/fixtures/muraja_phoneme_vocabulary.json``,
#: asserted in ``test_muraja_sukun_pin.py``) and the flag-on parity fixtures are recorded against
#: the harness built from it (``muraja_harness/sukun_parity_fixtures.json``).
SUKUN_COMMIT = "18d300b4f9fe15da9cf50108695849fc7c7c44fd"
#: Where ``tools/muraja_harness/build.sh`` puts the checkout, the binary and ``harness.json``.
HARNESS_ROOT = Path(os.environ.get("MURAJA_HARNESS_DIR", Path.home() / ".cache/hifzguide/muraja-harness"))
BUILD_SCRIPT = Path(__file__).parent.parent / "muraja_harness" / "build.sh"
#: How many harness binaries grade at once (each request is an independent session). The suite
#: exports ``HIFZ_HARNESS_WORKERS`` so its xdist workers share the cores instead of each forking
#: ``cpu_count`` binaries; read at import because :meth:`Harness.run` binds it as its default.
HARNESS_WORKERS = int(os.environ.get("HIFZ_HARNESS_WORKERS") or (os.cpu_count() or 1))
#: ``harness.json``'s keys for the two binaries ``build.sh`` builds: the item harness
#: (``muraja_harness/main.swift``) and the device-log replay (``muraja_harness/log_replay.swift``).
ITEM_BINARY = "binary"
LOG_REPLAY_BINARY = "log_replay_binary"
#: The request protocol this client speaks (``muraja_harness/scoring.swift``'s
#: ``harnessProtocol``). A binary reporting another, or none, is not used: an older binary
#: silently ignores keys it does not know, such as a scoring's ``soft_pairs_disabled``.
HARNESS_PROTOCOL = 3


def _camel(key: str) -> str:
    head, *rest = key.split("_")
    return head + "".join(part.title() for part in rest)

FLAGGED = "flagged"
FLAGGED_ELSEWHERE = "flagged_elsewhere"
FLAGGED_UNATTRIBUTED = "flagged_unattributed"
NOT_FLAGGED = "not_flagged"
NOT_GRADED = "not_graded"
UNPLACED = "unplaced"
OUTCOMES = (FLAGGED, FLAGGED_ELSEWHERE, FLAGGED_UNATTRIBUTED, NOT_FLAGGED, NOT_GRADED, UNPLACED)
#: The outcomes in which the site's word shows as not correct.
WORD_FLAGGED = frozenset({FLAGGED, FLAGGED_ELSEWHERE, FLAGGED_UNATTRIBUTED})

CORRECT = "correct"
MINOR = "minor"
TASHKEEL_ERROR = "tashkeelError"
PENDING = "pending"


# --- scorings ------------------------------------------------------------------------------------
#: The FT grading folds (#338), as the harness's copy of Muraja's ``normalizePhonemes`` applies
#: them (:mod:`muraja_harness.scoring`): ``rare_marks`` maps the marks the mushaf writes and the
#: reader does not sound (``ٲ→ء``, ``۪→َ``, ``ـ→ا``, ``ؙ→ُ``) on both sides; ``madd_collapse``
#: writes a run of one madd letter (``ا ۦ ۥ``) once, dropping a mark on a member, which lands on
#: the heard text only because the phonetizer never marks a madd letter in the reference.
FT_FOLD_GROUPS = ("rare_marks", "madd_collapse")


@dataclass(frozen=True)
class Scoring:
    """One Muraja configuration to replay; ``None`` keeps the mode's own flag."""

    name: str
    mode: str = "balanced"
    soft_pairs_enabled: bool | None = None
    shaddah_suppression: bool | None = None
    tashkeel_shown: bool = True
    #: Soft pairs (``"ح↔ه"``) not forgiven while the others are: the harness's one-pair switch
    #: over Muraja's own pair set (``muraja_harness/scoring.swift``).
    soft_pairs_disabled: tuple[str, ...] = ()
    #: The FT grading folds to apply, in :data:`FT_FOLD_GROUPS` order; empty keeps Muraja's own
    #: normalization exactly (:func:`ft_fold_scorings` enumerates the report's four sets).
    ft_folds: tuple[str, ...] = ()
    #: Whether the model's head has the sukun class (44 classes, Muraja#296): an empty tashkeel
    #: slot is then not graded and a heard ْ or ڇ is a mark like a haraka. Off grades every
    #: 43-class model exactly as before, and records and requests no such key.
    model_hears_sukun: bool = False

    def __post_init__(self) -> None:
        folds = tuple(self.ft_folds)
        unknown = [fold for fold in folds if fold not in FT_FOLD_GROUPS]
        if unknown:
            raise ValueError(f"unknown FT fold group(s) {unknown}; expected one of {FT_FOLD_GROUPS}")
        # Canonical order and no duplicates, so the same fold set is always one engine run.
        object.__setattr__(self, "ft_folds", tuple(fold for fold in FT_FOLD_GROUPS if fold in folds))

    @property
    def engine_name(self) -> str:
        """The engine run this scoring reads; the Tashkeel toggle is display only."""
        name = f"{self.mode}|soft_pairs={self.soft_pairs_enabled}|shaddah={self.shaddah_suppression}"
        if self.soft_pairs_disabled:
            name += f"|not_forgiven={','.join(self.soft_pairs_disabled)}"
        if self.ft_folds:
            name += f"|ft_folds={','.join(self.ft_folds)}"
        if self.model_hears_sukun:
            name += "|model_hears_sukun=True"
        return name

    def as_dict(self, commit: str = MURAJA_COMMIT) -> dict:
        """The scoring as a report records it, at the Muraja commit it was graded with."""
        return {
            "name": self.name,
            "muraja_commit": commit,
            "mode": self.mode,
            "soft_pairs_enabled": self.soft_pairs_enabled,
            "shaddah_suppression": self.shaddah_suppression,
            "tashkeel_shown": self.tashkeel_shown,
            **({"soft_pairs_disabled": list(self.soft_pairs_disabled)} if self.soft_pairs_disabled else {}),
            **({"ft_folds": list(self.ft_folds)} if self.ft_folds else {}),
            **({"model_hears_sukun": True} if self.model_hears_sukun else {}),
        }


#: The app as shipped: balanced, tashkeel detection on.
SHIPPED_DEFAULT = Scoring("shipped_default")
#: Muraja's own strict mode: no soft-pair or shaddah forgiveness, the phoneme gate on and haraka
#: drops counted (``ScoringParameters.strict``, ``FollowAlong/FollowAlongTypes.swift:111-139``).
#: Every flag is the mode's own, so this is not one of :data:`SCORINGS`' allowance runs.
STRICT = Scoring("strict", mode="strict")
#: What the follow-along audit reports at :data:`CURRENT_COMMIT`: Muraja's own strict mode and
#: the shipped default. Not part of :data:`SCORINGS`, whose runs the frozen readouts pin.
AUDIT_SCORINGS: tuple[Scoring, ...] = (STRICT, SHIPPED_DEFAULT)
#: Balanced with ADR-0012's three allowances on: soft pairs, shaddah suppression, tashkeel hidden.
ALLOWANCES_ON = Scoring("allowances_on", tashkeel_shown=False)


@dataclass(frozen=True)
class Allowance:
    """One ADR-0012 allowance: how to switch it off, and the sites it affects (decided from the
    truth record alone)."""

    name: str
    switch_off: Callable[[Scoring], Scoring]
    affects: Callable[[TruthSite], bool]


def _in_geminate(site: TruthSite) -> bool:
    index, letter = site.reference_index, site.reference[site.reference_index]
    return letter in (site.reference[index - 1 : index], site.reference[index + 1 : index + 2])


ALLOWANCES: tuple[Allowance, ...] = (
    Allowance(
        "soft_pair_forgiveness",
        lambda s: replace(s, soft_pairs_enabled=False),
        lambda site: site.mark in SOFT_PAIRS,
    ),
    Allowance(
        "shaddah_suppression",
        lambda s: replace(s, shaddah_suppression=False),
        # held geminates, and the tashkeel an un-collapsed geminate exposes (ADR-0012)
        lambda site: (site.mark == SHADDAH and site.prescribed == HELD)
        or (family(site.mark) == TASHKEEL and _in_geminate(site)),
    ),
    Allowance(
        "tashkeel_toggle",
        lambda s: replace(s, tashkeel_shown=True),
        lambda site: family(site.mark) == TASHKEEL,
    ),
)


def all_off(scoring: Scoring) -> Scoring:
    for allowance in ALLOWANCES:
        scoring = allowance.switch_off(scoring)
    return scoring


#: Every scoring a report replays: the baseline, each allowance off alone (the Tashkeel one is
#: the shipped default), and all three off.
SCORINGS: tuple[Scoring, ...] = (
    ALLOWANCES_ON,
    replace(ALLOWANCES[0].switch_off(ALLOWANCES_ON), name="soft_pair_forgiveness_off"),
    replace(ALLOWANCES[1].switch_off(ALLOWANCES_ON), name="shaddah_suppression_off"),
    SHIPPED_DEFAULT,
    replace(all_off(ALLOWANCES_ON), name="allowances_off"),
)


def allowance_off(allowance: Allowance) -> Scoring:
    """The scoring of :data:`SCORINGS` that is :data:`ALLOWANCES_ON` with ``allowance`` off."""
    off = allowance.switch_off(ALLOWANCES_ON)
    return next(s for s in SCORINGS if replace(s, name=off.name) == off)


def ft_fold_scorings(scoring: Scoring) -> list[Scoring]:
    """``scoring`` under no fold, each :data:`FT_FOLD_GROUPS` group alone, and all together.

    The four runs #338's FT fold test reports; the first is ``scoring`` itself, so a report that
    shows the folds' effect always carries its unfolded baseline beside them.
    """
    sets = ((), *((group,) for group in FT_FOLD_GROUPS), FT_FOLD_GROUPS)
    return [replace(scoring, name=scoring.name + "".join(f"+{f}" for f in folds), ft_folds=folds)
            for folds in sets]


def displayed(quality: str, scoring: Scoring) -> str:
    """The kept quality as the reader sees it (``GradeFilter+iOS.swift:68-73, 80-85``)."""
    if quality == TASHKEEL_ERROR and not scoring.tashkeel_shown:
        return CORRECT
    if quality == MINOR and scoring.mode == "lenient":
        return CORRECT
    return quality


# --- the checks an item is graded on ----------------------------------------------------------------
#: The recorded check sequence (module docstring) and the single-decode approximation, and the
#: statement a report carries for each.
RECORDED_CHECKS = "recorded_check_sequence"
SINGLE_DECODE = "single_decode_on_app_cadence"
APPROXIMATIONS = {
    RECORDED_CHECKS: (
        "Each check Muraja would run over the item's audio (a hop per second once 5 s are "
        "pending, a preview per 200 ms once 2 s are, and the stop's decode of what is pending) "
        "was decoded on its own audio, featurised, split and stripped as the app does it "
        "(`training.decoding`, `APP_CHECKS`), and replayed through Muraja's engine, the stop "
        "through its final alignment pass. The audio is taken to arrive in 200 ms steps with "
        "every inference instantaneous; the speech detector is not modelled, so no silence flush "
        "fires and the VAD gate and window/preview hallucination gates are bypassed (the reciter "
        "speaks throughout the item); and the decodes are PyTorch bf16, not the device's CoreML. "
        "None of these is known to move grades one way only: this estimates the device's grades, "
        "it does not bound them. The session starts on the item's first word."
    ),
    SINGLE_DECODE: (
        "Each item has one decode per arm, not one per Muraja check. The checks Muraja would run "
        "over the item's audio (a hop per second once 5 s are pending, a preview per 200 ms once "
        "2 s are) are replayed through Muraja's engine with each check's text cut from that one "
        "decode, its characters spread evenly over the item's samples; the audio after the last "
        "whole 200 ms step goes to the closing flush. The session starts on the item's first "
        "word. Placement, grading, the "
        "ratchet, the hold buffer and the end-word holdback are Muraja's own; a check that would "
        "decode differently from the whole-item decode is not represented. Each item is one "
        "session, ended by a silence flush."
    ),
}


def single_decode_checks(decode: str, n_samples: int) -> list[dict]:
    """The checks Muraja would run over an item of ``n_samples``, each cut from one decode.

    The transcriber's schedule (:func:`training.decoding.check_schedule`, exact sample counts)
    with each inference's text cut from ``decode``, its Characters spread evenly over the
    samples: a window's hop is its first second and its overlap the rest, and a preview is all
    of its audio. Updates with nothing in them are not sent, as the transcriber sends none
    (:func:`training.decoding.make_check`). The schedule's last inference, the recorded
    sequence's stop, is sent here as a silence flush of its audio, as #123 defined this
    approximation; the fallback's grades are kept exactly as they were.
    """
    chars = clusters(decode)
    per_sample = len(chars) / n_samples if n_samples else 0.0

    def text(start: int, end: int) -> str:
        return "".join(chars[round(start * per_sample) : round(end * per_sample)])

    checks = []
    for span in check_schedule(n_samples):
        if span.kind == WINDOW:
            hop = span.start + HOP_SAMPLES
            check = make_check(WINDOW, text(span.start, hop), text(hop, span.end))
        elif span.kind == PREVIEW:
            check = make_check(PREVIEW, "", text(span.start, span.end))
        else:  # STOP
            check = make_check(FLUSH, text(span.start, span.end), "")
        if check is not None:
            checks.append(check)
    return checks


# --- truth sites on Muraja's reference --------------------------------------------------------------
@dataclass(frozen=True)
class MurajaSite:
    """A site on Muraja's reference: the phoneme word (1-based) its carrier sits in, and the
    ordinal of the carrier's phoneme group in that word, ``None`` when the carrier itself has no
    counterpart on Muraja's reference (the word is still known from its neighbours)."""

    surah: int
    ayah: int
    word: int
    group: int | None


def highlights(letters: dict) -> tuple[frozenset[int], ...]:
    """Per phoneme group of a word, the printed graphemes the app marks for an error there: the
    harness's ``phonemeGroupCharIndices`` (scalar indices of the printed word) taken to grapheme
    indices as ``toGraphemeIndices`` does (``App/MistakeSnippetRenderer.swift:350-363``), an
    index past the printed text marking nothing."""
    grapheme_of = graphemes(letters["text"])
    return tuple(
        frozenset(grapheme_of[i] for i in group if 0 <= i < len(grapheme_of))
        for group in letters["group_chars"]
    )


def _ayah(site: TruthSite) -> tuple[int, int]:
    surah, ayah = site.surah_ayah.split(":")
    return int(surah), int(ayah)


def graphemes(text: str) -> list[int]:
    """The grapheme index of each code point of ``text``: a base and the marks that extend it
    (Swift's ``Character``, for the Arabic script's Mn/Me marks)."""
    index, out = -1, []
    for char in text:
        if index < 0 or unicodedata.category(char) not in ("Mn", "Me"):
            index += 1
        out.append(index)
    return out


#: The shortest run of identical characters a site's word may be placed by when its carrier
#: has no counterpart: shorter runs match by coincidence.
ANCHOR_RUN = 3


@lru_cache(maxsize=1024)
def anchored_alignment(text: str, reference: str) -> tuple[dict[int, int], frozenset[int]]:
    """Map each index of ``text`` to its counterpart in ``reference``, and which are anchored.

    Spaces are ignored on both sides, but the indices are the two strings' own code points,
    spaces counted: ``"abc de"`` against ``"abcde"`` maps ``4`` (``"d"``) to ``3``.

    A character maps when it aligns in an ``equal`` run, or — a pausal ``ه`` against the wasl
    ``ت`` of a taa marbuta's tanween (:func:`_pausal_taa`) — in a ``replace``, where only the
    first index maps. An index is *anchored* when its ``equal`` run is at least
    :data:`ANCHOR_RUN` long: a placement anchor, not a coincidental match. A mismatched
    character, or either side empty, maps to nothing.

    Both results are cached and shared: callers must not mutate them.
    """
    a = [i for i, c in enumerate(text) if c != " "]
    b = [i for i, c in enumerate(reference) if c != " "]
    left, right = [text[i] for i in a], [reference[i] for i in b]
    mapping: dict[int, int] = {}
    anchored: set[int] = set()
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, left, right, autojunk=False).get_opcodes():
        if tag == "equal":
            for k in range(i2 - i1):
                mapping[a[i1 + k]] = b[j1 + k]
                if i2 - i1 >= ANCHOR_RUN:
                    anchored.add(a[i1 + k])
        elif tag == "replace" and _pausal_taa(left[i1:i2], right[j1:j2]):
            mapping[a[i1]] = b[j1]
    return mapping, frozenset(anchored)


def counterpart(text: str, index: int, reference: str) -> int | None:
    """The index in ``reference`` that ``text[index]`` aligns to, spaces ignored on both sides.

    Matched characters map one to one. The one spelling difference mapped across is a taa
    marbuta at a pause: a pausal ``ه`` against the wasl ``ت`` group Muraja's reference holds
    (``تَںںں``, ``تِن``, ``تِوو``) maps to that ``ت``. Anything else spelled differently maps to
    nothing (``None``)."""
    return anchored_alignment(text, reference)[0].get(index)


def counterparts_in(text: str, reference: str) -> dict[int, int]:
    """Each index of ``reference`` some character of ``text`` aligns to (:func:`counterpart`'s
    alignment), with that character's index: the reference characters ``text`` also holds."""
    return {position: index for index, position in anchored_alignment(text, reference)[0].items()}


def _pausal_taa(realized: Sequence[str], reference: Sequence[str]) -> bool:
    """A pausal ``ه`` (with its marks) against a ``ت`` with its marks and at most a run of one
    repeated letter, the tanween's spelling."""
    def bare(chars: Sequence[str]) -> list[str]:
        return [c for c in chars if not unicodedata.combining(c)]

    left, right = bare(realized), bare(reference)
    return left == ["ه"] and right[:1] == ["ت"] and len(set(right[1:])) <= 1


class MurajaText:
    """Muraja's reference phonemes and phoneme groups, read from the harness's ``quran.db``."""

    def __init__(self, quran_db: Path):
        self._db = sqlite3.connect(f"file:{quran_db}?mode=ro", uri=True)

    def phonemes(self, surah: int, ayah: int) -> str:
        (text,) = self._db.execute(
            "SELECT phonemes FROM ayahs WHERE surah=? AND ayah=?", (surah, ayah)
        ).fetchone()
        return text

    def _text_word(self, surah: int, ayah: int, word: int) -> int:
        """The printed word a phoneme word is drawn on (``MistakeSnippetRenderer.swift:142``)."""
        row = self._db.execute(
            "SELECT MIN(text_word) FROM word_map WHERE surah=? AND ayah=? AND phoneme_word=?",
            (surah, ayah, word),
        ).fetchone()
        return row[0] if row and row[0] is not None else word

    def phoneme_word(self, surah: int, ayah: int, text_word: int) -> int:
        """The phoneme word a printed word (1-based) is recited in (``word_map``)."""
        row = self._db.execute(
            "SELECT phoneme_word FROM word_map WHERE surah=? AND ayah=? AND text_word=?",
            (surah, ayah, text_word),
        ).fetchone()
        if row is None:
            raise KeyError(f"{surah}:{ayah} has no printed word {text_word}")
        return row[0]

    def text_words(self, surah: int, ayah: int, word: int) -> list[int]:
        """The printed words (1-based) a phoneme word is recited from (``word_map``)."""
        return [row[0] for row in self._db.execute(
            "SELECT text_word FROM word_map WHERE surah=? AND ayah=? AND phoneme_word=? ORDER BY text_word",
            (surah, ayah, word))]

    def printed(self, surah: int, ayah: int, word: int) -> str:
        """The printed text of a phoneme word: its printed words, space-joined."""
        return " ".join(self._db.execute(
            "SELECT text FROM words WHERE surah=? AND ayah=? AND word=?", (surah, ayah, w)).fetchone()[0]
            for w in self.text_words(surah, ayah, word))

    def word_groups(self, surah: int, ayah: int, word: int) -> list[tuple[int, int]]:
        """A phoneme word's groups as code-point spans of the ayah's phonemes, through the first
        printed word the phoneme word is drawn on."""
        return list(
            self._db.execute(
                "SELECT ph_start, ph_end FROM phoneme_groups WHERE surah=? AND ayah=? AND uthmani_word=? "
                "ORDER BY ph_start",
                (surah, ayah, self._text_word(surah, ayah, word)),
            )
        )

    def word_rows(self, surah: int, ayah: int, word: int) -> list[str]:
        """A phoneme word's ``phoneme_groups`` rows, in order: the row a ``WordError.groupIndex``
        names from Muraja 028bc51 (``e0b8b18``), through the first printed word the phoneme word
        is drawn on, as :meth:`word_groups` does."""
        return [row[0] for row in self._db.execute(
            "SELECT group_text FROM phoneme_groups WHERE surah=? AND ayah=? AND uthmani_word=? "
            "ORDER BY ph_start",
            (surah, ayah, self._text_word(surah, ayah, word)),
        )]

    def locate(self, site: TruthSite) -> MurajaSite | None:
        """The site on Muraja's reference: its word from the carrier, or, when the carrier has
        no counterpart, from its anchored neighbours (:meth:`_word_of`); ``None`` when neither
        places it."""
        surah, ayah = _ayah(site)
        reference = self.phonemes(surah, ayah)
        position = counterpart(site.reference, site.reference_index, reference)
        if position is not None:
            word = reference[:position].count(" ") + 1
        else:
            word = self._word_of(site, reference)
            if word is None:
                return None
        group = None
        if position is not None:
            groups = self.word_groups(surah, ayah, word)
            group = next((g for g, (lo, hi) in enumerate(groups) if lo <= position < hi), None)
        return MurajaSite(surah, ayah, word, group)

    @staticmethod
    def _word_of(site: TruthSite, reference: str) -> int | None:
        """The Muraja word an unmatched carrier belongs to, read off its immediate neighbours and
        never off whitespace, which the phonetizer drops where it runs two words together (#129).

        The character just before the carrier and the first one after its own marks (spaces
        skipped) are its neighbours. A neighbour counts only when it is anchored (in a matched
        run of at least :data:`ANCHOR_RUN`). The carrier takes the word of its anchored
        neighbours when they agree; with none, or two that disagree, it is not placed (``None``):
        a word recited twice, or one whose letters around the carrier match nothing, never
        borrows a neighbouring word's grade."""
        text, index = site.reference, site.reference_index
        mapping, anchored = anchored_alignment(text, reference)
        before = index - 1
        while before >= 0 and text[before] == " ":
            before -= 1
        after = index + 1
        while after < len(text) and (text[after] == " " or unicodedata.combining(text[after])):
            after += 1
        words = {reference[: mapping[i]].count(" ") + 1 for i in (before, after) if i in anchored}
        if len(words) != 1:
            return None
        (word,) = words
        return word

    def word_phonemes(self, where: MurajaSite) -> str:
        """The phonemes of a placed site's word on Muraja's reference."""
        return self.phonemes(where.surah, where.ayah).split(" ")[where.word - 1]

    def start_word(self, site: TruthSite) -> int:
        """The phoneme word the site's item starts on (word 1 when its start has no counterpart)."""
        surah, ayah = _ayah(site)
        reference = self.phonemes(surah, ayah)
        first = next(i for i, c in enumerate(site.reference) if c != " ")
        position = counterpart(site.reference, first, reference)
        return 1 if position is None else reference[:position].count(" ") + 1


# --- the harness -----------------------------------------------------------------------------------
@dataclass(frozen=True)
class Harness:
    """A built harness (``tools/muraja_harness/build.sh``), as its ``harness.json`` records it."""

    binary: Path
    quran_db: Path
    layout_db: Path
    muraja_commit: str
    compiler: str
    #: The build record the binary prints first, holding its protocol and its scoring keys.
    build: dict = field(default_factory=dict, compare=False)

    @classmethod
    def locate(
        cls, root: Path = HARNESS_ROOT, commit: str = MURAJA_COMMIT, binary: str = ITEM_BINARY
    ) -> Harness | None:
        """One binary (``harness.json``'s ``binary`` key: :data:`ITEM_BINARY` or
        :data:`LOG_REPLAY_BINARY`) of the harness built for ``commit``, or ``None`` when there
        is none or when the binary does not report :data:`HARNESS_PROTOCOL` (a stale build:
        rebuild it with ``build.sh``)."""
        manifest = root / commit / "harness.json"
        if not manifest.exists():
            return None
        record = json.loads(manifest.read_text(encoding="utf-8"))
        if binary not in record:
            return None
        harness = cls(
            Path(record[binary]), Path(record["quran_db"]), Path(record["layout_db"]),
            record["muraja_commit"], record["compiler"],
        )
        present = all(p.exists() for p in (harness.binary, harness.quran_db, harness.layout_db))
        if not present or harness.muraja_commit != commit:
            return None
        build, _ = harness._run_one([])
        speaks = build.get("protocol_version") == HARNESS_PROTOCOL and build["muraja_commit"] == commit
        return replace(harness, build=build) if speaks else None

    def check(self, requests: Sequence[dict]) -> None:
        """Refuse a request with a scoring key the binary does not declare."""
        declared = set(self.build["scoring_keys"])
        unknown = sorted({key for r in requests for s in r["scorings"] for key in s if _camel(key) not in declared})
        if unknown:
            raise ValueError(f"the harness binary does not support the scoring keys {unknown}; rebuild it")

    def run(
        self, requests: Iterable[dict], workers: int = HARNESS_WORKERS, env: Mapping[str, str] | None = None
    ) -> tuple[dict, list[dict]]:
        """The build record the binary prints, and one result per request and scoring, in
        request order. Each request is its own session, so the requests are split into
        ``workers`` contiguous runs graded by as many binaries at once. ``env`` is added to each
        binary's environment (the log replay reads its scoring mode from ``REPLAY_MODE``)."""
        if self.build.get("muraja_commit") != self.muraja_commit:
            raise ValueError(
                f"the binary's build record names {self.build.get('muraja_commit')}, not "
                f"{self.muraja_commit}: rebuild it with `bash {BUILD_SCRIPT} {self.muraja_commit}`")
        requests = list(requests)
        self.check(requests)
        size = max(1, -(-len(requests) // workers))
        chunks = [requests[i:i + size] for i in range(0, len(requests), size)] or [[]]
        with ThreadPoolExecutor(len(chunks)) as pool:
            runs = list(pool.map(lambda chunk: self._run_one(chunk, env), chunks))
        builds = {json.dumps(build, sort_keys=True) for build, _ in runs} | {json.dumps(self.build, sort_keys=True)}
        if len(builds) != 1:
            raise ValueError(f"the harness binaries printed different build records: {builds}")
        return runs[0][0], [result for _, results in runs for result in results]

    def _run_one(self, requests: list[dict], env: Mapping[str, str] | None = None) -> tuple[dict, list[dict]]:
        payload = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in requests)
        completed = subprocess.run(
            [str(self.binary), str(self.quran_db)],
            input=payload, capture_output=True, text=True, check=True,
            env={**os.environ, **(env or {}), "QURAN_LAYOUT_DB_PATH": str(self.layout_db)},
        )
        build, *results = (json.loads(line) for line in completed.stdout.splitlines() if line)
        return build, results


def require_harness(commit: str = MURAJA_COMMIT) -> Harness:
    harness = Harness.locate(commit=commit)
    if harness is None:
        raise SystemExit(f"no Muraja harness for {commit} under {HARNESS_ROOT}; "
                         f"build it with `bash {BUILD_SCRIPT} {commit}`")
    return harness


# --- items in, site outcomes out -------------------------------------------------------------------
@dataclass(frozen=True)
class Item:
    """One item to grade: its sites (one realized reference in one ayah) and the checks the
    engine replays, recorded (:meth:`training.decoding.Decoder.app_checks`) or cut from one
    decode (:func:`single_decode_checks`). A sampled word (:mod:`tadabur.word_sample`) is
    graded as a site whose carrier is the word's first letter: placement reads only its id,
    ayah, realized reference and that index, and only its word's grade is read."""

    key: str
    sites: tuple[TruthSite | SampledWord, ...]
    checks: tuple[dict, ...]


@dataclass(frozen=True)
class SiteGrade:
    """A site's outcome under one scoring, and the kept grade it was read from."""

    outcome: str
    quality: str | None = None
    errors: tuple = field(default=(), compare=False)
    #: The checks (indices into the item's checks) whose own grade of the word is the one kept:
    #: the check that set the kept grade, or every check that graded the word so.
    setting_checks: tuple[int, ...] = field(default=(), compare=False)


def site_outcome(
    where: MurajaSite | None, kept: dict | None, marks: Sequence[frozenset[int]], scoring: Scoring
) -> SiteGrade:
    """What the kept grade of the site's word means for the site (module docstring)."""
    if where is None:
        return SiteGrade(UNPLACED)
    if kept is None or kept["quality"] == PENDING:
        return SiteGrade(NOT_GRADED, kept["quality"] if kept else None)
    shown = displayed(kept["quality"], scoring)
    errors = tuple(kept["errors"])
    if shown == CORRECT:
        return SiteGrade(NOT_FLAGGED, shown, errors)
    if where.group is None or where.group >= len(marks):
        return SiteGrade(FLAGGED_UNATTRIBUTED, shown, errors)
    marked = set().union(*(marks[e["group_index"]] for e in errors if e["group_index"] < len(marks)))
    return SiteGrade(FLAGGED if marked & marks[where.group] else FLAGGED_ELSEWHERE, shown, errors)


def engine_runs(scorings: Sequence[Scoring]) -> list[dict]:
    """The engine runs a harness request asks for: one per distinct engine configuration among
    ``scorings``, each named by its :attr:`Scoring.engine_name`."""
    engines = {s.engine_name: s for s in scorings}
    return [
        {
            "name": name,
            "mode": s.mode,
            "soft_pairs_enabled": s.soft_pairs_enabled,
            "shaddah_suppression": s.shaddah_suppression,
            **({"soft_pairs_disabled": list(s.soft_pairs_disabled)} if s.soft_pairs_disabled else {}),
            **({"ft_folds": list(s.ft_folds)} if s.ft_folds else {}),
            **({"model_hears_sukun": True} if s.model_hears_sukun else {}),
        }
        for name, s in sorted(engines.items())
    ]


@dataclass(frozen=True)
class Placement:
    """Where an item's session runs on Muraja's reference: its ayah, the phoneme word the
    session starts on, and where each of its sites sits (``None`` when unplaced)."""

    surah: int
    ayah: int
    start_word: int
    where: dict[str, MurajaSite | None]


def place(item: Item, text: MurajaText) -> Placement:
    """The item placed from its sites' realized references (:meth:`MurajaText.locate`,
    :meth:`MurajaText.start_word`)."""
    surah, ayah = _ayah(item.sites[0])
    return Placement(surah, ayah, text.start_word(item.sites[0]),
                     {site.site_id: text.locate(site) for site in item.sites})


def request(item: Item, placement: Placement, scorings: Sequence[Scoring]) -> dict:
    """The harness request for a placed item (one engine run per distinct engine
    configuration)."""
    return {
        "item": item.key,
        "surah": placement.surah,
        "ayah": placement.ayah,
        "start_word": placement.start_word,
        "report_words": sorted({w.word for w in placement.where.values() if w is not None}),
        "checks": list(item.checks),
        "scorings": engine_runs(scorings),
    }


def build_request(item: Item, text: MurajaText, scorings: Sequence[Scoring]) -> tuple[dict, dict]:
    """The harness request for an item placed by :func:`place`, and where each of its sites
    sits on Muraja's reference."""
    placement = place(item, text)
    return request(item, placement, scorings), placement.where


@dataclass(frozen=True)
class AppOutcomes:
    """Every site's outcome per scoring, and the harness build that graded them."""

    #: ``[scoring name][(item key, site id)]``
    grades: dict[str, dict[tuple[str, str], SiteGrade]]
    build: dict
    #: Site ids whose word has no counterpart on Muraja's reference (always ``unplaced``).
    unplaced: tuple[str, ...]
    #: Site ids whose word is placed but whose carrier has no counterpart.
    unattributed: tuple[str, ...]


def setting_checks(checks: Sequence[dict], word: int, kept: dict | None) -> tuple[int, ...]:
    """The checks whose own grade of ``word`` (the harness's per-check statuses, before the
    ratchet) is the kept one: its quality, or the quality the end-word holdback withheld, its
    score and its errors."""
    if kept is None or not checks:
        return ()
    same = (kept["quality"], kept["score"], kept["errors"])
    return tuple(i for i, check in enumerate(checks) for status in check["statuses"]
                 if status["word"] == word
                 and (status.get("withheld") or status["quality"], status["score"], status["errors"]) == same)


def word_traces(
    request: Mapping, results: Iterable[dict], scorings: Sequence[Scoring]
) -> list[dict]:
    """One row per graded word per scoring: the kept grade, the letters the app marks for its
    errors (:func:`highlights`' mapping), every check's own pre-ratchet status of the word with
    that check's hop and overlap text (the request's own, never a device log's clipped preview),
    and the checks that set the kept grade (:func:`setting_checks`).

    ``results`` is the run that graded ``request``: a batch of requests keys each result by item
    and scoring, and a trace never reads another item's result (a missing one raises). Rows follow
    ``scorings``' order; a scoring whose engine run another also reads (the Tashkeel toggle is
    display only) repeats that run's row, differing only in ``scoring``."""
    by_engine = {(result["item"], result["scoring"]): result for result in results}
    rows: list[dict] = []
    for scoring in scorings:
        result = by_engine.get((request["item"], scoring.engine_name))
        if result is None:
            raise ValueError(f"no harness result for {request['item']} under {scoring.name}: "
                             "trace a request against the run that graded it")
        letters = {word["word"]: word for word in result.get("letters", ())}
        for kept in result["final"]:
            word = kept["word"]
            marks = highlights(letters[word]) if word in letters else ()
            rows.append({
                "item": request["item"],
                "scoring": scoring.name,
                "word": word,
                "quality": kept["quality"],
                "score": kept["score"],
                "withheld": kept.get("withheld"),
                "errors": kept["errors"],
                "marked": sorted({letter for error in kept["errors"]
                                  if error["group_index"] < len(marks)
                                  for letter in marks[error["group_index"]]}),
                "checks": [{
                    "hop": check.get("hop", ""),
                    "overlap": check.get("overlap", ""),
                    "flush": check["flush"],
                    **({"stop": True} if check.get("stop") else {}),
                    "status": next((status for status in result["checks"][i]["statuses"]
                                    if status["word"] == word), None),
                } for i, check in enumerate(request["checks"])],
                "setting_checks": list(setting_checks(result["checks"], word, kept)),
            })
    return rows


def read_results(
    items: Sequence[Item], where: dict, results: Iterable[dict], scorings: Sequence[Scoring], build: dict
) -> AppOutcomes:
    """Parse the harness's results into every site's outcome under every scoring."""
    results = list(results)
    kept = {(r["item"], r["scoring"]): {s["word"]: s for s in r["final"]} for r in results}
    checks = {(r["item"], r["scoring"]): r["checks"] for r in results}
    marks = {(r["item"], w["word"]): highlights(w) for r in results for w in r["letters"]}
    grades: dict[str, dict[tuple[str, str], SiteGrade]] = {s.name: {} for s in scorings}
    for item in items:
        for site in item.sites:
            loc = where[item.key][site.site_id]
            word_marks = marks.get((item.key, loc.word), ()) if loc else ()
            for scoring in scorings:
                status = kept[(item.key, scoring.engine_name)].get(loc.word) if loc else None
                grades[scoring.name][(item.key, site.site_id)] = replace(
                    site_outcome(loc, status, word_marks, scoring),
                    setting_checks=setting_checks(checks[(item.key, scoring.engine_name)], loc.word, status) if loc else ())
    placed = [(s.site_id, where[i.key][s.site_id]) for i in items for s in i.sites]
    unplaced = sorted({site_id for site_id, loc in placed if loc is None})
    unattributed = sorted({site_id for site_id, loc in placed if loc is not None and loc.group is None})
    return AppOutcomes(grades, build, tuple(unplaced), tuple(unattributed))


def grade_items(items: Sequence[Item], scorings: Sequence[Scoring], harness: Harness) -> AppOutcomes:
    """Replay every item under every scoring through the harness, placed by :func:`place`."""
    text = MurajaText(harness.quran_db)
    return grade_placed(items, {item.key: place(item, text) for item in items}, scorings, harness)


def grade_placed(
    items: Sequence[Item], placements: Mapping[str, Placement], scorings: Sequence[Scoring],
    harness: Harness,
) -> AppOutcomes:
    """Replay every item under every scoring through the harness, at the placement the caller
    knows (``placements`` by item key)."""
    build, results = harness.run([request(item, placements[item.key], scorings) for item in items])
    where = {key: placement.where for key, placement in placements.items()}
    return read_results(items, where, results, scorings, build)
